# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import copy
import dataclasses
import gc
import inspect
import json
import logging
import re
from functools import partial
from typing import Dict, List

import torch
from executorch.backends.qualcomm._passes import FoldQDQ, I64toI32, TagQuantIO
from executorch.backends.qualcomm._passes.build_quant_io import BuildQuantIo
from executorch.backends.qualcomm._passes.qnn_pass_manager import (
    get_qnn_pass_manager_cls,
)
from executorch.backends.qualcomm.builders.utils import (
    get_attr_from_target,
    is_graph_output,
    set_attr_from_target,
)
from executorch.backends.qualcomm.export_utils import make_quantizer
from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype
from executorch.backends.qualcomm.utils.constants import (
    QCOM_PASS_ACTIVATE_KEY,
    QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY,
)
from executorch.backends.qualcomm.utils.utils import (
    convert_linear_to_conv2d,
    to_edge_transform_and_lower_to_qnn,
    update_spill_fill_size,
)
from executorch.devtools.backend_debug import print_delegation_info
from executorch.examples.models.llama.hf_download import (
    download_and_convert_hf_checkpoint,
)
from executorch.examples.models.llama.source_transformation.quantize import (
    get_quant_embedding_transform,
)
from executorch.examples.qualcomm.oss_scripts.llama import (
    LLM_VARIANT_ARCHS,
    LLMModelConfig,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset import (
    DataConfig,
    DatasetBuilder,
    ModalityEncoderDataset,
)
from executorch.examples.qualcomm.oss_scripts.llama.decoder_constants import (
    AUDIO_ENCODER,
    DECODE_QDQ_FILENAME,
    DECODER_GRAPH_NAMES,
    LFM3_DECODER_MODELS,
    TEXT_DECODER,
    TEXT_ENCODER,
    TOK_EMBEDDING,
    TOK_EMBEDDING_GRAPH_NAMES,
    VISION_ENCODER,
)
from executorch.examples.qualcomm.oss_scripts.llama.encoder.encoder_config import (
    AudioModalityConfig,
    GraniteSpeechEncoder,
)
from executorch.examples.qualcomm.oss_scripts.llama.encoder.encoder_quant_recipe import (
    EncoderQuantRecipe,
)
from executorch.examples.qualcomm.oss_scripts.llama.evaluator.lm_eval_adapter import (
    run_lm_eval,
)
from executorch.examples.qualcomm.oss_scripts.llama.inference import (
    DecoderInference,
    EncoderInference,
)
from executorch.examples.qualcomm.oss_scripts.llama.mix_precision_analyzer import (
    PerLayerSqnrAnalyzer,
    save_suggest_recipes,
)
from executorch.examples.qualcomm.oss_scripts.llama.model.embedding import (
    TokenEmbedding,
)
from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
    LlamaModel,
    ModelArgs,
)
from executorch.examples.qualcomm.oss_scripts.llama.quantize import (
    PTQStrategy,
    QATStrategy,
)
from executorch.examples.qualcomm.oss_scripts.llama.static_llm_quant_recipe import (
    StaticLLMQuantRecipe,
)
from executorch.examples.qualcomm.oss_scripts.llama.tokenizer import TokenizerWrapper
from executorch.examples.qualcomm.oss_scripts.llama.train.config import TrainingArgs
from executorch.examples.qualcomm.oss_scripts.llama.wrappers.base_component import (
    Component,
    get_model_specific_kwargs,
    log_info,
    Mode,
    process_model_args,
    Processor,
    Request,
)
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.capture._config import ExecutorchBackendConfig
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
from executorch.extension.llm.custom_ops import model_sharding
from executorch.extension.llm.export.builder import DType
from torch.utils.data import DataLoader
from torchao.quantization.pt2e import MinMaxObserver, move_exported_model_to_train
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)
from transformers import AutoModel, AutoModelForSpeechSeq2Seq


def is_node_src_start_with_name(node: torch.fx.Node, kv_cache_prefix: str) -> bool:
    """
    Return True if any NodeSource in node.meta['from_node'] has a name
    starting with `kv_cache_prefix`. Used to identify K/V cache nodes by their
    "k_" or "v_" name prefix in the traced graph.
    """

    def has_source_name_prefix(
        node_src: torch.fx.traceback.NodeSource, kv_cache_prefix: str
    ) -> bool:

        name = getattr(node_src, "name", None)
        if isinstance(name, str) and name.startswith(kv_cache_prefix):
            return True

        children = getattr(node_src, "from_node", None)
        if not children:
            return False

        for src in children:
            if has_source_name_prefix(src, kv_cache_prefix):
                return True

        return False

    node_srcs = node.meta.get("from_node", None)
    if not node_srcs:
        return False

    return any(
        has_source_name_prefix(node_src, kv_cache_prefix) for node_src in node_srcs
    )


class TextDecoder(Component):
    def __init__(
        self,
        control_args: argparse.Namespace,
        config: LLMModelConfig,
        mode: Mode,
        apply_embedding: bool = False,
    ):
        self.control_args = control_args
        self.config = config
        self.mode = mode
        self.pass_manager_cls = get_qnn_pass_manager_cls()
        self.passes_job = self.pass_manager_cls.get_capture_program_passes()
        self.dep_table = (
            self.pass_manager_cls.get_passes_dependency_for_capture_program()
        )
        self.meta = {}
        recipe_cls = (
            self.config.qat_recipe
            if control_args.qat and self.config.qat_recipe
            else self.config.quant_recipe
        )
        self.quant_recipe: StaticLLMQuantRecipe = (
            recipe_cls(mode == Mode.CALIBRATE) if recipe_cls else None
        )

        # For multimodal embedding
        self.apply_embedding = apply_embedding
        self.tok_embedding_passes_job = (
            self.pass_manager_cls.get_capture_program_passes()
            if apply_embedding
            else None
        )
        self.tok_embedding_dep_table = (
            self.pass_manager_cls.get_passes_dependency_for_capture_program()
            if apply_embedding
            else None
        )

        # load static llama model args
        if control_args.decoder_model == "gemma4-e2b":
            from executorch.examples.models.gemma4.text_decoder.gemma4_config import (
                Gemma4Config,
            )

            params_path = config.params_path
            self.gemma4_config = Gemma4Config.from_json(params_path)
            self.gemma4_config.use_kv_cache = True
            self.gemma4_config.max_batch_size = 1
            self.gemma4_config.max_seq_len = control_args.max_seq_len
            self.gemma4_config.max_context_len = control_args.max_context_len
            self.model_args = None
        else:
            params_path = (
                config.params_path
                if control_args.params is None
                else control_args.params
            )
            with open(params_path) as f:
                self.model_args = process_model_args(
                    control_args,
                    ModelArgs(**json.load(f)),
                    self.quant_recipe,
                    config,
                    mode,
                )
        # prepare instance
        self.tok_embedding, self.decoder = self._prepare_model()

        # check if sharding required
        if self.decoder is not None:
            if self.meta["get_n_layers"] >= self.config.num_sharding > 1:
                layer_prefix_offsets = None
                if self.control_args.decoder_model == "gemma4-e2b":
                    n_self = self.gemma4_config.num_self_decoder_layers
                    layer_prefix_offsets = {
                        "model.self_decoder.layers": 0,
                        "model.cross_decoder.layers": n_self,
                    }
                SplitGraph, setting = model_sharding.get_split_graph_pass(
                    self.meta["get_n_layers"],
                    shares=self.config.num_sharding,
                    pattern=self._get_sharding_get_pattern(),
                    layer_prefix_offsets=layer_prefix_offsets,
                )
                self.passes_job[SplitGraph] = setting
                self.dep_table[SplitGraph] = [FoldQDQ]
                self.dep_table[TagQuantIO] = [SplitGraph]
            else:
                logging.info(
                    f"Disabling sharding because the requested number of shards "
                    f"({self.config.num_sharding}) is not valid for the number of layers "
                    f"({self.meta['get_n_layers']}). "
                    "Sharding is enabled only when the number of shards is greater than 1 "
                    "and no greater than the number of layers."
                )

        self._decoder_inference = (
            DecoderInference(
                get_example_inputs=self.get_example_inputs,
                modality_token_ids=self.modality_token_ids,
                max_context_len=self.meta["get_max_context_len"],
                max_batch_size=self.meta["get_max_batch_size"],
                use_i64_token=self.control_args.embedding_quantize is not None,
            )
            if self.decoder is not None
            else None
        )

    def _get_sharding_get_pattern(self):
        if self.control_args.decoder_model == "gemma4-e2b":
            prefixes = [
                "model.cross_decoder.layers",
                "model.self_decoder.layers",
            ]
        else:
            prefixes = [
                "layers",
            ]
        prefix_alt = "|".join(re.escape(p) for p in prefixes)
        return rf"^(?:{prefix_alt})\.(\d+)"

    def _prepare_model(self):  # noqa: C901
        if (instance := self._get_model_instance()) is None:
            return None, None
        tok_embedding, decoder = instance
        # load parameters for HF models
        if self.control_args.checkpoint is None:
            if self.control_args.decoder_model == "gemma4-e2b":
                from executorch.examples.qualcomm.oss_scripts.gemma4.text_decoder.convert_weights import (
                    remap_keys,
                )
                from huggingface_hub import snapshot_download

                state_dict = self.config.convert_weights.__func__(
                    snapshot_download(repo_id=self.config.repo_id),
                    self.gemma4_config,
                    torch.float32,
                )
                state_dict = remap_keys(state_dict)
            else:
                checkpoint = download_and_convert_hf_checkpoint(
                    self.config.repo_id,
                    self.config.convert_weights.__func__,
                )
                state_dict = torch.load(
                    checkpoint, weights_only=True, map_location="cpu", mmap=True
                )
                if self.control_args.decoder_model in {
                    "gemma-2b",
                    "gemma2-2b",
                    "gemma3-1b",
                }:
                    for k, v in state_dict.items():
                        if "norm" not in k:
                            continue
                        # Llama does x.to(float16) * w whilst Gemma3 is (x * w).to(float16)
                        # See https://github.com/huggingface/transformers/pull/29402
                        state_dict[k] = v.float() + torch.ones(
                            v.shape, dtype=torch.float32
                        )
                for k, v in state_dict.items():
                    if "tok_embeddings.weight" == k:
                        state_dict[k] = (
                            v.float() * self.model_args.embedding_scale_factor
                        )
        else:
            state_dict = torch.load(
                self.control_args.checkpoint,
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )
            if "model" in state_dict:
                state_dict = state_dict["model"]

            if self.control_args.decoder_model == "stories260k":
                state_dict = {
                    k.replace("_orig_mod.", ""): v for k, v in state_dict.items()
                }

        # change to HF weight to improve the performance of RoPE in HTP backend.
        if self.config.transform_weight:

            def permute(w, heads, partial_rotary_dim):
                dim_0 = w.size(0)
                dim_1 = w.size(1)
                transformed_weight = (
                    w.view(
                        heads, -1, dim_0 // heads // 2 // partial_rotary_dim, 2, dim_1
                    )
                    .transpose(2, 3)
                    .reshape(dim_0, dim_1)
                )
                return transformed_weight

            # TODO: handle cases where input size isn't divisible.
            partial_rotary_dim = int(1 // self.model_args.partial_rotary_factor)
            for layer_i in range(decoder.n_layers):
                state_dict[f"layers.{layer_i}.attention.wq.weight"] = permute(
                    state_dict[f"layers.{layer_i}.attention.wq.weight"],
                    decoder.n_heads,
                    partial_rotary_dim,
                )
                state_dict[f"layers.{layer_i}.attention.wk.weight"] = permute(
                    state_dict[f"layers.{layer_i}.attention.wk.weight"],
                    decoder.n_kv_heads,
                    partial_rotary_dim,
                )

        decoder.load_state_dict(state_dict, strict=True, assign=True)

        if any([self.config.r1, self.config.r2]):
            raise RuntimeError(
                "SpinQuant (r1/r2) is no longer supported: the "
                "torchao.prototype.spinquant module has been deleted."
            )

        # perform model transformation
        for layer in decoder.layers:
            if hasattr(layer, "attention") and getattr(
                layer.attention, "prepare_attention_conv", None
            ):
                layer.attention.prepare_attention_conv()
            if getattr(layer.feed_forward, "prepare_feedforward_conv", None):
                layer.feed_forward.prepare_feedforward_conv()

        decoder = convert_linear_to_conv2d(decoder)

        # check dtype override
        if self.control_args.dtype_override is not None:
            dtype_override = DType[self.control_args.dtype_override]
            decoder = decoder.to(dtype_override.to_torch_dtype())

        # check embedding fallback
        if self.control_args.embedding_quantize:
            self.passes_job[I64toI32][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
                "skip_node"
            ] = {"tokens"}
            if self.apply_embedding:
                self.tok_embedding_passes_job[I64toI32][
                    QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY
                ]["skip_node"] = {"tokens"}

        if tok_embedding is not None:
            tok_embedding = tok_embedding.eval()

        return tok_embedding, decoder.eval()

    def _get_model_instance(self) -> LlamaModel:
        if self.mode == Mode.PREFILL and self.control_args.model_mode == "kv":
            return None
        use_i64_token = self.control_args.embedding_quantize is not None

        # get embedding model
        tok_embedding = None
        if (
            self.apply_embedding
            and self.control_args.decoder_model not in LFM3_DECODER_MODELS
        ):
            if AUDIO_ENCODER in self.config.modality_encoders:
                auto_model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self.config.repo_id, _attn_implementation="eager"
                )
            elif VISION_ENCODER in self.config.modality_encoders:
                auto_model = AutoModel.from_pretrained(
                    self.config.repo_id, _attn_implementation="eager"
                )
            tok_embedding = TokenEmbedding(
                auto_model.get_input_embeddings().to(torch.float32),
                self.model_args.max_batch_size,
                self.model_args.ar_len,
                self.model_args.vocab_size,
                self.model_args.dim,
                use_i64_token,
            )
        # get decoder model
        if self.control_args.decoder_model in {"gemma-2b", "gemma3-1b"}:
            # For gemma, we have preprocessed the weight of rmsnorm
            self.model_args.norm_type = "rmsnorm"

        if self.control_args.decoder_model == "gemma4-e2b":
            from executorch.examples.qualcomm.oss_scripts.gemma4.model_wrapper import (
                Gemma4TextModelWrapper,
            )

            ar_len = (
                self.control_args.prefill_ar_len
                if self.mode == Mode.PREFILL
                else (
                    self.control_args.max_context_len
                    if self.mode == Mode.CALIBRATE
                    else 1
                )
            )
            extra_kwargs = {
                # 32 is the sentinel for "unquantized KV IO"; get_kv_io_bit_width()
                # returns it too when the recipe has no default_quant_dtype.
                "kv_io_bit_width": (
                    self.quant_recipe.get_kv_io_bit_width() if self.quant_recipe else 32
                ),
            }
            decoder: Gemma4TextModelWrapper = Gemma4TextModelWrapper(
                self.gemma4_config,
                ar_len=ar_len,
                output_new_cache_only=True,
                output_cache=True,
                use_i64_token=use_i64_token,
                enable_masked_softmax=False,
                **extra_kwargs,
            )
        else:
            decoder: LlamaModel = LLM_VARIANT_ARCHS.get(
                self.control_args.decoder_model, LlamaModel
            )(
                self.model_args,
                ar_len=self.model_args.ar_len,
                output_new_cache_only=True,
                output_cache=True,
                use_i64_token=use_i64_token,
                **get_model_specific_kwargs(self.control_args, self.config),
            )
            if (
                self.apply_embedding
                and self.control_args.decoder_model in LFM3_DECODER_MODELS
            ):
                tok_embedding = TokenEmbedding(
                    decoder.tok_embeddings,
                    decoder.max_batch_size,
                    decoder.ar_len,
                    decoder.vocab_size,
                    decoder.dim,
                    use_i64_token,
                )

        self.meta = decoder.get_metadata()
        self.modality_token_ids = {
            modality: self.meta[key]
            for modality, key in (
                (AUDIO_ENCODER, "audio_token_id"),
                (VISION_ENCODER, "image_token_id"),
            )
            if modality in self.config.modality_encoders and key in self.meta
        }
        # get example input
        self.example_input = decoder.get_example_inputs()
        self.get_example_inputs = decoder.get_example_inputs
        self.export_input = (
            self.example_input[0],  # tokens or hidden_states
            *self.example_input[1],  # attn_mask
            *((self.example_input[2],) if decoder.use_kv_cache else []),  # pos_ids
            *(self.example_input[3] if decoder.use_kv_cache else []),  # k_caches
            *(self.example_input[4] if decoder.use_kv_cache else []),  # v_caches
        )
        self.io_shape = {
            # logit output
            (
                decoder.max_batch_size,
                decoder.ar_len,
                decoder.vocab_size,
            ),
        }
        # shape of k caches and v caches
        if self.control_args.decoder_model == "gemma4-e2b":
            # Gemma 4 has per-layer head_dim: sliding=256, full=512
            kv_head_dims = {
                self.meta["get_head_dim"],
                self.meta["get_global_head_dim"],
            }
            self.kv_cache_shape = set()
            for head_dim in kv_head_dims:
                self.kv_cache_shape.add((head_dim, self.meta["get_max_context_len"]))
                self.kv_cache_shape.add((self.meta["get_max_context_len"], head_dim))
                self.kv_cache_shape.add((head_dim, self.meta["get_ar_len"]))
                self.kv_cache_shape.add((self.meta["get_ar_len"], head_dim))
        else:
            self.kv_cache_shape = {
                # single head, kv input
                (self.meta["get_head_dim"], self.meta["get_max_context_len"]),
                (self.meta["get_max_context_len"], self.meta["get_head_dim"]),
                # single head, kv output
                (self.meta["get_head_dim"], self.meta["get_ar_len"]),
                (self.meta["get_ar_len"], self.meta["get_head_dim"]),
            }

        if self.apply_embedding:
            self.tok_embedding_export_input = (
                tok_embedding.get_example_input()
            )  # tokens

        return tok_embedding, decoder

    @property
    def attn_mask(self):
        """Attention mask for this decoder graph, used as a schema for dataset construction."""
        return self.example_input[1]

    def _save_logits_quant_attrs(self):
        for node in self.decoder.graph.nodes:
            if node.op == "output":
                for output_node in node.args[0]:
                    if (
                        output_node.target
                        == torch.ops.quantized_decomposed.dequantize_per_tensor.default
                    ):
                        source_node = output_node.args[0].args[0]
                        if source_node.meta["val"].size() in self.io_shape:
                            self.meta["get_logits_scale"] = output_node.args[1]
                            self.meta["get_logits_zero_point"] = output_node.args[2]
                            break

    def _calibrate_with_embeddings(self):
        """Extra calibration on precomputed input-embedding sequences
        (--calib_embeddings), e.g. speech frames fed back to an embedding-input
        decoder."""
        path = self.control_args.calib_embeddings
        if not path:
            return
        for embeds in torch.load(path, weights_only=True):
            inputs = self._decoder_inference.get_inputs(
                torch.zeros(1, self.export_input[0].shape[1], dtype=torch.int32),
                tok_embedding=self.tok_embedding,
            )
            padded = torch.zeros_like(inputs.inputs_embeds)
            n = min(embeds.shape[1], padded.shape[1])
            padded[:, :n] = embeds[:, :n]
            self.decoder(*dataclasses.replace(inputs, inputs_embeds=padded))
        logging.info(f"Calibrated on precomputed embeddings from {path}")

    def _save_hidden_quant_attrs(self):
        """Decoders with a hidden-state output return it right after the logits."""
        if not self.meta.get("get_output_hidden"):
            return
        output = next(n for n in self.decoder.graph.nodes if n.op == "output")
        hidden = output.args[0][1] if len(output.args[0]) > 1 else None
        if (
            not isinstance(hidden, torch.fx.Node)
            or hidden.target
            != torch.ops.quantized_decomposed.dequantize_per_tensor.default
        ):
            raise RuntimeError(
                "Hidden-state output 1 must have per-tensor dequantization attributes"
            )
        self.meta["get_hidden_scale"] = hidden.args[1]
        self.meta["get_hidden_zero_point"] = hidden.args[2]

    def _save_output_kv_cache_quant_attrs(self):
        kv_idx = 0
        for node in self.decoder.graph.nodes:
            if not is_graph_output(node):
                continue
            cache_output_node = node.args[0].args[0]
            if cache_output_node.meta["val"].size()[-2:] in self.kv_cache_shape:
                # [QCOM_SCALE, QCOM_ZERO_POINT, QCOM_QUANT_MIN, QCOM_QUANT_MAX, QCOM_DTYPE]
                # This meta is for attention sink feature
                self.meta[f"get_kv_output_{kv_idx}_quant_attr"] = [
                    node.args[1],
                    node.args[2],
                    node.args[3],
                    node.args[4],
                    str(node.args[5]),
                ]
                kv_idx += 1

    def _tag_conv_state_ios(self, node, fixed_point_type):
        n_attn = self.meta["get_n_self_layers"]
        n_conv = self.meta["get_n_conv_layers"]
        if node.op == "placeholder" and node.name.startswith("args_"):
            argument = int(node.name.removeprefix("args_"))
            if 2 * n_attn <= argument < 2 * n_attn + n_conv:
                return fixed_point_type["io_type"]
        if not is_graph_output(node):
            return None
        first_state = 1 + int(self.meta.get("get_output_hidden", 0)) + 2 * n_attn
        output = next(n for n in node.graph.nodes if n.op == "output")
        outputs = torch.utils._pytree.tree_leaves(output.args[0])
        for index in range(first_state, min(first_state + n_conv, len(outputs))):
            source = outputs[index]
            while isinstance(source, torch.fx.Node):
                if source is node:
                    return fixed_point_type["io_type"]
                if getattr(source.target, "__name__", "") != "getitem":
                    break
                source = source.args[0]
        return None

    def _tag_ios(self, node, fixed_point_type, is_tok_embedding=False):  # noqa: C901
        atten_mask_shape = {
            (
                self.meta["get_max_batch_size"],
                1,  # num_heads=1: the mask broadcasts across all heads.
                self.meta["get_ar_len"],
                self.meta["get_max_context_len"],
            ),
        }

        freq_shape = {
            (self.meta["get_ar_len"], self.meta["get_head_dim"] // 2),
        }
        if self.control_args.decoder_model == "gemma4-e2b":
            freq_shape.add(
                (self.meta["get_ar_len"], self.meta["get_global_head_dim"] // 2)
            )

        freq_op = {exir_ops.edge.aten.select.int, exir_ops.edge.aten.select_copy.int}
        quant_io_type = None

        if node.op == "placeholder":
            if (
                len(users := list(node.users)) > 0
                and "args_" in node.name
                and users[0].meta["val"].size()[-2:] in self.kv_cache_shape
            ):
                quant_io_type = fixed_point_type["kv_type"]
            elif node.meta["val"].size() in self.io_shape:
                quant_io_type = fixed_point_type["io_type"]
            elif node.meta["val"].size() in atten_mask_shape:
                quant_io_type = fixed_point_type["io_type"]

        if not is_tok_embedding and self.meta.get("get_output_hidden"):
            if any(
                user.op == "output"
                and len(user.args[0]) > 1
                and user.args[0][1] is node
                for user in node.users
            ):
                return fixed_point_type["io_type"]

        if (
            self.control_args.decoder_model in LFM3_DECODER_MODELS
            and not is_tok_embedding
        ):
            conv_type = self._tag_conv_state_ios(node, fixed_point_type)
            if conv_type is not None:
                return conv_type

        if is_graph_output(node):
            if node.meta["val"].size()[-2:] in self.kv_cache_shape:
                quant_io_type = fixed_point_type["kv_type"]
            elif node.meta["val"].size() in self.io_shape:
                quant_io_type = fixed_point_type["io_type"]

        # tag sharding io
        if exir_ops.edge.llama.fallback.default in [
            u.target for u in list(node.users.keys())
        ] + [node.target]:
            quant_io_type = fixed_point_type["io_type"]

        # tag select op as quantized tensors for freq_sin and freq_cos. It is caused by sharding
        if node.target in freq_op and node.meta["val"].size() in freq_shape:
            quant_io_type = fixed_point_type["io_type"]

        # Matched against stack_trace source text, so this is coupled to the
        # variable names in model forward: renaming per_layer_inputs or
        # changing how it is sliced silently drops the tag.
        if (
            self.control_args.decoder_model == "gemma4-e2b"
            and "stack_trace" in node.meta
            and (
                "per_layer_inputs[n_self:]" in node.meta["stack_trace"]
                or "per_layer_inputs[i]" in node.meta["stack_trace"]
            )
        ):
            quant_io_type = fixed_point_type["io_type"]

        # Tag the donor K/V that YOCO shared layers consume.
        #
        # Matched on full_k/full_v are the local variable names in model forward.
        # Renaming them drops the tag.
        if self.control_args.decoder_model == "gemma4-e2b" and (
            is_node_src_start_with_name(node, "full_k")
            or is_node_src_start_with_name(node, "full_v")
        ):
            quant_io_type = fixed_point_type["io_type"]
        return quant_io_type

    def _quant_recipe_suggestion(
        self,
        fp32_gm: torch.fx.GraphModule,
        qdq_gm: torch.fx.GraphModule,
        text_dataloader: DataLoader,
        recipe: StaticLLMQuantRecipe,
    ):
        """
        Compare fp32 vs QDQ intermediate outputs and write SQNR reports.

        fp32_gm: Fp32 exported GraphModule (before prepare_pt2e).
        qdq_gm: QDQ GraphModule (after convert_pt2e).

        Output files:
          ``{model_name}_quantization_error.csv``: per-group statistics
          ``{model_name}_suggest_recipe.py``: Python script containing quantization recipe classes
        based on the suggested quant recipe overrides.
        """
        model_name = self.control_args.decoder_model
        report = PerLayerSqnrAnalyzer(
            model_name=model_name,
            num_layers=self.meta["get_n_layers"],
            fp32_gm=fp32_gm,
            qdq_gm=qdq_gm,
            analysis_recipe=recipe,
        ).analyze(
            self._decoder_inference,
            text_dataloader,
        )
        report.save_analysis_summary()
        suggest_recipe_overrides = report.suggest_recipe_overrides()
        save_suggest_recipes(report, suggest_recipe_overrides)

    @log_info
    def quantize(self, request: Request):  # noqa: C901
        if self.quant_recipe is None:
            return

        if self.decoder is None or (
            self.apply_embedding and self.tok_embedding is None
        ):
            return

        data = request.method_data[TEXT_DECODER]
        # check bit width graph io
        fixed_point_type = {"kv_type": torch.float32, "io_type": torch.float32}
        if data.skip_quantize:
            # already init as float32
            return
        else:
            if self.quant_recipe.get_kv_io_bit_width() == 8:
                fixed_point_type["kv_type"] = torch.uint8
            elif self.quant_recipe.get_kv_io_bit_width() == 16:
                fixed_point_type["kv_type"] = torch.uint16
            else:
                raise RuntimeError(
                    f"unknown kv io bit width {self.quant_recipe.get_kv_io_bit_width()}"
                )

            if self.quant_recipe.get_logits_output_bit_width() == 16:
                fixed_point_type["io_type"] = torch.uint16
            else:
                raise RuntimeError(
                    f"unknown logits io bit width {self.quant_recipe.get_logits_output_bit_width()}"
                )

        # embedding fallback and quantization
        if self.control_args.embedding_quantize:
            self.decoder = get_quant_embedding_transform(
                embedding_quantize=self.control_args.embedding_quantize
            )(self.decoder)
            if self.apply_embedding:
                self.tok_embedding = get_quant_embedding_transform(
                    embedding_quantize=self.control_args.embedding_quantize
                )(self.tok_embedding)

        data = request.method_data[TEXT_DECODER]

        quantizer = make_quantizer(backend=data.backend, soc_model=data.soc_model)
        quantizer.set_recipe(self.quant_recipe.recipe)
        tok_embedding_quantizer = make_quantizer(
            quant_dtype=QuantDtype.use_16a8w,
            per_channel_conv=True,
            per_channel_linear=True,
            act_observer=MinMaxObserver,
            backend=data.backend,
            soc_model=data.soc_model,
        )

        use_qat = self.control_args.qat and self.mode == Mode.CALIBRATE
        with torch.no_grad():
            graph_module = None
            self.decoder = torch.export.export(
                self.decoder, self.export_input, strict=True
            ).module()
            if self.mode == Mode.CALIBRATE and (
                self.control_args.quant_recipe_suggestion or use_qat
            ):
                graph_module = copy.deepcopy(self.decoder)
            if self.apply_embedding:
                self.tok_embedding = torch.export.export(
                    self.tok_embedding,
                    self.tok_embedding.get_example_input(),
                    strict=True,
                ).module()

            if (
                self.control_args.verbose
                and self.mode == Mode.CALIBRATE
                and not self.apply_embedding
            ):
                run_lm_eval(
                    module=self.decoder,
                    get_example_inputs=self.get_example_inputs,
                    tokenizer=data.tokenizer,
                    max_seq_length=self.meta["get_max_context_len"],
                    tasks=self.control_args.eval_tasks,
                    use_i64_token=self.control_args.embedding_quantize is not None,
                    num_fewshot=self.control_args.eval_num_fewshot,
                    limit=self.control_args.eval_limit,
                    max_batch_size=self.meta["get_max_batch_size"],
                    event_name="export_tasks",
                )

            if use_qat:
                self.decoder = prepare_qat_pt2e(self.decoder, quantizer)
                move_exported_model_to_train(self.decoder)
            else:
                self.decoder = prepare_pt2e(self.decoder, quantizer)
            if self.apply_embedding:
                self.tok_embedding = prepare_pt2e(
                    self.tok_embedding, tok_embedding_quantizer
                )

            if self.mode == Mode.CALIBRATE:
                calibration_dataloaders = {
                    modality: request.method_data[
                        modality
                    ].quantization_data.intermediate_outputs
                    for modality in self.config.modality_encoders
                }
                calibration_dataloaders[TEXT_DECODER] = (
                    data.quantization_data.calib_loader
                )

                if use_qat:
                    training_args = TrainingArgs.from_yaml(
                        self.control_args.train_config
                    )
                    training_args.lr_config = self.control_args.lr_config
                    frozen = (
                        [".*"]
                        if self.control_args.freeze_all_params
                        # freeze_all_params: CI-only flag to verify QAT vs PTQ accuracy difference
                        # by disabling weight updates and only updating scale/zero_point.
                        else getattr(self.quant_recipe, "frozen_param_patterns", None)
                    )
                    QATStrategy(
                        inference=self._decoder_inference,
                        module=self.decoder,
                        tok_embedding=self.tok_embedding,
                        seq_mse_candidates=self.config.seq_mse_candidates,
                    ).quantize(
                        calib_loader=calibration_dataloaders,
                        training_args=training_args,
                        teacher=graph_module,
                        train_loader=data.quantization_data.train_loader,
                        val_loader=data.quantization_data.val_loader,
                        frozen_param_patterns=frozen,
                    )
                    logging.info("QAT training complete")
                else:
                    PTQStrategy(
                        inference=self._decoder_inference,
                        module=self.decoder,
                        tok_embedding=self.tok_embedding,
                        seq_mse_candidates=self.config.seq_mse_candidates,
                    ).quantize(calib_loader=calibration_dataloaders)
                    self._calibrate_with_embeddings()
                    logging.info("Calibration complete")
            else:
                # one dummy inference to remove affine observer
                # error happened in convert_pt2e
                self.decoder(*self.export_input)

            self.decoder = convert_pt2e(self.decoder)

            if (
                self.mode == Mode.CALIBRATE
                and self.control_args.quant_recipe_suggestion
            ):
                self._quant_recipe_suggestion(
                    graph_module,
                    self.decoder,
                    calibration_dataloaders[TEXT_DECODER],
                    self.quant_recipe.recipe,
                )

            # FP32 model used as QAT teacher or quant-recipe-suggestion reference; release after use.
            del graph_module
            gc.collect()

            if self.apply_embedding:
                self.tok_embedding = convert_pt2e(self.tok_embedding)

            if (
                self.control_args.verbose
                and self.mode == Mode.CALIBRATE
                and not self.apply_embedding
            ):
                run_lm_eval(
                    module=self.decoder,
                    get_example_inputs=self.get_example_inputs,
                    tokenizer=data.tokenizer,
                    max_seq_length=self.meta["get_max_context_len"],
                    tasks=self.control_args.eval_tasks,
                    use_i64_token=self.control_args.embedding_quantize is not None,
                    num_fewshot=self.control_args.eval_num_fewshot,
                    limit=self.control_args.eval_limit,
                    max_batch_size=self.meta["get_max_batch_size"],
                    event_name="convert_pt2e_tasks",
                )

        # setup quantized IO
        self.passes_job[TagQuantIO][QCOM_PASS_ACTIVATE_KEY] = True
        self.passes_job[TagQuantIO][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
            "get_quant_io_dtype_fn"
        ] = partial(self._tag_ios, fixed_point_type=fixed_point_type)
        if self.tok_embedding_passes_job is not None:
            self.tok_embedding_passes_job[TagQuantIO][QCOM_PASS_ACTIVATE_KEY] = True
            self.tok_embedding_passes_job[TagQuantIO][
                QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY
            ]["get_quant_io_dtype_fn"] = partial(
                self._tag_ios, fixed_point_type=fixed_point_type, is_tok_embedding=True
            )


class HybridTextDecoder(Component):
    @log_info
    def __init__(
        self,
        control_args: argparse.Namespace,
        config: LLMModelConfig,
        apply_embedding: bool = False,
    ):
        self.decode = TextDecoder(
            control_args,
            config,
            Mode.DECODE,
            apply_embedding=apply_embedding,
        )
        self.prefill = TextDecoder(
            control_args,
            config,
            Mode.PREFILL,
            apply_embedding=apply_embedding,
        )
        # Full AR sequence with KV cache; used only for quantization.
        # Scales/zp collected here are propagated to decode and prefill graphs via _encoding_override.
        self.calibration_prefill = TextDecoder(
            control_args,
            config,
            Mode.CALIBRATE,
            apply_embedding=apply_embedding,
        )

        self.control_args = control_args
        self.config = config
        self.set_next(self.decode).set_next(self.prefill)

        self.apply_embedding = apply_embedding

    def _encoding_override(  # noqa: C901
        self,
        quantized_model,
        unquantized_model,
        override_kv_cache,
    ):
        pbq_target = {
            torch.ops.torchao.dequantize_affine,
            torch.ops.torchao.quantize_affine,
            torch.ops.torchao.dequantize_affine.default,
            torch.ops.torchao.quantize_affine.default,
        }
        pcq_target = {
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
            torch.ops.quantized_decomposed.quantize_per_channel.default,
        }
        ptq_target = {
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        }
        qdq_target = pbq_target | pcq_target | ptq_target

        def compare_nodes(quantized_node, unquantized_node):
            def info(node):
                return node.name + (
                    str(node.meta["nn_module_stack"].values())
                    if node.op == "call_function"
                    else ""
                )

            assert info(quantized_node) == info(
                unquantized_node
            ), f"found unmatched order for ops: {quantized_node} vs {unquantized_node}"

        def resolve_param_target(node):
            return (
                node
                if node.op == "call_function" and node.target not in qdq_target
                else resolve_param_target(list(node.users)[0])
            )

        def activation_override(quantized_node, unquantized_node):
            for quantized_user, unquantized_user in zip(
                list(quantized_node.users), list(unquantized_node.users)
            ):
                if "output" == quantized_user.name:
                    continue
                assert quantized_user.target == unquantized_user.target, (
                    "found unmatched targets: "
                    f"{quantized_user.target} vs {unquantized_user.target}"
                )
                if quantized_user.target in qdq_target:
                    unquantized_user.args = (
                        unquantized_user.args[0],
                        *quantized_user.args[1:],
                    )
                    activation_override(quantized_user, unquantized_user)

        def parameter_override(quantized_node, unquantized_node):
            # Some parameters need to be iterated over to retrieve attributes such as static_llama.tok_embedding.weight
            set_attr_from_target(
                unquantized_model,
                unquantized_node.target,
                get_attr_from_target(quantized_model, quantized_node.target),
            )
            # scale / zero point are part of op's attributes
            if list(quantized_node.users)[0].target in ptq_target:
                activation_override(quantized_node, unquantized_node)

        # copy encoding for hybrid mode
        parameters = [
            {
                n: resolve_param_target(n)
                for n in model.graph.nodes
                if n.op == "get_attr"
            }
            for model in (quantized_model, unquantized_model)
        ]
        activations = [
            [
                n
                for n in model.graph.nodes
                if n.target not in qdq_target
                and n.op in {"call_function", "placeholder"}
            ]
            for model in (quantized_model, unquantized_model)
        ]
        # check topology order by node name & nn_module_stack
        for act_quantized, act_unquantized in zip(*activations):
            compare_nodes(act_quantized, act_unquantized)

        for op_quantized, op_unquantized in zip(*[p.values() for p in parameters]):
            compare_nodes(op_quantized, op_unquantized)
        # perform encoding override
        for act_quantized, act_unquantized in zip(*activations):
            activation_override(act_quantized, act_unquantized)

        for param_quantized, param_unquantized in zip(*[p.keys() for p in parameters]):
            parameter_override(param_quantized, param_unquantized)

        if override_kv_cache:
            k_input_cache_nodes = []
            v_input_cache_nodes = []
            for node in unquantized_model.graph.nodes:
                if node.op != "placeholder":
                    continue

                if "args_" in node.name:
                    args_idx = int(node.name.split("_")[-1])

                    n_cache_layers = (
                        self.decode.meta["get_n_self_layers"]
                        if self.control_args.decoder_model == "gemma4-e2b"
                        or self.control_args.decoder_model in LFM3_DECODER_MODELS
                        else self.decode.meta["get_n_layers"]
                    )
                    if args_idx >= 2 * n_cache_layers:
                        # Extra recurrent state (e.g. conv state), not a KV cache.
                        continue
                    if args_idx >= n_cache_layers:
                        v_input_cache_nodes.append(node)
                    else:
                        k_input_cache_nodes.append(node)

            if not k_input_cache_nodes or not v_input_cache_nodes:
                raise RuntimeError(
                    "KV cache input detection failed. This likely means the model naming "
                    "does not match expected prefixes."
                )

            k_output_cache_nodes = []
            v_output_cache_nodes = []
            for node in quantized_model.graph.nodes:
                if not is_graph_output(node):
                    continue
                cache_output_node = node.args[0].args[0]
                if is_node_src_start_with_name(cache_output_node, kv_cache_prefix="k_"):
                    k_output_cache_nodes.append(cache_output_node)
                elif is_node_src_start_with_name(
                    cache_output_node, kv_cache_prefix="v_"
                ):
                    v_output_cache_nodes.append(cache_output_node)

            if not k_output_cache_nodes or not v_output_cache_nodes:
                raise RuntimeError(
                    "KV cache detection failed. This likely means the model naming "
                    "does not match expected prefixes."
                )

            for input_k_cache_node, output_k_cache_node in zip(
                k_input_cache_nodes, k_output_cache_nodes
            ):
                activation_override(output_k_cache_node, input_k_cache_node)
            for input_v_cache_node, output_v_cache_node in zip(
                v_input_cache_nodes, v_output_cache_nodes
            ):
                activation_override(output_v_cache_node, input_v_cache_node)

        unquantized_model.recompile()

    def quantize(self, request: Request):
        if request.method_data[TEXT_DECODER].skip_quantize:
            return
        self.calibration_prefill.quantize(request)

    @log_info
    def compile(self, request: Request):  # noqa: C901
        # perform encoding override for models to compile
        # ---
        # theoretically decode & prefill model should share the same encoding
        # given that they are using the identical calibration dataset.
        #
        #
        # here we use a mechanism to make sure the encoding align correctly and
        # save AoT quantization time as well.
        # ---
        if not request.method_data[TEXT_DECODER].skip_quantize:
            self._encoding_override(
                quantized_model=self.calibration_prefill.decoder,
                unquantized_model=self.decode.decoder,
                override_kv_cache=True,
            )

            # save logit's quantization attributes to meta
            self.decode._save_logits_quant_attrs()
            self.decode._save_hidden_quant_attrs()

            # save output KV cache's quantization attributes to meta for attention sink
            self.decode._save_output_kv_cache_quant_attrs()

            if self.apply_embedding:
                self._encoding_override(
                    quantized_model=self.calibration_prefill.tok_embedding,
                    unquantized_model=self.decode.tok_embedding,
                    override_kv_cache=False,
                )

            # Saving Decode QDQ Model EP for SQNR evaluation
            qdq_ep = torch.export.export(
                self.calibration_prefill.decoder,
                self.calibration_prefill.export_input,
                strict=True,
            )
            qdq_ep_path = f"{self.decode.control_args.artifact}/{DECODE_QDQ_FILENAME}"
            torch.export.save(qdq_ep, qdq_ep_path)
            logging.info(f"QDQ EP saved to {qdq_ep_path}")

            if self.apply_embedding:
                self._encoding_override(
                    quantized_model=self.calibration_prefill.tok_embedding,
                    unquantized_model=self.decode.tok_embedding,
                    override_kv_cache=False,
                )

            # For hybrid mode, override encoding of prefill model.
            if (
                self.prefill.decoder is not None
                and self.prefill.meta["get_use_kv_cache"]
            ):
                self._encoding_override(
                    quantized_model=self.decode.decoder,
                    unquantized_model=self.prefill.decoder,
                    override_kv_cache=True,
                )

                if self.apply_embedding:
                    self._encoding_override(
                        quantized_model=self.decode.tok_embedding,
                        unquantized_model=self.prefill.tok_embedding,
                        override_kv_cache=False,
                    )

        # calibration_prefill is only used for encoding override
        # free it once encoding override is complete.
        del self.calibration_prefill
        gc.collect()

        # prepare lowering tok_embedding if applicable
        if self.apply_embedding:
            tok_embedding_data = request.method_data[TOK_EMBEDDING]
            models = [
                d for d in [self.decode, self.prefill] if d.tok_embedding is not None
            ]
            tok_embedding_example_inputs = [
                m.tok_embedding_export_input for m in models if m is not None
            ]  # tokens
            tok_embedding_graph_names = TOK_EMBEDDING_GRAPH_NAMES[: len(models)]

        # prepare lowering decoder
        data = request.method_data[TEXT_DECODER]
        models = [d for d in [self.decode, self.prefill] if d.decoder is not None]
        example_inputs = [m.export_input for m in models if m is not None]
        graph_names = DECODER_GRAPH_NAMES[: len(models)]

        # start lowering
        if self.apply_embedding:
            tok_embedding_edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module=dict(
                    zip(
                        tok_embedding_graph_names,
                        [model.tok_embedding for model in models],
                    )
                ),
                inputs=dict(
                    zip(tok_embedding_graph_names, tok_embedding_example_inputs)
                ),
                compiler_specs=dict(
                    zip(tok_embedding_graph_names, tok_embedding_data.compile_spec)
                ),
                dep_table=dict(
                    zip(
                        tok_embedding_graph_names,
                        [model.tok_embedding_dep_table for model in models],
                    )
                ),
                passes_job=dict(
                    zip(
                        tok_embedding_graph_names,
                        [model.tok_embedding_passes_job for model in models],
                    )
                ),
            )
            if self.control_args.verbose:
                for ep in tok_embedding_edge_prog_mgr._edge_programs.values():
                    print_delegation_info(ep.graph_module)

            executorch_config = ExecutorchBackendConfig(
                # For shared buffer, user must pass the memory address
                # which is allocated by RPC memory to executor runner
                memory_planning_pass=MemoryPlanningPass(
                    alloc_graph_input=False,
                    alloc_graph_output=False,
                ),
                passes=[BuildQuantIo()],
            )
            tok_embedding_exec_prog_mgr = tok_embedding_edge_prog_mgr.to_executorch(
                executorch_config
            )
            data = request.method_data[TOK_EMBEDDING]
            with open(
                f"{self.control_args.artifact}/{data.pte_filename}.pte", "wb"
            ) as file:
                tok_embedding_exec_prog_mgr.write_to_file(file)

        # decoder lowering
        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module=dict(zip(graph_names, [model.decoder for model in models])),
            inputs=dict(zip(graph_names, example_inputs)),
            compiler_specs=dict(zip(graph_names, data.compile_spec)),
            constant_methods={**self.decode.meta},
            dep_table=dict(zip(graph_names, [model.dep_table for model in models])),
            passes_job=dict(zip(graph_names, [model.passes_job for model in models])),
            skip_node_op_set={"llama.fallback.default"},
        )

        if self.config.num_sharding > 1:
            for graph_name in graph_names:
                update_spill_fill_size(edge_prog_mgr.exported_program(graph_name))

        if self.control_args.verbose:
            for ep in edge_prog_mgr._edge_programs.values():
                print_delegation_info(ep.graph_module)

        executorch_config = ExecutorchBackendConfig(
            # For shared buffer, user must pass the memory address
            # which is allocated by RPC memory to executor runner
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False,
                alloc_graph_output=False,
            ),
            passes=[BuildQuantIo()],
        )
        exec_prog_mgr = edge_prog_mgr.to_executorch(executorch_config)
        data = request.method_data[TEXT_DECODER]
        with open(
            f"{self.control_args.artifact}/{data.pte_filename}.pte", "wb"
        ) as file:
            exec_prog_mgr.write_to_file(file)


class Modality(Component):
    def __init__(
        self, control_args: argparse.Namespace, config: LLMModelConfig, modality
    ):
        self.control_args = control_args
        self.model = None
        self.modality = modality
        repo_id = config.repo_id

        config = config.modality_encoders.get(modality)
        if config is not None and config.loads_own_weights:
            # Weights come from the checkpoint inside create_encoder; no HF modeling code.
            self.model = config().create_encoder(None).eval()
            self.meta = self.model.get_metadata()
            self.example_input = self.model.get_example_inputs()
            self.quant_recipe = None
            self.config = config
            self._encoder_inference = EncoderInference()
        elif config:
            if modality == AUDIO_ENCODER:
                auto_model = AutoModelForSpeechSeq2Seq.from_pretrained(repo_id)
            elif modality == TEXT_ENCODER:
                raise NotImplementedError(f"{modality} is under development")
            elif modality == VISION_ENCODER:
                auto_model = AutoModel.from_pretrained(
                    repo_id, _attn_implementation="eager"
                )
            else:
                raise NotImplementedError(f"Find no {modality}")

            auto_model = auto_model.to(torch.float32).eval()
            self.model = config().create_encoder(auto_model.config).eval()
            self.meta = self.model.get_metadata()
            if "get_n_layers" not in self.meta:
                raise ValueError(
                    f"{type(self.model).__name__}.get_metadata() must provide "
                    "'get_n_layers'"
                )
            self.model.load_state_dict(
                auto_model.state_dict(), strict=False
            )  # set strict to false to simplify parameter loading for non-text models

            # check dtype override
            if self.control_args.dtype_override is not None:
                dtype_override = DType[self.control_args.dtype_override]
                self.model = self.model.to(dtype_override.to_torch_dtype())

            self.example_input = self.model.get_example_inputs()

            # set quant recipe
            self.quant_recipe: EncoderQuantRecipe = (
                config.quant_recipe(True) if config.quant_recipe else None
            )

            # metadata
            self.config = config

            self._encoder_inference = EncoderInference()

        self.pass_manager_cls = get_qnn_pass_manager_cls()
        self.passes_job = self.pass_manager_cls.get_capture_program_passes()
        self.dep_table = (
            self.pass_manager_cls.get_passes_dependency_for_capture_program()
        )

    def _tag_ios(self, node, fixed_point_type):
        quant_io_type = None

        # tag sharding io: for quantized models, where adjacent partitions are directly
        # connected (partition1 -> llama_fallback -> partition2) without redundant explicit Q/DQ nodes in between
        # (partition1 -> Q -> llama_fallback  -> DQ -> partition2).
        if exir_ops.edge.llama.fallback.default in [
            u.target for u in list(node.users.keys())
        ] + [node.target]:
            quant_io_type = fixed_point_type["io_type"]

        # GraniteSpeech: tag _to_copy op as quantized tensors for attn dist. It is caused by sharding
        ctx_size = self.meta.get("get_context_size")
        if (
            issubclass(self.config, GraniteSpeechEncoder)
            and node.target == exir_ops.edge.aten._to_copy.default
            and ctx_size is not None
            and node.meta["val"].size() == (ctx_size, ctx_size)
        ):
            quant_io_type = torch.int32
            logging.info(f"Tagging {node} with {quant_io_type} quantized IO ")

        return quant_io_type

    def _get_sharding_get_pattern(self):
        prefixes = [
            "model.encoder.layers",
            "vision_tower.encoder.layer",
            "vision_model.encoder.layers",
        ]
        prefix_alt = "|".join(re.escape(p) for p in prefixes)
        return rf"^(?:{prefix_alt})\.(\d+)"

    def compile(self, request: Request):
        if self.model is None:
            return

        request_data = request.method_data[self.modality]
        # check if sharding required
        if self.meta["get_n_layers"] >= self.config.num_sharding > 1:
            SplitGraph, setting = model_sharding.get_split_graph_pass(
                self.meta["get_n_layers"],
                shares=self.config.num_sharding,
                pattern=self._get_sharding_get_pattern(),
            )
            self.passes_job[SplitGraph] = setting
            self.dep_table[SplitGraph] = [FoldQDQ]
            self.dep_table[TagQuantIO] = [SplitGraph]

            if not request_data.skip_quantize:
                fixed_point_type = {}

                # Tag sharding I/O as uint16 for A16 quantization.
                # TODO: Add uint8 dtype handling for A8 quantization when a use case arises.
                if self.quant_recipe.get_act_bit_width() == 16:
                    fixed_point_type["io_type"] = torch.uint16
                else:
                    raise RuntimeError(
                        f"unknown io bit width: {self.quant_recipe.get_act_bit_width()}"
                    )

                # setup quantized IO
                self.passes_job[TagQuantIO][QCOM_PASS_ACTIVATE_KEY] = True
                self.passes_job[TagQuantIO][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
                    "get_quant_io_dtype_fn"
                ] = partial(self._tag_ios, fixed_point_type=fixed_point_type)
        else:
            logging.info(
                f"Disabling sharding for {self.modality} because the requested number "
                f"of shards ({self.config.num_sharding}) is not valid for the number "
                f"of layers ({self.meta['get_n_layers']}). "
                "Sharding is enabled only when the number of shards is greater than 1 "
                "and no greater than the number of layers."
            )

        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module=self.model,
            inputs=self.example_input,
            compiler_specs=request_data.compile_spec,
            dep_table=self.dep_table,
            passes_job=self.passes_job,
            skip_node_op_set={"llama.fallback.default"},
        )

        if self.config.num_sharding > 1:
            update_spill_fill_size(edge_prog_mgr.exported_program())
        if self.control_args.verbose:
            print_delegation_info(edge_prog_mgr.exported_program().graph_module)

        exec_prog_mgr = edge_prog_mgr.to_executorch(
            ExecutorchBackendConfig(passes=[BuildQuantIo()])
        )
        data = request.method_data[self.modality]
        with open(
            f"{self.control_args.artifact}/{data.pte_filename}.pte", "wb"
        ) as file:
            exec_prog_mgr.write_to_file(file)

    def _calibrate(self, model, calibration_datasets):
        if calibration_datasets is None:
            return None
        outputs = []
        for batch in calibration_datasets:
            outputs_each_sample = []
            for data in batch["inputs"]:
                embeddings = self._encoder_inference.predict_step(model, data)
                if issubclass(self.config, AudioModalityConfig):
                    embeddings = embeddings[:, : self.config.output_token_count(data)]
                outputs_each_sample.append(embeddings)
            outputs.append(outputs_each_sample)
        return DataLoader(ModalityEncoderDataset(outputs), batch_size=None)

    def quantize(self, request: Request):
        if self.model is None:
            return

        request_data = request.method_data[self.modality]
        calibration_datasets = request_data.quantization_data.calib_loader

        with torch.no_grad():
            self.model = torch.export.export(self.model, self.example_input).module()

            if request_data.skip_quantize:
                logging.info(f"skipping encoder quantization for {self.modality}")
                intermediate_outputs = self._calibrate(self.model, calibration_datasets)
                request_data.quantization_data.intermediate_outputs = (
                    intermediate_outputs
                )
                return

            quantizer = make_quantizer(
                backend=request_data.backend, soc_model=request_data.soc_model
            )
            quantizer.set_recipe(self.quant_recipe.recipe)
            self.model = prepare_pt2e(self.model, quantizer)

            # start calibration
            intermediate_outputs = self._calibrate(self.model, calibration_datasets)
            request_data.quantization_data.intermediate_outputs = intermediate_outputs

            self.model = convert_pt2e(self.model)

            # QDQ inference
            if self.control_args.verbose:
                qdq_intermediate_outputs = self._calibrate(
                    self.model, calibration_datasets
                )
                request_data.quantization_data.qdq_intermediate_outputs = (
                    qdq_intermediate_outputs
                )


class MultiModalManager(Component):
    def __init__(self, control_args: argparse.Namespace, config: LLMModelConfig):
        self.control_args = control_args
        self.config = config
        self.audio_encoder = Modality(
            control_args,
            config,
            AUDIO_ENCODER,
        )
        self.text_encoder = Modality(
            control_args,
            config,
            TEXT_ENCODER,
        )
        self.vision_encoder = Modality(
            control_args,
            config,
            VISION_ENCODER,
        )
        self.encoders = {
            modality: component.model
            for modality, component in (
                (AUDIO_ENCODER, self.audio_encoder),
                (VISION_ENCODER, self.vision_encoder),
            )
            if component.model is not None
        }
        self.text_decoder = HybridTextDecoder(
            control_args, config, apply_embedding=bool(self.encoders)
        )
        self._modalities = [
            AUDIO_ENCODER,
            TEXT_ENCODER,
            VISION_ENCODER,
            TOK_EMBEDDING,
            TEXT_DECODER,
        ]
        # build dependency chain
        self.set_next(self.vision_encoder).set_next(self.audio_encoder).set_next(
            self.text_decoder
        )

    def process(self, request: Request) -> Request:
        Processor.process(self, request)

    @log_info
    def compile(
        self,
        compile_specs: Dict[str, List[CompileSpec]],
        pte_filenames: Dict[str, str],
        skip_quantize: Dict[str, bool],
    ):
        compile_request = Request(
            inspect.currentframe().f_code.co_name,
            {
                m: Request.Data(
                    compile_spec=compile_specs[m],
                    pte_filename=pte_filenames[m],
                    skip_quantize=skip_quantize[m] if m in skip_quantize else False,
                )
                for m in self._modalities
            },
        )
        self.process(compile_request)

    @log_info
    def quantize(
        self,
        tokenizer_wrapper: TokenizerWrapper,
        skip_quantize: Dict[str, bool],
        backend,
        soc_model,
    ):
        data_config = DataConfig.from_args(self.control_args)
        dataset_builder = DatasetBuilder(
            data_config=data_config,
            llm_config=self.config,
            tokenizer_wrapper=tokenizer_wrapper,
            attn_mask=self.text_decoder.calibration_prefill.attn_mask,
        )
        if self.control_args.qat:
            calib_loader, train_loader, val_loader = (
                dataset_builder.build_qat_dataloaders()
            )
        else:
            calib_loader = dataset_builder.build_calib_dataloaders()
            train_loader = dict.fromkeys(calib_loader)
            val_loader = dict.fromkeys(calib_loader)

        quantize_request = Request(
            inspect.currentframe().f_code.co_name,
            {
                m: Request.Data(
                    quantization_data=Request.QuantizationData(
                        calib_loader=calib_loader[m],
                        train_loader=train_loader[m],
                        val_loader=val_loader[m],
                    ),
                    skip_quantize=skip_quantize.get(m, False),
                    tokenizer=tokenizer_wrapper.tokenizer,
                    backend=backend,
                    soc_model=soc_model,
                )
                for m in self._modalities
            },
        )
        self.process(quantize_request)
