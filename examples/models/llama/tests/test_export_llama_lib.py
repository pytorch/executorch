# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import importlib.util
import itertools
import json
import os
import tempfile
import unittest
import warnings
from argparse import Namespace
from functools import partial
from importlib.resources import files
from unittest.mock import Mock, patch

import torch
from executorch.devtools.backend_debug import get_delegation_info
from executorch.devtools.etrecord import parse_etrecord
from executorch.devtools.etrecord._etrecord import ETRecord
from omegaconf import OmegaConf

try:
    from executorch.backends.arm.quantizer.arm_quantizer import (
        EthosUQuantizer,
        TOSAQuantizer,
        VgfQuantizer,
    )

    HAS_ARM_BACKEND = True
except ImportError:
    HAS_ARM_BACKEND = False
    EthosUQuantizer = None
    TOSAQuantizer = None
    VgfQuantizer = None

from executorch.examples.models.llama import export_llama_lib
from executorch.examples.models.llama.attention import RingKVCache, SDPA
from executorch.examples.models.llama.export_llama_lib import (
    _export_llama,
    build_args_parser,
    EXECUTORCH_DEFINED_MODELS,
    get_quantizer_and_quant_params,
    TORCHTUNE_DEFINED_MODELS,
)
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.source_transformation.attention_sink import (
    KVCacheWithAttentionSink,
    RopeWithAttentionSink,
)
from executorch.examples.models.llama.source_transformation.custom_kv_cache import (
    CustomKVCacheWithAttentionSink,
    CustomRingKVCache,
    QuantizedRingKVCache,
    StaticQuantizedKVCache,
)
from executorch.extension.llm.export.builder import LLMEdgeManager
from executorch.extension.llm.export.config.llm_config import (
    BaseConfig,
    LlmConfig,
    MethodConfig,
    ModelConfig,
    ModelType,
    Pt2eQuantize,
    QuantizationConfig,
    QuantizeScope,
    VgfQuantizeScope,
)
from executorch.extension.llm.export.config.model_identity import (
    LEGACY_MODEL_CLASS_TO_FAMILY,
    MODEL_SPECS,
    ModelFamily,
)
from executorch.extension.llm.export.quantizer_lib import get_ethosu_quantizer
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)

UNWANTED_OPS = [
    "aten_permute_copy_default",
    "aten_transpose_copy_default",
]


def _tiny_llm_builder():
    """An LLMEdgeManager small enough to lower in a unit test.

    `_export_llama` exports it, so this returns it unexported.
    """

    class Tiny(torch.nn.Module):
        def forward(self, tokens):
            return tokens.to(torch.float32) * 2.0 + 1.0

    return LLMEdgeManager(
        model=Tiny(),
        modelname="tiny",
        max_seq_len=4,
        use_kv_cache=False,
        example_inputs=(torch.ones(1, 4, dtype=torch.long),),
    )


def _llm_config(**base_options):
    return LlmConfig(base=BaseConfig(**base_options))


def _export_result(filename="qwen.pte"):
    return Namespace(get_saved_pte_filename=lambda: filename)


class ExportLlamaLibTest(unittest.TestCase):
    def test_lfm3_model_identity_selectors(self):
        cases = (
            (["--model-id", "lfm3_1_7b"], "lfm3_1_7b"),
            (["--model-family", "lfm3"], None),
            (["--model", "lfm3_1_7b"], "lfm3_1_7b"),
        )
        for argv, model_id in cases:
            with self.subTest(argv=argv), warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                config = LlmConfig.from_args(build_args_parser().parse_args(argv))
                self.assertIs(config.model_identity.family, ModelFamily.lfm3)
                self.assertEqual(config.model_identity.model_id, model_id)
        self.assertEqual(MODEL_SPECS["lfm3_1_7b"].hf_repo_id, "LiquidAI/LFM3-1.7B")

    def test_lfm3_model_id_download_uses_shared_converter(self):
        from executorch.examples.models.lfm3 import convert_weights

        config = _llm_config(model_id="lfm3_1_7b", params="/tmp/params.json")
        with (
            patch.object(
                export_llama_lib,
                "download_and_convert_hf_checkpoint",
                return_value="/tmp/lfm3.pth",
            ) as download_checkpoint,
            patch.object(
                export_llama_lib, "_export_llama", return_value=_export_result()
            ),
        ):
            export_llama_lib.export_llama(config)
        download_checkpoint.assert_called_once_with(
            "LiquidAI/LFM3-1.7B", convert_weights
        )
        self.assertEqual(config.base.checkpoint, "/tmp/lfm3.pth")

    def test_exported_ring_only_metadata(self):
        with (
            files("executorch.examples.models.lfm3")
            .joinpath("config/1_7b_config.json")
            .open() as config_file
        ):
            lfm3_config = json.load(config_file)
        lfm3_config.update(
            dim=32,
            hidden_dim=64,
            n_heads=2,
            n_kv_heads=1,
            head_dim=16,
            vocab_size=32,
        )
        for all_sliding in (False, True):
            with (
                self.subTest(all_sliding=all_sliding),
                tempfile.TemporaryDirectory() as directory,
            ):
                config = dict(lfm3_config)
                if all_sliding:
                    config["layer_types"] = ["sliding_attention"] * config["n_layers"]
                params_path = os.path.join(directory, "params.json")
                with open(params_path, "w") as config_file:
                    json.dump(config, config_file)
                llm_config = LlmConfig()
                llm_config.base.model_class = ModelType.lfm3_1_7b
                llm_config.base.params = params_path
                llm_config.base.metadata = '{"get_is_ring_only": true}'
                llm_config.model.use_kv_cache = True
                llm_config.export.max_seq_length = 256
                llm_config.export.max_context_length = 1024
                metadata = export_llama_lib._prepare_for_llama_export(
                    llm_config
                ).metadata
                self.assertIs(metadata["get_is_ring_only"], all_sliding)
                builder = _tiny_llm_builder()
                builder.metadata.update(metadata)
                program = (
                    builder.export().to_edge_transform_and_lower([]).to_executorch()
                )
                module = _load_for_executorch_from_buffer(program.export_program.buffer)
                self.assertEqual(
                    module.run_method("get_is_ring_only", ()), [all_sliding]
                )

    def test_ring_only_metadata_uses_prepared_caches(self):
        params = {
            "dim": 32,
            "hidden_dim": 64,
            "n_heads": 2,
            "n_kv_heads": 1,
            "n_layers": 2,
            "vocab_size": 32,
        }
        cases = (
            ([8], False, None, False, True),
            ([8, 0], False, None, False, False),
            ([8], True, None, False, False),
            (None, False, "0,8", False, True),
            (None, False, "0,8", True, True),
        )
        for pattern, coreml, sink, quantized, expected in cases:
            with (
                self.subTest(
                    pattern=pattern, coreml=coreml, sink=sink, quantized=quantized
                ),
                tempfile.TemporaryDirectory() as directory,
            ):
                params_path = os.path.join(directory, "params.json")
                with open(params_path, "w") as config_file:
                    json.dump(params, config_file)
                llm_config = LlmConfig()
                llm_config.base.params = params_path
                llm_config.model.use_kv_cache = True
                llm_config.model.enable_dynamic_shape = False
                llm_config.model.local_global_attention = pattern
                llm_config.model.use_attention_sink = sink
                llm_config.model.quantize_kv_cache = quantized
                llm_config.backend.coreml.enabled = coreml
                llm_config.export.max_seq_length = 8
                llm_config.export.max_context_length = 32
                prepared = export_llama_lib._prepare_for_llama_export(llm_config)
                self.assertIs(prepared.metadata["get_is_ring_only"], expected)

    def test_quantize_kv_cache_refuses_a_sink_size_above_0(self):
        params = {"dim": 32, "n_heads": 2, "n_layers": 2, "vocab_size": 32}
        with tempfile.TemporaryDirectory() as directory:
            params_path = os.path.join(directory, "params.json")
            with open(params_path, "w") as config_file:
                json.dump(params, config_file)
            llm_config = LlmConfig()
            llm_config.base.params = params_path
            llm_config.model.use_kv_cache = True
            llm_config.model.use_attention_sink = "2,8"
            llm_config.model.quantize_kv_cache = True
            llm_config.export.max_seq_length = 8
            llm_config.export.max_context_length = 32
            with self.assertRaisesRegex(ValueError, "attention sink size of 0"):
                export_llama_lib._validate_args(llm_config)
            # The cache swap refuses it too, for callers that skip _validate_args.
            with self.assertRaisesRegex(ValueError, "specialized cache type"):
                export_llama_lib._prepare_for_llama_export(llm_config)
            # Sink size 0 builds plain ring caches, which quantize like windows.
            llm_config.model.use_attention_sink = "0,8"
            export_llama_lib._validate_args(llm_config)

    def test_quantize_kv_cache_keeps_sliding_windows(self):
        params = {
            "dim": 32,
            "hidden_dim": 64,
            "n_heads": 2,
            "n_kv_heads": 1,
            "n_layers": 2,
            "vocab_size": 32,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"],
        }
        torch.manual_seed(0)
        tokens = torch.randint(0, 32, (1, 32))
        with tempfile.TemporaryDirectory() as directory:
            params_path = os.path.join(directory, "params.json")
            checkpoint_path = os.path.join(directory, "model.pth")
            with open(params_path, "w") as config_file:
                json.dump(params, config_file)
            torch.save(
                construct_transformer(ModelArgs(**params)).state_dict(),
                checkpoint_path,
            )

            def decode(sdpa, max_context_length, quantize):
                llm_config = LlmConfig()
                llm_config.base.params = params_path
                llm_config.base.checkpoint = checkpoint_path
                llm_config.model.use_kv_cache = True
                llm_config.model.use_sdpa_with_kv_cache = sdpa
                llm_config.model.quantize_kv_cache = quantize
                llm_config.export.max_seq_length = 1
                llm_config.export.max_context_length = max_context_length
                model = export_llama_lib._prepare_for_llama_export(llm_config).model
                with torch.no_grad():
                    return torch.cat(
                        [
                            model(
                                tokens[:, p : p + 1], {"input_pos": torch.tensor([p])}
                            )
                            for p in range(max_context_length)
                        ]
                    )

            # Past the window, and past 2 x window, where the ring wraps.
            for sdpa, max_context_length in ((True, 16), (True, 32), (False, 32)):
                with self.subTest(sdpa=sdpa, max_context_length=max_context_length):
                    float_logits = decode(sdpa, max_context_length, quantize=False)
                    quantized_logits = decode(sdpa, max_context_length, quantize=True)
                    error = (quantized_logits - float_logits).abs().max()
                    # int8 noise is about 0.1%; a lost window is off by percents.
                    self.assertLess(error / float_logits.abs().max(), 0.01)

    def test_cuda_config_is_opt_in_and_routes_to_cuda(self):
        from omegaconf import OmegaConf

        config = OmegaConf.structured(LlmConfig)
        self.assertFalse(config.backend.cuda.enabled)
        for flag in (
            "max_autotune",
            "autotune_at_compile_time",
            "cuda_graph_autotune_timing",
        ):
            self.assertIsNone(config.backend.cuda[flag])
        config = OmegaConf.to_object(
            OmegaConf.merge(
                config,
                {"backend": {"cuda": {"enabled": True, "max_autotune": False}}},
            )
        )
        config.debug.generate_etrecord = True
        with (
            patch.object(export_llama_lib, "_prepare_for_llama_export"),
            patch.object(export_llama_lib, "_to_edge_and_lower_llama_cuda") as lowering,
        ):
            _export_llama(config)
        lowering.assert_called_once()
        self.assertFalse(lowering.call_args.kwargs["max_autotune"])
        self.assertTrue(lowering.call_args.kwargs["generate_etrecord"])
        self.assertIsNone(lowering.call_args.kwargs["autotune_at_compile_time"])
        self.assertIsNone(lowering.call_args.kwargs["cuda_graph_autotune_timing"])

    def test_cuda_disabled_preserves_xnnpack_route(self):
        config = LlmConfig()
        config.backend.cuda.enabled = False
        config.backend.xnnpack.enabled = True
        with (
            patch.object(export_llama_lib, "_prepare_for_llama_export"),
            patch.object(
                export_llama_lib, "_to_edge_and_lower_llama_xnnpack"
            ) as lowering,
        ):
            _export_llama(config)
        lowering.assert_called_once()

    @unittest.skipUnless(
        importlib.util.find_spec("triton") is not None,
        "needs triton for the CUDA backend",
    )
    def test_cuda_autotune_compile_specs(self):
        from executorch.backends.cuda.cuda_backend import (
            CUDA_GRAPH_AUTOTUNE_TIMING_COMPILE_SPEC,
            CudaBackend,
        )

        for max_tune, compile_tune, graph_timing in itertools.product(
            (None, False, True), repeat=3
        ):
            with (
                self.subTest(options=(max_tune, compile_tune, graph_timing)),
                patch.dict(os.environ),
            ):
                builder = Mock()
                export_llama_lib._to_edge_and_lower_llama_cuda(
                    builder,
                    [],
                    max_autotune=max_tune,
                    autotune_at_compile_time=compile_tune,
                    cuda_graph_autotune_timing=graph_timing,
                    generate_etrecord=False,
                )
                partitioner = builder.to_edge_transform_and_lower.call_args.args[0][0]
                compile_specs = partitioner.delegation_spec.compile_specs
                specs = {s.key: s.value for s in compile_specs}
                self.assertEqual(specs["method_name"], b"forward")
                self.assertEqual(specs["target_device"], b"cuda:0")
                for key, enabled in (
                    ("max_autotune", max_tune),
                    ("autotune_at_compile_time", compile_tune),
                    (CUDA_GRAPH_AUTOTUNE_TIMING_COMPILE_SPEC, graph_timing),
                ):
                    if enabled is None:
                        self.assertNotIn(key, specs)
                    else:
                        self.assertEqual(specs[key], b"ON" if enabled else b"OFF")
                if (max_tune, compile_tune, graph_timing) == (None, None, None):
                    self.assertEqual(set(specs), {"method_name", "target_device"})
                options = CudaBackend.get_aoti_compile_options(compile_specs)
                self.assertEqual(
                    options["max_autotune"], True if max_tune is None else max_tune
                )
                self.assertEqual(
                    options["triton.autotune_at_compile_time"],
                    (
                        torch._inductor.config.triton.autotune_at_compile_time
                        is not False
                        if compile_tune is None
                        else compile_tune
                    ),
                )

    @unittest.skipUnless(
        importlib.util.find_spec("triton") is not None,
        "needs triton for the CUDA backend",
    )
    def test_cuda_forwards_etrecord_flag_to_edge_export(self):
        builder = _tiny_llm_builder()
        self.assertFalse(builder.generate_etrecord)
        with (
            patch(
                "executorch.extension.llm.export.builder.to_edge_transform_and_lower"
            ) as lowering,
            patch("executorch.backends.cuda.cuda_partitioner.CudaPartitioner"),
        ):
            export_llama_lib._to_edge_and_lower_llama_cuda(
                builder,
                [],
                max_autotune=None,
                autotune_at_compile_time=None,
                cuda_graph_autotune_timing=None,
                generate_etrecord=True,
            )
        self.assertTrue(lowering.call_args.kwargs["generate_etrecord"])

    def test_cuda_rejects_incompatible_export_options(self):
        for backend in (
            "xnnpack",
            "coreml",
            "vulkan",
            "qnn",
            "openvino",
            "tosa",
            "ethosu",
            "vgf",
            "mlx",
            "samsung",
        ):
            with self.subTest(backend=backend):
                config = LlmConfig()
                config.backend.cuda.enabled = True
                getattr(config.backend, backend).enabled = True
                with self.assertRaisesRegex(ValueError, "another backend"):
                    export_llama_lib._validate_args(config)
        for option, expected_error in (
            ("pt2e", "PT2E"),
            ("multimethod", "single method"),
            ("custom_sdpa", "ATen SDPA"),
            ("foundation_weights_file", "foundation/LoRA"),
            ("lora_weights_file", "foundation/LoRA"),
        ):
            with self.subTest(option=option):
                config = LlmConfig()
                config.backend.cuda.enabled = True
                if option == "pt2e":
                    config.quantization.pt2e_quantize = Pt2eQuantize.xnnpack_dynamic
                elif option == "multimethod":
                    config.multimethod.methods = [MethodConfig(method_name="forward")]
                elif option == "custom_sdpa":
                    config.model.use_sdpa_with_kv_cache = True
                elif option == "foundation_weights_file":
                    config.export.foundation_weights_file = "foundation.ptd"
                else:
                    config.export.lora_weights_file = "adapter.ptd"
                with self.assertRaisesRegex(ValueError, expected_error):
                    export_llama_lib._validate_args(config)

    def test_cuda_rejects_cpu_quantization_before_model_preparation(self):
        for setting, expected_error in (
            ("quantize_kv_cache", "quantized KV caches"),
            ("static_quantize_kv_cache", "quantized KV caches"),
            ("torchao_linear", "backend.torchao CPU kernels"),
            ("torchao_embedding", "backend.torchao CPU kernels"),
            ("qmode", "qmode and embedding_quantize"),
            ("embedding_quantize", "qmode and embedding_quantize"),
        ):
            with self.subTest(setting=setting):
                config = LlmConfig()
                config.backend.cuda.enabled = True
                config.model.use_kv_cache = True
                if setting == "quantize_kv_cache":
                    config.model.quantize_kv_cache = True
                elif setting == "static_quantize_kv_cache":
                    config.model.static_quantize_kv_cache = True
                    config.model.enable_dynamic_shape = False
                elif setting == "torchao_linear":
                    config.backend.torchao.use_torchao_kernels_linear = True
                elif setting == "torchao_embedding":
                    config.backend.torchao.use_torchao_kernels_tied_embedding = True
                elif setting == "qmode":
                    config.quantization.qmode = "4w"
                else:
                    config.quantization.embedding_quantize = "4,32"
                with patch.object(
                    export_llama_lib, "_prepare_for_llama_export"
                ) as prepare:
                    with self.assertRaisesRegex(ValueError, expected_error):
                        _export_llama(config)
                    prepare.assert_not_called()
                config.backend.cuda.enabled = False
                export_llama_lib._validate_args(config)

    def test_reset_vgf_static_kv_buffers_handles_buffer_persistence(self):
        class Model(torch.nn.Module):
            def __init__(self, persistent):
                super().__init__()
                self.kv_cache = StaticQuantizedKVCache(
                    max_batch_size=1,
                    max_context_length=4,
                    n_heads=1,
                    head_dim=2,
                    scale=0.25,
                    use_custom_update_cache_op=False,
                    return_float_values=False,
                )
                if persistent:
                    for name in ("k_cache", "v_cache"):
                        self.kv_cache.register_buffer(
                            name, self.kv_cache.get_buffer(name), persistent=True
                        )
                self.kv_cache.k_cache.fill_(7)
                self.kv_cache.v_cache.fill_(-3)

            def forward(self, input_pos, k, v):
                return self.kv_cache.update(input_pos, k, v)

        inputs = (
            torch.tensor([0]),
            torch.ones(1, 1, 1, 2),
            torch.full((1, 1, 1, 2), 2.0),
        )
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                builder = LLMEdgeManager(
                    model=Model(persistent),
                    modelname="static_kv",
                    max_seq_len=1,
                    use_kv_cache=True,
                    example_inputs=inputs,
                ).export()
                exported = builder._export(builder.pre_autograd_graph_module)
                names = {"kv_cache.k_cache", "kv_cache.v_cache"}
                self.assertEqual(
                    set(exported.graph_signature.buffers_to_mutate.values()), names
                )
                for name in names:
                    self.assertEqual(
                        name in exported.graph_signature.non_persistent_buffers,
                        not persistent,
                    )
                    storage = exported.state_dict if persistent else exported.constants
                    self.assertGreater(storage[name].count_nonzero().item(), 0)

                export_llama_lib._reset_vgf_mutable_buffers(builder)

                module = builder.pre_autograd_graph_module
                for name in names:
                    buffer = module.get_buffer(name)
                    self.assertEqual(buffer.dtype, torch.int8)
                    self.assertEqual(buffer.count_nonzero().item(), 0)
                for name in ("k_cache_scales", "v_cache_scales"):
                    scales = module.get_buffer(f"kv_cache.{name}")
                    torch.testing.assert_close(scales, torch.full_like(scales, 0.25))

                k, v = module(*inputs)
                expected = torch.zeros(1, 1, 4, 2, dtype=torch.int8)
                expected[:, :, 0] = 4
                torch.testing.assert_close(k, expected)
                torch.testing.assert_close(v, expected * 2)

    def test_reset_vgf_mutable_buffers_rejects_unsupported_dtype(self):
        class Model(torch.nn.Module):
            def __init__(self, persistent):
                super().__init__()
                self.register_buffer(
                    "cache", torch.ones(2, dtype=torch.int16), persistent=persistent
                )

            def forward(self, value):
                self.cache.copy_(value)
                return self.cache

        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                builder = LLMEdgeManager(
                    model=Model(persistent),
                    modelname="float_kv",
                    max_seq_len=1,
                    use_kv_cache=True,
                    example_inputs=(torch.ones(2, dtype=torch.int16),),
                ).export()
                with self.assertRaisesRegex(ValueError, "must use torch.int8"):
                    export_llama_lib._reset_vgf_mutable_buffers(builder)

    def test_new_model_identity_cli_args(self):
        args = build_args_parser().parse_args(["--model-id", "qwen2_5_0_5b"])

        llm_config = LlmConfig.from_args(args)

        self.assertIsNone(llm_config.base.model_family)
        self.assertEqual(llm_config.base.model_id, "qwen2_5_0_5b")
        self.assertIs(llm_config.model_identity.family, ModelFamily.qwen2_5)

    def test_model_family_cli_arg_cannot_be_combined_with_model_id(self):
        args = build_args_parser().parse_args(
            ["--model-family", "qwen2_5", "--model-id", "qwen2_5_0_5b"]
        )

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            LlmConfig.from_args(args)

    def test_empty_model_id_from_args_is_rejected(self):
        args = Namespace(model=None, model_family=None, model_id="")

        with self.assertRaisesRegex(ValueError, "Unknown model_id ''"):
            LlmConfig.from_args(args)

    def test_legacy_model_choices_are_derived_from_legacy_mappings(self):
        expected_executorch_models = [
            model_class
            for model_class, model_family in LEGACY_MODEL_CLASS_TO_FAMILY.items()
            if model_family in export_llama_lib.EXECUTORCH_DEFINED_MODEL_FAMILIES
        ]
        expected_torchtune_models = [
            model_class
            for model_class, model_family in LEGACY_MODEL_CLASS_TO_FAMILY.items()
            if model_family in export_llama_lib.TORCHTUNE_DEFINED_MODEL_FAMILIES
        ]

        self.assertEqual(EXECUTORCH_DEFINED_MODELS, expected_executorch_models)
        self.assertEqual(TORCHTUNE_DEFINED_MODELS, expected_torchtune_models)

    def test_registered_model_families_have_eager_routes(self):
        registered_families = {spec.family for spec in MODEL_SPECS.values()}
        for model_family in registered_families:
            with self.subTest(model_family=model_family):
                export_llama_lib._get_eager_model_class(model_family)

    def test_gemma4_export_rejects_pt2e_quantization(self):
        config = LlmConfig()
        config.base.model_id = "gemma4_e2b_it"
        config.quantization.pt2e_quantize = Pt2eQuantize.xnnpack_dynamic

        with self.assertRaisesRegex(ValueError, "PT2E quantization.*Gemma 4"):
            _export_llama(config)

    def test_gemma4_export_rejects_kv_cache_quantization(self):
        for static in (False, True):
            with self.subTest(static=static):
                config = LlmConfig()
                config.base.model_id = "gemma4_e2b_it"
                config.model.use_kv_cache = True
                config.model.enable_dynamic_shape = False
                config.model.quantize_kv_cache = not static
                config.model.static_quantize_kv_cache = static

                with self.assertRaisesRegex(
                    ValueError, "KV-cache quantization.*Gemma 4"
                ):
                    _export_llama(config)

    def test_registered_hf_model_families_have_weight_converters(self):
        hf_model_families = {
            spec.family for spec in MODEL_SPECS.values() if spec.hf_repo_id is not None
        }
        for model_family in hf_model_families:
            with self.subTest(model_family=model_family):
                self.assertTrue(
                    callable(export_llama_lib._get_hf_weight_converter(model_family))
                )

    def test_legacy_model_cli_arg_warns(self):
        args = build_args_parser().parse_args(["--model", "qwen3_0_6b"])

        with self.assertWarnsRegex(
            FutureWarning,
            r"base\.model_class is deprecated and will be removed "
            r"in a future release\. Use base\.model_id, or "
            r"base\.model_family with base\.checkpoint for local models\.",
        ):
            llm_config = LlmConfig.from_args(args)

        self.assertEqual(llm_config.base.model_class, ModelType.qwen3_0_6b)

    def test_legacy_model_cli_arg_cannot_be_combined_with_new_model_fields(self):
        args = build_args_parser().parse_args(
            ["--model", "qwen3_0_6b", "--model-family", "qwen3"]
        )

        with self.assertRaisesRegex(ValueError, "base.model_class cannot be used"):
            LlmConfig.from_args(args)

    def test_model_family_selects_code_path_and_model_id_names_output(self):
        model = Namespace(
            max_seq_len=128,
            max_context_len=128,
            n_layers=2,
            vocab_size=128,
            num_kv_shared_layers=0,
        )
        cases = (
            ({"model_id": "qwen2_5_0_5b"}, "qwen2_5_0_5b"),
            ({"model_class": ModelType.static_llama}, "llama3_2"),
        )
        for selectors, expected_name in cases:
            with self.subTest(selectors=selectors), warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                llm_config = _llm_config(**selectors)
                with patch.object(
                    export_llama_lib.EagerModelFactory,
                    "create_model",
                    return_value=(model, (), {}, None),
                ) as create_model:
                    manager = export_llama_lib._load_llama_model(llm_config)

                create_model.assert_called_once_with(
                    "llama", "Llama2Model", llm_config=llm_config
                )
                self.assertEqual(manager.modelname, expected_name)

    def test_mutated_identity_is_checked_before_download_or_export(self):
        llm_config = _llm_config(model_id="qwen2_5_0_5b", params="/tmp/params.json")
        llm_config.base.model_id = "unknown_model"
        with (
            patch.object(
                export_llama_lib, "download_and_convert_hf_checkpoint"
            ) as download_checkpoint,
            patch.object(export_llama_lib, "_export_llama") as export_model,
            self.assertRaisesRegex(ValueError, "Unknown model_id"),
        ):
            export_llama_lib.export_llama(llm_config)
        download_checkpoint.assert_not_called()
        export_model.assert_not_called()

    def test_model_id_drives_download(self):
        llm_config = _llm_config(
            model_id="qwen2_5_0_5b",
            params="/tmp/params.json",
        )

        with (
            patch.object(
                export_llama_lib,
                "_get_hf_weight_converter",
                return_value="convert_weights",
            ) as get_converter,
            patch.object(
                export_llama_lib,
                "download_and_convert_hf_checkpoint",
                return_value="/tmp/qwen.pth",
            ) as download_checkpoint,
            patch.object(
                export_llama_lib, "_export_llama", return_value=_export_result()
            ),
        ):
            self.assertEqual(export_llama_lib.export_llama(llm_config), "qwen.pte")

        self.assertEqual(llm_config.base.checkpoint, "/tmp/qwen.pth")
        get_converter.assert_called_once_with(ModelFamily.qwen2_5)
        self.assertEqual(download_checkpoint.call_args.args[0], "Qwen/Qwen2.5-0.5B")
        self.assertEqual(download_checkpoint.call_args.args[1], "convert_weights")

    def test_hf_model_id_requires_params_before_download(self):
        llm_config = _llm_config(model_id="qwen2_5_0_5b")

        with patch.object(
            export_llama_lib, "download_and_convert_hf_checkpoint"
        ) as download_checkpoint:
            with self.assertRaisesRegex(
                ValueError,
                r"base\.model_id 'qwen2_5_0_5b' requires base\.params",
            ):
                export_llama_lib.export_llama(llm_config)

        download_checkpoint.assert_not_called()

    def test_hf_model_id_with_local_checkpoint_requires_params(self):
        llm_config = _llm_config(model_id="qwen2_5_0_5b", checkpoint="/tmp/local.pth")

        with (
            patch.object(
                export_llama_lib, "download_and_convert_hf_checkpoint"
            ) as download_checkpoint,
            patch.object(export_llama_lib, "_export_llama") as export_model,
            self.assertRaisesRegex(
                ValueError,
                r"base\.model_id 'qwen2_5_0_5b' requires base\.params",
            ),
        ):
            export_llama_lib.export_llama(llm_config)

        download_checkpoint.assert_not_called()
        export_model.assert_not_called()

    def test_local_only_model_id_requires_checkpoint(self):
        for model_id in (
            "stories110m",
            "llama3_2_1b_instruct",
            "llama3_2_3b_instruct",
        ):
            with self.subTest(model_id=model_id):
                llm_config = _llm_config(model_id=model_id)

                with self.assertRaisesRegex(
                    ValueError,
                    rf"base\.model_id {model_id!r} has no linked Hugging Face repository",
                ):
                    export_llama_lib.export_llama(llm_config)

    def test_local_only_model_id_uses_checkpoint(self):
        llm_config = _llm_config(
            model_id="llama3_2_1b_instruct",
            checkpoint="/tmp/local.pth",
            params="/tmp/params.json",
        )

        with (
            patch.object(
                export_llama_lib, "download_and_convert_hf_checkpoint"
            ) as download_checkpoint,
            patch.object(
                export_llama_lib, "_export_llama", return_value=_export_result()
            ),
        ):
            self.assertEqual(export_llama_lib.export_llama(llm_config), "qwen.pte")

        download_checkpoint.assert_not_called()

    def test_local_only_model_id_requires_params(self):
        for model_id in (
            "stories110m",
            "llama3_2_1b_instruct",
            "llama3_2_3b_instruct",
        ):
            with self.subTest(model_id=model_id):
                llm_config = _llm_config(
                    model_id=model_id,
                    checkpoint="/tmp/local.pth",
                )

                with self.assertRaisesRegex(
                    ValueError,
                    rf"base\.model_id {model_id!r} requires base\.params",
                ):
                    export_llama_lib.export_llama(llm_config)

    def test_legacy_hf_model_class_requires_params_before_download(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            llm_config = _llm_config(model_class=ModelType.qwen3_0_6b)

        with patch.object(
            export_llama_lib, "download_and_convert_hf_checkpoint"
        ) as download_checkpoint:
            with self.assertRaisesRegex(
                ValueError,
                r"base\.model_id 'qwen3_0_6b' requires base\.params",
            ):
                export_llama_lib.export_llama(llm_config)

        download_checkpoint.assert_not_called()

    def test_legacy_stories_model_class_requires_local_inputs(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            llm_config = _llm_config(model_class=ModelType.stories110m)

        with self.assertRaisesRegex(
            ValueError,
            r"base\.model_id 'stories110m'.*Provide base\.checkpoint",
        ):
            export_llama_lib.export_llama(llm_config)

        llm_config.base.checkpoint = "/tmp/local.pth"
        with self.assertRaisesRegex(
            ValueError,
            r"base\.model_id 'stories110m' requires base\.params",
        ):
            export_llama_lib.export_llama(llm_config)

    def test_checkpoint_overrides_model_id_download(self):
        llm_config = _llm_config(
            model_id="qwen2_5_0_5b",
            checkpoint="/tmp/local.pth",
            params="/tmp/params.json",
        )

        with (
            patch.object(
                export_llama_lib, "download_and_convert_hf_checkpoint"
            ) as download_checkpoint,
            patch.object(
                export_llama_lib, "_export_llama", return_value=_export_result()
            ),
        ):
            self.assertEqual(export_llama_lib.export_llama(llm_config), "qwen.pte")

        download_checkpoint.assert_not_called()

    def test_custom_local_checkpoint_uses_model_family_without_model_id(self):
        llm_config = _llm_config(
            model_family=ModelFamily.qwen3,
            checkpoint="/tmp/custom.pth",
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with (
                patch.object(
                    export_llama_lib, "download_and_convert_hf_checkpoint"
                ) as download_checkpoint,
                patch.object(
                    export_llama_lib,
                    "_export_llama",
                    return_value=_export_result(),
                ),
            ):
                self.assertEqual(export_llama_lib.export_llama(llm_config), "qwen.pte")

        download_checkpoint.assert_not_called()

    def test_model_family_without_weights_warns(self):
        llm_config = _llm_config(model_family=ModelFamily.qwen2_5)

        with (
            patch.object(
                export_llama_lib, "_export_llama", return_value=_export_result()
            ),
            self.assertWarnsRegex(UserWarning, "randomly initialized weights"),
        ):
            self.assertEqual(export_llama_lib.export_llama(llm_config), "qwen.pte")

    def test_empty_model_identity_without_weights_warns(self):
        llm_config = _llm_config()

        with (
            patch.object(
                export_llama_lib, "_export_llama", return_value=_export_result()
            ),
            self.assertWarnsRegex(UserWarning, "randomly initialized weights"),
        ):
            self.assertEqual(export_llama_lib.export_llama(llm_config), "qwen.pte")

    def test_legacy_dict_config_is_supported(self):
        llm_config = OmegaConf.create({"base": {"model_class": "llama3"}})

        with patch.object(
            export_llama_lib, "_export_llama", return_value=_export_result("llama.pte")
        ):
            with self.assertWarnsRegex(
                FutureWarning,
                r"base\.model_class is deprecated and will be removed "
                r"in a future release\. Use base\.model_id, or "
                r"base\.model_family with base\.checkpoint for local models\.",
            ):
                self.assertEqual(export_llama_lib.export_llama(llm_config), "llama.pte")

    def test_legacy_static_attention_option_is_rejected(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            build_args_parser().parse_args(["--static_quantize_qk_attention"])
        self.assertEqual(error.exception.code, 2)
        with self.assertRaises(TypeError):
            ModelConfig(static_quantize_qk_attention=True)

    def test_static_cache_cli_preserves_generic_options(self):
        args = build_args_parser().parse_args(
            [
                "--use_kv_cache",
                "--disable_dynamic_shape",
                "--static_quantize_kv_cache",
                "--no-static_quantize_kv_cache_per_channel",
                "--quantize_scope",
                "linear",
            ]
        )
        config = LlmConfig.from_args(args)
        self.assertTrue(config.model.static_quantize_kv_cache)
        self.assertFalse(config.model.static_quantize_kv_cache_per_channel)
        self.assertEqual(config.quantization.quantize_scope, QuantizeScope.linear)
        self.assertIsNone(config.quantization.attention_activation_bits)
        export_llama_lib._validate_quantized_kv_cache_args(config)
        defaults = LlmConfig.from_args(build_args_parser().parse_args([]))
        self.assertTrue(defaults.model.static_quantize_kv_cache_per_channel)
        self.assertIsNone(defaults.quantization.attention_activation_bits)

    def test_legacy_ethosu_attention_options_are_rejected(self):
        for options in (
            ["--attention_activation_bits", "8"],
            ["--attention_activation_bits", "16"],
            ["--quantize_scope", "linear_attention"],
            ["--pt2e_quantize", "ethosu_8a8w"],
            ["--pt2e_quantize", "ethosu_16a8w"],
        ):
            with self.subTest(options=options):
                with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                    build_args_parser().parse_args(options)
                self.assertEqual(error.exception.code, 2)

    def test_legacy_ethosu_quantization_namespace_is_rejected(self):
        for options in (
            {"pt2e_quantize": "ethosu_8a8w"},
            {"pt2e_quantize": "ethosu_16a8w"},
            {"attention_activation_bits": 8},
            {"attention_activation_bits": 16},
        ):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, "Ethos-U.*Hydra"):
                    LlmConfig.from_args(Namespace(**options))

    def test_hydra_native_attention_reaches_ethosu_quantizer(self):
        for storage, bits in (
            ("static_quantize_kv_cache", 8),
            ("static_quantize_kv_cache", 16),
            ("int16_kv_cache", 16),
        ):
            with self.subTest(storage=storage, bits=bits):
                config = OmegaConf.to_object(
                    OmegaConf.merge(
                        OmegaConf.structured(LlmConfig),
                        OmegaConf.from_dotlist(
                            [
                                "model.use_kv_cache=true",
                                "model.enable_dynamic_shape=false",
                                "model.static_quantize_kv_cache_per_channel=false",
                                f"model.{storage}=true",
                                "backend.ethosu.enabled=true",
                                "backend.ethosu.delegate_mutable_buffers=true",
                                "quantization.pt2e_quantize=ethosu_16a8w",
                                "quantization.quantize_scope=linear_attention",
                                f"quantization.attention_activation_bits={bits}",
                            ]
                        ),
                    )
                )
                self.assertIsInstance(config, LlmConfig)
                export_llama_lib._validate_quantized_kv_cache_args(config)
                with patch.object(export_llama_lib, "get_ethosu_quantizer") as factory:
                    _, quantizers, _ = get_quantizer_and_quant_params(config)
                factory.assert_called_once_with(
                    config.backend.ethosu.target,
                    config.backend.ethosu.system_config,
                    config.backend.ethosu.memory_mode,
                    config.backend.ethosu.extra_flags,
                    "ethosu_16a8w",
                    "linear_attention",
                    attention_activation_bits=bits,
                )
                self.assertEqual(quantizers, [factory.return_value])

    def test_hydra_ethosu_quantization_requires_enabled_backend(self):
        for quantizer, scope in (
            ("ethosu_8a8w", "full"),
            ("ethosu_16a8w", "linear_attention"),
            ("null", "linear_attention"),
        ):
            with self.subTest(quantizer=quantizer, scope=scope):
                config = OmegaConf.to_object(
                    OmegaConf.merge(
                        OmegaConf.structured(LlmConfig),
                        OmegaConf.from_dotlist(
                            [
                                "backend.ethosu.enabled=false",
                                f"quantization.pt2e_quantize={quantizer}",
                                f"quantization.quantize_scope={scope}",
                            ]
                        ),
                    )
                )
                self.assertIsNone(config.quantization.attention_activation_bits)
                with self.assertRaisesRegex(
                    ValueError, "Ethos-U.*backend.ethosu.enabled=True"
                ):
                    export_llama_lib._validate_args(config)
                config.backend.ethosu.enabled = True
                export_llama_lib._validate_args(config)

    def test_hydra_delegated_static_int8_cache_requires_enabled_backend(self):
        config = OmegaConf.to_object(
            OmegaConf.merge(
                OmegaConf.structured(LlmConfig),
                OmegaConf.from_dotlist(
                    [
                        "model.use_kv_cache=true",
                        "model.enable_dynamic_shape=false",
                        "model.static_quantize_kv_cache=true",
                        "backend.ethosu.enabled=false",
                        "backend.ethosu.delegate_mutable_buffers=true",
                    ]
                ),
            )
        )
        self.assertIsNone(config.quantization.attention_activation_bits)
        with self.assertRaisesRegex(
            ValueError, "delegate_mutable_buffers.*backend.ethosu.enabled=True"
        ):
            export_llama_lib._validate_args(config)
        config.backend.ethosu.enabled = True
        export_llama_lib._validate_args(config)

    def test_legacy_int16_cache_options_are_rejected(self):
        for args in (["--int16_kv_cache"], ["--int16_kv_cache_scale", "0.01"]):
            with self.subTest(args=args):
                with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                    build_args_parser().parse_args(args)
                self.assertEqual(error.exception.code, 2)

    def test_vgf_cli_generic_scope_reaches_quantizer(self):
        for scope in ("full", "linear"):
            for vgf_args in ([], ["--vgf-quantize-scope", "full"]):
                with self.subTest(scope=scope, vgf_args=vgf_args):
                    args = build_args_parser().parse_args(
                        [
                            "--vgf",
                            "--pt2e_quantize",
                            "vgf_16a8w",
                            "--quantize_scope",
                            scope,
                            *vgf_args,
                        ]
                    )
                    config = LlmConfig.from_args(args)
                    self.assertEqual(
                        config.quantization.quantize_scope, QuantizeScope(scope)
                    )
                    self.assertEqual(
                        config.backend.vgf.quantize_scope, VgfQuantizeScope(scope)
                    )
                    with patch.object(export_llama_lib, "get_vgf_quantizer") as factory:
                        get_quantizer_and_quant_params(config)
                    factory.assert_called_once_with(
                        config.backend.vgf.compile_spec,
                        config.backend.vgf.compiler_flags,
                        "vgf_16a8w",
                        scope,
                    )

    def test_vgf_cli_rejects_attention_scope(self):
        args = Namespace(vgf=True, quantize_scope="linear_attention")
        with self.assertRaisesRegex(ValueError, "VGF.*linear_attention"):
            LlmConfig.from_args(args)

    def test_vgf_cli_specific_scope_and_conflicting_generic_scope(self):
        for generic_scope in (None, "linear", "full"):
            with self.subTest(generic_scope=generic_scope):
                options = ["--vgf", "--vgf-quantize-scope", "linear"]
                if generic_scope is not None:
                    options.extend(["--quantize_scope", generic_scope])
                args = build_args_parser().parse_args(options)
                if generic_scope == "full":
                    with self.assertRaisesRegex(ValueError, "conflicts"):
                        LlmConfig.from_args(args)
                else:
                    config = LlmConfig.from_args(args)
                    self.assertEqual(
                        config.quantization.quantize_scope, QuantizeScope.linear
                    )
                    self.assertEqual(
                        config.backend.vgf.quantize_scope, VgfQuantizeScope.linear
                    )

    def test_ethosu_cache_validation_rechecks_mutated_cli_model(self):
        for storage, invalid, value, error in (
            ("static_quantize_kv_cache", "use_kv_cache", False, "use_kv_cache"),
            ("int16_kv_cache", "use_kv_cache", False, "use_kv_cache"),
            ("static_quantize_kv_cache", "enable_dynamic_shape", True, "static export"),
            ("int16_kv_cache", "enable_dynamic_shape", True, "static export"),
            (
                "static_quantize_kv_cache",
                "static_quantize_kv_cache_scale",
                0.0,
                "positive",
            ),
            ("int16_kv_cache", "int16_kv_cache_scale", float("nan"), "positive"),
            (
                "int16_kv_cache",
                "local_global_attention",
                [16],
                "does not support local_global_attention",
            ),
            (
                "int16_kv_cache",
                "use_attention_sink",
                "4,2048",
                "does not support use_attention_sink",
            ),
        ):
            with self.subTest(storage=storage, invalid=invalid):
                settings = {
                    "use_kv_cache": True,
                    "enable_dynamic_shape": False,
                    storage: True,
                    invalid: value,
                }
                with self.assertRaisesRegex(ValueError, error):
                    ModelConfig(**settings)
                config = LlmConfig.from_args(Namespace(**settings))
                with self.assertRaisesRegex(ValueError, error):
                    export_llama_lib._validate_quantized_kv_cache_args(config)

    def test_ethosu_native_attention_bits_validate_backend_and_cache_dtype(self):
        config = LlmConfig()
        config.model.use_kv_cache = True
        config.model.enable_dynamic_shape = False
        config.backend.ethosu.enabled = True
        config.quantization.pt2e_quantize = Pt2eQuantize.ethosu_16a8w
        config.quantization.quantize_scope = QuantizeScope.linear_attention
        for bits in (8, 16):
            config.quantization.attention_activation_bits = bits
            export_llama_lib._validate_quantized_kv_cache_args(config)
        config.backend.ethosu.enabled = False
        with self.assertRaisesRegex(ValueError, "native Ethos-U"):
            export_llama_lib._validate_quantized_kv_cache_args(config)
        config.backend.ethosu.enabled = True
        config.model.int16_kv_cache = True
        config.quantization.attention_activation_bits = 8
        with self.assertRaisesRegex(ValueError, "INT8 or FP32 KV storage"):
            export_llama_lib._validate_quantized_kv_cache_args(config)
        for bits in (True, 8.0, 4, "8"):
            with self.subTest(bits=bits), self.assertRaisesRegex(
                ValueError, "attention_activation_bits"
            ):
                QuantizationConfig(attention_activation_bits=bits)

    @unittest.skipUnless(HAS_ARM_BACKEND, "Arm backend is unavailable")
    def test_ethosu_static_cache_keeps_index_partitionable(self):
        class Builder:
            def pt2e_quantize(self, quantizers):
                return self

            def to_edge_transform_and_lower(self, partitioners):
                return self

            def to_executorch(self, passes):
                return self

        config = LlmConfig()
        config.backend.ethosu.enabled = True
        config.model.use_kv_cache = True
        config.model.enable_dynamic_shape = False

        with patch(
            "executorch.backends.arm.ethosu.partitioner.EthosUPartitioner"
        ) as partitioner_class:
            for int16_cache in (False, True):
                config.model.int16_kv_cache = int16_cache
                config.model.static_quantize_kv_cache = not int16_cache
                export_llama_lib._to_edge_and_lower_llama_arm(
                    Builder(), "tiny", [], [], config
                )
                self.assertIsNone(
                    partitioner_class.call_args.kwargs["additional_checks"]
                )

            config.model.int16_kv_cache = False
            config.model.static_quantize_kv_cache = False
            export_llama_lib._to_edge_and_lower_llama_arm(
                Builder(), "tiny", [], [], config
            )
            self.assertIsNotNone(
                partitioner_class.call_args.kwargs["additional_checks"]
            )

    @unittest.skipUnless(HAS_ARM_BACKEND, "Arm backend is unavailable")
    def test_ethosu_linear_attention_selects_native_sdpa(self):
        with patch(
            "executorch.backends.arm.quantizer.arm_quantizer.EthosUQuantizer"
        ) as quantizer_class:
            get_ethosu_quantizer(
                "ethos-u85-256",
                "default",
                "default",
                [],
                "ethosu_16a8w",
                "linear_attention",
            )
            module_types = [
                call.args[0]
                for call in quantizer_class.return_value.set_module_type.call_args_list
            ]
            self.assertEqual(module_types, [torch.nn.Linear])
            quantizer_class.return_value.set_node_finder.assert_called_once()

    @unittest.skipUnless(HAS_ARM_BACKEND, "Arm backend is unavailable")
    def test_ethosu_native_attention_bits_keep_linear_a16_and_scope(self):
        with patch(
            "executorch.backends.arm.quantizer.arm_quantizer.EthosUQuantizer"
        ) as quantizer_class:
            for bits in (None, 8, 16):
                with self.subTest(bits=bits):
                    quantizer = quantizer_class.return_value
                    quantizer.reset_mock()
                    get_ethosu_quantizer(
                        "ethos-u85-256",
                        "default",
                        "default",
                        [],
                        "ethosu_16a8w",
                        "linear_attention",
                        attention_activation_bits=bits,
                    )
                    quantizer.set_global.assert_not_called()
                    self.assertEqual(quantizer.set_module_type.call_count, 1)
                    module, config = quantizer.set_module_type.call_args.args
                    self.assertIs(module, torch.nn.Linear)
                    self.assertEqual(config.input_activation.dtype, torch.int16)
                    from executorch.backends.arm.quantizer.quantization_config import (
                        TOSAQuantizationConfig,
                    )
                    from executorch.backends.cortex_m.quantizer.node_finders import (
                        SDPAFinder,
                        SDPAScoreFinder,
                    )

                    calls = quantizer.set_node_finder.call_args_list
                    self.assertEqual(len(calls), 3 if bits == 8 else 1)
                    self.assertIs(type(calls[0].args[1]), SDPAFinder)
                    self.assertEqual(
                        calls[0].args[0].input_activation.dtype,
                        torch.int8 if bits == 8 else torch.int16,
                    )
                    attention_config = calls[-1].args[0]
                    self.assertEqual(
                        attention_config.input_activation.dtype,
                        torch.int8 if bits == 8 else torch.int16,
                    )
                    if bits == 8:
                        self.assertIsInstance(calls[1].args[1], SDPAScoreFinder)
                        self.assertEqual(
                            calls[1].args[0].input_activation.dtype, torch.int16
                        )
                        self.assertIs(type(attention_config), TOSAQuantizationConfig)
                        self.assertTrue(callable(attention_config.output_activation))
                        self.assertEqual(calls[-1].args[1].role, "qk")

    def test_ethosu_native_attention_requires_per_tensor_cache_storage(self):
        config = LlmConfig()
        config.model.use_kv_cache = True
        config.model.enable_dynamic_shape = False
        config.model.static_quantize_kv_cache = True
        config.backend.ethosu.enabled = True
        config.backend.ethosu.delegate_mutable_buffers = True
        config.quantization.pt2e_quantize = Pt2eQuantize.ethosu_16a8w
        config.quantization.quantize_scope = QuantizeScope.linear_attention
        with self.assertRaisesRegex(ValueError, "per_channel=False"):
            export_llama_lib._validate_quantized_kv_cache_args(config)
        config.model.static_quantize_kv_cache_per_channel = False
        export_llama_lib._validate_quantized_kv_cache_args(config)
        config.model.static_quantize_kv_cache_per_channel = True
        config.quantization.pt2e_quantize = Pt2eQuantize.ethosu_8a8w
        config.quantization.quantize_scope = QuantizeScope.full
        export_llama_lib._validate_quantized_kv_cache_args(config)

    def test_ethosu_native_attention_keeps_sdpa_source_and_int8_cache(self):
        transforms = export_llama_lib._get_source_transforms(
            export_llama_lib.DType.fp32,
            use_kv_cache=True,
            static_quantize_kv_cache=True,
            static_quantize_kv_cache_per_channel=False,
            ethosu=True,
        )
        cache_transforms = [
            transform
            for transform in transforms
            if isinstance(transform, partial)
            and transform.func
            is export_llama_lib.replace_kv_cache_with_static_quantized_kv_cache
        ]
        self.assertEqual(len(cache_transforms), 1)
        self.assertFalse(cache_transforms[0].keywords["use_per_channel"])
        attention = torch.nn.Module()
        attention.SDPA = SDPA(8, 4, 2, 4)
        original_sdpa = attention.SDPA
        for transform in transforms:
            attention = transform(attention)
        self.assertIs(attention.SDPA, original_sdpa)

    def test_ethosu_int16_cache_requires_delegate_owned_a16_attention(self):
        config = LlmConfig()
        config.model.use_kv_cache = True
        config.model.enable_dynamic_shape = False
        config.model.int16_kv_cache = True
        config.backend.ethosu.enabled = True
        config.quantization.pt2e_quantize = Pt2eQuantize.ethosu_16a8w
        config.quantization.quantize_scope = QuantizeScope.linear_attention

        with self.assertRaisesRegex(ValueError, "delegate_mutable_buffers"):
            export_llama_lib._validate_quantized_kv_cache_args(config)

        config.backend.ethosu.delegate_mutable_buffers = True
        export_llama_lib._validate_quantized_kv_cache_args(config)

        config.quantization.quantize_scope = QuantizeScope.linear
        with self.assertRaisesRegex(ValueError, "linear_attention"):
            export_llama_lib._validate_quantized_kv_cache_args(config)

        config.quantization.quantize_scope = QuantizeScope.linear_attention
        config.model.static_quantize_kv_cache = True
        with self.assertRaisesRegex(ValueError, "INT8 KV cache"):
            export_llama_lib._validate_quantized_kv_cache_args(config)

    def _assert_routes_to(self, lowering, coreml=False, vulkan=False, qnn=False):
        """Assert which lowering an export routes to, without running one."""
        llm_config = LlmConfig()
        llm_config.backend.coreml.enabled = coreml
        llm_config.backend.vulkan.enabled = vulkan
        llm_config.backend.qnn.enabled = qnn
        # _validate_args rejects dynamic shapes when Core ML or QNN is enabled.
        llm_config.model.enable_dynamic_shape = False
        # With the KV cache on, the source transforms import the Qualcomm SDK, which routing
        # does not need and which is not present on most machines.
        llm_config.model.use_kv_cache = False

        class Reached(Exception):
            pass

        # Routing is decided before the model is touched, so the export is stubbed out: without
        # this each case traces and lowers the whole model to check one branch.
        with (
            patch.object(export_llama_lib, lowering, side_effect=Reached) as target,
            patch.object(export_llama_lib, "_prepare_for_llama_export"),
        ):
            with self.assertRaises(Reached):
                _export_llama(llm_config)
        target.assert_called_once()
        return target

    def test_core_ml_alone_routes_to_the_core_ml_lowering(self):
        """Core ML on its own must reach the Core ML lowering.

        The guard read a backend config field that no longer exists, so this raised AttributeError
        before reaching any lowering.
        """
        self._assert_routes_to("_to_edge_and_lower_llama_coreml", coreml=True)

    def test_core_ml_with_qnn_routes_to_the_combined_lowering(self):
        """Core ML with QNN must keep the QNN partitioner, so it takes the combined lowering."""
        target = self._assert_routes_to(
            "_to_edge_and_lower_llama", coreml=True, qnn=True
        )
        self.assertTrue(target.call_args.kwargs["coreml"])
        self.assertTrue(target.call_args.kwargs["qnn"])

    def test_core_ml_with_vulkan_routes_to_the_combined_lowering(self):
        """Core ML with Vulkan must keep the Vulkan partitioner the same way.

        This is what pins the Vulkan half of the exclusion clause: the Core ML lowering takes no
        Vulkan argument, so routing there would drop the partitioner silently.
        """
        target = self._assert_routes_to(
            "_to_edge_and_lower_llama", coreml=True, vulkan=True
        )
        self.assertTrue(target.call_args.kwargs["coreml"])
        self.assertTrue(target.call_args.kwargs["vulkan"])

    def _run_tiny_export(
        self,
        generate_etrecord,
        directory,
        output_name="tiny.pte",
        output_dir=None,
        xnnpack=True,
    ):
        """Export the tiny model, writing the .pte into `directory`.

        The builder is pointed at a directory rather than chdir'ing the process, because these
        tests run under pytest-xdist where the cwd is shared between tests in a worker.

        `output_dir` defaults to `directory`, and is set separately only by the test that
        checks a `.pte` output name does not separate the model from its record.

        `xnnpack=False` selects the combined lowering, which reaches the edge export by a
        different route than the backend-specific helpers.
        """
        llm_config = LlmConfig()
        llm_config.backend.xnnpack.enabled = xnnpack
        llm_config.debug.generate_etrecord = generate_etrecord
        llm_config.model.enable_dynamic_shape = False
        llm_config.export.output_dir = output_dir or directory
        llm_config.export.output_name = os.path.join(directory, output_name)
        builder = _tiny_llm_builder().set_output_dir(output_dir or directory)
        with patch(
            "executorch.examples.models.llama.export_llama_lib._prepare_for_llama_export",
            return_value=builder,
        ):
            _export_llama(llm_config)
        return sorted(os.listdir(directory))

    def test_combined_lowering_saves_the_etrecord_beside_the_model(self):
        """The combined lowering must write a record too.

        It reaches the edge export by a different route than the backend helpers, so the flag
        has to be set on the builder before that export rather than at the lowering.
        """
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                self._run_tiny_export(
                    generate_etrecord=True, directory=directory, xnnpack=False
                ),
                ["etrecord.bin", "tiny.pte"],
            )
            self.assertIsNotNone(
                parse_etrecord(
                    os.path.join(directory, "etrecord.bin")
                ).edge_dialect_program
            )

    def test_export_saves_the_etrecord_beside_the_model(self):
        """The record must be written, and land beside the model.

        A `.pte` output name is used as the path verbatim, so `output_dir` points somewhere
        else here: a record keyed off `output_dir` would separate it from the model.
        """
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryDirectory() as elsewhere,
        ):
            self.assertEqual(
                self._run_tiny_export(
                    generate_etrecord=True, directory=directory, output_dir=elsewhere
                ),
                ["etrecord.bin", "tiny.pte"],
            )
            # An empty file would satisfy the listing, so load it back.
            self.assertIsNotNone(
                parse_etrecord(
                    os.path.join(directory, "etrecord.bin")
                ).edge_dialect_program
            )

    def test_export_writes_no_etrecord_when_not_asked(self):
        """The common case must stay silent rather than raise or leave a stray file."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertNoLogs(level="WARNING"):
                landed = self._run_tiny_export(
                    generate_etrecord=False, directory=directory
                )
            self.assertEqual(landed, ["tiny.pte"])

    def test_export_keeps_the_model_when_the_etrecord_cannot_be_written(self):
        """A debug artifact must not cost the caller the export.

        The record is written after the model, so a failed record write costs the record and
        not the .pte. A full disk is the likely trigger, since the record is the larger.
        """
        with tempfile.TemporaryDirectory() as directory:
            # A directory of that name makes the rename fail without touching permissions.
            os.mkdir(os.path.join(directory, "etrecord.bin"))
            with self.assertLogs(level="WARNING") as logs:
                landed = self._run_tiny_export(
                    generate_etrecord=True, directory=directory
                )
            self.assertIn("tiny.pte", landed)
            self.assertTrue(any("Could not write" in line for line in logs.output))
            # The staged record must not be left behind next to the model.
            self.assertEqual(landed, ["etrecord.bin", "tiny.pte"])

    def test_export_keeps_the_previous_etrecord_when_a_rewrite_fails(self):
        """A failed rewrite must not destroy the record that was already there.

        The record format truncates its target on open, so writing in place would leave a
        short file under the real name and report only a warning.
        """
        with tempfile.TemporaryDirectory() as directory:
            self._run_tiny_export(generate_etrecord=True, directory=directory)
            record = os.path.join(directory, "etrecord.bin")
            good = os.path.getsize(record)

            with patch.object(
                ETRecord, "_save_graph_map", side_effect=RuntimeError("disk full")
            ):
                with self.assertLogs(level="WARNING"):
                    self._run_tiny_export(generate_etrecord=True, directory=directory)

            self.assertEqual(os.path.getsize(record), good)
            self.assertIsNotNone(parse_etrecord(record).edge_dialect_program)

    def test_multimethod_export_saves_the_etrecord_beside_the_model(self):
        """The multimethod path must write the record too.

        It builds a record the same way the single-method paths do, so leaving out the save
        would reproduce the silent-flag bug on that path alone.
        """
        with tempfile.TemporaryDirectory() as directory:
            llm_config = LlmConfig()
            llm_config.backend.xnnpack.enabled = True
            llm_config.debug.generate_etrecord = True
            llm_config.multimethod.methods = [MethodConfig(method_name="forward")]
            llm_config.export.output_dir = directory
            llm_config.export.output_name = os.path.join(directory, "tiny.pte")
            with patch.object(
                export_llama_lib,
                "_prepare_for_llama_export",
                side_effect=lambda _: _tiny_llm_builder().set_output_dir(directory),
            ):
                _export_llama(llm_config)
            self.assertEqual(
                sorted(os.listdir(directory)), ["etrecord.bin", "tiny.pte"]
            )

    def test_has_expected_ops_and_op_counts(self):
        """
        Checks the presence of unwanted expensive ops.

        Serves as a proxy for a performance regression test, as performance
        is directly tied to which and how many of each ops are in the graph.

        If this test breaks, please ensure that the difference in ops
        is intentional before updating the expected ops.
        """
        # Since we aren't loading a checkpoint, it doesn't
        # matter what model we specify. Note that
        # we cannot test quantization args in this way
        # since quantization requires promoting meta tensors
        # to device=cpu, which requires real weights.
        parser = build_args_parser()
        args = parser.parse_args([])
        args.use_sdpa_with_kv_cache = True
        args.use_kv_cache = True
        args.verbose = True

        llm_config = LlmConfig.from_args(args)
        builder = _export_llama(llm_config)
        graph_module = builder.edge_manager.exported_program().graph_module
        delegation_info = get_delegation_info(graph_module)

        for op, _op_info in delegation_info.delegation_by_operator.items():
            self.assertTrue(op not in UNWANTED_OPS)

    def test_kv_cache_dynamic_shape_forward_accepts_get_max_seq_len_tokens(self):
        """
        The text runner prefills in chunks of at most get_max_seq_len tokens, so a
        KV-cache, dynamic-shape export should accept that many tokens in one forward
        call and match the eager model on every full chunk.
        """
        from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
        from executorch.runtime import Runtime

        params = {
            "dim": 32,
            "hidden_dim": 64,
            "n_heads": 4,
            "n_kv_heads": 2,
            "n_layers": 2,
            "vocab_size": 97,
        }
        max_seq_len = 8
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as directory:
            params_path = os.path.join(directory, "params.json")
            checkpoint_path = os.path.join(directory, "model.pth")
            with open(params_path, "w") as config_file:
                json.dump(params, config_file)
            torch.save(
                construct_transformer(ModelArgs(**params)).state_dict(),
                checkpoint_path,
            )
            for max_context_len, sdpa in itertools.product((8, 16), (True, False)):
                with self.subTest(max_context_len=max_context_len, sdpa=sdpa):
                    llm_config = LlmConfig()
                    llm_config.base.params = params_path
                    llm_config.base.checkpoint = checkpoint_path
                    llm_config.model.use_kv_cache = True
                    llm_config.model.use_sdpa_with_kv_cache = sdpa
                    llm_config.model.enable_dynamic_shape = True
                    llm_config.debug.generate_full_logits = True
                    llm_config.export.max_seq_length = max_seq_len
                    llm_config.export.max_context_length = max_context_len
                    llm_config.export.output_dir = directory
                    builder = _export_llama(llm_config)
                    buffer = builder.export_program.buffer
                    program = Runtime.get().load_program(buffer)

                    self.assertEqual(
                        program.load_method("get_max_seq_len").execute([])[0],
                        max_seq_len,
                    )
                    self.assertEqual(
                        program.metadata("forward").input_tensor_meta(0).sizes()[1],
                        max_seq_len,
                    )
                    # Full chunks until the cache is full: one when the chunk
                    # equals the context, a second at start_pos 8 otherwise.
                    tokens = torch.randint(0, params["vocab_size"], (1, max_context_len))
                    forward = program.load_method("forward")
                    for start in range(0, max_context_len, max_seq_len):
                        chunk = tokens[:, start : start + max_seq_len]
                        input_pos = torch.tensor([start], dtype=torch.long)
                        with torch.no_grad():
                            expected = builder.model(chunk, {"input_pos": input_pos})
                        actual = forward.execute([chunk, input_pos])[0]
                        self.assertEqual(
                            tuple(actual.shape),
                            (1, max_seq_len, params["vocab_size"]),
                        )
                        torch.testing.assert_close(
                            actual, expected, atol=1e-4, rtol=1e-4
                        )
                    # With room left in the cache, only the token bound can
                    # refuse max_seq_len + 1 tokens.
                    if max_context_len > max_seq_len:
                        fresh = Runtime.get().load_program(buffer).load_method("forward")
                        with self.assertRaisesRegex(
                            RuntimeError,
                            f"Input 0 dimension 1 is {max_seq_len + 1} "
                            f"but its upper bound is {max_seq_len}",
                        ):
                            fresh.execute(
                                [
                                    torch.ones(1, max_seq_len + 1, dtype=torch.long),
                                    torch.tensor([0], dtype=torch.long),
                                ]
                            )

    def test_xnnpack_extended_ops_defaults_on(self):
        args = build_args_parser().parse_args([])
        self.assertTrue(args.xnnpack_extended_ops)
        self.assertTrue(LlmConfig.from_args(args).backend.xnnpack.extended_ops)

    def test_no_xnnpack_extended_ops_opts_out(self):
        args = build_args_parser().parse_args(["--no-xnnpack-extended-ops"])
        self.assertFalse(args.xnnpack_extended_ops)
        self.assertFalse(LlmConfig.from_args(args).backend.xnnpack.extended_ops)

    def test_no_xnnpack_extended_ops_builds_dq_partitioner_only(self):
        # Covers the multimethod path. _to_edge_and_lower_llama_xnnpack gates on
        # the same flag and is exercised by the full-export tests in this file.
        from executorch.backends.xnnpack.partition.config.xnnpack_config import (
            ConfigPrecisionType,
        )
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackDynamicallyQuantizedPartitioner,
        )

        def build(argv):
            args = build_args_parser().parse_args(["-X", *argv])
            return export_llama_lib._get_xnnpack_partitioners(LlmConfig.from_args(args))

        def precisions(partitioner):
            return {
                precision
                for config in partitioner.target_partitioner_configs.values()
                for precision in config.enabled_precision_types
            }

        dq_only = build(["--no-xnnpack-extended-ops"])
        self.assertEqual(len(dq_only), 1)
        self.assertIsInstance(dq_only[0], XnnpackDynamicallyQuantizedPartitioner)
        self.assertEqual(precisions(dq_only[0]), {ConfigPrecisionType.DYNAMIC_QUANT})

        # The default adds a second, general partitioner. It is not a subclass
        # instance, and it enables precisions the dynamic-quant one cannot.
        both = build([])
        self.assertEqual(len(both), 2)
        self.assertIsInstance(both[0], XnnpackDynamicallyQuantizedPartitioner)
        self.assertNotIsInstance(both[1], XnnpackDynamicallyQuantizedPartitioner)
        self.assertIn(ConfigPrecisionType.FP32, precisions(both[1]))

    def test_bf16_xnnpack_delegates_linears_when_enabled(self):
        parser = build_args_parser()
        args = parser.parse_args([])
        args.use_kv_cache = True
        args.xnnpack = True
        args.xnnpack_extended_ops = True
        args.xnnpack_enable_bf16 = True
        args.dtype_override = "bf16"

        llm_config = LlmConfig.from_args(args)
        builder = _export_llama(llm_config)
        graph_module = builder.edge_manager.exported_program().graph_module
        delegation_info = get_delegation_info(graph_module)

        linear = delegation_info.delegation_by_operator["aten_linear_default"]
        self.assertGreater(linear.delegated, 0)
        self.assertEqual(linear.non_delegated, 0)

    @unittest.skipUnless(HAS_ARM_BACKEND, "ARM backend not available")
    def test_get_quantizer_and_quant_params_returns_tosa_quantizer(self):
        llm_config = LlmConfig()
        llm_config.backend.tosa.enabled = True
        llm_config.quantization.pt2e_quantize = Pt2eQuantize.tosa_8a8w

        pt2e_quant_params, quantizers, quant_dtype = get_quantizer_and_quant_params(
            llm_config
        )

        self.assertIsNone(pt2e_quant_params)
        self.assertIsNone(quant_dtype)
        self.assertEqual(len(quantizers), 1)
        self.assertIsInstance(quantizers[0], TOSAQuantizer)

    @unittest.skipUnless(HAS_ARM_BACKEND, "ARM backend not available")
    def test_get_quantizer_and_quant_params_returns_ethosu_quantizer(self):
        llm_config = LlmConfig()
        llm_config.backend.ethosu.enabled = True
        llm_config.quantization.pt2e_quantize = Pt2eQuantize.ethosu_8a8w

        pt2e_quant_params, quantizers, quant_dtype = get_quantizer_and_quant_params(
            llm_config
        )

        self.assertIsNone(pt2e_quant_params)
        self.assertIsNone(quant_dtype)
        self.assertEqual(len(quantizers), 1)
        self.assertIsInstance(quantizers[0], EthosUQuantizer)

    @unittest.skipUnless(HAS_ARM_BACKEND, "ARM backend not available")
    def test_get_quantizer_and_quant_params_returns_vgf_quantizer(self):
        llm_config = LlmConfig()
        llm_config.backend.vgf.enabled = True
        llm_config.backend.vgf.compile_spec = "TOSA-1.0+INT"
        llm_config.quantization.pt2e_quantize = Pt2eQuantize.vgf_8a8w

        pt2e_quant_params, quantizers, quant_dtype = get_quantizer_and_quant_params(
            llm_config
        )

        self.assertIsNone(pt2e_quant_params)
        self.assertIsNone(quant_dtype)
        self.assertEqual(len(quantizers), 1)
        self.assertIsInstance(quantizers[0], VgfQuantizer)

    @unittest.skipUnless(HAS_ARM_BACKEND, "ARM backend not available")
    def test_get_quantizer_and_quant_params_returns_vgf_linear_quantizer(self):
        llm_config = LlmConfig()
        llm_config.backend.vgf.enabled = True
        llm_config.backend.vgf.compile_spec = "TOSA-1.0+INT"
        llm_config.backend.vgf.quantize_scope = VgfQuantizeScope.linear
        llm_config.quantization.pt2e_quantize = Pt2eQuantize.vgf_8a8w

        _pt2e_quant_params, quantizers, _quant_dtype = get_quantizer_and_quant_params(
            llm_config
        )

        self.assertEqual(len(quantizers), 1)
        self.assertIsInstance(quantizers[0], VgfQuantizer)

    @unittest.skipUnless(HAS_ARM_BACKEND, "ARM backend not available")
    def test_vgf_16a8w_requires_int16_compile_spec_extension(self):
        llm_config = LlmConfig()
        llm_config.backend.vgf.enabled = True
        llm_config.backend.vgf.compile_spec = "TOSA-1.0+INT"
        llm_config.backend.vgf.quantize_scope = VgfQuantizeScope.linear
        llm_config.quantization.pt2e_quantize = Pt2eQuantize.vgf_16a8w

        with self.assertRaisesRegex(ValueError, "INT16 support"):
            get_quantizer_and_quant_params(llm_config)

    @unittest.skipUnless(HAS_ARM_BACKEND, "ARM backend not available")
    def test_vgf_16a8w_accepts_int16_compile_spec_extension(self):
        llm_config = LlmConfig()
        llm_config.backend.vgf.enabled = True
        llm_config.backend.vgf.compile_spec = "TOSA-1.0+INT+int16"
        llm_config.backend.vgf.quantize_scope = VgfQuantizeScope.linear
        llm_config.quantization.pt2e_quantize = Pt2eQuantize.vgf_16a8w

        _pt2e_quant_params, quantizers, _quant_dtype = get_quantizer_and_quant_params(
            llm_config
        )

        self.assertEqual(len(quantizers), 1)
        self.assertIsInstance(quantizers[0], VgfQuantizer)


class RingKVCacheTokensPerCallTest(unittest.TestCase):
    def _builder(self, max_seq_len, max_context_len=32, **kwargs):
        args = ModelArgs(
            dim=32,
            n_heads=2,
            hidden_dim=64,
            n_layers=2,
            vocab_size=32,
            max_batch_size=1,
            max_seq_len=max_seq_len,
            max_context_len=max_context_len,
            use_kv_cache=True,
            enable_dynamic_shape=True,
            **kwargs,
        )
        torch.manual_seed(0)
        return LLMEdgeManager(
            model=construct_transformer(args).eval(),
            modelname="tiny",
            max_seq_len=max_seq_len,
            use_kv_cache=True,
            enable_dynamic_shape=True,
            example_inputs=(
                torch.tensor([[2, 3, 4]]),
                {"input_pos": torch.tensor([0])},
            ),
        )

    def _assert_chunks_match_one_token_calls(self, builder, chunks):
        eager = copy.deepcopy(builder.model)
        exported = builder.export().pre_autograd_graph_module
        tokens = torch.randint(0, 32, (1, sum(chunks)))
        with torch.no_grad():
            outputs, pos = [], 0
            for size in chunks:
                outputs.append(
                    exported(
                        tokens[:, pos : pos + size], {"input_pos": torch.tensor([pos])}
                    )
                )
                pos += size
            one_at_a_time = torch.cat(
                [
                    eager(tokens[:, p : p + 1], {"input_pos": torch.tensor([p])})
                    for p in range(pos)
                ],
                dim=1,
            )
        torch.testing.assert_close(torch.cat(outputs, dim=1), one_at_a_time)

    def test_sliding_window_limits_tokens_per_call(self):
        sliding = {
            "sliding_window": 4,
            "layer_types": ["sliding_attention"] * 2,
            # An overwrite only hurts the first tokens of a chunk, so compare all.
            "generate_full_logits": True,
        }
        check = export_llama_lib._check_ring_kv_cache_tokens_per_call
        with self.assertRaisesRegex(ValueError, "sliding window"):
            check(self._builder(max_seq_len=6, **sliding).model, 6, 32)

        builder = self._builder(max_seq_len=5, **sliding)
        check(builder.model, 5, 32)
        self._assert_chunks_match_one_token_calls(builder, [5, 5])

        # The C++ runner checks positions only with a full-attention cache.
        with self.assertRaisesRegex(ValueError, "sliding window"):
            check(self._builder(8, max_context_len=8, **sliding).model, 8, 8)
        hybrid = {**sliding, "layer_types": ["sliding_attention", "full_attention"]}
        builder = self._builder(max_seq_len=8, max_context_len=8, **hybrid)
        check(builder.model, 8, 8)
        self._assert_chunks_match_one_token_calls(builder, [8])
        # A 2 * window ring gives each of max_context_length positions its own slot.
        builder = self._builder(max_seq_len=6, max_context_len=8, **hybrid)
        check(builder.model, 6, 8)
        self._assert_chunks_match_one_token_calls(builder, [6, 2])
        with self.assertRaisesRegex(ValueError, "sliding window"):
            check(self._builder(9, max_context_len=9, **hybrid).model, 9, 9)

    def test_every_ring_cache_limits_tokens_per_call(self):
        args = ModelArgs(dim=32, n_heads=2, max_context_len=12, use_kv_cache=True)
        caches = [
            RingKVCache(1, 4, 2, 16, True),
            QuantizedRingKVCache(1, 4, 2, 16),
            CustomRingKVCache(1, 4, 2, 16),
            # A sink size unlike the window catches a check that reads the wrong one.
            KVCacheWithAttentionSink(
                2,
                16,
                True,
                RopeWithAttentionSink(args, window_size=4, sink_size=2),
                window_size=4,
                sink_size=2,
            ),
            CustomKVCacheWithAttentionSink(1, 2, 16, window_size=4, sink_size=2),
        ]
        check = export_llama_lib._check_ring_kv_cache_tokens_per_call

        class Attention(torch.nn.Module):
            def __init__(self, kv_cache):
                super().__init__()
                self.kv_cache = kv_cache

        for cache in caches:
            with self.subTest(type(cache).__name__):
                ring_only = Attention(cache)
                # Identity stands in for a full-attention cache.
                hybrid = torch.nn.Sequential(ring_only, Attention(torch.nn.Identity()))
                check(ring_only, 5, 32)
                check(hybrid, 5, 32)
                check(hybrid, 8, 8)
                check(hybrid, 6, 8)
                for model, max_seq_len, max_context_len in (
                    (ring_only, 8, 8),
                    (hybrid, 6, 32),
                    (hybrid, 9, 9),
                ):
                    with self.assertRaisesRegex(ValueError, "sliding window"):
                        check(model, max_seq_len, max_context_len)

        # The smallest window sets the limit, whatever order the caches are in.
        for windows in ((8, 4), (4, 8)):
            model = torch.nn.Sequential(
                *(Attention(RingKVCache(1, w, 2, 16, True)) for w in windows)
            )
            with self.assertRaisesRegex(ValueError, r"sliding window \+ 1 \(5\)"):
                check(model, 12, 32)

    def test_only_dynamic_shape_exports_run_the_ring_cache_check(self):
        with tempfile.TemporaryDirectory() as directory:
            params = os.path.join(directory, "params.json")
            with open(params, "w") as f:
                json.dump({"dim": 32, "n_layers": 2, "n_heads": 2, "vocab_size": 32}, f)
            llm_config = LlmConfig()
            llm_config.base.params = params
            llm_config.model.use_kv_cache = True
            # The full-attention layer makes the refusal depend on
            # max_context_length.
            llm_config.model.local_global_attention = [4, 0]
            llm_config.export.max_seq_length = 6
            llm_config.export.max_context_length = 32
            llm_config.export.output_dir = directory
            # The lm-eval wrapper calls the model once from position 0, which is
            # safe here.
            export_llama_lib._prepare_for_llama_export(copy.deepcopy(llm_config))
            with self.assertRaisesRegex(ValueError, "sliding window"):
                export_llama_lib._export_llama(copy.deepcopy(llm_config))
            multimethod = copy.deepcopy(llm_config)
            multimethod.multimethod.methods = [MethodConfig(method_name="forward")]
            with self.assertRaisesRegex(ValueError, "sliding window"):
                export_llama_lib._export_llama(multimethod)
            # A static-shape model takes one token per call.
            static = copy.deepcopy(llm_config)
            static.model.enable_dynamic_shape = False
            export_llama_lib._check_export_tokens_per_call(
                export_llama_lib._prepare_for_llama_export(static), static
            )
