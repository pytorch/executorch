# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

# Example script for exporting Llama2 to flatbuffer

import argparse
import copy
import json
import logging
import os
import re
import shlex
import tempfile
import warnings
from functools import partial
from importlib import resources as _resources
from json import JSONDecodeError
from pathlib import Path
from typing import Callable, cast, Dict, List, Optional, Union

import torch
from executorch.devtools.backend_debug import print_delegation_info
from executorch.examples.models.llama.hf_download import (
    download_and_convert_hf_checkpoint,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.backend.partitioner import Partitioner
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.extension.export_util.cuda_partitioner import get_cuda_partitioner
from executorch.extension.export_util.mlx_partitioner import get_mlx_lowering_factories
from executorch.extension.export_util.partitioner import (  # noqa: F401
    get_coreml_partitioner,
    get_openvino_partitioner,
    get_qnn_partitioner,
    get_samsung_partitioner,
    get_tosa_partitioner,
    get_vgf_partitioner,
    get_vulkan_partitioner,
    get_xnnpack_partitioner as get_xnnpack_partitioner,
    get_xnnpack_partitioners,
)
from executorch.extension.llm.export.builder import DType, LLMEdgeManager
from executorch.extension.llm.export.config.llm_config import LlmConfig
from executorch.extension.llm.export.config.model_identity import (
    LEGACY_MODEL_CLASS_TO_FAMILY,
    MODEL_SPECS,
    ModelFamily,
)
from executorch.extension.llm.export.quantizer_lib import (
    get_coreml_quantizer,
    get_ethosu_quantizer,
    get_ov_quantizer,
    get_pt2e_quantization_params,
    get_pt2e_quantizers,
    get_qnn_quantizer,
    get_tosa_quantizer,
    get_vgf_quantizer,
    get_vulkan_quantizer,
)
from executorch.util.activation_memory_profiler import generate_memory_trace
from omegaconf import DictConfig, OmegaConf
from torch.export import ExportedProgram

from ..model_factory import EagerModelFactory
from .attention import AttentionGatedDeltaNet, KVCache
from .source_transformation.apply_spin_quant_r1_r2 import (
    fuse_layer_norms,
    get_model_with_r1_r2,
)
from .source_transformation.attention import replace_attention_to_attention_sha
from .source_transformation.custom_kv_cache import (
    enable_static_kv_cache_calibration,
    finalize_static_kv_cache_calibration,
    replace_kv_cache_with_custom_kv_cache,
    replace_kv_cache_with_quantized_kv_cache,
    replace_kv_cache_with_ring_kv_cache,
    replace_kv_cache_with_static_quantized_kv_cache,
    StaticQuantizedKVCache,
)
from .source_transformation.quantize import (
    get_quant_embedding_transform,
    get_quant_weight_transform,
)
from .source_transformation.rope import materialze_broadcast_of_rope_freq_cis
from .source_transformation.sdpa import (
    replace_causal_mask,
    replace_kv_cache_with_coreml_kv_cache,
    replace_kv_cache_with_simple_kv_cache,
    replace_sdpa_with_coreml_sdpa,
    replace_sdpa_with_custom_op,
    replace_sdpa_with_flex_sdpa,
    replace_sdpa_with_quantized_sdpa,
    replace_sdpa_with_simple_sdpa,
)

IS_FBCODE = True  #  os.environ.get("FBCODE_PLATFORM", False)
FORMAT = "[%(levelname)s %(asctime)s %(filename)s:%(lineno)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=FORMAT)

pkg_name = __name__
verbosity_setting = None


EXECUTORCH_DEFINED_MODEL_FAMILIES = [
    ModelFamily.llama2,
    ModelFamily.llama3,
    ModelFamily.llama3_1,
    ModelFamily.llama3_2,
    ModelFamily.qwen2_5,
    ModelFamily.qwen3,
    ModelFamily.qwen3_5,
    ModelFamily.phi_4_mini,
    ModelFamily.smollm2,
    ModelFamily.lfm2,
    ModelFamily.lfm2_5,
    ModelFamily.lfm3,
    ModelFamily.spark_x2_5,
]
TORCHTUNE_DEFINED_MODEL_FAMILIES = [ModelFamily.llama3_2_vision]

# Legacy parser choices are derived from the fixed model_class compatibility map.
EXECUTORCH_DEFINED_MODELS = [
    model_class
    for model_class, model_family in LEGACY_MODEL_CLASS_TO_FAMILY.items()
    if model_family in EXECUTORCH_DEFINED_MODEL_FAMILIES
]
TORCHTUNE_DEFINED_MODELS = [
    model_class
    for model_class, model_family in LEGACY_MODEL_CLASS_TO_FAMILY.items()
    if model_family in TORCHTUNE_DEFINED_MODEL_FAMILIES
]


def set_pkg_name(name: str) -> None:
    global pkg_name
    pkg_name = name


def get_resource_path(resource_name) -> str:
    return str(_resources.files(pkg_name).joinpath(resource_name))


def set_verbosity(val):
    global verbosity_setting
    verbosity_setting = val


def verbose_export():
    return verbosity_setting


def build_model(
    model: str,
    checkpoint: str,
    params: str,
    output_dir: Optional[str] = ".",
    extra_opts: Optional[str] = "",
) -> str:
    argString = f"--model {model} --checkpoint {checkpoint} --params {params} {extra_opts} --output-dir {output_dir}"
    parser = build_args_parser()
    args = parser.parse_args(shlex.split(argString))
    llm_config = LlmConfig.from_args(args)
    return export_llama(llm_config)


def parse_list_of_ints(s):
    import ast

    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list) and all(isinstance(i, int) for i in parsed):
            print(parsed)
            return parsed
        raise argparse.ArgumentTypeError(
            "Must be a list of integers, e.g., [0, 16, 0, 16]"
        )
    except Exception:
        raise argparse.ArgumentTypeError(
            "Must be a list of integers, e.g., [0, 16, 0, 16]"
        )


def _get_hf_weight_converter(model_family: ModelFamily) -> Callable[[str, str], None]:
    if model_family == ModelFamily.qwen2_5:
        from executorch.examples.models.qwen2_5 import convert_weights
    elif model_family == ModelFamily.qwen3:
        from executorch.examples.models.qwen3 import convert_weights
    elif model_family == ModelFamily.qwen3_5:
        from executorch.examples.models.qwen3_5 import convert_weights
    elif model_family == ModelFamily.phi_4_mini:
        from executorch.examples.models.phi_4_mini import convert_weights
    elif model_family == ModelFamily.smollm2:
        from executorch.examples.models.smollm2 import convert_weights
    elif model_family in (ModelFamily.lfm2, ModelFamily.lfm2_5):
        from executorch.examples.models.lfm2 import convert_weights
    elif model_family == ModelFamily.lfm3:
        from executorch.examples.models.lfm3 import convert_weights
    elif model_family == ModelFamily.spark_x2_5:
        from executorch.examples.models.spark_x2_5 import convert_weights
    else:
        raise ValueError(
            f"Converting weights to meta format for {model_family.value} is not yet supported"
        )
    return convert_weights


def build_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output-dir", default=".", help="output directory")
    # parser.add_argument(
    #     "-q", "--quantized_ckpt", default=None, help="quantized checkpoint file"
    # )
    parser.add_argument(
        "--model",
        default=None,
        choices=EXECUTORCH_DEFINED_MODELS + TORCHTUNE_DEFINED_MODELS,
        help="Legacy combined model selector. Prefer --model-family or --model-id.",
    )
    parser.add_argument(
        "--model-family",
        choices=[model_family.value for model_family in ModelFamily],
        help="Model architecture. Cannot be combined with --model-id or --model.",
    )
    parser.add_argument(
        "--model-id",
        choices=list(MODEL_SPECS),
        help=(
            "Registered concrete model id. Downloads from Hugging Face when a "
            "source is linked; otherwise requires --checkpoint."
        ),
    )
    parser.add_argument(
        "-E",
        "--embedding-quantize",
        default=None,
        type=str,
        help="type of embedding quantization, '<bitwidth>,<groupsize>', e.g., '8,1024'.",
    )
    parser.add_argument(
        "--use_shared_embedding",
        action="store_true",
        help="Whether the embedding/unembedding weights should be shared.  Only available with torchao kernels.",
    )
    parser.add_argument(
        "--pt2e_quantize",
        default=None,
        choices=[
            "xnnpack_dynamic",
            "xnnpack_dynamic_qc4",
            "openvino_4wo",
            "openvino_8wo",
            "qnn_8a8w",
            "qnn_16a16w",
            "qnn_16a4w",
            "coreml_c4w",
            "coreml_8a_c8w",
            "coreml_8a_c4w",
            "coreml_baseline_8a_c8w",
            "coreml_baseline_8a_c4w",
            "vulkan_8w",
            "tosa_8a8w",
            "vgf_8a8w",
            "vgf_16a8w",
        ],
        help=(
            "Use PT2E quantization. Comma separated options. e.g. "
            "xnnpack_dynamic (for per channel 8 bit weight), "
            "xnnpack_dynamic_qc4 (for per channel 4 bit weight), embedding. "
            "Ethos-U export is configured through Hydra, not this legacy CLI."
        ),
    )

    parser.add_argument(
        "-qmode",
        "--quantization_mode",
        type=_qmode_type,
        default=None,
        help="type of quantization",
    )

    parser.add_argument(
        "-c",
        "--checkpoint",
        required=False,
        help="Path to the checkpoint .pth file. When not provided, the model will be initialized with random weights.",
    )

    parser.add_argument(
        "--adapter_checkpoint",
        required=False,
        help="Path to the adapter.pt file from torchtune. Used if the model has trained LoRA adapters. Must provide adapter_config.json",
    )

    parser.add_argument(
        "--adapter_config",
        required=False,
        help="Path to the adapter_config.json file. Used if the model has trained LoRA adapters. Must provide adapter_checkpoint.",
    )

    parser.add_argument(
        "--openvino_awq",
        action="store_true",
        help="Whether to use AWQ from NNCF. Applicable only for the OpenVINO backend.",
    )

    parser.add_argument(
        "--openvino_scale_estimation",
        action="store_true",
        help="Whether to use Scale Estimation algorithm from NNCF. Applicable only for the OpenVINO backend",
    )

    parser.add_argument(
        "--use_qnn_sha",
        action="store_true",
        help="Change multi head attention to multiple single head attention for qnn backend (Qualcomm)",
    )

    parser.add_argument(
        "--calibration_tasks",
        nargs="+",
        type=str,
        default=None,
        help="Tasks for GPTQ calibration from lm_eval",
    )
    parser.add_argument(
        "--calibration_limit",
        type=int,
        default=None,
        help="number of samples used for calibration from lm_eval",
    )
    parser.add_argument(
        "--calibration_seq_length",
        type=int,
        default=None,
        help="Sequence length for GPTQ calibration from lm_eval",
    )
    parser.add_argument(
        "--calibration_data",
        type=str,
        default="Once upon a time",
        help="Calibration prompts from users",
    )
    parser.add_argument(
        "-t",
        "--tokenizer_path",
        default=None,
        help="tokenizer path (Note: .model not .bin)",
    )
    parser.add_argument(
        "-kv",
        "--use_kv_cache",
        default=False,
        action="store_true",
        help="Whether or not to export a model using kv cache",
    )
    parser.add_argument(
        "--quantize_kv_cache",
        default=False,
        action="store_true",
        help="Whether or not to export a model using int8 per token quantized kv cache",
    )
    parser.add_argument(
        "--static_quantize_kv_cache",
        default=False,
        action="store_true",
        help="Whether or not to export a model using static-qparams int8 KV cache storage",
    )
    parser.add_argument(
        "--static_quantize_kv_cache_per_channel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use channel-wise cache scales; disable for per-tensor storage",
    )
    parser.add_argument(
        "--quantize_scope",
        choices=("full", "linear"),
        default=None,
        help="PT2E quantization scope for TOSA/VGF export",
    )
    parser.add_argument(
        "--static_quantize_kv_cache_scale",
        type=float,
        default=1.0 / 127.0,
        help="Fixed symmetric per-head-dim scale for static quantized KV cache",
    )
    parser.add_argument(
        "--num_sharding",
        type=int,
        default=0,
        help="Specify the number of splits by inserting the fallback custom op. The graph will be split evenly by layers.",
    )
    parser.add_argument(
        "--use_sdpa_with_kv_cache",
        default=False,
        action="store_true",
        help="Whether to use sdpa_with_kv_cache update op when using kv cache",
    )
    parser.add_argument(
        "--disable_dynamic_shape",
        dest="enable_dynamic_shape",
        default=True,  # Enable this by default
        action="store_false",
        help="Enable dynamic shape along seq dim. Used for faster prefill",
    )
    parser.add_argument(
        "-p",
        "--params",
        required=False,
        help="Config file for model parameters. When not provided, the model will fallback on default values defined in examples/models/llama/model_args.py.",
    )
    parser.add_argument(
        "--optimized_rotation_path",
        default=None,
        required=False,
        help="[QNN backend] Optimized rotation checkpoint path. Just apply R1/R2 here."
        "You can download the optimized rotation matrices from https://github.com/facebookresearch/SpinQuant/tree/main",
    )
    parser.add_argument(
        "-m",
        "--metadata",
        default=None,
        help='metadata string in json format. Example {"key": 1, "key2": "value2"}',
    )
    parser.add_argument(
        "-s",
        "--so_library",
        default=None,
        required=False,
        help="shared library for quantized operators",
    )
    parser.add_argument(
        "--profile_memory",
        required=False,
        action="store_true",
        help="Generate chrome trace of activation memory for intermediate tensors.",
    )
    parser.add_argument(
        "-prof",
        "--profile_path",
        default=None,
        help="Use cProfile to profile model export. Results saved to profile_path as a html file.",
    )
    parser.add_argument(
        "-G",
        "--group_size",
        type=int,
        default=None,
        help="group_size for weight quantization",
    )

    parser.add_argument(
        "-d",
        "--dtype-override",
        default="fp32",
        type=str,
        choices=["fp32", "fp16", "bf16"],
        help="Provide the dtype of the model. This must match up with the supported dtypes of the backends that you are using."
        "Please be aware that only some backends support fp16 and bf16.",
    )

    parser.add_argument(
        "-n",
        "--output_name",
        default=None,
        help="Override the output filename of the saved pte model file.",
    )

    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=128,
        help="maximum number of tokens in one call",
    )

    parser.add_argument(
        "--max_context_length",
        type=int,
        default=128,
        help="maximum length of context for model to remember",
    )

    parser.add_argument(
        "--local_global_attention",
        type=parse_list_of_ints,
        default=None,
        help="List of integers specifying local and global attention pattern, e.g., [0, 16, 0, 16] to specify that every other layer is sliding window of 16."
        " [0, 16, 32] pattern specifes 2nd and 3rd layer has sliding window of 16 and 32 respectively."
        " [16] pattern specifies all layers have sliding window of 16.",
    )

    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "-X",
        "--xnnpack",
        action="store_true",
        help="Delegate to DQLinear ops to the xnnpack backend",
    )
    parser.add_argument(
        "--xnnpack-extended-ops",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delegate more operators beyond DQLinear to the xnnpack backend. On by "
        "default; pass --no-xnnpack-extended-ops to delegate DQLinear only. Requires "
        "-X or --xnnpack to be set.",
    )
    parser.add_argument(
        "--xnnpack-enable-bf16",
        action="store_true",
        help="Delegate BF16 operators to XNNPACK. Requires runtime hardware support.",
    )
    parser.add_argument(
        "--use-torchao-kernels",
        action="store_true",
        help="Delegate tied-embedding and quantized linear ops to torchao kernels",
    )
    parser.add_argument(
        "--use-torchao-kernels-tied-embedding",
        action="store_true",
        help="Delegate tied-embedding ops to torchao kernels",
    )
    parser.add_argument(
        "--use-torchao-kernels-linear",
        action="store_true",
        help="Delegate linear ops to torchao kernels",
    )
    parser.add_argument("-V", "--vulkan", action="store_true")
    parser.add_argument("--vulkan-force-fp16", action="store_true")
    parser.add_argument("--vgf", "--arm-vgf", dest="vgf", action="store_true")
    parser.add_argument(
        "--vgf-compile-spec",
        default="TOSA-1.0+INT",
        help="VGF compile spec, e.g. TOSA-1.0+INT or TOSA-1.0+INT+int16.",
    )
    parser.add_argument(
        "--vgf-quantize-scope",
        default="full",
        choices=["full", "linear"],
        help="VGF quantization scope. Use 'linear' to quantize only Linear modules.",
    )
    parser.add_argument("--coreml", action="store_true")
    parser.add_argument(
        "--coreml-enable-state",
        action="store_true",
        help="This option is only for coreml, and is only supported for MacOS15+/iOS18+",
    )
    parser.add_argument(
        "--coreml-preserve-sdpa",
        action="store_true",
        help="This option is only for coreml: Preserve sdpa in torch edge program to use coreml iOS18.sdpa op",
    )
    parser.add_argument(
        "--coreml-quantize",
        default=None,
        choices=["b4w", "c4w"],
        help="This option is only for coreml: Use coreml quantization, e.g. b4w (for blockwise 4 bit weight), c4w (for channelwise 4 bit weight)",
    )
    parser.add_argument(
        "--coreml-ios",
        type=int,
        default=15,
        choices=(15, 16, 17, 18),
        help="This option is only for coreml: The minimum iOS version to deploy",
    )
    parser.add_argument(
        "--coreml-compute-units",
        type=str,
        default="cpu_only",
        choices=("cpu_only", "cpu_and_gpu", "cpu_and_ne", "all"),
        help="This option is only for coreml: the compute units to use when running the model",
    )
    parser.add_argument(
        "--qnn",
        action="store_true",
        help="Delegate llama2 to qnn backend (Qualcomm), please use it --kv_cahce=True",
    )
    parser.add_argument("--openvino", action="store_true")
    parser.add_argument(
        "--openvino_device",
        type=str,
        default="CPU",
        choices=["CPU", "GPU", "NPU"],
        help="Specify the device for Openvino (CPU, GPU or NPU).",
    )

    parser.add_argument(
        "--mlx",
        action="store_true",
        help="Delegate to MLX backend (Apple Silicon). Use with --use_kv_cache=True.",
    )

    parser.add_argument(
        "--expand_rope_table",
        default=False,
        action="store_true",
        help="[Temp workaround] Expand sin/cos table in head dim to take vectorized path in optimized kernels.",
    )

    parser.add_argument(
        "--generate_etrecord",
        action="store_true",
        required=False,
        default=False,
        help="Generate the ETRecord debug artifact.",
    )

    parser.add_argument(
        "--generate_full_logits",
        action="store_true",
        required=False,
        default=False,
        help="Generate logits for all inputs.",
    )

    parser.add_argument(
        "--soc_model",
        help="[QNN backend] SoC model of current device. e.g. 'SM8650' for Snapdragon 8 Gen 3.",
        type=str,
        required=False,
        default="SM8650",
    )

    parser.add_argument(
        "-sq",
        "--use_spin_quant",
        type=str,
        default=None,
        choices=["cuda", "native"],
        help="Use SpinQuant for better quantization performance. Only support cuda and native.",
    )

    parser.add_argument(
        "--use_moe_quantized_op",
        action="store_true",
        default=False,
        help=(
            "Replace eager MoE feed-forward modules with the "
            "`llama::quantized_moe_ffn` portable-runtime custom op (INT4 "
            "weights, INT8 dyn-quant activations via torchao). On aarch64 "
            "an optimized runtime build uses the torchao kernel; otherwise "
            "a portable reference fallback runs."
        ),
    )

    parser.add_argument(
        "-qat",
        "--use_qat",
        default=False,
        action="store_true",
        help="Whether the checkpoint is pre-quantized with QAT or not.",
    )

    parser.add_argument(
        "-lora",
        "--use_lora",
        type=int,
        default=0,
        help="Whether the checkpoint contains LoRA adaptors or not. 0: no LoRA adaptors; "
        "otherwise, it means the rank of LoRA adaptors. Currently it only works if QAT is enabled.",
    )

    parser.add_argument(
        "--preq_mode",
        type=str,
        default=None,
        choices=["8da4w", "8da4w_output_8da8w"],
        help="Quantization mode used for pre-quantized checkpoint. Only support 8da4w and 8da4w_output_8da8w right now.",
    )

    parser.add_argument(
        "--preq_group_size",
        type=int,
        default=32,
        help="group_size for pre-quantized checkpoint weight quantization",
    )

    parser.add_argument(
        "--preq_embedding_quantize",
        default="8,0",
        type=str,
        help="type of embedding quantization for pre-quantized checkpoint, '<bitwidth>,<groupsize>', e.g., '8,1024'.",
    )

    parser.add_argument(
        "--use_attention_sink",
        default=None,
        type=str,
        help="Use attention sink to have fluent multi-round conversation. '<sink_size>,<window_size>', e.g., '4,2044'.",
    )

    parser.add_argument(
        "--output_prune_map",
        default=None,
        help="path to the output pruning token mapping file (token_map.json)",
    )

    parser.add_argument(
        "--input_prune_map",
        default=None,
        help="path to the input pruning token mapping file (token_map.json)",
    )

    parser.add_argument(
        "--export_only",
        default=False,
        action="store_true",
        help="If true, stops right after torch.export() and saves the exported model.",
    )

    parser.add_argument(
        "--samsung",
        action="store_true",
        help="Delegate llama3_2 to enn backend (Samsung Exynos), please use it --kv_cache=True",
    )

    parser.add_argument(
        "--samsung_chipset",
        default="E9965",
        help="Samsung chipset, i.e. E9955, E9965, etc",
        type=str,
    )
    return parser


def canonical_path(path: Union[str, Path], *, dir: bool = False) -> str:
    path = str(path)

    if verbose_export():
        print(f"creating canonical path for {path}")

    if not path.startswith("par:"):
        return path

    if not IS_FBCODE:
        print("not FBCODE")
        return path[4:]
    else:
        return_val = str(_resources.files(pkg_name).joinpath(path[4:]))
        if verbose_export():
            print(f"canonical name is: {return_val}")
        return return_val


def export_llama(  # noqa: C901
    export_options: Union[argparse.Namespace, LlmConfig, DictConfig],
) -> str:
    if isinstance(export_options, argparse.Namespace):
        # Legacy CLI.
        llm_config = LlmConfig.from_args(export_options)
    elif isinstance(export_options, LlmConfig):
        llm_config = export_options
    elif isinstance(export_options, DictConfig):
        llm_config = OmegaConf.to_object(
            OmegaConf.merge(OmegaConf.structured(LlmConfig), export_options)
        )
        if not isinstance(llm_config, LlmConfig):
            raise TypeError("Expected DictConfig input to materialize as LlmConfig")
    else:
        raise ValueError(
            "Input to export_llama must be argparse.Namespace, LlmConfig, or DictConfig"
        )

    # Download and convert weights when the selected model id has no local override.
    model_identity = llm_config.model_identity
    model_family = model_identity.family
    model_id = model_identity.model_id
    if not llm_config.base.checkpoint and model_id is not None:
        repo_id = MODEL_SPECS[model_id].hf_repo_id
        if repo_id is None:
            raise ValueError(
                f"base.model_id {model_id!r} has no linked Hugging Face repository. "
                "Provide base.checkpoint."
            )

        if not llm_config.base.params:
            raise ValueError(
                f"base.model_id {model_id!r} requires base.params to construct the model."
            )

        convert_weights = _get_hf_weight_converter(model_family)
        checkpoint = download_and_convert_hf_checkpoint(repo_id, convert_weights)
        llm_config.base.checkpoint = checkpoint
    elif model_id is not None and not llm_config.base.params:
        raise ValueError(
            f"base.model_id {model_id!r} requires base.params to construct the model."
        )
    elif not llm_config.base.checkpoint:
        warnings.warn(
            "No base.model_id or base.checkpoint was supplied; "
            "exporting randomly initialized weights",
            UserWarning,
            stacklevel=2,
        )

    if llm_config.debug.profile_path is not None:
        try:
            from executorch.util.python_profiler import CProfilerFlameGraph

            with CProfilerFlameGraph(llm_config.debug.profile_path):
                builder = _export_llama(llm_config)
                assert (
                    filename := builder.get_saved_pte_filename()
                ) is not None, "Fail to get file name from builder"
                return filename
        except ImportError:
            print(
                "Please run `pip install snakeviz` to install required dependencies for cProfiler flamegraph."
            )
            return ""
    else:
        builder = _export_llama(llm_config)
        assert (
            filename := builder.get_saved_pte_filename()
        ) is not None, "Fail to get file name from builder"
        return filename


def _static_kvq_out_variants_registered() -> bool:
    try:
        _ = torch.ops.quantized_decomposed.quantize_per_tensor.out
        _ = torch.ops.quantized_decomposed.dequantize_per_tensor.out
        return True
    except AttributeError:
        return False


def _ensure_static_kvq_out_variants(llm_config: LlmConfig) -> None:
    if _static_kvq_out_variants_registered():
        return

    if llm_config.export.so_library:
        libraries = [llm_config.export.so_library]
    else:
        import glob

        import executorch
        from executorch.extension.pybindings import portable_lib  # noqa # usort: skip

        libraries = sorted(
            {
                os.path.realpath(library)
                for package_path in executorch.__path__
                for library in glob.glob(
                    f"{package_path}/**/*quantized_ops_aot_lib.*", recursive=True
                )
            }
        )
        if len(libraries) != 1:
            discovered = ", ".join(libraries) if libraries else "none"
            raise RuntimeError(
                "Static quantized KV cache export could not select a packaged "
                "quantized ops out-variant library. "
                f"Discovered: {discovered}. Set export.so_library explicitly."
            )

    library = libraries[0]
    logging.info("Loading quantized ops library for static KV cache: %s", library)
    torch.ops.load_library(library)
    if not _static_kvq_out_variants_registered():
        raise RuntimeError(
            f"{library} does not register the required quantized_decomposed "
            "per-tensor out variants."
        )


def _calibrate_static_kv_cache(
    edge_manager: LLMEdgeManager, llm_config: LlmConfig
) -> None:
    tasks = llm_config.quantization.calibration_tasks
    if not tasks:
        configured_scale = (
            llm_config.model.int16_kv_cache_scale
            if llm_config.model.int16_kv_cache
            else llm_config.model.static_quantize_kv_cache_scale
        )
        logging.warning(
            "No calibration task provided for quantized KV cache; using the configured "
            "fixed scale %s",
            configured_scale,
        )
        return
    if llm_config.quantization.calibration_seq_length is None:
        raise ValueError(
            "Static KV cache calibration requires quantization.calibration_seq_length"
        )
    if llm_config.base.tokenizer_path is None:
        raise ValueError("Static KV cache calibration requires base.tokenizer_path")

    from executorch.examples.models.llama.eval_llama_lib import GraphModuleEvalWrapper
    from lm_eval.evaluator import simple_evaluate
    from pytorch_tokenizers import get_tokenizer

    caches = enable_static_kv_cache_calibration(edge_manager.model)
    tokenizer = get_tokenizer(llm_config.base.tokenizer_path)
    eval_wrapper = GraphModuleEvalWrapper(
        model=edge_manager.model,
        tokenizer=tokenizer,
        max_seq_length=llm_config.quantization.calibration_seq_length,
        use_kv_cache=True,
        generate_full_logits=edge_manager.generate_full_logits,
        enable_dynamic_shape=False,
        device="cpu",
    )
    logging.info(
        "Calibrating static KV cache with tasks=%s, limit=%s, seq_length=%s",
        tasks,
        llm_config.quantization.calibration_limit,
        llm_config.quantization.calibration_seq_length,
    )
    with torch.no_grad():
        simple_evaluate(
            model=eval_wrapper,
            tasks=tasks,
            limit=llm_config.quantization.calibration_limit,
        )
    finalize_static_kv_cache_calibration(edge_manager.model)

    k_scales = torch.cat([cache.k_cache_scales.flatten() for cache in caches])
    v_scales = torch.cat([cache.v_cache_scales.flatten() for cache in caches])
    logging.info(
        "Calibrated %d static KV caches: K scale range [%g, %g], "
        "V scale range [%g, %g]",
        len(caches),
        k_scales.min().item(),
        k_scales.max().item(),
        v_scales.min().item(),
        v_scales.max().item(),
    )


def _check_ring_kv_cache_tokens_per_call(
    model: torch.nn.Module, max_seq_length: int, max_context_length: int
) -> None:
    """Refuse a max_seq_length that would make a ring KV cache overwrite context.

    A ring cache of window w holds 2 * w entries (plus the sink, with attention
    sink), so one call can take at most w + 1 tokens without overwriting tokens
    still in the window. Longer calls are still safe when max_context_length is
    at most 2 * w and the model also has a full-attention cache: the C++
    runner's generate() then keeps every position below max_context_length, so
    each position has its own slot. A ring-only model gets no exemption,
    because the runner does not check its positions.
    """
    windows = [
        cast(int, module.window_size)
        for module in model.modules()
        if getattr(module, "is_ring_buffer", False)
    ]
    if not windows:
        return
    window = min(windows)
    if max_seq_length <= window + 1:
        return
    ring_only = _is_ring_only(model)
    if not ring_only and max_context_length <= 2 * window:
        return
    exemption = (
        ""
        if ring_only
        else f", or both it and export.max_context_length ({max_context_length}) "
        f"must be at most {2 * window}"
    )
    raise ValueError(
        f"export.max_seq_length ({max_seq_length}) must be at most the smallest "
        f"sliding window + 1 ({window + 1}){exemption}. The runner sends up to "
        "max_seq_length tokens per call, and a longer call would overwrite "
        "context the window still attends to."
    )


def _check_export_tokens_per_call(
    manager: LLMEdgeManager, llm_config: LlmConfig
) -> None:
    # Exports only. The lm-eval wrapper calls the model once from position 0,
    # which is safe for up to 2 * window tokens. The eager runner prefills each
    # prompt and chat turn in one call, and this check does not cover it.
    if llm_config.model.use_kv_cache and llm_config.model.enable_dynamic_shape:
        _check_ring_kv_cache_tokens_per_call(
            manager.model,
            llm_config.export.max_seq_length,
            llm_config.export.max_context_length,
        )


def _prepare_for_llama_export(llm_config: LlmConfig) -> LLMEdgeManager:
    """
    Helper function for export_llama. Loads the model from checkpoint and params,
    and sets up a LLMEdgeManager with initial transforms and dtype conversion.

    Returns a LLMEdgeManager prior to calling export_to_edge with quantizers
    """
    # load model from checkpoint and params.json
    checkpoint_path = (
        canonical_path(llm_config.base.checkpoint)
        if llm_config.base.checkpoint
        else None
    )
    params_path = (
        canonical_path(llm_config.base.params) if llm_config.base.params else None
    )
    output_dir_path = canonical_path(llm_config.export.output_dir, dir=True)

    llm_config.base.checkpoint = checkpoint_path
    llm_config.base.params = params_path
    llm_config.export.output_dir = output_dir_path

    # Convert dtype override string to actual type.
    dtype_override = DType[llm_config.model.dtype_override.value]

    edge_manager = _load_llama_model(llm_config)

    # At this point, the model is loaded in the default fp32.

    # Checkpoint dtype should be lower or equal precision to the dtype override.
    checkpoint_dtype = edge_manager.model.checkpoint_dtype
    if not (
        checkpoint_dtype == dtype_override.to_torch_dtype()
        or (
            checkpoint_dtype == torch.float16
            and dtype_override.to_torch_dtype() == torch.float32
        )
        or (
            checkpoint_dtype == torch.bfloat16
            and dtype_override.to_torch_dtype() == torch.float32
        )
    ):
        logging.warning(
            f"Checkpoint dtype {checkpoint_dtype} precision is higher than dtype override {dtype_override.to_torch_dtype()}."
        )

    # Quantize weights in checkpoint dtype for accuracy, then cast to
    # dtype_override afterward. IntxUnpackedToInt8Tensor.to() properly
    # propagates the dtype change to scale/zero_point/output dtype.
    logging.info(f"Checkpoint dtype: {edge_manager.model.checkpoint_dtype}")
    if llm_config.backend.vgf.enabled and llm_config.model.static_quantize_kv_cache:
        pt2e_quantize = (
            llm_config.quantization.pt2e_quantize.value
            if llm_config.quantization.pt2e_quantize
            else None
        )
        if (
            pt2e_quantize != "vgf_16a8w"
            or llm_config.backend.vgf.quantize_scope.value != "linear"
        ):
            raise ValueError(
                "VGF static quantized KV cache is only supported with the "
                "linear16a8w demo path. Set "
                "quantization.pt2e_quantize=vgf_16a8w and "
                "backend.vgf.quantize_scope=linear."
            )

    edge_manager = edge_manager.set_output_dir(output_dir_path).source_transform(
        _get_source_transforms(
            dtype_override=dtype_override,
            checkpoint=llm_config.base.checkpoint,
            checkpoint_dtype=DType.from_torch_dtype(checkpoint_dtype),  # type: ignore
            promote_quantization_to_fp32=llm_config.quantization.promote_to_fp32,
            embedding_use_hqq=llm_config.quantization.embedding_use_hqq,
            tokenizer_path=llm_config.base.tokenizer_path,
            use_spin_quant=(
                llm_config.quantization.use_spin_quant.value
                if llm_config.quantization.use_spin_quant
                else None
            ),
            embedding_quantize=llm_config.quantization.embedding_quantize,
            use_shared_embedding=llm_config.model.use_shared_embedding,
            quantization_mode=llm_config.quantization.qmode,
            group_size=llm_config.quantization.group_size,
            calibration_tasks=llm_config.quantization.calibration_tasks,
            calibration_limit=llm_config.quantization.calibration_limit,
            calibration_seq_length=llm_config.quantization.calibration_seq_length,
            expand_rope_table=llm_config.model.expand_rope_table,
            use_custom_sdpa_with_attention_mask=getattr(
                llm_config.model, "use_custom_sdpa_with_attention_mask", False
            )
            or bool(llm_config.model.use_attention_sink),
            use_sdpa_with_kv_cache=llm_config.model.use_sdpa_with_kv_cache,
            quantize_kv_cache=llm_config.model.quantize_kv_cache,
            static_quantize_kv_cache=llm_config.model.static_quantize_kv_cache,
            static_quantize_kv_cache_per_channel=llm_config.model.static_quantize_kv_cache_per_channel,
            static_quantize_kv_cache_scale=llm_config.model.static_quantize_kv_cache_scale,
            int16_kv_cache=llm_config.model.int16_kv_cache,
            int16_kv_cache_scale=llm_config.model.int16_kv_cache_scale,
            use_kv_cache=llm_config.model.use_kv_cache,
            qnn=llm_config.backend.qnn.enabled,
            vgf=llm_config.backend.vgf.enabled,
            tosa=llm_config.backend.tosa.enabled,
            ethosu=llm_config.backend.ethosu.enabled,
            use_qnn_sha=llm_config.backend.qnn.use_sha,
            optimized_rotation_path=llm_config.backend.qnn.optimized_rotation_path,
            coreml=llm_config.backend.coreml.enabled,
            coreml_ios=llm_config.backend.coreml.ios,
            vulkan=llm_config.backend.vulkan.enabled,
            use_ring_kv_cache=llm_config.model.use_ring_kv_cache,
            mlx=llm_config.backend.mlx.enabled,
            samsung=llm_config.backend.samsung.enabled,
            use_qat=llm_config.quantization.use_qat,
            use_lora=llm_config.base.use_lora,
            preq_mode=(
                llm_config.base.preq_mode.value if llm_config.base.preq_mode else None
            ),
            preq_group_size=llm_config.base.preq_group_size,
            preq_embedding_quantize=llm_config.base.preq_embedding_quantize,
            local_global_attention=llm_config.model.local_global_attention,
            use_torchao_kernels_linear=llm_config.backend.torchao.use_torchao_kernels_linear,
            use_torchao_kernels_tied_embedding=llm_config.backend.torchao.use_torchao_kernels_tied_embedding,
            quantize_with_hqq=llm_config.quantization.use_hqq,
            use_moe_quantized_op=llm_config.model.use_moe_quantized_op,
        )
    )

    edge_manager.metadata["get_is_ring_only"] = (
        llm_config.model.use_kv_cache and _is_ring_only(edge_manager.model)
    )
    return edge_manager


def get_quantizer_and_quant_params(llm_config):
    pt2e_quant_params = get_pt2e_quantization_params(
        (
            llm_config.quantization.pt2e_quantize.value
            if llm_config.quantization.pt2e_quantize
            else None
        ),
        llm_config.quantization.qmode,
    )
    quantizers = get_pt2e_quantizers(pt2e_quant_params, llm_config.export.so_library)
    quant_dtype = None
    if llm_config.backend.qnn.enabled and llm_config.quantization.pt2e_quantize:
        assert len(quantizers) == 0, "Should not enable both xnnpack and qnn"
        qnn_quantizer, quant_dtype = get_qnn_quantizer(
            llm_config.quantization.pt2e_quantize.value, llm_config.quantization.qmode
        )
        quantizers.append(qnn_quantizer)
    if llm_config.backend.openvino.enabled and llm_config.quantization.pt2e_quantize:
        assert not quantizers, "Should not enable openvino and other quantizers"
        group_size = llm_config.quantization.group_size
        group_size = group_size if group_size else 128
        ov_quantizer = get_ov_quantizer(
            llm_config.quantization.pt2e_quantize.value, group_size
        )
        quantizers.append(ov_quantizer)
    if llm_config.backend.coreml.enabled and llm_config.quantization.pt2e_quantize:
        assert len(quantizers) == 0, "Should not enable both xnnpack / qnn and coreml"
        coreml_quantizer = get_coreml_quantizer(
            llm_config.quantization.pt2e_quantize.value
        )
        quantizers.append(coreml_quantizer)
    arm_quantize_scope = llm_config.quantization.quantize_scope.value
    if (
        arm_quantize_scope == "full"
        and llm_config.backend.vgf.enabled
        and llm_config.backend.vgf.quantize_scope.value != "full"
    ):
        arm_quantize_scope = llm_config.backend.vgf.quantize_scope.value

    if llm_config.backend.tosa.enabled and llm_config.quantization.pt2e_quantize:
        tosa_quantizer = get_tosa_quantizer(
            llm_config.backend.tosa.version,
            llm_config.quantization.pt2e_quantize.value,
            arm_quantize_scope,
        )
        quantizers.append(tosa_quantizer)
    if llm_config.backend.ethosu.enabled and llm_config.quantization.pt2e_quantize:
        ethosu_quantizer = get_ethosu_quantizer(
            llm_config.backend.ethosu.target,
            llm_config.backend.ethosu.system_config,
            llm_config.backend.ethosu.memory_mode,
            llm_config.backend.ethosu.extra_flags,
            llm_config.quantization.pt2e_quantize.value,
            arm_quantize_scope,
            attention_activation_bits=llm_config.quantization.attention_activation_bits,
        )
        quantizers.append(ethosu_quantizer)
    if llm_config.backend.vgf.enabled and llm_config.quantization.pt2e_quantize:
        vgf_quantizer = get_vgf_quantizer(
            llm_config.backend.vgf.compile_spec,
            llm_config.backend.vgf.compiler_flags,
            llm_config.quantization.pt2e_quantize.value,
            llm_config.backend.vgf.quantize_scope.value,
        )
        quantizers.append(vgf_quantizer)
    if llm_config.backend.vulkan.enabled and llm_config.quantization.pt2e_quantize:
        assert (
            len(quantizers) == 0
        ), "Should not enable both vulkan and other quantizers"
        vulkan_quantizer = get_vulkan_quantizer(
            llm_config.quantization.pt2e_quantize.value
        )
        quantizers.append(vulkan_quantizer)
    logging.info(f"Applying quantizers: {quantizers}")
    return pt2e_quant_params, quantizers, quant_dtype


def _qmode_type(value):
    choices = ["int8", "8da4w", "8da4w-gptq", "4w"]
    patterns = [r"torchao:8da(\d+)w", r"torchao:fpa(\d+)w"]

    if value in choices:
        return value

    for pattern in patterns:
        matches = re.findall(pattern, value)
        if len(matches) == 1:
            return value

    raise argparse.ArgumentTypeError(
        f"Got qmode {value}, but expected one of {choices}, or one of the regex patterns {patterns}."
    )


def _validate_quantized_kv_cache_args(llm_config):  # noqa: C901
    if (
        llm_config.model.quantize_kv_cache or llm_config.model.static_quantize_kv_cache
    ) and llm_config.model_identity.family == ModelFamily.gemma4:
        raise ValueError("KV-cache quantization is not supported for Gemma 4 export.")

    if llm_config.model.use_attention_sink and not llm_config.model.use_ring_kv_cache:
        raise ValueError("model.use_attention_sink requires model.use_ring_kv_cache")

    if not llm_config.model.use_ring_kv_cache and not (
        llm_config.backend.vulkan.enabled
        and llm_config.model.use_kv_cache
        and llm_config.model.use_sdpa_with_kv_cache
    ):
        raise ValueError(
            "model.use_ring_kv_cache=False requires Vulkan with "
            "model.use_kv_cache=True and model.use_sdpa_with_kv_cache=True"
        )

    # CLI conversion updates ModelConfig after construction.
    sink = llm_config.model.use_attention_sink
    if llm_config.model.quantize_kv_cache and sink and int(sink.split(",")[0]) > 0:
        raise ValueError("quantize_kv_cache needs an attention sink size of 0")
    llm_config.model.validate_kv_cache()
    quantizer = llm_config.quantization.pt2e_quantize
    recipe = (
        quantizer.value if quantizer is not None else None,
        llm_config.quantization.quantize_scope.value,
    )
    attention_bits = llm_config.quantization.attention_activation_bits
    if attention_bits is not None:
        if (
            type(attention_bits) is not int
            or attention_bits not in (8, 16)
            or not llm_config.backend.ethosu.enabled
            or recipe != ("ethosu_16a8w", "linear_attention")
        ):
            raise ValueError(
                "attention_activation_bits requires native Ethos-U "
                "ethosu_16a8w with linear_attention scope"
            )
        if attention_bits == 8 and llm_config.model.int16_kv_cache:
            raise ValueError(
                "Native A8 attention currently requires INT8 or FP32 KV storage"
            )
    if not llm_config.backend.ethosu.enabled:
        if (
            recipe[0] in ("ethosu_8a8w", "ethosu_16a8w")
            or recipe[1] == "linear_attention"
        ):
            raise ValueError(
                "Native Ethos-U quantization requires backend.ethosu.enabled=True"
            )
        if llm_config.backend.ethosu.delegate_mutable_buffers:
            raise ValueError(
                "delegate_mutable_buffers requires backend.ethosu.enabled=True"
            )
    if llm_config.backend.ethosu.delegate_mutable_buffers and not (
        llm_config.model.use_kv_cache
        and (
            llm_config.model.static_quantize_kv_cache or llm_config.model.int16_kv_cache
        )
    ):
        raise ValueError(
            "Ethos-U delegate-owned state requires a static INT8 or INT16 KV cache"
        )
    if (
        llm_config.model.static_quantize_kv_cache
        and llm_config.backend.ethosu.enabled
        and llm_config.backend.ethosu.delegate_mutable_buffers
        and llm_config.quantization.quantize_scope == "linear_attention"
        and llm_config.model.static_quantize_kv_cache_per_channel
    ):
        raise ValueError(
            "Native Ethos-U delegate-owned attention requires "
            "model.static_quantize_kv_cache_per_channel=False; "
            "per-channel cache arithmetic does not preserve delegated state "
            "ownership with linear_attention scope"
        )
    if not llm_config.model.int16_kv_cache:
        return
    if not llm_config.backend.ethosu.enabled:
        raise ValueError("int16_kv_cache requires the Ethos-U backend")
    if not llm_config.backend.ethosu.delegate_mutable_buffers:
        raise ValueError("int16_kv_cache requires delegate_mutable_buffers=True")
    if recipe != ("ethosu_16a8w", "linear_attention"):
        raise ValueError(
            "INT16 KV/attention requires ethosu_16a8w with linear_attention scope"
        )


def _validate_cuda_args(llm_config: LlmConfig) -> None:
    other_backends = (
        llm_config.backend.xnnpack,
        llm_config.backend.coreml,
        llm_config.backend.vulkan,
        llm_config.backend.qnn,
        llm_config.backend.openvino,
        llm_config.backend.tosa,
        llm_config.backend.ethosu,
        llm_config.backend.vgf,
        llm_config.backend.mlx,
        llm_config.backend.samsung,
    )
    if any(backend.enabled for backend in other_backends):
        raise ValueError("CUDA export cannot be combined with another backend")
    if llm_config.quantization.pt2e_quantize is not None:
        raise ValueError("CUDA export does not support PT2E quantization")
    if (
        llm_config.export.foundation_weights_file is not None
        or llm_config.export.lora_weights_file is not None
    ):
        raise ValueError(
            "CUDA export uses aoti_cuda_blob.ptd; separate foundation/LoRA files are unsupported"
        )
    if llm_config.multimethod.enabled:
        raise ValueError("CUDA export currently supports a single method")
    if llm_config.model.use_sdpa_with_kv_cache:
        raise ValueError("CUDA export requires the ATen SDPA implementation")
    if llm_config.model.quantize_kv_cache or llm_config.model.static_quantize_kv_cache:
        raise ValueError("CUDA export does not support quantized KV caches")
    if (
        llm_config.backend.torchao.use_torchao_kernels_linear
        or llm_config.backend.torchao.use_torchao_kernels_tied_embedding
    ):
        raise ValueError("CUDA export does not support backend.torchao CPU kernels")
    if (
        llm_config.quantization.qmode is not None
        or llm_config.quantization.embedding_quantize is not None
    ):
        raise ValueError(
            "CUDA export supports unquantized models; qmode and embedding_quantize are unsupported"
        )


def _validate_args(llm_config):
    if llm_config.backend.cuda.enabled:
        _validate_cuda_args(llm_config)

    _validate_quantized_kv_cache_args(llm_config)

    if (
        llm_config.quantization.pt2e_quantize is not None
        and llm_config.model_identity.family == ModelFamily.gemma4
    ):
        raise ValueError("PT2E quantization is not supported for Gemma 4 export.")

    if llm_config.export.max_context_length < llm_config.export.max_seq_length:
        raise ValueError(
            f"max_context_length {llm_config.export.max_context_length} must be >= max_seq_len {llm_config.export.max_seq_length}. max_context_length impacts kv cache size that is used to remember history, while max_seq_length bounds the tokens in one call. Please use --max_context_length to specify context length."
        )
    if llm_config.model.enable_dynamic_shape and (
        llm_config.backend.coreml.enabled or llm_config.backend.qnn.enabled
    ):
        raise ValueError(
            "Dynamic shape is not supported with coreml or qnn backends."
            " Please use --disable_dynamic_shape."
        )

    if llm_config.backend.qnn.num_sharding > 0 and not llm_config.backend.qnn.enabled:
        raise ValueError("Model shard is only supported with qnn backend now.")

    if llm_config.model.use_shared_embedding:
        if not (
            llm_config.quantization.embedding_quantize is not None
            and llm_config.quantization.embedding_quantize.startswith("torchao:")
        ):
            raise ValueError(
                "Shared embedding is only supported with torchao quantization."
            )

    if llm_config.multimethod.enabled:
        if llm_config.base.lora_config is not None:
            raise ValueError(
                "Cannot use both base.lora_config and multimethod.methods. "
                "Use multimethod.methods for all LoRA variants."
            )
        if llm_config.quantization.pt2e_quantize is not None:
            raise ValueError(
                "PT2E quantization is not supported with multimethod export."
            )
        if (
            llm_config.backend.coreml.enabled
            or llm_config.backend.vulkan.enabled
            or llm_config.backend.qnn.enabled
            or llm_config.backend.openvino.enabled
        ):
            raise ValueError(
                "multimethod export only supports XNNPACK backend or portable ops. "
                "Please disable other backends (coreml, vulkan, qnn, openvino)."
            )


def _to_edge_and_lower_llama_xnnpack(
    builder_exported,
    modelname,
    additional_passes,
    pt2e_quant_params,
    quantizers,
    quant_dtype,
    xnnpack_extended_ops: bool = True,
    generate_etrecord: bool = False,
    verbose: bool = False,
    gen_tag_fn: Optional[Callable[[torch.fx.Node], Optional[str]]] = None,
    enable_bf16: bool = False,
) -> LLMEdgeManager:  # noqa: C901
    partitioners = get_xnnpack_partitioners(
        extended_ops=xnnpack_extended_ops, enable_bf16=enable_bf16
    )

    modelname = (
        f"xnnpack_{modelname}" if xnnpack_extended_ops else f"xnnpack_dq_{modelname}"
    )

    logging.info("Lowering model using following partitioner(s): ")
    for partitioner in partitioners:
        logging.info(f"--> {partitioner.__class__.__name__}")

    if generate_etrecord:
        builder_exported.generate_etrecord = True

    builder = builder_exported.pt2e_quantize(quantizers)
    if gen_tag_fn is not None:
        from executorch.exir.passes.external_constants_pass import (
            delegate_external_constants_pass_unlifted,
        )

        assert (
            builder_exported.pre_autograd_graph_module is not None
        ), "pre_autograd_graph_module shouldn't be None here"
        delegate_external_constants_pass_unlifted(
            module=builder_exported.pre_autograd_graph_module,
            gen_tag_fn=gen_tag_fn,
        )

    builder = builder.to_edge_transform_and_lower(partitioners)
    if verbose:
        print_delegation_info(builder.edge_manager.exported_program().graph_module)

    # Add gen_tag_fn to tag non-delegated weights as well.
    return builder.to_executorch(
        passes=additional_passes, external_constants_tag=gen_tag_fn
    )


def _etrecord_path_beside_model(builder) -> str:
    """Where to write the etrecord so it lands beside the model.

    `save_pte_program` uses an output name ending in `.pte` as the path verbatim, ignoring
    `output_dir`, so the model's own directory is the only reliable anchor. Falls back to
    `output_dir` before the model is saved.
    """
    saved = builder.get_saved_pte_filename()
    directory = os.path.dirname(saved) if saved else builder.output_dir
    return os.path.join(directory, "etrecord.bin")


def _save_etrecord_if_generated(builder) -> None:
    """Write the etrecord the lowering produced, if there is one.

    The record goes beside the model rather than under `output_dir`, because an output name
    ending in `.pte` is used as the path verbatim and so bypasses `output_dir`.

    A failed write costs the record and not the export, because a debug artifact must not
    cost a caller the model. The record is staged under a temporary name and moved into
    place, so a failure part way cannot leave a half-written record under the real name.
    """
    try:
        etrecord = builder.export_program.get_etrecord()
    except RuntimeError:
        # Not generated, which is the normal case.
        return

    path = _etrecord_path_beside_model(builder)
    try:
        with tempfile.NamedTemporaryFile(
            dir=os.path.dirname(path) or ".", suffix=".bin", delete=False
        ) as temporary:
            staged = temporary.name
        try:
            etrecord.save(staged)
            os.replace(staged, path)
        except BaseException:
            os.unlink(staged)
            raise
    except Exception as error:
        logging.warning("Could not write %s: %s", path, error)
        return

    logging.info("Generated %s", path)


def _to_edge_and_lower_llama_cuda(
    builder_exported: LLMEdgeManager,
    additional_passes,
    *,
    max_autotune: Optional[bool],
    autotune_at_compile_time: Optional[bool],
    cuda_graph_autotune_timing: Optional[bool],
    generate_etrecord: bool,
) -> LLMEdgeManager:
    partitioner = get_cuda_partitioner(
        "forward",
        max_autotune=max_autotune,
        autotune_at_compile_time=autotune_at_compile_time,
        cuda_graph_autotune_timing=cuda_graph_autotune_timing,
    )
    builder_exported.generate_etrecord = generate_etrecord
    # CudaBackend moves the captured CPU graph and its state to the target GPU.
    return builder_exported.to_edge_transform_and_lower([partitioner]).to_executorch(
        passes=additional_passes
    )


def _to_edge_and_lower_llama_openvino(
    builder_exported,
    modelname,
    quantizers,
    additional_passes,
    awq,
    scale_estimation,
    openvino_device: str = "CPU",
    verbose: bool = False,
) -> LLMEdgeManager:  # noqa: C901
    partitioners = []

    # Add OpenVINO partitioner
    partitioners.append(get_openvino_partitioner(openvino_device))
    modelname = f"openvino_{modelname}"

    logging.info("Lowering model using following partitioner(s): ")
    for partitioner in partitioners:
        logging.info(f"--> {partitioner.__class__.__name__}")

    from executorch.backends.openvino.quantizer import apply_nncf_data_aware_compression

    logging.info(f"Applying AWQ = {awq}, Scale Estimation = {scale_estimation}")
    builder = apply_nncf_data_aware_compression(
        builder_exported, quantizers[0], awq, scale_estimation
    )

    builder = builder.to_edge_transform_and_lower(partitioners)

    if verbose:
        print_delegation_info(builder.edge_manager.exported_program().graph_module)

    return builder.to_executorch(passes=additional_passes)


def _vgf_mutable_buffer_names(model: torch.nn.Module) -> set[str]:
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, (KVCache, StaticQuantizedKVCache)):
            buffers = ("k_cache", "v_cache")
        elif isinstance(module, AttentionGatedDeltaNet):
            buffers = ("conv_state", "recurrent_state")
        else:
            continue
        names.update(
            f"{name}.{buffer_name}" if name else buffer_name for buffer_name in buffers
        )
    return names


def _reset_vgf_mutable_buffers(
    builder: LLMEdgeManager, buffer_names: Optional[set[str]] = None
) -> None:
    assert builder.pre_autograd_graph_module is not None
    exported_program = builder._export(builder.pre_autograd_graph_module)
    signature = exported_program.graph_signature
    mutated_buffers = set(signature.buffers_to_mutate.values())
    if buffer_names is not None:
        missing = buffer_names - mutated_buffers
        if missing:
            raise ValueError(f"VGF mutable buffers are absent: {sorted(missing)}")
        mutated_buffers &= buffer_names
    for name in mutated_buffers:
        buffer = (
            exported_program.constants[name]
            if name in signature.non_persistent_buffers
            else exported_program.state_dict[name]
        )
        if buffer.dtype not in (torch.int8, torch.float32):
            raise ValueError(
                f"VGF mutable buffer {name!r} must use torch.int8 or torch.float32, "
                f"got {buffer.dtype}."
            )
        buffer.zero_()
    builder.pre_autograd_graph_module = exported_program.module()


def _to_edge_and_lower_llama_arm(
    builder_exported,
    modelname,
    quantizers,
    additional_passes,
    llm_config: LlmConfig,
    verbose: bool = False,
) -> LLMEdgeManager:
    logging.info("Lowering model using TOSA partitioner")

    partitioners = []
    if llm_config.backend.ethosu.enabled:
        from executorch.backends.arm.ethosu.compile_spec import EthosUCompileSpec
        from executorch.backends.arm.ethosu.partitioner import EthosUPartitioner

        compile_spec = EthosUCompileSpec(
            llm_config.backend.ethosu.target,
            system_config=(
                None
                if llm_config.backend.ethosu.system_config == "default"
                else llm_config.backend.ethosu.system_config
            ),
            memory_mode=(
                None
                if llm_config.backend.ethosu.memory_mode == "default"
                else llm_config.backend.ethosu.memory_mode
            ),
            extra_flags=llm_config.backend.ethosu.extra_flags,
        )
        if llm_config.backend.ethosu.delegate_mutable_buffers:
            compile_spec.set_delegate_mutable_buffers()

        additional_checks = []
        if (
            llm_config.model.use_kv_cache
            and not llm_config.model.static_quantize_kv_cache
            and not llm_config.model.int16_kv_cache
        ):
            from torch.fx.passes.operator_support import OperatorSupportBase

            class EthosUKVCacheOperatorSupport(OperatorSupportBase):
                def is_node_supported(self, submodules, node):
                    return "aten.index.Tensor" not in str(node.target)

            additional_checks.append(EthosUKVCacheOperatorSupport())

        partitioners.append(
            EthosUPartitioner(
                compile_spec,
                additional_checks=additional_checks or None,
            )
        )
        modelname = f"ethosu_{modelname}"
    elif llm_config.backend.vgf.enabled:
        partitioners.append(
            get_vgf_partitioner(
                llm_config.backend.vgf.compile_spec,
                llm_config.backend.vgf.compiler_flags,
                llm_config.backend.vgf.alias_buffer_mutations,
                mutable_buffer_names=_vgf_mutable_buffer_names(builder_exported.model),
            )
        )
        modelname = f"vgf_{modelname}"
    elif llm_config.backend.tosa.enabled:
        partitioners.append(get_tosa_partitioner(llm_config.backend.tosa.version))
        modelname = f"tosa_{modelname}"

    builder_exported.generate_etrecord = llm_config.debug.generate_etrecord
    builder = builder_exported.pt2e_quantize(quantizers)
    if llm_config.backend.vgf.enabled and llm_config.backend.vgf.alias_buffer_mutations:
        _reset_vgf_mutable_buffers(builder, _vgf_mutable_buffer_names(builder.model))
    builder = builder.to_edge_transform_and_lower(partitioners)

    if verbose:
        print_delegation_info(builder.edge_manager.exported_program().graph_module)

    return builder.to_executorch(passes=additional_passes)


def _to_edge_and_lower_llama_mlx(
    builder_exported,
    modelname,
    quantizers,
    additional_passes,
    verbose: bool = False,
) -> LLMEdgeManager:
    """
    Lower Llama model to MLX backend using to_edge_transform_and_lower.
    """
    logging.info("Lowering model using MLX partitioner")

    make_partitioner, make_passes = get_mlx_lowering_factories()
    builder = builder_exported.pt2e_quantize(quantizers).to_edge_transform_and_lower(
        [make_partitioner()], transform_passes=make_passes()
    )

    if verbose:
        print_delegation_info(builder.edge_manager.exported_program().graph_module)

    return builder.to_executorch(passes=additional_passes)


def _to_edge_and_lower_llama_coreml(
    builder_exported,
    modelname,
    quantizers,
    additional_passes,
    embedding_quantize: Optional[str] = None,
    pt2e_quantize: Optional[str] = None,
    coreml_ios: int = 15,
    coreml_quantize: Optional[str] = None,
    coreml_compute_units: str = "cpu_only",
    generate_etrecord: bool = False,
    verbose: bool = False,
) -> LLMEdgeManager:
    """
    Lower Llama model to Core ML using to_edge_transform_and_lower.

    The deprecated export_to_edge() + to_backend() split decomposes the graph
    before the partitioner runs, so the ops Core ML has its own implementations
    for are already broken into primitives by the time it sees them.
    CoreMLPartitioner.ops_to_not_decompose() asks to keep every op Core ML
    supports, and only to_edge_transform_and_lower honours that request.
    """
    logging.info("Lowering model using Core ML partitioner")

    partitioners = [
        get_coreml_partitioner(
            coreml_ios,
            embedding_quantize,
            pt2e_quantize,
            coreml_quantize,
            coreml_compute_units,
        )
    ]

    builder_exported.generate_etrecord = generate_etrecord

    builder = builder_exported.pt2e_quantize(quantizers).to_edge_transform_and_lower(
        partitioners
    )
    if verbose:
        print_delegation_info(builder.edge_manager.exported_program().graph_module)

    return builder.to_executorch(passes=additional_passes)


def _to_edge_and_lower_llama_samsung(
    builder_exported,
    modelname,
    additional_passes,
    samsung_chipset: str = "E9965",
    use_kv_cache: bool = False,
    verbose: bool = False,
) -> LLMEdgeManager:
    partitioners = []

    partitioners.append(get_samsung_partitioner(samsung_chipset, use_kv_cache))

    modelname = f"samsung_{modelname}"

    logging.info("Lowering model using following partitioner(s): ")
    for partitioner in partitioners:
        logging.info(f"--> {partitioner.__class__.__name__}")

    builder = builder_exported.to_edge_transform_and_lower(partitioners)

    if verbose:
        print_delegation_info(builder.edge_manager.exported_program().graph_module)

    return builder.to_executorch(passes=additional_passes)


def _to_edge_and_lower_llama(  # noqa: C901
    builder_exported,
    modelname,
    additional_passes,
    pt2e_quant_params,
    quantizers,
    quant_dtype,
    vulkan: bool = False,
    coreml: bool = False,
    qnn: bool = False,
    dtype_override: str = "fp32",
    enable_dynamic_shape: bool = True,
    use_kv_cache: bool = False,
    embedding_quantize: Optional[str] = None,
    pt2e_quantize: Optional[str] = None,
    vulkan_force_fp16: bool = False,
    coreml_ios: int = 15,
    coreml_quantize: Optional[str] = None,
    coreml_compute_units: str = "cpu_only",
    use_qnn_sha: bool = False,
    num_sharding: int = 0,
    soc_model: str = "SM8650",
    generate_etrecord: bool = False,
    verbose: bool = False,
    vulkan_alias_buffer_mutations: bool = False,
    vulkan_skip_decode_activation_qparams: bool = False,
):
    # Set before the edge export, because that is where the record is created.
    builder_exported.generate_etrecord = generate_etrecord
    builder_exported_to_edge = builder_exported.pt2e_quantize(
        quantizers
    ).export_to_edge()

    # to_backend
    partitioners = []
    if vulkan:
        partitioners.append(
            get_vulkan_partitioner(
                dtype_override,
                enable_dynamic_shape,
                vulkan_force_fp16,
                alias_buffer_mutations=vulkan_alias_buffer_mutations,
                skip_decode_activation_qparams=vulkan_skip_decode_activation_qparams,
            )
        )
        modelname = f"vulkan_{modelname}"

    if coreml:
        coreml_partitioner = get_coreml_partitioner(
            coreml_ios,
            embedding_quantize,
            pt2e_quantize,
            coreml_quantize,
            coreml_compute_units,
        )
        partitioners.append(coreml_partitioner)
        modelname = f"coreml_{modelname}"

    if qnn:
        logging.warning(
            "The model definition in current repro is not performant, please refer to the instruction"
            " in https://github.com/pytorch/executorch/tree/main/examples/qualcomm/oss_scripts/llama/README.md for better performance."
        )
        from executorch.extension.llm.custom_ops import model_sharding

        qnn_partitioner = get_qnn_partitioner(
            use_kv_cache, pt2e_quantize, num_sharding, soc_model
        )
        partitioners.append(qnn_partitioner)
        # pyre-ignore: Undefined import [21]: Could not find a module corresponding to import `executorch.backends.qualcomm._passes`
        from executorch.backends.qualcomm._passes import (
            AnnotateStack,
            ConvertBmmToMatmul,
            FoldQDQ,
            TagQuantIO,
        )

        # pyre-ignore: Undefined import [21]: Could not find a module corresponding to import `executorch.backends.qualcomm._passes.qnn_pass_manager`
        from executorch.backends.qualcomm._passes.qnn_pass_manager import (
            get_qnn_pass_manager_cls,
            LiftConstantTensors,
        )

        # pyre-ignore
        from executorch.backends.qualcomm.quantizer.custom_annotation import (
            get_custom_quant_ios_dtype,
        )

        # pyre-ignore: Undefined import [21]: Could not find a module corresponding to import `executorch.backends.qualcomm.utils.constants`
        from executorch.backends.qualcomm.utils.constants import (
            QCOM_PASS_ACTIVATE_KEY,
            QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY,
        )

        atten = builder_exported_to_edge.model.layers[0].attention
        if use_qnn_sha:
            cache_shape = torch.Size(
                (atten.max_batch_size, atten.max_context_len, atten.head_dim)
            )
        else:
            cache_shape = torch.Size(
                (
                    atten.max_batch_size,
                    atten.max_context_len,
                    atten.n_kv_heads,
                    atten.head_dim,
                )
            )

        # TODO: Use to_edge_lower_and_transform for QNN
        pass_manager_cls = get_qnn_pass_manager_cls()
        passes_job = pass_manager_cls.get_capture_program_passes()
        dep_table = pass_manager_cls.get_passes_dependency_for_capture_program()
        passes_job[AnnotateStack][QCOM_PASS_ACTIVATE_KEY] = True
        passes_job[ConvertBmmToMatmul][QCOM_PASS_ACTIVATE_KEY] = True
        passes_job[TagQuantIO][QCOM_PASS_ACTIVATE_KEY] = True
        passes_job[TagQuantIO][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
            "get_quant_io_dtype_fn"
        ] = partial(get_custom_quant_ios_dtype, cache_shape)
        if num_sharding > 0:
            SplitGraph, setting = model_sharding.get_split_graph_pass(
                builder_exported_to_edge.metadata["get_n_layers"],
                shares=num_sharding,
            )
            passes_job[SplitGraph] = setting
            dep_table[SplitGraph] = [FoldQDQ]
            dep_table[TagQuantIO] = [SplitGraph]
        edge_manager = builder_exported_to_edge.edge_manager
        edge_passes = pass_manager_cls().get_to_edge_transform_passes(
            edge_manager.exported_program(),
            dep_table=dep_table,
            passes_job=passes_job,
            compiler_specs=qnn_partitioner.compiler_specs_snapshot,
            skip_node_id_set=qnn_partitioner.skip_node_id_set,
            skip_node_op_set=qnn_partitioner.skip_node_op_set,
        )
        edge_passes.append(LiftConstantTensors())
        builder_exported_to_edge.edge_manager = edge_manager.transform(edge_passes)

    logging.info("Lowering model using following partitioner(s): ")
    for partitioner in partitioners:
        logging.info(f"--> {partitioner.__class__.__name__}")

    if generate_etrecord:
        if not builder_exported_to_edge.edge_manager:
            raise ValueError("Unable to generate etrecord due to missing edge manager.")

        builder = builder_exported_to_edge.to_backend(partitioners)
        if verbose:
            print_delegation_info(builder.edge_manager.exported_program().graph_module)
        if num_sharding > 0 and qnn:
            # pyre-ignore: Undefined import [21]: Could not find a module corresponding to import `executorch.backends.qualcomm.utils.utils`.
            from executorch.backends.qualcomm.utils.utils import canonicalize_program

            canonicalize_program(builder.edge_manager.exported_program())

        builder = builder.to_executorch(
            passes=additional_passes,
        )
        # The record rides along with the program, so _save_etrecord_if_generated writes it
        # after the model like every other path.
    else:
        builder = builder_exported_to_edge.to_backend(partitioners)
        if verbose:
            print_delegation_info(builder.edge_manager.exported_program().graph_module)
        if num_sharding > 0 and qnn:
            from executorch.backends.qualcomm.utils.utils import canonicalize_program

            canonicalize_program(builder.edge_manager.exported_program())

        builder = builder.to_executorch(passes=additional_passes)

    return builder


def _get_xnnpack_partitioners(llm_config: LlmConfig) -> Optional[List[Partitioner]]:
    """Get XNNPACK partitioners for multimethod export."""
    xnnpack = llm_config.backend.xnnpack
    if not xnnpack.enabled:
        return None
    return get_xnnpack_partitioners(
        extended_ops=xnnpack.extended_ops, enable_bf16=xnnpack.enable_bf16
    )


def _get_output_filename(
    llm_config: LlmConfig, modelname: str, output_dir: str, dtype: DType
) -> str:
    """Determine output filename for the .pte file."""
    if dtype == DType.fp16:
        modelname = f"{modelname}_h"

    if llm_config.export.output_name:
        output_name = llm_config.export.output_name
        if output_name.endswith(".pte"):
            return output_name
        else:
            return f"{output_dir}/{output_name}.pte"
    else:
        return f"{output_dir}/{modelname}.pte"


def _export_llama_multimethod(llm_config: LlmConfig) -> LLMEdgeManager:
    """
    Export multiple methods (base + LoRA variants) to a single .pte file.

    For each method in llm_config.multimethod.methods:
    - If LoraConfig is None: use base model
    - If LoraConfig is provided: create model with LoRA weights

    Limitations:
    - Only XNNPACK backend is supported for multimethod export.
    - PT2E quantization is not supported.
    - Each method is exported separately; export time scales linearly
      with the number of methods.
    - The final .pte file deduplicates shared weights automatically.
    """
    num_methods = len(llm_config.multimethod.methods)
    logging.info(
        f"multimethod export: exporting {num_methods} method(s). "
        "Each method requires separate model instantiation and export."
    )

    additional_passes = []
    model_family = llm_config.model_identity.family
    if model_family in TORCHTUNE_DEFINED_MODEL_FAMILIES:
        additional_passes = [InitializedMutableBufferPass(["kv_cache_pos"])]

    # For attention sink models, cache_positions must be initialized to -1
    # (sentinel for "empty slot"). Without this pass, ExecuTorch only serializes
    # shape+dtype for mutable buffers, leaving them zero-initialized at runtime,
    # which corrupts the causal mask computation.
    if llm_config.model.use_attention_sink:
        additional_passes.append(InitializedMutableBufferPass(["cache_positions"]))

    # Build dict of exported programs
    method_to_program: Dict[str, ExportedProgram] = {}
    first_builder = None

    for method in llm_config.multimethod.methods:
        logging.info(f"Exporting method: {method.method_name}")

        # Create a copy of config with this method's LoRA setting
        method_config = copy.deepcopy(llm_config)
        method_config.base.lora_config = method.lora_config
        # Disable multimethod to avoid infinite recursion
        method_config.multimethod.methods = []

        # Load and prepare model for this method
        builder = _prepare_for_llama_export(method_config)
        _check_export_tokens_per_call(builder, method_config)
        builder = builder.export()
        builder.run_canonical_optimizations()

        # Get the exported program
        exported_program = builder._export(builder.pre_autograd_graph_module)
        method_to_program[method.method_name] = exported_program

        if first_builder is None:
            first_builder = builder

    assert first_builder is not None, "No methods to export"

    # Get partitioners based on backend config
    partitioners = _get_xnnpack_partitioners(llm_config)

    # Lower all methods together using multimethod API
    edge_config = first_builder._get_edge_config()
    edge_manager = to_edge_transform_and_lower(
        method_to_program,
        partitioner=partitioners,
        compile_config=edge_config,
        constant_methods=first_builder.metadata,
        generate_etrecord=llm_config.debug.generate_etrecord,
    )

    # Convert to executorch and save
    first_builder.edge_manager = edge_manager
    first_builder = first_builder.to_executorch(
        passes=additional_passes,
        share_mutable_buffers=llm_config.multimethod.share_mutable_buffers,
    )

    output_file = _get_output_filename(
        llm_config,
        first_builder.modelname,
        first_builder.output_dir,
        first_builder.dtype,
    )
    first_builder.save_to_pte(output_file)
    _save_etrecord_if_generated(first_builder)

    return first_builder


def _export_llama(llm_config: LlmConfig) -> LLMEdgeManager:  # noqa: C901
    _validate_args(llm_config)
    if llm_config.model.static_quantize_kv_cache or llm_config.model.int16_kv_cache:
        _ensure_static_kvq_out_variants(llm_config)

    # Check for multimethod export
    if llm_config.multimethod.enabled:
        return _export_llama_multimethod(llm_config)

    pt2e_quant_params, quantizers, quant_dtype = get_quantizer_and_quant_params(
        llm_config
    )

    additional_passes = []
    model_family = llm_config.model_identity.family
    if model_family in TORCHTUNE_DEFINED_MODEL_FAMILIES:
        additional_passes = [InitializedMutableBufferPass(["kv_cache_pos"])]
    if llm_config.model.use_kv_cache and (
        llm_config.backend.tosa.enabled
        or llm_config.backend.vgf.enabled
        or llm_config.backend.ethosu.enabled
    ):
        additional_passes.append(InitializedMutableBufferPass(["k_cache", "v_cache"]))

    if (
        llm_config.backend.vulkan.enabled
        and llm_config.model.use_kv_cache
        and not llm_config.model.use_ring_kv_cache
    ):
        additional_passes.append(
            InitializedMutableBufferPass(["k_cache", "v_cache", "conv_state"])
        )

    # For attention sink models, cache_positions must be initialized to -1
    # (sentinel for "empty slot"). Without this pass, ExecuTorch only serializes
    # shape+dtype for mutable buffers, leaving them zero-initialized at runtime,
    # which corrupts the causal mask computation.
    if llm_config.model.use_attention_sink:
        additional_passes.append(InitializedMutableBufferPass(["cache_positions"]))

    # export_to_edge
    builder_manager = _prepare_for_llama_export(llm_config)
    _check_export_tokens_per_call(builder_manager, llm_config)
    if llm_config.model.static_quantize_kv_cache or llm_config.model.int16_kv_cache:
        _calibrate_static_kv_cache(builder_manager, llm_config)
    if (
        llm_config.backend.tosa.enabled
        or llm_config.backend.vgf.enabled
        or llm_config.backend.ethosu.enabled
    ):
        builder_manager.skip_dim_order = False
    builder_exported = builder_manager.export()
    builder_exported.run_canonical_optimizations()
    modelname = builder_exported.modelname

    if llm_config.export.export_only:
        exit()

    if pt2e_quant_params is not None and pt2e_quant_params.quantize_linear is not None:
        # Force xnnpack to be true if pt2e_quant_params is not None and xnnpack is False
        llm_config.backend.xnnpack.enabled = True

    if llm_config.backend.cuda.enabled:
        builder = _to_edge_and_lower_llama_cuda(
            builder_exported,
            additional_passes,
            max_autotune=llm_config.backend.cuda.max_autotune,
            autotune_at_compile_time=llm_config.backend.cuda.autotune_at_compile_time,
            cuda_graph_autotune_timing=llm_config.backend.cuda.cuda_graph_autotune_timing,
            generate_etrecord=llm_config.debug.generate_etrecord,
        )
    elif llm_config.backend.xnnpack.enabled:
        gen_tag_fn = None
        if (
            llm_config.export.foundation_weights_file is not None
            or llm_config.export.lora_weights_file is not None
        ):
            gen_tag_fn: Callable[[torch.fx.Node], Optional[str]] = lambda x: (
                llm_config.export.foundation_weights_file
                if "lora" not in x.name
                else llm_config.export.lora_weights_file
            )
        builder = _to_edge_and_lower_llama_xnnpack(
            builder_exported,
            modelname,
            additional_passes,
            pt2e_quant_params,
            quantizers,
            quant_dtype,
            xnnpack_extended_ops=llm_config.backend.xnnpack.extended_ops,
            generate_etrecord=llm_config.debug.generate_etrecord,
            verbose=llm_config.debug.verbose,
            gen_tag_fn=gen_tag_fn,
            enable_bf16=llm_config.backend.xnnpack.enable_bf16,
        )
    elif llm_config.backend.openvino.enabled:
        builder = _to_edge_and_lower_llama_openvino(
            builder_exported,
            modelname,
            quantizers,
            additional_passes,
            awq=llm_config.backend.openvino.openvino_awq,
            scale_estimation=llm_config.backend.openvino.openvino_scale_estimation,
            openvino_device=llm_config.backend.openvino.device,
            verbose=llm_config.debug.verbose,
        )
    elif (
        llm_config.backend.tosa.enabled
        or llm_config.backend.ethosu.enabled
        or llm_config.backend.vgf.enabled
    ):
        builder = _to_edge_and_lower_llama_arm(
            builder_exported,
            modelname,
            quantizers,
            additional_passes,
            llm_config,
            verbose=llm_config.debug.verbose,
        )
    elif llm_config.backend.mlx.enabled:
        builder = _to_edge_and_lower_llama_mlx(
            builder_exported,
            modelname,
            quantizers,
            additional_passes,
            verbose=llm_config.debug.verbose,
        )
    elif llm_config.backend.coreml.enabled and not (
        llm_config.backend.vulkan.enabled or llm_config.backend.qnn.enabled
    ):
        builder = _to_edge_and_lower_llama_coreml(
            builder_exported,
            modelname,
            quantizers,
            additional_passes,
            embedding_quantize=llm_config.quantization.embedding_quantize,
            pt2e_quantize=(
                llm_config.quantization.pt2e_quantize.value
                if llm_config.quantization.pt2e_quantize
                else None
            ),
            coreml_ios=llm_config.backend.coreml.ios,
            coreml_quantize=(
                llm_config.backend.coreml.quantize.value
                if llm_config.backend.coreml.quantize
                else None
            ),
            coreml_compute_units=llm_config.backend.coreml.compute_units.value,
            generate_etrecord=llm_config.debug.generate_etrecord,
            verbose=llm_config.debug.verbose,
        )
    elif llm_config.backend.samsung.enabled:
        builder = _to_edge_and_lower_llama_samsung(
            builder_exported,
            modelname,
            additional_passes,
            samsung_chipset=llm_config.backend.samsung.samsung_chipset,
            use_kv_cache=llm_config.model.use_kv_cache,
            verbose=llm_config.debug.verbose,
        )
    else:
        builder = _to_edge_and_lower_llama(
            builder_exported,
            modelname,
            additional_passes,
            pt2e_quant_params,
            quantizers,
            quant_dtype,
            vulkan=llm_config.backend.vulkan.enabled,
            coreml=llm_config.backend.coreml.enabled,
            qnn=llm_config.backend.qnn.enabled,
            dtype_override=llm_config.model.dtype_override.value,
            enable_dynamic_shape=llm_config.model.enable_dynamic_shape,
            use_kv_cache=llm_config.model.use_kv_cache,
            embedding_quantize=llm_config.quantization.embedding_quantize,
            pt2e_quantize=(
                llm_config.quantization.pt2e_quantize.value
                if llm_config.quantization.pt2e_quantize
                else None
            ),
            vulkan_force_fp16=llm_config.backend.vulkan.force_fp16,
            vulkan_alias_buffer_mutations=llm_config.backend.vulkan.alias_buffer_mutations,
            vulkan_skip_decode_activation_qparams=llm_config.backend.vulkan.skip_decode_activation_qparams,
            coreml_ios=llm_config.backend.coreml.ios,
            coreml_quantize=(
                llm_config.backend.coreml.quantize.value
                if llm_config.backend.coreml.quantize
                else None
            ),
            coreml_compute_units=llm_config.backend.coreml.compute_units.value,
            use_qnn_sha=llm_config.backend.qnn.use_sha,
            num_sharding=llm_config.backend.qnn.num_sharding,
            soc_model=llm_config.backend.qnn.soc_model,
            generate_etrecord=llm_config.debug.generate_etrecord,
            verbose=llm_config.debug.verbose,
        )

    if llm_config.debug.profile_memory:
        generate_memory_trace(builder.export_program, "memory_profile.json")

    output_file = _get_output_filename(
        llm_config,
        modelname,
        builder.output_dir,
        builder.dtype,
    )
    builder.save_to_pte(output_file)
    _save_etrecord_if_generated(builder)
    return builder


def _is_ring_only(model: torch.nn.Module) -> bool:
    caches = [
        module.kv_cache
        for module in model.modules()
        if hasattr(module, "kv_cache") and module.kv_cache is not None
    ]
    return bool(caches) and all(
        hasattr(cache, "is_ring_buffer") and cache.is_ring_buffer for cache in caches
    )


def _load_llama_model_metadata(
    use_kv_cache: bool,
    use_sdpa_with_kv_cache: bool,
    enable_dynamic_shape: bool,
    max_seq_len: int,
    max_context_len: int,
    n_layers: int,
    vocab_size: int,
    metadata_str: Optional[str] = None,
    num_kv_shared_layers: int = 0,
    is_ring_only: bool = False,
):
    metadata = {
        "get_max_seq_len": max_seq_len,
        "get_max_context_len": max_context_len,
        "get_n_layers": n_layers,
        "get_vocab_size": vocab_size,
        "use_kv_cache": use_kv_cache,
        "use_sdpa_with_kv_cache": use_sdpa_with_kv_cache,
        "enable_dynamic_shape": enable_dynamic_shape,
    }
    # YOCO (You Only Cache Once) KV sharing metadata
    if num_kv_shared_layers > 0:
        metadata["get_num_kv_shared_layers"] = num_kv_shared_layers
    if metadata_str:
        try:
            extra = json.loads(metadata_str)
            for k, v in extra.items():
                metadata[k] = v
        except JSONDecodeError:
            logging.error("Invalid metadata, should be a valid JSON string")
    metadata["get_is_ring_only"] = is_ring_only
    return metadata


def _get_eager_model_class(model_family: ModelFamily) -> tuple[str, str]:
    if model_family in EXECUTORCH_DEFINED_MODEL_FAMILIES:
        return "llama", "Llama2Model"
    if model_family == ModelFamily.gemma4:
        return "gemma4", "Gemma4Model"
    if model_family == ModelFamily.llama3_2_vision:
        return "llama3_2_vision", "Llama3_2Decoder"
    raise ValueError(f"{model_family.value} is not a valid Llama model.")


def _load_llama_model(llm_config: LlmConfig) -> "LLMEdgeManager":
    """
    A helper util that builds a Llama2 model. It returns a LLMEdgeManager that
    can help further lower the model to ExecuTorch.
    Returns:
        An instance of LLMEdgeManager which contains the eager mode model.
    """

    model_identity = llm_config.model_identity
    model_family = model_identity.family
    modelname = model_identity.model_id or model_family.value
    module_name, model_class_name = _get_eager_model_class(model_family)

    (
        model,
        example_inputs,
        example_kwarg_inputs,
        dynamic_shapes,
    ) = EagerModelFactory.create_model(
        module_name,
        model_class_name,
        llm_config=llm_config,
    )
    # Convert dtype override string to actual type.
    dtype_override = DType[llm_config.model.dtype_override.value]

    return LLMEdgeManager(
        model=model,
        modelname=modelname,
        max_seq_len=model.max_seq_len,  # type: ignore
        dtype=dtype_override,
        use_kv_cache=llm_config.model.use_kv_cache,
        generate_full_logits=llm_config.debug.generate_full_logits,
        example_inputs=example_inputs,
        example_kwarg_inputs=example_kwarg_inputs,
        dynamic_shapes=dynamic_shapes,
        enable_dynamic_shape=llm_config.model.enable_dynamic_shape,
        calibration_tasks=llm_config.quantization.calibration_tasks,
        calibration_limit=llm_config.quantization.calibration_limit,
        calibration_seq_length=llm_config.quantization.calibration_seq_length,
        calibration_data=llm_config.quantization.calibration_data,
        tokenizer_path=llm_config.base.tokenizer_path,
        save_exported_program=llm_config.export.export_only,
        verbose=llm_config.debug.verbose,
        metadata=_load_llama_model_metadata(
            llm_config.model.use_kv_cache,
            llm_config.model.use_sdpa_with_kv_cache,
            llm_config.model.enable_dynamic_shape,
            # pyre-fixme[6]: For 5th argument expected `ModelArgs` but got
            #  `Union[Tensor, Module]`.
            model.max_seq_len,
            # pyre-fixme[6]: For 6th argument expected `ModelArgs` but got
            #  `Union[Tensor, Module]`.
            model.max_context_len,
            # pyre-fixme[6]: For 7th argument expected `int` but got `Union[Tensor,
            #  Module]`.
            model.n_layers,
            # pyre-fixme[6]: For 8th argument expected `int` but got `Union[Tensor,
            #  Module]`.
            model.vocab_size,
            llm_config.base.metadata,
            # pyre-fixme[6]: For 10th argument expected `int` but got `Union[Tensor,
            #  Module]`.
            num_kv_shared_layers=getattr(model, "num_kv_shared_layers", 0),
        ),
    )


def _get_source_transforms(  # noqa
    dtype_override: DType,
    *,
    checkpoint: Optional[str] = None,
    checkpoint_dtype: Optional[DType] = None,
    promote_quantization_to_fp32: bool = False,
    embedding_use_hqq: Optional[bool] = None,
    tokenizer_path: Optional[str] = None,
    use_spin_quant: Optional[str] = None,
    embedding_quantize: Optional[str] = None,
    use_shared_embedding: bool = False,
    quantization_mode: Optional[str] = None,
    group_size: Optional[int] = None,
    calibration_tasks: Optional[List[str]] = None,
    calibration_limit: Optional[int] = None,
    calibration_seq_length: Optional[int] = None,
    expand_rope_table: bool = False,
    use_custom_sdpa_with_attention_mask: bool = False,
    use_sdpa_with_kv_cache: bool = False,
    quantize_kv_cache: bool = False,
    static_quantize_kv_cache: bool = False,
    static_quantize_kv_cache_scale: float = 1.0 / 127.0,
    static_quantize_kv_cache_per_channel: bool = True,
    int16_kv_cache: bool = False,
    int16_kv_cache_scale: float = 1.0 / 32767.0,
    use_kv_cache: bool = False,
    use_ring_kv_cache: bool = True,
    qnn: bool = False,
    vgf: bool = False,
    tosa: bool = False,
    ethosu: bool = False,
    use_qnn_sha: bool = False,
    optimized_rotation_path: Optional[str] = None,
    coreml: bool = False,
    coreml_ios: int = 15,
    vulkan: bool = False,
    mlx: bool = False,
    samsung: bool = False,
    use_qat: bool = False,
    use_lora: int = 0,
    preq_mode: Optional[str] = None,
    preq_group_size: Optional[int] = None,
    preq_embedding_quantize: Optional[str] = None,
    local_global_attention: Optional[List[int]] = None,
    use_torchao_kernels_linear: bool = False,
    use_torchao_kernels_tied_embedding: bool = False,
    quantize_with_hqq: bool = True,
    use_moe_quantized_op: bool = False,
) -> List[Callable[[torch.nn.Module], torch.nn.Module]]:
    """
    Return a list of functions that transform a graph.

    Args:
        dtype_override: The dtype to use for the model.
        checkpoint: Path to the checkpoint file.
        checkpoint_dtype: The dtype of the checkpoint. At the moment, if this is specified,
            it means that you want to run quantize transformations on the weights represented
            in their original dtype, while the overall dtype of the model maybe something
            different. If not specified, defaults to dtype_override.
        promote_quantization_to_fp32: Promote floating-point weights before source quantization.
        embedding_use_hqq: Optional embedding-only override of quantize_with_hqq.
        tokenizer_path: Path to the tokenizer file.
        use_spin_quant: Type of spin quant to use ("cuda" or "native").
        embedding_quantize: Type of embedding quantization.
        quantization_mode: Type of quantization mode.
        expand_rope_table: Whether to expand rope table.
        use_custom_sdpa_with_attention_mask: Whether to use custom SDPA with attention mask.
        use_sdpa_with_kv_cache: Whether to use SDPA with KV cache.
        quantize_kv_cache: Whether to quantize KV cache.
        static_quantize_kv_cache: Whether to use static-qparams int8 KV cache storage.
        static_quantize_kv_cache_per_channel: Whether static cache scales vary
            by channel instead of using one scale per cache tensor.
        use_kv_cache: Whether to use KV cache.
        qnn: Whether to use QNN.
        vgf: Whether to use VGF.
        tosa: Whether to use TOSA.
        ethosu: Whether to use Ethos-U.
        use_qnn_sha: Whether to use QNN SHA.
        optimized_rotation_path: Path to optimized rotation.
        coreml: Whether to use CoreML.
        coreml_ios: CoreML iOS version.
        vulkan: Whether to use Vulkan.
        use_ring_kv_cache: Whether sliding attention uses a ring cache.
        use_shared_embedding: Whether to use shared embedding.
        use_qat: Whether to use QAT.
        use_lora: LoRA rank (0 means no LoRA).
        preq_mode: Pre-quantization mode.
        preq_group_size: Pre-quantization group size.
        preq_embedding_quantize: Pre-quantization embedding quantize.

    Returns:
        A list of transformation functions.
    """

    if not checkpoint_dtype:
        checkpoint_dtype = dtype_override

    transforms = []
    if promote_quantization_to_fp32:
        if not (quantization_mode or embedding_quantize):
            raise ValueError(
                "quantization.promote_to_fp32 requires source quantization"
            )
        checkpoint_dtype = DType.fp32
        transforms.append(lambda m: m.float())

    if use_spin_quant:
        if use_spin_quant == "cuda":
            from .source_transformation.spin_quant import (
                inject_fast_hadamard_transform_cuda_for_spin_quant,
            )

            transforms.append(inject_fast_hadamard_transform_cuda_for_spin_quant)
        elif use_spin_quant == "native":
            from .source_transformation.spin_quant import (
                inject_fast_hadamard_transform_native_for_spin_quant,
            )

            transforms.append(inject_fast_hadamard_transform_native_for_spin_quant)

    if use_moe_quantized_op:
        from .source_transformation.moe import replace_moe_with_quantized_op

        transforms.append(
            partial(
                replace_moe_with_quantized_op,
                group_size=group_size or 32,
                weight_nbit=4,
            )
        )

    if embedding_quantize:
        """
        When this option is selected, it finds all embedding layers and transforms
        into quantized embedding equivalent module.

        There are cases where the checkpoint is already quantized, for example
        on use_spin_quant is enabled. In that case, it will do the appropriate
        transformations based on the given checkpoint first. In those cases,
        this wil be a no-op.
        """
        transforms.append(
            get_quant_embedding_transform(
                embedding_quantize,
                use_shared_embedding,
                quantize_with_hqq=(
                    quantize_with_hqq
                    if embedding_use_hqq is None
                    else embedding_use_hqq
                ),
            )
        )

    # quantization_mode should be applied after embedding_quantize
    # to support shared_embedding
    if quantization_mode:
        """
        When this option is selected, it finds all linear layers and transforms
        into quantized linear equivalent module.

        There are cases where the checkpoint is already quantized, for example
        on use_spin_quant is enabled. In that case, it will do the appropriate
        transformations based on the given checkpoint first. In those cases,
        if quantization_mode is enabled, it will quantize any remaining linear
        ops that is not quantized.

        There are cases where this may be a no-op, namely, if all linears are
        quantized in the checkpoint.
        """
        transforms.append(
            get_quant_weight_transform(
                quantization_mode=quantization_mode,
                group_size=group_size,
                computation_dtype=dtype_override,
                checkpoint_dtype=checkpoint_dtype,
                checkpoint_path=checkpoint,
                tokenizer_path=tokenizer_path,
                calibration_tasks=calibration_tasks,
                calibration_limit=calibration_limit,
                calibration_seq_length=calibration_seq_length,
                quantize_with_hqq=quantize_with_hqq,
            )
        )

    if expand_rope_table:
        transforms.append(materialze_broadcast_of_rope_freq_cis)

    use_attention_mask_for_custom_sdpa = use_custom_sdpa_with_attention_mask

    if use_sdpa_with_kv_cache:
        # Replace SDPA first, then KV cache. Order matters: the KV cache
        # replacement sets SDPACustom.use_attention_mask=True for ring buffer
        # models (attention sink, sliding window). If SDPA is replaced after,
        # a new SDPACustom(use_attention_mask=False) would overwrite it.
        if use_attention_mask_for_custom_sdpa:
            transforms.append(
                partial(replace_sdpa_with_custom_op, use_attention_mask=True)
            )
        else:
            transforms.append(replace_sdpa_with_custom_op)
        transforms.append(replace_kv_cache_with_custom_kv_cache)

    if quantize_kv_cache:
        assert use_kv_cache, "quantize_kv_cache requires use_kv_cache=True"
        if static_quantize_kv_cache:
            raise ValueError(
                "Cannot enable both quantize_kv_cache and static_quantize_kv_cache"
            )
        transforms.append(replace_kv_cache_with_quantized_kv_cache)
        transforms.append(replace_sdpa_with_quantized_sdpa)

    if static_quantize_kv_cache:
        assert use_kv_cache, "static_quantize_kv_cache requires use_kv_cache=True"
        if use_sdpa_with_kv_cache:
            raise ValueError(
                "Static quantized KV cache uses standard tensor cache updates; "
                "disable model.use_sdpa_with_kv_cache."
            )
        transforms.append(
            partial(
                replace_kv_cache_with_static_quantized_kv_cache,
                scale=static_quantize_kv_cache_scale,
                use_custom_update_cache_op=not (vgf or tosa or ethosu),
                use_per_channel=static_quantize_kv_cache_per_channel,
            )
        )

    if int16_kv_cache:
        assert use_kv_cache, "int16_kv_cache requires use_kv_cache=True"
        transforms.append(
            partial(
                replace_kv_cache_with_static_quantized_kv_cache,
                scale=int16_kv_cache_scale,
                use_custom_update_cache_op=False,
                use_per_channel=False,
                quantized_cache_dtype=torch.int16,
            )
        )

    if use_kv_cache:
        if qnn:
            from executorch.backends.qualcomm.utils.utils import (
                convert_linear_to_conv2d,
            )

            if use_qnn_sha:
                if optimized_rotation_path:
                    transforms.append(fuse_layer_norms)
                    transforms.append(get_model_with_r1_r2(optimized_rotation_path))
                transforms.append(replace_attention_to_attention_sha)
                transforms.append(replace_causal_mask)
                # pyre-fixme[16]: Module `backends` has no attribute `qualcomm`.
                transforms.append(convert_linear_to_conv2d)
            else:
                transforms.append(replace_kv_cache_with_simple_kv_cache)
                transforms.append(replace_sdpa_with_flex_sdpa)
                transforms.append(replace_causal_mask)
                if optimized_rotation_path:
                    transforms.append(fuse_layer_norms)
                    transforms.append(get_model_with_r1_r2(optimized_rotation_path))
                # pyre-fixme[16]: Module `backends` has no attribute `qualcomm`.
                transforms.append(convert_linear_to_conv2d)

        elif coreml:
            # iOS 18 introduced fused sdpa op
            if coreml_ios >= 18:
                transforms.append(replace_sdpa_with_coreml_sdpa)
            else:
                transforms.append(replace_sdpa_with_simple_sdpa)
            transforms.append(replace_kv_cache_with_coreml_kv_cache)

        elif vulkan and not use_ring_kv_cache and use_sdpa_with_kv_cache:
            from executorch.examples.models.llama.source_transformation.vulkan import (
                prepare_vulkan_attention,
            )

            transforms.append(prepare_vulkan_attention)

        elif mlx:
            from executorch.backends.mlx.llm.source_transformation import (
                replace_et_kv_cache_with_mlx,
                transform_attention_mha_to_mlx,
            )
            from executorch.examples.models.llama.source_transformation.rms_norm import (
                replace_rms_norm_with_native_rms_norm,
            )

            transforms.append(transform_attention_mha_to_mlx)
            transforms.append(replace_et_kv_cache_with_mlx)
            transforms.append(replace_rms_norm_with_native_rms_norm)

        elif samsung:
            transforms.append(replace_sdpa_with_simple_sdpa)
            transforms.append(replace_causal_mask)

    if local_global_attention:
        transforms.append(
            partial(
                replace_kv_cache_with_ring_kv_cache,
                layer_sizes=local_global_attention,
            )
        )

    # Cast to dtype_override after quantization transforms, so non-quantized
    # components use the desired computation dtype. This must happen before
    # _convert_model_for_aarch64 which converts IntxUnpackedToInt8Tensor to
    # IntxOpaqueTensor (which doesn't support .to()).
    transforms.append(lambda m: m.to(dtype=dtype_override.to_torch_dtype()))

    if any([use_torchao_kernels_linear, use_torchao_kernels_tied_embedding]):
        from torchao.prototype.tensor_conversion.api import _convert_model_for_aarch64

        transforms.append(
            partial(
                _convert_model_for_aarch64,
                convert_linear=use_torchao_kernels_linear,
                convert_tied_embedding=use_torchao_kernels_tied_embedding,
            )
        )

    return transforms


def get_llama_model(llm_config: LlmConfig):
    _validate_args(llm_config)
    e_mgr = _prepare_for_llama_export(llm_config)
    model = (
        e_mgr.model.eval().to(device="cuda")
        if torch.cuda.is_available()
        else e_mgr.model.eval().to(device="cpu")
    )
    return model, e_mgr.example_inputs, e_mgr.metadata
