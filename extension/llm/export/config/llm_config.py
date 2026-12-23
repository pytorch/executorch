# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""
Configurations for exporting Llama.

Uses dataclasses, which integrate with OmegaConf and Hydra.

Note:
- Hydra is a bit finnicky with string values that include quotations, please
refer to https://hydra.cc/docs/1.2/advanced/override_grammar/basic/#quoted-values
for more information.
"""

import argparse
import math
import re
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, List, Optional

from executorch.extension.llm.export.config.model_identity import (
    ModelFamily,
    ModelIdentity,
    ModelType,
    normalize_model_identity,
    resolve_model_identity,
)

_MODEL_CLASS_DEPRECATION_MESSAGE = (
    "base.model_class is deprecated and will be removed in a future release. "
    "Use base.model_id, or base.model_family with base.checkpoint for local models."
)


def _warn_model_class_deprecated(stacklevel: int = 2) -> None:
    warnings.warn(
        _MODEL_CLASS_DEPRECATION_MESSAGE, FutureWarning, stacklevel=stacklevel
    )


class PreqMode(str, Enum):
    """
    If you are dealing with pre-quantized checkpoints, this used to
    be the way to specify them. Now you don't need to specify these
    options if you use a TorchAo-prequantized checkpoint, but they
    are still around to preserve backward compatibility.
    """

    preq_8da4w = "8da4w"
    preq_8da4w_out_8da8w = "8da4w_output_8da8w"


@dataclass
class LoraConfig:
    """LoRA adapter configuration.

    Can be created in two ways:

    1. From an adapter_config JSON file:
        LoraConfig(
            adapter_checkpoint="/path/to/adapter.safetensors",
            adapter_config="/path/to/adapter_config.json",
        )
        Note: user is responsible for parsing the config and
        ensure it doesn't conflict with any explicit values.

    2. With explicit values:
        LoraConfig(
            adapter_checkpoint="/path/to/adapter.safetensors",
            lora_rank=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
        )
    """

    adapter_checkpoint: str
    adapter_config: Optional[str] = None
    lora_rank: int = 0
    lora_alpha: int = 0
    target_modules: List[str] = field(default_factory=list)
    # Per-adapter quantization/precision: "int8" | "fp16" | "fp32" | None.
    # Overrides the global --lora_precision flag for this adapter only.
    adapter_quant: Optional[str] = None


################################################################################
################################## BaseConfig ##################################
################################################################################


@dataclass
class BaseConfig:
    """
    Configurations specific to the model, e.g. whether it's Qwen3 or Phi-4-mini,
    and are the minimal set of parameters needed to load the pretrained
    eager model and its weights.

    Attributes:
        model_class: Deprecated legacy field; supported during migration.
        model_family: Explicit architecture to use for the model implementation.
            Mutually exclusive with model_id, which infers the family.
        model_id: Specific registered model id. If it has a linked Hugging Face
            checkpoint source, weights download unless checkpoint selects a local
            override. Otherwise, checkpoint is required. Requires matching params
            to construct the model.
        params: Model parameters, such as n_layers, hidden_size, etc.
            Required to construct a registered model selected by model_id. If left
            empty otherwise, uses defaults specified in model_args.py.
        checkpoint: Path to the checkpoint file.
            If left empty, the model will either be initialized with random weights
            or downloaded from Hugging Face when model_id has a linked source.
        lora_config: LoRA adapter configuration.
        tokenizer_path: Path to the tokenizer file.
        metadata: Json string containing metadata information.
            e.g. '"{\"get_bos_id\":128000, \"get_eos_ids\":[128009, 128001]}"'
        use_lora: Only for use with QAT. Rank of the LoRA adapter, disabled
            if set to 0.
        preq_mode: Legacy option to specify how prequantized weights are loaded.
            Going forward, ExecuTorch supports loading weights prequantized through
            TorchAo as-is, without any special handling.
        preq_group_size: Legacy option to specify the group size of prequantized weights.
        preq_embedding_quantize: Legacy option to specify how prequantized embeddings
            are loaded.
    """

    model_class: Optional[ModelType] = None
    model_family: Optional[ModelFamily] = None
    model_id: Optional[str] = None
    params: Optional[str] = None
    checkpoint: Optional[str] = None
    lora_config: Optional[LoraConfig] = None
    tokenizer_path: Optional[str] = None
    metadata: Optional[str] = None
    use_lora: int = 0
    preq_mode: Optional[PreqMode] = None
    preq_group_size: int = 32
    preq_embedding_quantize: str = "8,0"

    def __post_init__(self) -> None:
        identity = normalize_model_identity(
            model_class=self.model_class,
            model_family=self.model_family,
            model_id=self.model_id,
        )
        if self.model_family is not None:
            self.model_family = identity.family
        if self.model_class is not None:
            _warn_model_class_deprecated(stacklevel=4)


################################################################################
################################# ModelConfig ##################################
################################################################################


class DtypeOverride(str, Enum):
    """
    DType of the model. Highly recommended to use "fp32", unless you want to
    export without a backend, in which case you can also use "bf16". "fp16"
    is not recommended.
    """

    fp32 = "fp32"
    fp16 = "fp16"
    bf16 = "bf16"


@dataclass
class ModelConfig:
    """
    Configurations not necessarily specific to the model, but are needed to
    finish off the rest of the model configuration in eager. You can think
    of these like optimizations / actual configurations. The same ModelConfig
    can be applied to multiple models.

    Attributes:
        dtype_override: dtype to cast the model to.
        enable_dynamic_shape: whether to enable dynamic shapes on the sequence
            length so that the model can handle arbitrary prefill lengths and
            token generation.
        use_shared_embeddings: whether the embedding/output weights should be
            shared. Only available with torchao kernels, e.g. when
            qmode set to use a "torchao:8da(\\d+)w" pattern.
        use_sdpa_with_kv_cache: Whether to use flash attention by substituting
            for our custom SDPA op. Note that the naming is poor and this
            doesn't actually have anything to do with the kv_cache at the moment.
        expand_rope_table: Temporary workaround to expand sin/cos table in head
            dim to take vectorized path in optimized kernels.
        use_attention_sink: Whether to use attention sink to support multi-round
            conversation. Structured as:
            '<sink_size>,<window_size>',
            e.g., '4,2044'.
        output_prune_map: Path to the output pruning token mapping file (token_map.json).
        input_prune_map: Path to the output pruning token mapping file (token_map.json).
        use_kv_cache: Whether to use KV cache.
        use_ring_kv_cache: Use a ring cache for sliding-window attention.
        quantize_kv_cache: Whether to perform int8 per token quantization on the KV cache.
        static_quantize_kv_cache: Whether to use static-qparams int8 KV cache storage.
        static_quantize_kv_cache_per_channel: Whether cache scales vary by
            channel. Disable for native Ethos-U ``linear_attention`` scope.
        int16_kv_cache: Whether to use experimental Vela-specific INT16
            EXT-VARIABLE cache storage with A16W8 attention. Configure through
            Hydra with ``model.int16_kv_cache=True``; the legacy CLI does not
            expose the required Ethos-U backend settings. Requires Vela
            5.3.0 or a compatible development build; the default dependency
            pins do not provide this experimental feature.
        int16_kv_cache_scale: Fixed symmetric per-tensor INT16 cache scale.
        local_global_attention: List of integers specifying local and global attention pattern.
            e.g., [0, 16, 0, 16] to specify that every other layer is sliding window of 16.
            [0, 16, 32] pattern specifies 2nd and 3rd layers have sliding windows of 16 and 32.
            [16] pattern specifies all layers have a sliding window of 16.
    """

    dtype_override: DtypeOverride = DtypeOverride.fp32
    enable_dynamic_shape: bool = True
    use_shared_embedding: bool = False
    use_sdpa_with_kv_cache: bool = False
    expand_rope_table: bool = False
    use_attention_sink: Optional[str] = None
    output_prune_map: Optional[str] = None
    input_prune_map: Optional[str] = None
    use_kv_cache: bool = False
    quantize_kv_cache: bool = False
    static_quantize_kv_cache: bool = False
    static_quantize_kv_cache_per_channel: bool = True
    static_quantize_kv_cache_scale: float = 1.0 / 127.0
    int16_kv_cache: bool = False
    int16_kv_cache_scale: float = 1.0 / 32767.0
    local_global_attention: Optional[List[int]] = None
    # Replace eager MOEFeedForward modules with the
    # `llama::quantized_moe_ffn` portable-runtime custom op.
    use_moe_quantized_op: bool = False
    use_ring_kv_cache: bool = True

    def __post_init__(self):
        self._validate_attention_sink()
        self.validate_kv_cache()

    def validate_kv_cache(self):  # noqa: C901
        """Validate cache settings after construction or CLI configuration."""
        if self.quantize_kv_cache and not self.use_kv_cache:
            raise ValueError(
                "Cannot quantize the KV cache (quantize_kv_cache) without enabling the KV cache (use_kv_cache)"
            )

        if self.static_quantize_kv_cache and not self.use_kv_cache:
            raise ValueError(
                "Cannot statically quantize the KV cache (static_quantize_kv_cache) without enabling the KV cache (use_kv_cache)"
            )

        if self.int16_kv_cache and not self.use_kv_cache:
            raise ValueError("int16_kv_cache requires use_kv_cache")

        if self.int16_kv_cache and (
            self.quantize_kv_cache or self.static_quantize_kv_cache
        ):
            raise ValueError("int16_kv_cache cannot be combined with an INT8 KV cache")

        if self.int16_kv_cache and self.enable_dynamic_shape:
            raise ValueError("int16_kv_cache requires static export shapes")

        if self.int16_kv_cache and self.use_sdpa_with_kv_cache:
            raise ValueError("int16_kv_cache requires standard tensor cache updates")

        if self.int16_kv_cache and self.local_global_attention:
            raise ValueError("int16_kv_cache does not support local_global_attention")

        if self.int16_kv_cache and self.use_attention_sink:
            raise ValueError("int16_kv_cache does not support use_attention_sink")

        if self.quantize_kv_cache and self.static_quantize_kv_cache:
            raise ValueError(
                "Cannot enable both dynamic quantized KV cache (quantize_kv_cache) and static quantized KV cache (static_quantize_kv_cache)"
            )

        if self.static_quantize_kv_cache and self.enable_dynamic_shape:
            raise ValueError(
                "static_quantize_kv_cache requires static export shapes (enable_dynamic_shape=False)"
            )

        if self.static_quantize_kv_cache and self.local_global_attention:
            raise ValueError(
                "static_quantize_kv_cache does not support local_global_attention"
            )

        if self.static_quantize_kv_cache and self.use_attention_sink:
            raise ValueError(
                "static_quantize_kv_cache does not support use_attention_sink"
            )

        if (
            not math.isfinite(self.static_quantize_kv_cache_scale)
            or self.static_quantize_kv_cache_scale <= 0
        ):
            raise ValueError(
                "static_quantize_kv_cache_scale must be finite and positive"
            )

        if (
            not math.isfinite(self.int16_kv_cache_scale)
            or self.int16_kv_cache_scale <= 0
        ):
            raise ValueError("int16_kv_cache_scale must be finite and positive")

        if self.local_global_attention and not self.use_kv_cache:
            raise ValueError(
                "Cannot use local_global_attention without enabling the KV cache (use_kv_cache)"
            )

    def _validate_attention_sink(self):
        if self.use_attention_sink:
            attention_sink_params = self.use_attention_sink.split(",")
            if len(attention_sink_params) != 2:
                raise ValueError(
                    "The value of use_attention_sink must be structured like '<sink_size>,<window_size>'"
                )
            if self.quantize_kv_cache and int(attention_sink_params[0]) > 0:
                raise ValueError("quantize_kv_cache needs an attention sink size of 0")


################################################################################
################################ ExportConfig ##################################
################################################################################


@dataclass
class ExportConfig:
    """
    Configures properties relevant to the export process.

    Attributes:
        max_seq_length: Maximum number of tokens in one call.
        max_context_length: Maximum of context for the model to remember.
        output_dir: Output dir to save the exported .pte file to.
        output_name: File name to override the exported .pte file.
        so_library: Shared library to specify custom quantized operators.
        export_only: Whether to stop right after torch.export() and
            just save the exported .pt2 graph file.
        foundation_weights_file: place the foundation weights of the model into
            a separate file, external to the PTE. Pass the file name here.
        lora_weights_file: place the lora weights of the model into a
            separate file, external to the PTE. Pass the file name here.
    """

    max_seq_length: int = 128
    max_context_length: int = 128
    output_dir: str = "."
    output_name: Optional[str] = None
    so_library: Optional[str] = None
    export_only: bool = False
    foundation_weights_file: Optional[str] = None
    lora_weights_file: Optional[str] = None

    def __post_init__(self):
        if self.max_context_length < self.max_seq_length:
            raise ValueError(
                f"max_context_length of {self.max_context_length} cannot be shorter than max_seq_length of {self.max_seq_length}"
            )


################################################################################
################################# DebugConfig ##################################
################################################################################


@dataclass
class DebugConfig:
    """
    Configures options to debug the export process.

    Attributes:
        profile_memory: Whether to generate a chrome trace of activation memory
            for intermediate tensors.
        profile_path: Use cProfile to profile the export. Results are saved to
            profile_path as an html file.
        generate_etrecord: Whether to generate an ETRecord debug artifact.
        generate_full_logits: Whether to keep the full logits, potentially useful
            for debugging purposes. Kept off by default to save memory.
        verbose: Whether to log the export process verbosely (log level >= INFO).
    """

    profile_memory: bool = False
    profile_path: Optional[str] = None
    generate_etrecord: bool = False
    generate_full_logits: bool = False
    verbose: bool = False


################################################################################
############################## MultimethodConfig ###########################
################################################################################


@dataclass
class MethodConfig:
    """Configuration for exporting a single method to a .pte file.
    By default, all other fields fall back to the default configs in
    the yaml file.

    Attributes:
        method_name: Name of the method to export.
        lora_config: Optional LoRA configuration.
        export_seq_len: Sequence length of example inputs used during
            torch.export tracing. Controls which graph path is captured, e.g.
            prefill vs decode, or for YOCO, where all layers run for decode
            but not prefill. When unset, uses the model's default input length.
    """

    method_name: str
    lora_config: Optional[LoraConfig] = None
    export_seq_len: Optional[int] = None


@dataclass
class MultimethodConfig:
    """Configuration for exporting multiple methods to a single .pte file.

    Holds a list of method configs, as well as global options that apply
    across all methods.

    Attributes:
        methods: List of MethodConfig objects with method name and config
            for each method.
        share_mutable_buffers: Whether to share mutable buffers across methods.
            If True, sets all mutable buffers to mem_id=2. Mutable buffers with
            the same FQN (fully qualified name) will have the same offset.

    Example:
        MultimethodConfig(methods=[
            MethodConfig("forward", lora_config=None),  # base model
            MethodConfig("lora_forward", lora_config=lora_config),  # LoRA variant
        ])
    """

    methods: List[MethodConfig] = field(default_factory=list)
    share_mutable_buffers: bool = False

    @property
    def enabled(self) -> bool:
        """Returns True if multimethod export is configured."""
        return len(self.methods) > 0


################################################################################
############################# QuantizationConfig ###############################
################################################################################


class Pt2eQuantize(str, Enum):
    """
    Type of backend-specific Pt2e quantization strategy to use.

    Pt2e uses a different quantization library that is graph-based
    compared to `qmode`, which is also specified in the QuantizationConfig
    and is source transform-based.
    """

    xnnpack_dynamic = "xnnpack_dynamic"
    xnnpack_dynamic_qc4 = "xnnpack_dynamic_qc4"
    openvino_4wo = "openvino_4wo"
    openvino_8wo = "openvino_8wo"
    qnn_8a8w = "qnn_8a8w"
    qnn_16a16w = "qnn_16a16w"
    qnn_16a4w = "qnn_16a4w"
    coreml_c4w = "coreml_c4w"
    coreml_8a_c8w = "coreml_8a_c8w"
    coreml_8a_c4w = "coreml_8a_c4w"
    coreml_baseline_8a_c8w = "coreml_baseline_8a_c8w"
    coreml_baseline_8a_c4w = "coreml_baseline_8a_c4w"
    vulkan_8w = "vulkan_8w"
    tosa_8a8w = "tosa_8a8w"
    ethosu_8a8w = "ethosu_8a8w"
    ethosu_16a8w = "ethosu_16a8w"
    vgf_8a8w = "vgf_8a8w"
    vgf_16a8w = "vgf_16a8w"


class SpinQuant(str, Enum):
    cuda = "cuda"
    native = "native"


class QuantizeScope(str, Enum):
    full = "full"
    linear = "linear"
    linear_attention = "linear_attention"


@dataclass
class QuantizationConfig:
    """
    Configures how the model should be quantized (PTQ).

    Attributes:
        qmode: Quantization mode using TorchAo, expressed as a string.
            See the __post_init__ validation for available qmode options.
        embedding_quantize: Type of embedding quantization.
            Must be of the format '<bitwidth>,<groupsize>', e.g., '8,1024'.
        pt2e_quantize: Quantization mode using pt2e, which is an alternative
            to TorchAo that uses backend-aware graph mode quantization rather
            than source transformation quantization.
        group_size: Group size for quantization.
        use_spin_quant: Which spin quant mode to use. If unspecified, don't use
            spin quant.
        use_qat: Whether the checkpoint is quantization-awarely trained.
        quantize_scope: Scope for Arm PT2E quantization. "full" quantizes the
            full supported graph, while "linear" limits quantization to
            torch.nn.Linear modules. "linear_attention" also quantizes
            native Ethos-U SDPA through node-finder policies and is configured
            through Hydra, not the legacy CLI.
        attention_activation_bits: Optional native Ethos-U attention override
            for linear_attention scope, configured through Hydra. Linear
            layers retain the main recipe.
        calibration_tasks: Tasks for GPTQ calibration from lm_eval.
        calibration_limit: Number of samples used for calibration from lm_eval.
        calibration_seq_length: Sequence length for GPTQ calibration from lm_eval.
        calibration_data: Prompts use for calibration.
        promote_to_fp32: Promote floating-point weights before source quantization.
        embedding_use_hqq: Optional embedding-only HQQ setting; defaults to use_hqq.
    """

    # Constants.
    QMODE_OPTIONS: ClassVar[List[str]] = [
        "int8",
        "8da4w",
        "8da4w-gptq",
        "4w",
    ]
    AO_QUANT_PATTERNS: ClassVar[List[str]] = [
        r"torchao:8da(\d+)w",
        r"torchao:fpa(\d+)w",
    ]

    qmode: Optional[str] = None
    embedding_quantize: Optional[str] = None
    pt2e_quantize: Optional[Pt2eQuantize] = None
    group_size: Optional[int] = None
    use_spin_quant: Optional[SpinQuant] = None
    use_qat: bool = False
    quantize_scope: QuantizeScope = QuantizeScope.full
    attention_activation_bits: Optional[int] = None
    calibration_tasks: Optional[List[str]] = None
    calibration_limit: Optional[int] = None
    calibration_seq_length: Optional[int] = None
    calibration_data: str = "Once upon a time"
    use_hqq: bool = True
    promote_to_fp32: bool = False
    embedding_use_hqq: Optional[bool] = None

    def __post_init__(self):
        if self.attention_activation_bits is not None and (
            type(self.attention_activation_bits) is not int
            or self.attention_activation_bits not in (8, 16)
        ):
            raise ValueError("attention_activation_bits must be 8, 16, or None")
        if self.qmode:
            self._validate_qmode()

    def _validate_qmode(self) -> None:
        if not self.qmode:
            return

        if self.qmode in self.QMODE_OPTIONS:
            return

        # If qmode is one of these below patterns, this means that we
        # are using ARM-based torchao ops.
        for pattern in self.AO_QUANT_PATTERNS:
            matches = re.findall(pattern, self.qmode)
            if len(matches) == 1:
                return

        raise ValueError(
            f"Got qmode {self.qmode}, but expected one of {self.QMODE_OPTIONS}, or one of the regex patterns {self.AO_QUANT_PATTERNS}."
        )

    def _validate_embedding_quantize(self):
        if len(self.embedding_quantize.split(",")) != 2:
            raise ValueError(
                f'embedding_quantize of {self.embedding_quantize} must follow the following format: "<bitwidth>,<groupsize>"'
            )


################################################################################
############################### BackendConfig ##################################
################################################################################


@dataclass
class XNNPackConfig:
    """
    Configures the XNNPack backend.

    Attributes:
        enabled: :)
        extended_ops: Whether to match more types of ops to delegates to XNNPack.
            On by default; set to False to restrict the delegate to DQLinear.
        enable_bf16: Whether to delegate BF16 ops to XNNPack. The target runtime
            must have hardware support for XNNPACK's BF16 kernels.
    """

    enabled: bool = False
    extended_ops: bool = True
    enable_bf16: bool = False


class CoreMLQuantize(str, Enum):
    b4w = "b4w"
    c4w = "c4w"


class CoreMLComputeUnit(str, Enum):
    cpu_only = "cpu_only"
    cpu_and_gpu = "cpu_and_gpu"
    cpu_and_ne = "cpu_and_ne"
    all = "all"


@dataclass
class CoreMLConfig:
    """
    Configures the CoreML backend.
    """

    enabled: bool = False
    enable_state: bool = False
    preserve_sdpa: bool = False
    quantize: Optional[CoreMLQuantize] = None
    ios: int = 15
    compute_units: CoreMLComputeUnit = CoreMLComputeUnit.cpu_only

    def __post_init__(self):
        if self.ios not in (15, 16, 17, 18):
            raise ValueError(f"Invalid coreml ios version: {self.ios}")


@dataclass
class VulkanConfig:
    """
    Configures the Vulkan backend.
    """

    enabled: bool = False
    force_fp16: bool = False
    alias_buffer_mutations: bool = False
    skip_decode_activation_qparams: bool = False


@dataclass
class QNNConfig:
    """
    Configures the QNN backend.
    """

    enabled: bool = False
    use_sha: bool = False
    soc_model: str = "SM8650"
    use_qnn_sha: bool = False
    optimized_rotation_path: Optional[str] = None
    num_sharding: int = 0


@dataclass
class OpenvinoConfig:
    """
    Configures the QNN backend.
    """

    enabled: bool = False
    device: str = "CPU"
    nncf_compression_group_size: int = 32
    openvino_awq: bool = False
    openvino_scale_estimation: bool = False


@dataclass
class TorchAOKernelsConfig:
    """
    Configures the torchao-kernels backend.
    """

    use_torchao_kernels_linear: bool = False
    use_torchao_kernels_tied_embedding: bool = False


@dataclass
class TosaConfig:
    """
    Configures the TOSA backend.
    """

    enabled: bool = False
    version: str = "TOSA-1.0+INT"


@dataclass
class EthosUConfig:
    """
    Configures the Ethos-U backend through Hydra.

    Experimental delegate_mutable_buffers requires Vela 5.3.0 or a compatible
    development build and firmware built with ETHOSU_PERSISTENT_REGION.
    The default Vela dependency pin does not provide this feature.
    """

    enabled: bool = False
    target: str = "ethos-u85-128"  # Default target, can be overridden.
    memory_mode: str = "default"
    system_config: str = "default"
    extra_flags: List[str] = field(default_factory=list)
    delegate_mutable_buffers: bool = False


class VgfQuantizeScope(str, Enum):
    full = "full"
    linear = "linear"


@dataclass
class VgfConfig:
    """
    Configures the VGF backend.
    """

    enabled: bool = False
    compile_spec: Optional[str] = "TOSA-1.0+INT"
    compiler_flags: List[str] = field(default_factory=list)
    quantize_scope: VgfQuantizeScope = VgfQuantizeScope.full
    alias_buffer_mutations: bool = False


@dataclass
class MLXConfig:
    """
    Configures the MLX backend for Apple Silicon.
    """

    enabled: bool = False


@dataclass
class SamsungConfig:
    """
    Configures the Samsung backend.
    """

    enabled: bool = False
    samsung_chipset: str = "E9965"


@dataclass
class CudaConfig:
    """Experimental CUDA AOTI export for unquantized FP32/BF16 models.

    Unset tuning options retain the backend's platform-specific defaults.
    """

    enabled: bool = False
    max_autotune: Optional[bool] = None
    autotune_at_compile_time: Optional[bool] = None
    cuda_graph_autotune_timing: Optional[bool] = None


@dataclass
class BackendConfig:
    """
    Configures which backends should be used and how the backends
    should be set up.
    """

    xnnpack: XNNPackConfig = field(default_factory=XNNPackConfig)
    coreml: CoreMLConfig = field(default_factory=CoreMLConfig)
    vulkan: VulkanConfig = field(default_factory=VulkanConfig)
    qnn: QNNConfig = field(default_factory=QNNConfig)
    openvino: OpenvinoConfig = field(default_factory=OpenvinoConfig)
    torchao: TorchAOKernelsConfig = field(default_factory=TorchAOKernelsConfig)
    tosa: TosaConfig = field(default_factory=TosaConfig)
    ethosu: EthosUConfig = field(default_factory=EthosUConfig)
    vgf: VgfConfig = field(default_factory=VgfConfig)
    mlx: MLXConfig = field(default_factory=MLXConfig)
    samsung: SamsungConfig = field(default_factory=SamsungConfig)
    cuda: CudaConfig = field(default_factory=CudaConfig)


################################################################################
################################## LlmConfig ###################################
################################################################################


@dataclass
class LlmConfig:
    """
    The overall configuration for customizing the LLM export process.
    """

    base: BaseConfig = field(default_factory=BaseConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    multimethod: MultimethodConfig = field(default_factory=MultimethodConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)

    @property
    def model_identity(self) -> ModelIdentity:
        """Effective model identity derived from the current base selectors."""
        return resolve_model_identity(self.base)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "LlmConfig":  # noqa: C901
        """
        To support legacy purposes, this function converts CLI args from
        argparse to an LlmConfig, which is used by the LLM export process.
        """
        llm_config = LlmConfig(
            base=BaseConfig(
                model_class=(
                    ModelType(args.model)
                    if hasattr(args, "model") and args.model
                    else None
                ),
                model_family=(
                    ModelFamily(args.model_family)
                    if hasattr(args, "model_family") and args.model_family
                    else None
                ),
                model_id=args.model_id if hasattr(args, "model_id") else None,
            )
        )
        if hasattr(args, "params"):
            llm_config.base.params = args.params
        if hasattr(args, "checkpoint"):
            llm_config.base.checkpoint = args.checkpoint
        if hasattr(args, "adapter_checkpoint") and args.adapter_checkpoint:
            if not hasattr(args, "adapter_config") or not args.adapter_config:
                raise ValueError("--adapter_checkpoint requires --adapter_config")
            llm_config.base.lora_config = LoraConfig(
                adapter_checkpoint=args.adapter_checkpoint,
                adapter_config=args.adapter_config,
            )
        if hasattr(args, "tokenizer_path"):
            llm_config.base.tokenizer_path = args.tokenizer_path
        if hasattr(args, "metadata"):
            llm_config.base.metadata = args.metadata
        if hasattr(args, "use_lora"):
            llm_config.base.use_lora = args.use_lora

        # PreqMode settings
        if hasattr(args, "preq_mode") and args.preq_mode:
            llm_config.base.preq_mode = PreqMode(args.preq_mode)
            if hasattr(args, "preq_group_size"):
                llm_config.base.preq_group_size = args.preq_group_size
            if hasattr(args, "preq_embedding_quantize"):
                llm_config.base.preq_embedding_quantize = args.preq_embedding_quantize

        # ModelConfig
        if hasattr(args, "dtype_override"):
            llm_config.model.dtype_override = DtypeOverride(args.dtype_override)
        if hasattr(args, "enable_dynamic_shape"):
            llm_config.model.enable_dynamic_shape = args.enable_dynamic_shape
        if hasattr(args, "use_shared_embedding"):
            llm_config.model.use_shared_embedding = args.use_shared_embedding
        if hasattr(args, "use_sdpa_with_kv_cache"):
            llm_config.model.use_sdpa_with_kv_cache = args.use_sdpa_with_kv_cache
        if hasattr(args, "expand_rope_table"):
            llm_config.model.expand_rope_table = args.expand_rope_table
        if hasattr(args, "use_attention_sink"):
            llm_config.model.use_attention_sink = args.use_attention_sink
        if hasattr(args, "output_prune_map"):
            llm_config.model.output_prune_map = args.output_prune_map
        if hasattr(args, "input_prune_map"):
            llm_config.model.input_prune_map = args.input_prune_map
        if hasattr(args, "use_kv_cache"):
            llm_config.model.use_kv_cache = args.use_kv_cache
        if hasattr(args, "quantize_kv_cache"):
            llm_config.model.quantize_kv_cache = args.quantize_kv_cache
        if hasattr(args, "static_quantize_kv_cache"):
            llm_config.model.static_quantize_kv_cache = args.static_quantize_kv_cache
        if hasattr(args, "static_quantize_kv_cache_per_channel"):
            llm_config.model.static_quantize_kv_cache_per_channel = (
                args.static_quantize_kv_cache_per_channel
            )
        if hasattr(args, "int16_kv_cache"):
            llm_config.model.int16_kv_cache = args.int16_kv_cache
        if hasattr(args, "int16_kv_cache_scale"):
            llm_config.model.int16_kv_cache_scale = args.int16_kv_cache_scale
        if hasattr(args, "static_quantize_kv_cache_scale"):
            llm_config.model.static_quantize_kv_cache_scale = (
                args.static_quantize_kv_cache_scale
            )
        if hasattr(args, "local_global_attention"):
            llm_config.model.local_global_attention = args.local_global_attention
        if hasattr(args, "use_moe_quantized_op"):
            llm_config.model.use_moe_quantized_op = args.use_moe_quantized_op

        # ExportConfig
        if hasattr(args, "max_seq_length"):
            llm_config.export.max_seq_length = args.max_seq_length
        if hasattr(args, "max_context_length"):
            llm_config.export.max_context_length = args.max_context_length
        if hasattr(args, "output_dir"):
            llm_config.export.output_dir = args.output_dir
        if hasattr(args, "output_name"):
            llm_config.export.output_name = args.output_name
        if hasattr(args, "so_library"):
            llm_config.export.so_library = args.so_library
        if hasattr(args, "export_only"):
            llm_config.export.export_only = args.export_only
        if hasattr(args, "foundation_weights_file"):
            llm_config.export.foundation_weights_file = args.foundation_weights_file
        if hasattr(args, "lora_weights_file"):
            llm_config.export.lora_weights_file = args.lora_weights_file

        # QuantizationConfig
        if hasattr(args, "quantization_mode"):
            llm_config.quantization.qmode = args.quantization_mode
        if hasattr(args, "embedding_quantize"):
            llm_config.quantization.embedding_quantize = args.embedding_quantize
        if hasattr(args, "pt2e_quantize") and args.pt2e_quantize:
            llm_config.quantization.pt2e_quantize = Pt2eQuantize(args.pt2e_quantize)
            if llm_config.quantization.pt2e_quantize in (
                Pt2eQuantize.ethosu_8a8w,
                Pt2eQuantize.ethosu_16a8w,
            ):
                raise ValueError("Ethos-U export requires Hydra configuration")
        if (
            hasattr(args, "attention_activation_bits")
            and args.attention_activation_bits is not None
        ):
            raise ValueError("Native Ethos-U attention requires Hydra configuration")
        if hasattr(args, "group_size"):
            llm_config.quantization.group_size = args.group_size
        if hasattr(args, "use_spin_quant") and args.use_spin_quant:
            llm_config.quantization.use_spin_quant = SpinQuant(args.use_spin_quant)
        if hasattr(args, "use_qat"):
            llm_config.quantization.use_qat = args.use_qat
        if hasattr(args, "calibration_tasks"):
            llm_config.quantization.calibration_tasks = args.calibration_tasks
        if hasattr(args, "calibration_limit"):
            llm_config.quantization.calibration_limit = args.calibration_limit
        if hasattr(args, "calibration_seq_length"):
            llm_config.quantization.calibration_seq_length = args.calibration_seq_length
        if hasattr(args, "calibration_data"):
            llm_config.quantization.calibration_data = args.calibration_data

        # BackendConfig - XNNPack
        if hasattr(args, "xnnpack"):
            llm_config.backend.xnnpack.enabled = args.xnnpack
        if hasattr(args, "xnnpack_extended_ops"):
            llm_config.backend.xnnpack.extended_ops = args.xnnpack_extended_ops
        if hasattr(args, "xnnpack_enable_bf16"):
            llm_config.backend.xnnpack.enable_bf16 = args.xnnpack_enable_bf16

        # CoreML
        if hasattr(args, "coreml"):
            llm_config.backend.coreml.enabled = args.coreml
        llm_config.backend.coreml.enable_state = getattr(
            args, "coreml_enable_state", False
        )
        llm_config.backend.coreml.preserve_sdpa = getattr(
            args, "coreml_preserve_sdpa", False
        )
        if hasattr(args, "coreml_quantize") and args.coreml_quantize:
            llm_config.backend.coreml.quantize = CoreMLQuantize(args.coreml_quantize)
        if hasattr(args, "coreml_ios"):
            llm_config.backend.coreml.ios = args.coreml_ios
        if hasattr(args, "coreml_compute_units"):
            llm_config.backend.coreml.compute_units = CoreMLComputeUnit(
                args.coreml_compute_units
            )

        # Vulkan
        if hasattr(args, "vulkan"):
            llm_config.backend.vulkan.enabled = args.vulkan
        if hasattr(args, "vulkan_force_fp16"):
            llm_config.backend.vulkan.force_fp16 = args.vulkan_force_fp16

        # QNN
        if hasattr(args, "qnn"):
            llm_config.backend.qnn.enabled = args.qnn
        if hasattr(args, "use_qnn_sha"):
            llm_config.backend.qnn.use_sha = args.use_qnn_sha
        if hasattr(args, "soc_model"):
            llm_config.backend.qnn.soc_model = args.soc_model
        if hasattr(args, "optimized_rotation_path"):
            llm_config.backend.qnn.optimized_rotation_path = (
                args.optimized_rotation_path
            )
        if hasattr(args, "num_sharding"):
            llm_config.backend.qnn.num_sharding = args.num_sharding

        # MLX - auto-enable use_kv_cache when MLX is enabled
        if hasattr(args, "mlx"):
            llm_config.backend.mlx.enabled = args.mlx
            if args.mlx:
                llm_config.model.use_kv_cache = True

        # Openvino
        if hasattr(args, "openvino"):
            llm_config.backend.openvino.enabled = args.openvino
        if hasattr(args, "openvino_device"):
            llm_config.backend.openvino.device = args.openvino_device
        if hasattr(args, "openvino_awq"):
            llm_config.backend.openvino.openvino_awq = args.openvino_awq
        if hasattr(args, "openvino_scale_estimation"):
            llm_config.backend.openvino.openvino_scale_estimation = (
                args.openvino_scale_estimation
            )
        if hasattr(args, "group_size") and args.group_size:
            llm_config.backend.openvino.nncf_compression_group_size = args.group_size

        # VGF
        if hasattr(args, "vgf"):
            llm_config.backend.vgf.enabled = args.vgf
        if hasattr(args, "vgf_compile_spec"):
            llm_config.backend.vgf.compile_spec = args.vgf_compile_spec
        if hasattr(args, "vgf_quantize_scope") and args.vgf_quantize_scope:
            llm_config.backend.vgf.quantize_scope = VgfQuantizeScope(
                args.vgf_quantize_scope
            )
            llm_config.quantization.quantize_scope = QuantizeScope(
                args.vgf_quantize_scope
            )
        if hasattr(args, "quantize_scope") and args.quantize_scope:
            if hasattr(args, "vgf_quantize_scope") and args.vgf_quantize_scope not in (
                None,
                "full",
                args.quantize_scope,
            ):
                raise ValueError("quantize_scope conflicts with vgf_quantize_scope")
            llm_config.quantization.quantize_scope = QuantizeScope(args.quantize_scope)
            if llm_config.backend.vgf.enabled:
                if args.quantize_scope == "linear_attention":
                    raise ValueError(
                        "VGF does not support linear_attention quantization"
                    )
                llm_config.backend.vgf.quantize_scope = VgfQuantizeScope(
                    args.quantize_scope
                )

        # Samsung
        if hasattr(args, "samsung"):
            llm_config.backend.samsung.enabled = args.samsung
        if hasattr(args, "samsung_chipset"):
            llm_config.backend.samsung.samsung_chipset = args.samsung_chipset

        # TorchAoKernels
        if any(
            hasattr(args, a)
            for a in [
                "use_torchao_kernels",
                "use_torchao_kernels_linear",
                "use_torchao_kernels_tied_embedding",
            ]
        ):
            if hasattr(args, "use_torchao_kernels") and args.use_torchao_kernels:
                # Enable all conversions if torchao_kernels is specified
                llm_config.backend.torchao.use_torchao_kernels_linear = True
                llm_config.backend.torchao.use_torchao_kernels_tied_embedding = True
            else:
                # Otherwise, only enable the conversions that are specified
                llm_config.backend.torchao.use_torchao_kernels_linear = getattr(
                    args, "use_torchao_kernels_linear", False
                )
                llm_config.backend.torchao.use_torchao_kernels_tied_embedding = getattr(
                    args, "use_torchao_kernels_tied_embedding", False
                )

        # DebugConfig
        if hasattr(args, "profile_memory"):
            llm_config.debug.profile_memory = args.profile_memory
        if hasattr(args, "profile_path"):
            llm_config.debug.profile_path = args.profile_path
        if hasattr(args, "generate_etrecord"):
            llm_config.debug.generate_etrecord = args.generate_etrecord
        if hasattr(args, "generate_full_logits"):
            llm_config.debug.generate_full_logits = args.generate_full_logits
        if hasattr(args, "verbose"):
            llm_config.debug.verbose = args.verbose

        return llm_config

    def __post_init__(self):
        self._validate_low_bit()

    def _validate_low_bit(self):
        if not self.quantization.qmode:
            return

        using_lowbit_ops = False
        for pattern in self.quantization.AO_QUANT_PATTERNS:
            matches = re.findall(pattern, self.quantization.qmode)
            if len(matches) == 1:
                using_lowbit_ops = True

        # If we are using Ao's low bit quantization kernels for ARM,
        # we do not want to also be delegating to a CPU backend (XNNPack).
        if using_lowbit_ops and self.backend.xnnpack.enabled:
            raise ValueError(
                "Cannot use low-bit Ao ops (from qmode=torchao:...) while also delegating to XNNPack."
            )

        # Also we can only use shared embeddings if we are using low bit kernels.
        if self.model.use_shared_embedding and not using_lowbit_ops:
            raise ValueError(
                "Can only use shared embeddings with low-bit ops (with qmode=torchao:...)."
            )
