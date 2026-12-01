#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Export model to CUDA/Metal/XNNPACK/Vulkan format with optional quantization

show_help() {
  cat << EOF
Usage: export_model_artifact.sh <device> <hf_model> [quant_name] [output_dir] [mode]

Export a HuggingFace model to CUDA/Metal/XNNPACK/Vulkan format with optional quantization.

Arguments:
  device       cuda, metal, xnnpack, or vulkan (required)

  hf_model     HuggingFace model ID (required)
               Supported models:
                 - mistralai/Voxtral-Mini-3B-2507
                 - mistralai/Voxtral-Mini-4B-Realtime-2602
                 - openai/whisper series (whisper-{small, medium, large, large-v2, large-v3, large-v3-turbo})
                 - google/gemma-3-4b-it
                 - nvidia/diar_streaming_sortformer_4spk-v2
                 - nvidia/parakeet-tdt
                 - facebook/dinov2-small-imagenet1k-1-layer
                 - meta-models/Muse-Glimmer-30B-GGUF
                 - Qwen/Qwen3-0.6B
                 - unsloth/Llama-3.2-1B-Instruct
                 - microsoft/Phi-4-mini-instruct

  quant_name   Quantization type (optional, default: non-quantized)
               Options:
                 - non-quantized
                 - quantized-int4-tile-packed (CUDA only)
                 - quantized-int4-weight-only (CUDA/Vulkan)
                 - quantized-int4-metal (Metal only)
                 - quantized-8da4w (XNNPACK/Vulkan)
                 - quantized-8da4w-fp16 (Vulkan only)
                 - quantized-8da4w-embedding (Vulkan only)
                 - quantized-8da4w-fp16-embedding (Vulkan only)
                 - kquant-17gb (Muse Glimmer only)
                 - kquant-dynamic (Muse Glimmer only)
                 - nvfp4 (Muse Glimmer solo modes only; downloads its GGUF from
                   gabrielcosi/Muse-Glimmer-30B-NVFP4-GGUF at a pinned revision)

  output_dir   Output directory for artifacts (optional, default: current directory)

  mode         Export mode (optional, default: vr-streaming)
               Supported modes:
                 - vr-streaming: Voxtral Realtime streaming mode
                 - vr-offline: Voxtral Realtime offline mode
                 - solo-text: Muse Glimmer solo text mode
                 - solo-text-batching: Muse Glimmer solo text on the CUDA batching runtime
                 - dflash-image-batching: Muse Glimmer DFlash text and image on the CUDA batching runtime
                 - dflash-image: Muse Glimmer DFlash vision mode

Examples:
  export_model_artifact.sh metal "openai/whisper-small"
  export_model_artifact.sh metal "nvidia/parakeet-tdt" "quantized-int4-metal"
  export_model_artifact.sh metal "mistralai/Voxtral-Mini-4B-Realtime-2602" "quantized-int4-metal"
  export_model_artifact.sh metal "mistralai/Voxtral-Mini-4B-Realtime-2602" "non-quantized" "." "vr-streaming"
  export_model_artifact.sh cuda "mistralai/Voxtral-Mini-3B-2507" "quantized-int4-tile-packed"
  export_model_artifact.sh cuda-windows "nvidia/diar_streaming_sortformer_4spk-v2" "non-quantized" "./output"
  export_model_artifact.sh cuda "google/gemma-3-4b-it" "non-quantized" "./output"
  export_model_artifact.sh cuda "nvidia/parakeet-tdt" "non-quantized" "./output"
  export_model_artifact.sh xnnpack "nvidia/parakeet-tdt" "quantized-8da4w" "./output"
  export_model_artifact.sh xnnpack "mistralai/Voxtral-Mini-4B-Realtime-2602" "quantized-8da4w" "./output"
  export_model_artifact.sh xnnpack "mistralai/Voxtral-Mini-4B-Realtime-2602" "non-quantized" "./output" "vr-offline"
  export_model_artifact.sh cuda "meta-models/Muse-Glimmer-30B-GGUF" "kquant-17gb" "./output" "solo-text"
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  show_help
  exit 0
fi

if [ -z "${1:-}" ]; then
  echo "Error: hf_model argument is required"
  echo "Run with -h or --help for usage information"
  exit 1
fi

# Disable HF Xet storage to avoid stalled downloads on CI runners
export HF_HUB_DISABLE_XET=1

set -eux

DEVICE="$1"
HF_MODEL="$2"
QUANT_NAME="${3:-non-quantized}"
OUTPUT_DIR="${4:-.}"
MODE="${5:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXECUTORCH_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Validate mode if specified
if [ -n "$MODE" ]; then
  case "$MODE" in
    vr-streaming|vr-offline)
      # Voxtral Realtime modes require Voxtral Realtime model
      if [ "$HF_MODEL" != "mistralai/Voxtral-Mini-4B-Realtime-2602" ]; then
        echo "Error: Mode '$MODE' can only be used with Voxtral Realtime model"
        echo "Provided model: $HF_MODEL"
        exit 1
      fi
      ;;
    solo-text|solo-text-batching|dflash-image-batching|dflash-image)
      if [ "$HF_MODEL" != "meta-models/Muse-Glimmer-30B-GGUF" ]; then
        echo "Error: Mode '$MODE' can only be used with Muse Glimmer model"
        echo "Provided model: $HF_MODEL"
        exit 1
      fi
      ;;
    *)
      echo "Error: Unsupported mode '$MODE'"
      echo "Supported modes: vr-streaming, vr-offline, solo-text, solo-text-batching, dflash-image-batching, dflash-image"
      exit 1
      ;;
  esac
fi

case "$DEVICE" in
  cuda)
    ;;
  cuda-windows)
    ;;
  metal)
    ;;
  xnnpack|vulkan)
    ;;
  *)
    echo "Error: Unsupported device '$DEVICE'"
    echo "Supported devices: cuda, cuda-windows, metal, xnnpack, vulkan"
    exit 1
    ;;
esac

CHECKPOINT_SHA256=""
EXPORT_METADATA=""

# Determine model configuration based on HF model ID
case "$HF_MODEL" in
  mistralai/Voxtral-Mini-3B-2507)
    MODEL_NAME="voxtral"
    TASK="multimodal-text-to-text"
    MAX_SEQ_LEN="1024"
    EXTRA_PIP="mistral-common librosa"
    PREPROCESSOR_FEATURE_SIZE="128"
    PREPROCESSOR_OUTPUT="voxtral_preprocessor.pte"
    ;;
  openai/whisper-*)
    MODEL_NAME="whisper"
    TASK="automatic-speech-recognition"
    MAX_SEQ_LEN=""
    EXTRA_PIP="librosa"
    PREPROCESSOR_OUTPUT="whisper_preprocessor.pte"
    if [[ "$HF_MODEL" == *"large-v3"* ]]; then
      PREPROCESSOR_FEATURE_SIZE="128"
    else
      PREPROCESSOR_FEATURE_SIZE="80"
    fi
    ;;
  google/gemma-3-4b-it)
    if [ "$DEVICE" = "metal" ]; then
      echo "Error: Export for device 'metal' is not yet tested for model '$HF_MODEL'"
      exit 1
    fi
    MODEL_NAME="gemma3"
    TASK="multimodal-text-to-text"
    MAX_SEQ_LEN="64"
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  Qwen/Qwen3-0.6B)
    MODEL_NAME="qwen3"
    TASK="text-generation"
    MAX_SEQ_LEN="64"
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    if [ "$DEVICE" = "vulkan" ]; then
      test "$QUANT_NAME" = quantized-8da4w-fp16-embedding
      MODEL_NAME=qwen3_0_6b
      REVISION=c1899de289a04d12100db370d81485cdf75e47ca
      CONVERTER=executorch.examples.models.qwen3.convert_weights
      PARAMS="$EXECUTORCH_ROOT/examples/models/qwen3/config/0_6b_config.json"
      PROMPT=$'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
      EXPECTED_OUTPUT=Paris
    fi
    ;;
  unsloth/Llama-3.2-1B-Instruct)
    if [ "$DEVICE" != "vulkan" ]; then
      echo "Error: $HF_MODEL is only supported with Vulkan"
      exit 1
    fi
    MODEL_NAME=llama3_2
    REVISION=5a8abab4a5d6f164389b1079fb721cfab8d7126c
    CONVERTER=executorch.examples.models.llama.convert_weights
    CHECKPOINT_SHA256=1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f
    EXPORT_METADATA='{"append_eos_to_prompt":0,"get_bos_id":128000,"get_eos_ids":[128009,128001]}'
    PROMPT=$'<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat is the capital of France?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
    EXPECTED_OUTPUT="The capital of France is Paris"
    ;;
  microsoft/Phi-4-mini-instruct)
    if [ "$DEVICE" != "vulkan" ]; then
      echo "Error: $HF_MODEL is only supported with Vulkan"
      exit 1
    fi
    test "$QUANT_NAME" = quantized-8da4w-embedding
    MODEL_NAME=phi_4_mini
    REVISION=cfbefacb99257ffa30c83adab238a50856ac3083
    CONVERTER=executorch.examples.models.phi_4_mini.convert_weights
    PARAMS="$EXECUTORCH_ROOT/examples/models/phi_4_mini/config/config.json"
    PROMPT=$'<|user|>\nWhat is the capital of France?<|end|>\n<|assistant|>\n'
    EXPECTED_OUTPUT="The capital of France is Paris"
    ;;
  nvidia/parakeet-tdt)
    MODEL_NAME="parakeet"
    TASK=""
    MAX_SEQ_LEN=""
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  nvidia/diar_streaming_sortformer_4spk-v2)
    MODEL_NAME="sortformer"
    TASK=""
    MAX_SEQ_LEN=""
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  facebook/dinov2-small-imagenet1k-1-layer)
    MODEL_NAME="dinov2"
    TASK=""
    MAX_SEQ_LEN=""
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  mistralai/Voxtral-Mini-4B-Realtime-2602)
    MODEL_NAME="voxtral_realtime"
    TASK=""
    MAX_SEQ_LEN=""
    EXTRA_PIP="mistral-common librosa"
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  SocialLocalMobile/Qwen3.5-35B-A3B-HQQ-INT4)
    MODEL_NAME="qwen3_5_moe"
    TASK=""
    MAX_SEQ_LEN=""
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  unsloth/gemma-4-31B-it-GGUF)
    MODEL_NAME="gemma4_31b"
    TASK=""
    MAX_SEQ_LEN=""
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  meta-models/Muse-Glimmer-30B-GGUF)
    MODEL_NAME="muse_glimmer"
    TASK=""
    MAX_SEQ_LEN=""
    EXTRA_PIP=""
    PREPROCESSOR_FEATURE_SIZE=""
    PREPROCESSOR_OUTPUT=""
    ;;
  *)
    echo "Error: Unsupported model '$HF_MODEL'"
    echo "Supported models: mistralai/Voxtral-Mini-3B-2507, mistralai/Voxtral-Mini-4B-Realtime-2602, openai/whisper-{small, medium, large, large-v2, large-v3, large-v3-turbo}, google/gemma-3-4b-it, Qwen/Qwen3-0.6B, nvidia/diar_streaming_sortformer_4spk-v2, nvidia/parakeet-tdt, facebook/dinov2-small-imagenet1k-1-layer, SocialLocalMobile/Qwen3.5-35B-A3B-HQQ-INT4, unsloth/gemma-4-31B-it-GGUF, meta-models/Muse-Glimmer-30B-GGUF"
    exit 1
    ;;
esac

QMODE=8da4w
FORCE_FP16=false
EMBEDDING_QUANTIZE=""

# Determine quantization args based on quant name
case "$QUANT_NAME" in
  non-quantized)
    EXTRA_ARGS=""
    ;;
  quantized-int4-tile-packed)
    if [ "$DEVICE" = "metal" ]; then
      echo "Error: Metal backend does not support quantization '$QUANT_NAME'"
      exit 1
    fi
    EXTRA_ARGS="--qlinear 4w --qlinear_encoder 4w --qlinear_packing_format tile_packed_to_4d --qlinear_encoder_packing_format tile_packed_to_4d"
    ;;
  quantized-int4-weight-only)
    if [ "$DEVICE" = "metal" ]; then
      echo "Error: Metal backend does not support quantization '$QUANT_NAME'"
      exit 1
    fi
    EXTRA_ARGS="--qlinear_encoder 4w"
    QMODE=4w
    ;;
  quantized-int4-metal)
    if [ "$DEVICE" != "metal" ]; then
      echo "Error: Quantization '$QUANT_NAME' only supported on Metal backend"
      exit 1
    fi
    EXTRA_ARGS="--qlinear fpa4w --qlinear_encoder fpa4w"
    ;;
  quantized-8da4w)
    if [ "$DEVICE" != "xnnpack" ] && [ "$DEVICE" != "vulkan" ]; then
      echo "Error: quantized-8da4w is only supported with xnnpack or vulkan device"
      exit 1
    fi
    EXTRA_ARGS="--qlinear 8da4w --qlinear_group_size 32 --qlinear_encoder 8da4w --qlinear_encoder_group_size 32"
    ;;
  quantized-8da4w-fp16|quantized-8da4w-embedding|quantized-8da4w-fp16-embedding)
    if [ "$DEVICE" != "vulkan" ]; then
      echo "Error: Quantization '$QUANT_NAME' is only supported with Vulkan"
      exit 1
    fi
    case "$QUANT_NAME" in
      *-fp16*) FORCE_FP16=true ;;
    esac
    case "$QUANT_NAME" in
      *-embedding) EMBEDDING_QUANTIZE=4,64 ;;
    esac
    EXTRA_ARGS=""
    ;;
  kquant-17gb|kquant-dynamic|nvfp4)
    if [ "$HF_MODEL" != "meta-models/Muse-Glimmer-30B-GGUF" ]; then
      echo "Error: Quantization '$QUANT_NAME' can only be used with Muse Glimmer model"
      echo "Provided model: $HF_MODEL"
      exit 1
    fi
    EXTRA_ARGS=""
    ;;
  *)
    echo "Error: Unsupported quantization '$QUANT_NAME'"
    echo "Supported quantizations: non-quantized, quantized-int4-tile-packed, quantized-int4-weight-only, quantized-int4-metal, quantized-8da4w, kquant-17gb, kquant-dynamic, nvfp4"
    exit 1
    ;;
esac

if [ "$MODEL_NAME" = "muse_glimmer" ]; then
  if [ "$DEVICE" != "cuda" ]; then
    echo "Error: Muse Glimmer is only supported with the cuda device"
    exit 1
  fi
  if [ "$QUANT_NAME" != "kquant-17gb" ] && [ "$QUANT_NAME" != "kquant-dynamic" ] && [ "$QUANT_NAME" != "nvfp4" ]; then
    echo "Error: Muse Glimmer requires quantization 'kquant-17gb', 'kquant-dynamic' or 'nvfp4'"
    exit 1
  fi
  if [ "$QUANT_NAME" = "nvfp4" ] && [ "$MODE" != "solo-text" ] && [ "$MODE" != "solo-text-batching" ]; then
    echo "Error: The NVFP4 Muse Glimmer checkpoint is only exported in mode 'solo-text' or 'solo-text-batching'"
    exit 1
  fi
  if [ "$MODE" != "solo-text" ] && [ "$MODE" != "solo-text-batching" ] && [ "$MODE" != "dflash-image-batching" ] && [ "$MODE" != "dflash-image" ]; then
    echo "Error: Muse Glimmer requires mode 'solo-text', 'solo-text-batching', 'dflash-image-batching' or 'dflash-image'"
    exit 1
  fi
fi

if [ "$DEVICE" = "vulkan" ]; then
  case "$MODEL_NAME" in
    qwen3_0_6b|llama3_2|phi_4_mini) ;;
    *) echo "Error: Unsupported Vulkan model: $HF_MODEL"; exit 1 ;;
  esac
  case "$QUANT_NAME" in
    quantized-8da4w|quantized-8da4w-fp16|quantized-8da4w-embedding|quantized-8da4w-fp16-embedding|quantized-int4-weight-only) ;;
    *) echo "Error: Unsupported Vulkan quantization: $QUANT_NAME"; exit 1 ;;
  esac
  mkdir -p "$OUTPUT_DIR"
  OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
  (
    cd "$EXECUTORCH_ROOT"
    MAX_SIZE_MIB=""
    if [ "$MODEL_NAME" = "llama3_2" ] && [ -n "$EMBEDDING_QUANTIZE" ]; then MAX_SIZE_MIB=770; fi
    HASH_ARGS=(--metadata-path "$OUTPUT_DIR/metadata.json")
    if [ -n "${CHECKPOINT_SHA256:-}" ]; then HASH_ARGS+=(--expected-sha256 "$CHECKPOINT_SHA256"); fi
    python - "$OUTPUT_DIR" "$HF_MODEL" "$REVISION" "$QUANT_NAME" "$QMODE" "$FORCE_FP16" \
      "$EMBEDDING_QUANTIZE" "$MAX_SIZE_MIB" "$PROMPT" "$EXPECTED_OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

output, model, revision, variant, qmode, fp16, embedding, size, prompt, expected = sys.argv[1:]
metadata = {
    "model": model, "revision": revision, "variant": variant, "quantization": qmode,
    "group_size": 64, "embedding_quantize": embedding, "dtype": "fp32",
    "vulkan_force_fp16": fp16 == "true", "max_seq_length": 2048, "max_context_length": 2048,
    "use_kv_cache": True, "use_sdpa_with_kv_cache": True, "max_size_mib": int(size) if size else None,
    "prompt": prompt, "expected": expected, "temperature": 0, "max_new_tokens": 50,
}
if model == "unsloth/Llama-3.2-1B-Instruct":
    metadata["original_model"] = "meta-llama/Llama-3.2-1B-Instruct"
output = Path(output)
(output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
(output / "prompt.txt").write_text(prompt)
(output / "expected_output.txt").write_text(expected + "\n")
PY
    SNAPSHOT=$(python -m executorch.examples.models.llama.hf_download snapshot "$HF_MODEL" \
      --revision "$REVISION" "${HASH_ARGS[@]}" \
      2> "$OUTPUT_DIR/download.log")
    cp "$SNAPSHOT/tokenizer.json" "$SNAPSHOT/tokenizer_config.json" "$OUTPUT_DIR/"
    VULKAN_CHECKPOINT_DIR=$(mktemp -d "${RUNNER_TEMP:-/tmp}/vulkan_llm_XXXXXX")
    trap 'rm -rf "$VULKAN_CHECKPOINT_DIR"' EXIT
    CONVERT_ARGS=("$SNAPSHOT" "$VULKAN_CHECKPOINT_DIR/checkpoint.pth")
    if [ "$MODEL_NAME" = "llama3_2" ]; then
      PARAMS="$OUTPUT_DIR/params.json"
      CONVERT_ARGS=(hf-to-meta "${CONVERT_ARGS[@]}" --params-output "$PARAMS")
    fi
    python -m "$CONVERTER" "${CONVERT_ARGS[@]}" > "$OUTPUT_DIR/convert.log" 2>&1
    VULKAN_EXPORT_ARGS=(
      "base.model_class=$MODEL_NAME" "base.checkpoint=\"$VULKAN_CHECKPOINT_DIR/checkpoint.pth\""
      "base.params=\"$PARAMS\"" "base.tokenizer_path=\"$OUTPUT_DIR/tokenizer.json\""
      model.dtype_override=fp32 model.use_kv_cache=true model.use_sdpa_with_kv_cache=true
      model.enable_dynamic_shape=true backend.vulkan.enabled=true "backend.vulkan.force_fp16=$FORCE_FP16"
      "quantization.qmode=$QMODE" quantization.group_size=64
      export.max_seq_length=2048 export.max_context_length=2048
      "export.output_dir=\"$OUTPUT_DIR\"" "export.output_name=\"$OUTPUT_DIR/model.pte\"" debug.verbose=true
    )
    if [ -n "$EMBEDDING_QUANTIZE" ]; then
      VULKAN_EXPORT_ARGS+=("quantization.embedding_quantize=\"$EMBEDDING_QUANTIZE\"")
    fi
    if [ -n "${EXPORT_METADATA:-}" ]; then VULKAN_EXPORT_ARGS+=("base.metadata='$EXPORT_METADATA'"); fi
    rm -f "$OUTPUT_DIR/model.pte"
    python -m extension.llm.export.export_llm "${VULKAN_EXPORT_ARGS[@]}" > "$OUTPUT_DIR/export.log" 2>&1
    test -f "$OUTPUT_DIR/model.pte"
    python - "$OUTPUT_DIR/model.pte" "$QMODE" "$EMBEDDING_QUANTIZE" "$MAX_SIZE_MIB" <<'PY'
import sys
from executorch.backends.vulkan.test.utils import verify_vulkan_llm_pte

verify_vulkan_llm_pte(sys.argv[1], sys.argv[2], bool(sys.argv[3]), int(sys.argv[4]) if sys.argv[4] else None)
PY
  )
  exit 0
fi

# Downloads and compiler caches go in scratch dirs outside OUTPUT_DIR because the CI job
# templates upload OUTPUT_DIR even when the job fails. A failed export also empties
# OUTPUT_DIR, but only if it started out empty, so a local run with output_dir=. cannot
# delete the checkout. Scratch goes under RUNNER_TEMP, which the runner wipes between
# jobs, with a fallback for containers where RUNNER_TEMP is not writable.
LOCAL_MODEL_DIR=$(mktemp -d "${RUNNER_TEMP:-/tmp}/model_XXXXXX" 2>/dev/null || mktemp -d)
SCRATCH_DIRS=("$LOCAL_MODEL_DIR")
OUTPUT_DIR_WAS_EMPTY=0
[ -n "$(ls -A -- "$OUTPUT_DIR" 2>/dev/null)" ] || OUTPUT_DIR_WAS_EMPTY=1
cleanup() {
  local rc=$?
  set +e
  rm -rf "${SCRATCH_DIRS[@]}"
  if [ "$rc" -ne 0 ] && [ "$OUTPUT_DIR_WAS_EMPTY" = 1 ] && [ -d "$OUTPUT_DIR" ]; then
    echo "Export failed with exit code $rc; removing partial output from ${OUTPUT_DIR}"
    (cd -- "$OUTPUT_DIR" && find . -mindepth 1 -delete)
  fi
}
trap cleanup EXIT

echo "::group::Export $MODEL_NAME"

if [ -n "$EXTRA_PIP" ]; then
  pip install $EXTRA_PIP
fi
pip list

# Parakeet uses a custom export script
if [ "$MODEL_NAME" = "parakeet" ]; then
  pip install -r examples/models/parakeet/install_requirements.txt

  # Set dtype based on backend (XNNPACK uses fp32, CUDA/Metal use bf16)
  if [ "$DEVICE" = "xnnpack" ]; then
    DTYPE_ARG=""
  else
    DTYPE_ARG="--dtype bf16"
  fi

  python -m executorch.examples.models.parakeet.export_parakeet_tdt \
      --backend "$DEVICE" \
      --output-dir "${OUTPUT_DIR}" \
      ${DTYPE_ARG} \
      ${EXTRA_ARGS}

  test -f "${OUTPUT_DIR}/model.pte"
  # CUDA saves named data to separate .ptd file, Metal embeds in .pte
  if [ "$DEVICE" = "cuda" ]; then
    test -f "${OUTPUT_DIR}/aoti_cuda_blob.ptd"
  fi
  test -f "${OUTPUT_DIR}/tokenizer.model"
  ls -al "${OUTPUT_DIR}"
  echo "::endgroup::"
  exit 0
fi

# Sortformer uses a custom export script
if [ "$MODEL_NAME" = "sortformer" ]; then
  if [ "$QUANT_NAME" != "non-quantized" ]; then
    echo "Error: Sortformer currently supports only non-quantized export"
    exit 1
  fi

  pip install -r examples/models/sortformer/install_requirements.txt

  SORTFORMER_BACKEND="$DEVICE"
  if [ "$DEVICE" = "cuda-windows" ]; then
    SORTFORMER_BACKEND="cuda-windows"
  elif [ "$DEVICE" = "cuda" ]; then
    SORTFORMER_BACKEND="cuda"
  elif [ "$DEVICE" = "xnnpack" ]; then
    SORTFORMER_BACKEND="xnnpack"
  else
    SORTFORMER_BACKEND="portable"
  fi

  python -m executorch.examples.models.sortformer.export_sortformer \
      --hf-model "${HF_MODEL}" \
      --backend "${SORTFORMER_BACKEND}" \
      --output-dir "${OUTPUT_DIR}"

  test -f "${OUTPUT_DIR}/sortformer.pte"
  mv "${OUTPUT_DIR}/sortformer.pte" "${OUTPUT_DIR}/model.pte"
  # CUDA saves named data to separate .ptd file, XNNPACK/portable do not.
  if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "cuda-windows" ]; then
    test -f "${OUTPUT_DIR}/aoti_cuda_blob.ptd"
  fi
  ls -al "${OUTPUT_DIR}"
  echo "::endgroup::"
  exit 0
fi

# DINOv2 uses a custom export script
if [ "$MODEL_NAME" = "dinov2" ]; then
  pip install -r examples/models/dinov2/install_requirements.txt

  python -m executorch.examples.models.dinov2.export_dinov2 \
      --backend "$DEVICE" \
      --output-dir "${OUTPUT_DIR}"

  test -f "${OUTPUT_DIR}/model.pte"
  if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "cuda-windows" ]; then
    test -f "${OUTPUT_DIR}/aoti_cuda_blob.ptd"
  fi
  ls -al "${OUTPUT_DIR}"
  echo "::endgroup::"
  exit 0
fi

# Voxtral Realtime uses a custom export script
if [ "$MODEL_NAME" = "voxtral_realtime" ]; then
  pip install safetensors huggingface_hub

  # Download model weights outside OUTPUT_DIR to avoid uploading on failure (requires HF_TOKEN for gated model)
  python -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_MODEL}', local_dir='${LOCAL_MODEL_DIR}')"

  # Per-component quantization flags
  VR_QUANT_ARGS=""
  VR_DTYPE_ARGS=""
  if [ "$QUANT_NAME" = "quantized-8da4w" ]; then
    VR_QUANT_ARGS="--qlinear-encoder 8da4w --qlinear 8da4w --qlinear-group-size 32 --qembedding 8w"
  elif [ "$QUANT_NAME" = "quantized-int4-metal" ]; then
    VR_QUANT_ARGS="--qlinear-encoder fpa4w --qlinear fpa4w"
    VR_DTYPE_ARGS="--dtype bf16"
  elif [ "$QUANT_NAME" = "quantized-int4-tile-packed" ]; then
    VR_QUANT_ARGS="--qlinear-encoder 4w --qlinear-encoder-packing-format tile_packed_to_4d --qlinear 4w --qlinear-packing-format tile_packed_to_4d --qembedding 8w"
    VR_DTYPE_ARGS="--dtype bf16"
  fi

  # Determine streaming mode based on MODE parameter
  USE_STREAMING="true"
  if [ "$MODE" = "vr-offline" ]; then
    USE_STREAMING="false"
  fi

  # Configure export and preprocessor based on streaming mode
  STREAMING_ARG=""
  PREPROCESSOR_ARGS="--feature_size 128 --output_file ${OUTPUT_DIR}/preprocessor.pte"
  if [ "$USE_STREAMING" = "true" ]; then
    STREAMING_ARG="--streaming --sliding-window 2048"
    PREPROCESSOR_ARGS="$PREPROCESSOR_ARGS --streaming"
  else
    PREPROCESSOR_ARGS="$PREPROCESSOR_ARGS --stack_output --max_audio_len 300"
  fi

  python -m executorch.examples.models.voxtral_realtime.export_voxtral_rt \
      --model-path "$LOCAL_MODEL_DIR" \
      --backend "$DEVICE" \
      ${STREAMING_ARG} \
      --output-dir "${OUTPUT_DIR}" \
      ${VR_QUANT_ARGS} \
      ${VR_DTYPE_ARGS}

  # Export preprocessor
  python -m executorch.extension.audio.mel_spectrogram ${PREPROCESSOR_ARGS}

  test -f "${OUTPUT_DIR}/model.pte"
  test -f "${OUTPUT_DIR}/preprocessor.pte"
  if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "cuda-windows" ]; then
    test -f "${OUTPUT_DIR}/aoti_cuda_blob.ptd"
  fi
  # Copy tokenizer from downloaded model weights
  cp "$LOCAL_MODEL_DIR/tekken.json" "${OUTPUT_DIR}/tekken.json"
  ls -al "${OUTPUT_DIR}"
  echo "::endgroup::"
  exit 0
fi

# Qwen 3.5 MoE uses a prequantized checkpoint and custom export script
if [ "$MODEL_NAME" = "qwen3_5_moe" ]; then
  pip install safetensors huggingface_hub
  pip install -r examples/models/qwen3_5_moe/requirements.txt

  INDUCTOR_CACHE=$(mktemp -d "${RUNNER_TEMP:-/tmp}/inductor_cache_XXXXXX")
  INDUCTOR_TMPDIR=$(mktemp -d "${RUNNER_TEMP:-/tmp}/tmpdir_XXXXXX")
  SCRATCH_DIRS+=("$INDUCTOR_CACHE" "$INDUCTOR_TMPDIR")

  # Download prequantized model outside OUTPUT_DIR to avoid uploading on failure
  python -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_MODEL}', local_dir='${LOCAL_MODEL_DIR}')"

  # Sanity check: run inference on the prequantized model
  echo "::group::Inference sanity check"
  python -m executorch.examples.models.qwen3_5_moe.inference \
      --prequantized "$LOCAL_MODEL_DIR" \
      --prompt "What is the capital of France?" \
      --max-new-tokens 32 \
      --temperature 0 \
      --no-compile
  echo "::endgroup::"

  # Copy tokenizer files for the runner and model-specific serving launcher.
  cp "$LOCAL_MODEL_DIR/tokenizer.json" "${OUTPUT_DIR}/tokenizer.json"
  cp "$LOCAL_MODEL_DIR/tokenizer_config.json" "${OUTPUT_DIR}/tokenizer_config.json"

  # Export to .pte/.ptd (short cache dir avoids objcopy symbol length issues)
  echo "::group::Export"
  EXPORT_LOG=$(mktemp)
  TMPDIR="$INDUCTOR_TMPDIR" \
  TORCHINDUCTOR_CACHE_DIR="$INDUCTOR_CACHE" \
  python -m executorch.examples.models.qwen3_5_moe.export \
      --prequantized "$LOCAL_MODEL_DIR" \
      --output-dir "${OUTPUT_DIR}" \
      --dense-prefill dequant \
      --moe-activation-dtype int8 2>&1 | tee "$EXPORT_LOG"
  EXPORT_RC=${PIPESTATUS[0]}
  echo "::endgroup::"

  if [ "$EXPORT_RC" -ne 0 ]; then
    echo "ERROR: Qwen3.5 MoE export failed (exit $EXPORT_RC)"
    rm -f "$EXPORT_LOG"
    exit "$EXPORT_RC"
  fi

  # Gate peak GPU memory so we keep the export viable on consumer GPUs
  # (e.g. RTX 4090 with 24 GB). The export script prints a machine-
  # parseable marker line "EXPORT_GPU_PEAK_MEMORY_MB: <float>".
  # Max autotune makes the peak vary by about 160 MB between runs of the same
  # commit, so the budget needs headroom above the highest value we see or the
  # gate rejects an export that did not actually grow.
  EXPORT_GPU_PEAK_MB_LIMIT="${EXPORT_GPU_PEAK_MB_LIMIT:-21504}"
  PEAK_LINE=$(grep -E '^EXPORT_GPU_PEAK_MEMORY_MB:' "$EXPORT_LOG" | tail -1)
  rm -f "$EXPORT_LOG"
  if [ -z "$PEAK_LINE" ]; then
    echo "ERROR: export did not emit EXPORT_GPU_PEAK_MEMORY_MB marker; cannot enforce GPU memory budget"
    exit 1
  fi
  PEAK_MB=$(echo "$PEAK_LINE" | awk '{print $2}')
  echo "Export GPU peak memory: ${PEAK_MB} MB (limit ${EXPORT_GPU_PEAK_MB_LIMIT} MB)"
  if awk -v p="$PEAK_MB" -v l="$EXPORT_GPU_PEAK_MB_LIMIT" 'BEGIN{exit !(p>l)}'; then
    echo "ERROR: export exceeded GPU memory budget (${PEAK_MB} MB > ${EXPORT_GPU_PEAK_MB_LIMIT} MB)"
    echo "       — this would prevent the model from being exported on a 24 GB consumer GPU."
    exit 1
  fi

  test -f "${OUTPUT_DIR}/model.pte"
  test -f "${OUTPUT_DIR}/aoti_cuda_blob.ptd"
  ls -al "${OUTPUT_DIR}"

  exit 0
fi

# Muse Glimmer: download the selected GGUFs and export the requested CUDA configuration.
if [ "$MODEL_NAME" = "muse_glimmer" ]; then
  pip install safetensors huggingface_hub gguf

  INDUCTOR_CACHE=$(mktemp -d "${RUNNER_TEMP:-/tmp}/inductor_cache_XXXXXX")
  INDUCTOR_TMPDIR=$(mktemp -d "${RUNNER_TEMP:-/tmp}/tmpdir_XXXXXX")
  SCRATCH_DIRS+=("$INDUCTOR_CACHE" "$INDUCTOR_TMPDIR")

  GGUF_REPO="$HF_MODEL"
  GGUF_REVISION=""
  NVFP4_ARGS=""
  case "$QUANT_NAME" in
    kquant-17gb)
      TARGET_GGUF_FILE="Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
      ;;
    nvfp4)
      # NVFP4 weights with Q8_0 embedding/lm_head and an NVFP4 KV cache. The
      # attention projections use MXFP8 activations only with native FP4
      # (SM120); elsewhere prefill uses BF16 activations and decode the faster
      # of the W4A16 and INT8-activation W4A8 GEMVs.
      GGUF_REPO="gabrielcosi/Muse-Glimmer-30B-NVFP4-GGUF"
      GGUF_REVISION="ba4a88a32e448e340651689ae49a7ebc233631b1"
      TARGET_GGUF_FILE="Muse-Glimmer-30B-NVFP4-Q8_0.gguf"
      NVFP4_ARGS="--kv-cache-dtype nvfp4 --nvfp4-attn-act mxfp8"
      ;;
    kquant-dynamic)
      TARGET_GGUF_FILE="Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf"
      ;;
  esac

  python -c "from huggingface_hub import hf_hub_download; hf_hub_download('${GGUF_REPO}', '${TARGET_GGUF_FILE}', revision='${GGUF_REVISION}' or None, local_dir='${LOCAL_MODEL_DIR}')"
  TARGET_GGUF_PATH="${LOCAL_MODEL_DIR}/${TARGET_GGUF_FILE}"

  echo "::group::Export"
  case "$MODE" in
    solo-text|solo-text-batching)
      OFFGRAPH_FLAG=""
      if [ "$MODE" = "solo-text-batching" ]; then
        # A private history of up to 4096 tokens per sequence, for the 10
        # sessions the serving smoke holds (4 requests, 2 prefix snapshots and
        # 4 capture rows). forward_1 and forward_4 cover static single and
        # multi-session decode, forward_others the steps of up to 2048 tokens;
        # each is its own AOTI compile and autotune on the 11-vCPU runner.
        OFFGRAPH_FLAG="--use-offgraph-kv-cache --kv-layout sequence --max-kv-seqs 10 --max-seq-len 4096 --max-step-tokens 2048 --forward-sizes 1,4"
      fi
      EXPORT_START_SECONDS=$SECONDS
      TMPDIR="$INDUCTOR_TMPDIR" \
      TORCHINDUCTOR_CACHE_DIR="$INDUCTOR_CACHE" \
      python -m executorch.examples.models.muse_glimmer.export.export_solo \
          --gguf "$TARGET_GGUF_PATH" \
          --backend cuda \
          $NVFP4_ARGS \
          $OFFGRAPH_FLAG \
          --output-dir "${OUTPUT_DIR}"
      ;;
    dflash-image|dflash-image-batching)
      DRAFT_GGUF_FILE="dflash-Muse-Glimmer-30B-Q4_K_M.gguf"
      MMPROJ_GGUF_FILE="mmproj-Muse-Glimmer-30B-Q4_K_M.gguf"
      python -c "from huggingface_hub import hf_hub_download; hf_hub_download('${HF_MODEL}', '${DRAFT_GGUF_FILE}', local_dir='${LOCAL_MODEL_DIR}')"
      python -c "from huggingface_hub import hf_hub_download; hf_hub_download('${HF_MODEL}', '${MMPROJ_GGUF_FILE}', local_dir='${LOCAL_MODEL_DIR}')"
      # The off-graph cache exports the batching methods the CUDA DFlash
      # executor drives, plus the vision encoder and forward_from_embeddings.
      OFFGRAPH_FLAG=""
      if [ "$MODE" = "dflash-image-batching" ]; then
        # Every static forward_{N} and draft_forward_{N} is its own AOTI
        # compile and autotune, which the 11-vCPU runner cannot fit in the job
        # timeout at the default sizes. These still cover static and dynamic
        # target steps and multi-owner drafting and verification.
        OFFGRAPH_FLAG="--use-offgraph-kv-cache --forward-sizes 1,4 --max-draft-owners 2"
      fi
      EXPORT_START_SECONDS=$SECONDS
      PYTHONUNBUFFERED=1 \
      TMPDIR="$INDUCTOR_TMPDIR" \
      TORCHINDUCTOR_CACHE_DIR="$INDUCTOR_CACHE" \
      python -m executorch.examples.models.muse_glimmer.export.export_dflash \
          --target-gguf "$TARGET_GGUF_PATH" \
          --draft-gguf "${LOCAL_MODEL_DIR}/${DRAFT_GGUF_FILE}" \
          --mmproj "${LOCAL_MODEL_DIR}/${MMPROJ_GGUF_FILE}" \
          --backend cuda \
          $OFFGRAPH_FLAG \
          --output-dir "${OUTPUT_DIR}"
      ;;
    *)
      echo "Error: Muse Glimmer requires mode 'solo-text', 'solo-text-batching', 'dflash-image-batching' or 'dflash-image'"
      exit 1
      ;;
  esac
  EXPORT_DURATION_SECONDS=$((SECONDS - EXPORT_START_SECONDS))
  EXPORT_DURATION_MINUTES=$(awk -v seconds="$EXPORT_DURATION_SECONDS" 'BEGIN {printf "%.2f", seconds / 60}')
  echo "Muse Glimmer took ${EXPORT_DURATION_MINUTES} minutes to export."
  echo "::endgroup::"

  test -f "${OUTPUT_DIR}/model.pte"
  test -f "${OUTPUT_DIR}/aoti_cuda_blob.ptd"
  if [ "$MODE" = "dflash-image" ] || [ "$MODE" = "dflash-image-batching" ]; then
    test -f "${OUTPUT_DIR}/pos_embed.bin"
  fi
  ls -al "${OUTPUT_DIR}"

  exit 0
fi

# Gemma 4 31B: download the Q4_K_M GGUF and export via the GGUF loader
if [ "$MODEL_NAME" = "gemma4_31b" ]; then
  pip install safetensors huggingface_hub gguf

  INDUCTOR_CACHE=$(mktemp -d "${RUNNER_TEMP:-/tmp}/inductor_cache_XXXXXX")
  INDUCTOR_TMPDIR=$(mktemp -d "${RUNNER_TEMP:-/tmp}/tmpdir_XXXXXX")
  SCRATCH_DIRS+=("$INDUCTOR_CACHE" "$INDUCTOR_TMPDIR")

  # Download GGUF + tokenizer outside OUTPUT_DIR to avoid uploading on failure.
  # The unsloth GGUF repo ships the .gguf but no tokenizer.json, so the tokenizer
  # is fetched from the (non-GGUF) unsloth/gemma-4-31B-it repo.
  GGUF_FILE="gemma-4-31B-it-Q4_K_M.gguf"
  python -c "from huggingface_hub import hf_hub_download; hf_hub_download('unsloth/gemma-4-31B-it-GGUF', '${GGUF_FILE}', local_dir='${LOCAL_MODEL_DIR}')"
  python -c "from huggingface_hub import hf_hub_download; hf_hub_download('unsloth/gemma-4-31B-it', 'tokenizer.json', local_dir='${LOCAL_MODEL_DIR}')"
  GGUF_PATH="${LOCAL_MODEL_DIR}/${GGUF_FILE}"

  # Sanity check: run inference on the GGUF model
  echo "::group::Inference sanity check"
  INFERENCE_OUTPUT=$(python -m executorch.examples.models.gemma4_31b.inference \
      --gguf "$GGUF_PATH" \
      --tokenizer-path "${LOCAL_MODEL_DIR}/tokenizer.json" \
      --prompt "What is the capital of France?" \
      --max-new-tokens 32 \
      --temperature 0 \
      --no-compile 2>&1)
  echo "$INFERENCE_OUTPUT"
  if ! echo "$INFERENCE_OUTPUT" | grep -q "Paris"; then
    echo "ERROR: Inference sanity check failed — expected 'Paris' in output"
    exit 1
  fi
  echo "::endgroup::"

  # Copy tokenizer for the runner
  cp "${LOCAL_MODEL_DIR}/tokenizer.json" "${OUTPUT_DIR}/tokenizer.json"

  # Export to .pte/.ptd (short cache dir avoids objcopy symbol length issues)
  echo "::group::Export"
  TMPDIR="$INDUCTOR_TMPDIR" \
  TORCHINDUCTOR_CACHE_DIR="$INDUCTOR_CACHE" \
  python -m executorch.examples.models.gemma4_31b.export \
      --gguf "$GGUF_PATH" \
      --output-dir "${OUTPUT_DIR}"
  echo "::endgroup::"

  test -f "${OUTPUT_DIR}/model.pte"
  test -f "${OUTPUT_DIR}/aoti_cuda_blob.ptd"
  ls -al "${OUTPUT_DIR}"

  exit 0
fi

MAX_SEQ_LEN_ARG=""
if [ -n "$MAX_SEQ_LEN" ]; then
  MAX_SEQ_LEN_ARG="--max_seq_len $MAX_SEQ_LEN"
fi

DEVICE_ARG=""
if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "cuda-windows" ]; then
  DEVICE_ARG="--device cuda:0"
elif [ "$DEVICE" = "metal" ]; then
  DEVICE_ARG="--device mps"
fi

optimum-cli export executorch \
    --model "$HF_MODEL" \
    --task "$TASK" \
    --recipe "$DEVICE" \
    --dtype bfloat16 \
    ${DEVICE_ARG} \
    ${MAX_SEQ_LEN_ARG} \
    ${EXTRA_ARGS} \
    --output_dir ./

if [ -n "$PREPROCESSOR_OUTPUT" ]; then
  python -m executorch.extension.audio.mel_spectrogram \
      --feature_size $PREPROCESSOR_FEATURE_SIZE \
      --stack_output \
      --max_audio_len 300 \
      --output_file $PREPROCESSOR_OUTPUT
fi

# Determine blob file name - cuda and cuda-windows both use aoti_cuda_blob.ptd
if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "cuda-windows" ]; then
  BLOB_FILE="aoti_cuda_blob.ptd"
else
  BLOB_FILE="aoti_${DEVICE}_blob.ptd"
fi

test -f model.pte
# CUDA saves named data to separate .ptd file, Metal embeds in .pte
if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "cuda-windows" ]; then
  test -f $BLOB_FILE
fi
if [ -n "$PREPROCESSOR_OUTPUT" ]; then
  test -f $PREPROCESSOR_OUTPUT
fi
echo "::endgroup::"

echo "::group::Store $MODEL_NAME Artifacts"
mkdir -p "${OUTPUT_DIR}"
mv model.pte "${OUTPUT_DIR}/"
# CUDA saves named data to separate .ptd file, Metal embeds in .pte
if [ "$DEVICE" = "cuda" ] || [ "$DEVICE" = "cuda-windows" ]; then
  mv $BLOB_FILE "${OUTPUT_DIR}/"
fi
if [ -n "$PREPROCESSOR_OUTPUT" ]; then
  mv $PREPROCESSOR_OUTPUT "${OUTPUT_DIR}/"
fi
ls -al "${OUTPUT_DIR}"
echo "::endgroup::"
