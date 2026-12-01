#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Test CUDA/Metal/XNNPACK/Vulkan models end-to-end, optionally exporting artifacts first.

show_help() {
  cat << EOF
Usage: test_model_e2e.sh <device> <hf_model> <quant_name> [model_dir] [mode]

Build and run end-to-end tests for CUDA/Metal/XNNPACK/Vulkan models.

Arguments:
  device      cuda, metal, xnnpack, or vulkan (required)

  hf_model    HuggingFace model ID (required)
              Supported models:
                - mistralai/Voxtral-Mini-3B-2507
                - nvidia/diar_streaming_sortformer_4spk-v2
                - openai/whisper series (whisper-{small, medium, large, large-v2, large-v3, large-v3-turbo})
                - google/gemma-3-4b-it
                - Qwen/Qwen3-0.6B
                - nvidia/parakeet-tdt
                - facebook/dinov2-small-imagenet1k-1-layer
                - mistralai/Voxtral-Mini-4B-Realtime-2602
                - meta-models/Muse-Glimmer-30B-GGUF
                - unsloth/Llama-3.2-1B-Instruct (Vulkan only)
                - microsoft/Phi-4-mini-instruct (Vulkan only)

  quant_name  Quantization type (required)
              Options:
                - non-quantized
                - quantized-int4-tile-packed
                - quantized-int4-weight-only
                - quantized-8da4w (XNNPACK/Vulkan)
                - quantized-8da4w-fp16 (Vulkan only)
                - quantized-8da4w-embedding (Vulkan only)
                - quantized-8da4w-fp16-embedding (Vulkan only)
                - kquant-17gb (Muse Glimmer only)
                - kquant-dynamic (Muse Glimmer only)
                - nvfp4 (Muse Glimmer solo modes only; downloads its GGUF from
                  gabrielcosi/Muse-Glimmer-30B-NVFP4-GGUF at a pinned revision)

  model_dir   Directory containing model artifacts (optional, default: current directory)
              Expected files: model.pte, aoti_cuda_blob.ptd (CUDA only)
              Tokenizers and test files will be downloaded to this directory

  mode        Test mode (optional, default: auto-detect based on model and device)
              Supported modes:
                - vr-streaming: Voxtral Realtime streaming mode
                - vr-offline: Voxtral Realtime offline mode
                - solo-text: Muse Glimmer solo text mode
                - solo-text-batching: Muse Glimmer solo text on the CUDA batching runtime
                - dflash-image-batching: Muse Glimmer DFlash text and image on the CUDA batching runtime
                - dflash-image: Muse Glimmer DFlash vision mode

Environment:
  RUN_EXPORT  Set to 1 to export artifacts with export_model_artifact.sh before testing
  EXECUTORCH_E2E_RUNNER  Executable runner override; skips requirement setup and build

Examples:
  test_model_e2e.sh metal "openai/whisper-small" "non-quantized"
  test_model_e2e.sh cuda "mistralai/Voxtral-Mini-3B-2507" "quantized-int4-tile-packed" "./model_output"
  test_model_e2e.sh cuda "nvidia/diar_streaming_sortformer_4spk-v2" "non-quantized" "./model_output"
  test_model_e2e.sh cuda "nvidia/parakeet-tdt" "non-quantized" "./model_output"
  test_model_e2e.sh xnnpack "nvidia/parakeet-tdt" "quantized-8da4w" "./model_output"
  test_model_e2e.sh metal "mistralai/Voxtral-Mini-4B-Realtime-2602" "non-quantized" "." "vr-streaming"
  test_model_e2e.sh xnnpack "mistralai/Voxtral-Mini-4B-Realtime-2602" "quantized-8da4w" "./model_output" "vr-offline"
  RUN_EXPORT=1 test_model_e2e.sh cuda "meta-models/Muse-Glimmer-30B-GGUF" "kquant-17gb" "./model_output" "solo-text"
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

if [ -z "${2:-}" ]; then
  echo "Error: quant_name argument is required"
  echo "Run with -h or --help for usage information"
  exit 1
fi

set -eux

DEVICE="$1"
HF_MODEL="$2"
QUANT_NAME="$3"
# Download tokenizers, audio, and image files to this directory
MODEL_DIR="${4:-.}"
MODE="${5:-}"

# Locate EXECUTORCH_ROOT from the directory of this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXECUTORCH_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUN_EXPORT="${RUN_EXPORT:-0}"
PREBUILT_RUNNER="${EXECUTORCH_E2E_RUNNER:-}"
if [ -n "$PREBUILT_RUNNER" ]; then
  if [ ! -x "$PREBUILT_RUNNER" ]; then
    echo "Error: EXECUTORCH_E2E_RUNNER is not executable: $PREBUILT_RUNNER"
    exit 1
  fi
  PREBUILT_RUNNER="$(cd "$(dirname "$PREBUILT_RUNNER")" && pwd)/$(basename "$PREBUILT_RUNNER")"
fi
if [ "$RUN_EXPORT" = "1" ]; then
  mkdir -p "$MODEL_DIR"
fi
if [ -d "$MODEL_DIR" ]; then
  MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
fi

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

echo "Testing model: $HF_MODEL (quantization: $QUANT_NAME)"

if [ "$HF_MODEL" = "meta-models/Muse-Glimmer-30B-GGUF" ] && [ "$DEVICE" != "cuda" ]; then
  echo "Error: Muse Glimmer is only supported with the cuda device"
  exit 1
fi

if [ "$RUN_EXPORT" = "1" ]; then
  (
    cd "$EXECUTORCH_ROOT"
    bash "$SCRIPT_DIR/export_model_artifact.sh" "$DEVICE" "$HF_MODEL" "$QUANT_NAME" "$MODEL_DIR" "$MODE"
  )
fi

# Make sure model.pte exists
if [ ! -f "$MODEL_DIR/model.pte" ]; then
  echo "Error: model.pte not found in $MODEL_DIR"
  exit 1
fi
# For CUDA, also check for aoti_cuda_blob.ptd (Metal embeds data in .pte)
if [ "$DEVICE" = "cuda" ] && [ ! -f "$MODEL_DIR/aoti_cuda_blob.ptd" ]; then
  echo "Error: aoti_cuda_blob.ptd not found in $MODEL_DIR"
  exit 1
fi
pushd "$EXECUTORCH_ROOT"

# Determine model configuration based on HF model ID
case "$HF_MODEL" in
  mistralai/Voxtral-Mini-3B-2507)
    MODEL_NAME="voxtral"
    RUNNER_TARGET="voxtral_runner"
    RUNNER_PATH="voxtral"
    EXPECTED_OUTPUT="identity"
    PREPROCESSOR="voxtral_preprocessor.pte"
    TOKENIZER_URL="https://huggingface.co/mistralai/Voxtral-Mini-3B-2507/resolve/main" # @lint-ignore
    TOKENIZER_FILE="tekken.json"
    AUDIO_URL="https://github.com/voxserv/audio_quality_testing_samples/raw/refs/heads/master/testaudio/16000/test01_20s.wav"
    AUDIO_FILE="poem.wav"
    IMAGE_PATH=""
    ;;
  openai/whisper-*)
    MODEL_NAME="${HF_MODEL#openai/}"
    RUNNER_TARGET="whisper_runner"
    RUNNER_PATH="whisper"
    EXPECTED_OUTPUT="Mr. Quilter is the apostle of the middle classes"
    PREPROCESSOR="whisper_preprocessor.pte"
    TOKENIZER_URL="https://huggingface.co/${HF_MODEL}/resolve/main" # @lint-ignore
    TOKENIZER_FILE=""
    AUDIO_URL=""
    AUDIO_FILE="output.wav"
    IMAGE_PATH=""
    ;;
  google/gemma-3-4b-it)
    MODEL_NAME="gemma3"
    RUNNER_TARGET="gemma3_e2e_runner"
    RUNNER_PATH="gemma3"
    EXPECTED_OUTPUT="chip"
    PREPROCESSOR=""
    TOKENIZER_URL="https://huggingface.co/unsloth/gemma-3-4b-it/resolve/main" # @lint-ignore
    TOKENIZER_FILE=""
    AUDIO_URL=""
    AUDIO_FILE=""
    IMAGE_PATH="docs/source/_static/img/et-logo.png"
    ;;
  Qwen/Qwen3-0.6B|unsloth/Llama-3.2-1B-Instruct|microsoft/Phi-4-mini-instruct)
    MODEL_NAME="qwen3"
    RUNNER_TARGET="llama_main"
    RUNNER_PATH="llama"
    EXPECTED_OUTPUT="Paris"
    PREPROCESSOR=""
    TOKENIZER_URL="https://huggingface.co/${HF_MODEL}/resolve/main" # @lint-ignore
    TOKENIZER_FILE=""
    AUDIO_URL=""
    AUDIO_FILE=""
    IMAGE_PATH=""
    if [ "$DEVICE" = "vulkan" ]; then
      MODEL_NAME="vulkan_llm"
      TOKENIZER_FILE="tokenizer.json"
      RUNNER_VARIANTS=""
      IMAGE_URL=""
      EXPECTED_OUTPUT="$(cat "$MODEL_DIR/expected_output.txt")"
      if ! grep -q '[^[:space:]]' "$MODEL_DIR/expected_output.txt"; then
        echo "Error: expected_output.txt must contain an expected answer"
        exit 1
      fi
      test -f "$MODEL_DIR/prompt.txt"
      test -f "$MODEL_DIR/tokenizer.json"
    elif [ "$HF_MODEL" != "Qwen/Qwen3-0.6B" ]; then
      echo "Error: $HF_MODEL is only supported with Vulkan"
      exit 1
    fi
    ;;
  nvidia/parakeet-tdt)
    MODEL_NAME="parakeet"
    RUNNER_TARGET="parakeet_runner"
    RUNNER_PATH="parakeet"
    EXPECTED_OUTPUT="Phoebe"
    PREPROCESSOR=""
    TOKENIZER_URL=""
    TOKENIZER_FILE="tokenizer.model"
    AUDIO_URL="https://dldata-public.s3.us-east-2.amazonaws.com/2086-149220-0033.wav"
    AUDIO_FILE="test_audio.wav"
    IMAGE_PATH=""
    ;;
  nvidia/diar_streaming_sortformer_4spk-v2)
    MODEL_NAME="sortformer"
    RUNNER_TARGET="sortformer_runner"
    RUNNER_PATH="sortformer"
    EXPECTED_OUTPUT="Speaker 1"
    PREPROCESSOR=""
    TOKENIZER_URL=""
    TOKENIZER_FILE=""
    AUDIO_URL="https://github.com/voxserv/audio_quality_testing_samples/raw/refs/heads/master/testaudio/16000/test01_20s.wav"
    AUDIO_FILE="poem.wav"
    IMAGE_PATH=""
    ;;
  facebook/dinov2-small-imagenet1k-1-layer)
    MODEL_NAME="dinov2"
    RUNNER_TARGET="dinov2_runner"
    RUNNER_PATH="dinov2"
    EXPECTED_OUTPUT="Samoyed"
    PREPROCESSOR=""
    TOKENIZER_URL=""
    TOKENIZER_FILE=""
    AUDIO_URL=""
    AUDIO_FILE=""
    IMAGE_URL="https://github.com/pytorch/hub/raw/master/images/dog.jpg"
    IMAGE_PATH=""
    ;;
  mistralai/Voxtral-Mini-4B-Realtime-2602)
    MODEL_NAME="voxtral_realtime"
    RUNNER_TARGET="voxtral_realtime_runner"
    RUNNER_PATH="voxtral_realtime"
    EXPECTED_OUTPUT="Quilter"
    PREPROCESSOR="preprocessor.pte"
    TOKENIZER_URL="https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/resolve/main" # @lint-ignore
    TOKENIZER_FILE="tekken.json"
    AUDIO_URL=""
    AUDIO_FILE="test_audio.wav"
    IMAGE_PATH=""
    ;;
  SocialLocalMobile/Qwen3.5-35B-A3B-HQQ-INT4)
    MODEL_NAME="qwen3_5_moe"
    RUNNER_TARGET="qwen3_5_moe_runner"
    RUNNER_PATH="qwen3_5_moe"
    EXPECTED_OUTPUT="Paris"
    PREPROCESSOR=""
    TOKENIZER_URL=""
    TOKENIZER_FILE="tokenizer.json"
    AUDIO_URL=""
    AUDIO_FILE=""
    IMAGE_PATH=""
    ;;
  unsloth/gemma-4-31B-it-GGUF)
    MODEL_NAME="gemma4_31b"
    RUNNER_TARGET="gemma4_31b_runner"
    RUNNER_PATH="gemma4_31b"
    EXPECTED_OUTPUT="Paris"
    PREPROCESSOR=""
    TOKENIZER_URL=""
    TOKENIZER_FILE="tokenizer.json"
    AUDIO_URL=""
    AUDIO_FILE=""
    IMAGE_PATH=""
    ;;
  meta-models/Muse-Glimmer-30B-GGUF)
    MODEL_NAME="muse_glimmer"
    RUNNER_PATH="muse-glimmer"
    PREPROCESSOR=""
    TOKENIZER_URL="https://huggingface.co/meta-models/Muse-Glimmer-30B/resolve/main" # @lint-ignore
    TOKENIZER_FILE="tokenizer.json"
    AUDIO_URL=""
    AUDIO_FILE=""
    IMAGE_PATH=""
    DFLASH_FLAG=""
    case "$MODE" in
      solo-text)
        RUNNER_TARGET="solo_runner"
        EXPECTED_OUTPUT="Paris"
        IMAGE_URL=""
        ;;
      solo-text-batching)
        RUNNER_PATH="muse-glimmer-batching"
        RUNNER_TARGET="muse_glimmer_batching_runner"
        EXPECTED_OUTPUT="Paris"
        IMAGE_URL=""
        ;;
      dflash-image-batching)
        # Built by `make muse-glimmer-batching-cuda` into its own directory.
        RUNNER_PATH="muse-glimmer-batching"
        RUNNER_TARGET="muse_glimmer_batching_runner"
        DFLASH_FLAG="--dflash"
        EXPECTED_OUTPUT="dog"
        IMAGE_URL="https://github.com/pytorch/hub/raw/master/images/dog.jpg"
        ;;
      dflash-image)
        RUNNER_TARGET="dflash_runner"
        EXPECTED_OUTPUT="dog"
        IMAGE_URL="https://github.com/pytorch/hub/raw/master/images/dog.jpg"
        ;;
      *)
        echo "Error: Muse Glimmer requires mode 'solo-text', 'solo-text-batching', 'dflash-image-batching' or 'dflash-image'"
        exit 1
        ;;
    esac
    ;;
  *)
    echo "Error: Unsupported model '$HF_MODEL'"
    echo "Supported models: mistralai/Voxtral-Mini-3B-2507, mistralai/Voxtral-Mini-4B-Realtime-2602, nvidia/diar_streaming_sortformer_4spk-v2, openai/whisper series (whisper-{small, medium, large, large-v2, large-v3, large-v3-turbo}), google/gemma-3-4b-it, Qwen/Qwen3-0.6B, nvidia/parakeet-tdt, facebook/dinov2-small-imagenet1k-1-layer, SocialLocalMobile/Qwen3.5-35B-A3B-HQQ-INT4, unsloth/gemma-4-31B-it-GGUF, meta-models/Muse-Glimmer-30B-GGUF"
    exit 1
    ;;
esac

if [ "$DEVICE" = "vulkan" ] && [ "$MODEL_NAME" != "vulkan_llm" ]; then
  echo "Error: Unsupported Vulkan model: $HF_MODEL"
  exit 1
fi

if [ -z "$PREBUILT_RUNNER" ]; then
  echo "::group::Setup ExecuTorch Requirements"
  ./install_requirements.sh
  pip list
  echo "::endgroup::"
fi

echo "::group::Prepare $MODEL_NAME Artifacts"


# Download tokenizer files (skip for models that bundle tokenizer in export or do not use one)
if [ "$MODEL_NAME" != "vulkan_llm" ] && [ "$MODEL_NAME" != "parakeet" ] && [ "$MODEL_NAME" != "voxtral_realtime" ] && [ "$MODEL_NAME" != "sortformer" ] && [ "$MODEL_NAME" != "dinov2" ] && [ "$MODEL_NAME" != "qwen3_5_moe" ] && [ "$MODEL_NAME" != "gemma4_31b" ]; then
  if [ "$TOKENIZER_FILE" != "" ]; then
    curl -L --retry 3 --retry-all-errors $TOKENIZER_URL/$TOKENIZER_FILE -o $MODEL_DIR/$TOKENIZER_FILE
  else
    curl -L --retry 3 --retry-all-errors $TOKENIZER_URL/tokenizer.json -o $MODEL_DIR/tokenizer.json
    curl -L --retry 3 --retry-all-errors $TOKENIZER_URL/tokenizer_config.json -o $MODEL_DIR/tokenizer_config.json
    curl -L --retry 3 --retry-all-errors $TOKENIZER_URL/special_tokens_map.json -o $MODEL_DIR/special_tokens_map.json
  fi
fi

# Download test files
if [ "$AUDIO_URL" != "" ]; then
  curl -L --retry 3 --retry-all-errors $AUDIO_URL -o ${MODEL_DIR}/$AUDIO_FILE
elif [[ "$MODEL_NAME" == *whisper* ]] || [ "$MODEL_NAME" = "voxtral_realtime" ]; then
  if ! command -v ffmpeg >/dev/null; then
    if [ "$(uname -s)" = "Linux" ] && command -v apt-get >/dev/null; then
      if [ "$(id -u)" -eq 0 ]; then
        apt-get update
        apt-get install -y --no-install-recommends ffmpeg
      else
        sudo apt-get update
        sudo apt-get install -y --no-install-recommends ffmpeg
      fi
    else
      conda install -y -c conda-forge ffmpeg
    fi
  fi
  pip install datasets soundfile
  pip install torchcodec==0.11.0 --extra-index-url https://download.pytorch.org/whl/test/cpu
  python -c "from datasets import load_dataset;import soundfile as sf;sample = load_dataset('distil-whisper/librispeech_long', 'clean', split='validation')[0]['audio'];sf.write('${MODEL_DIR}/$AUDIO_FILE', sample['array'][:sample['sampling_rate']*30], sample['sampling_rate'])"
fi

# Download test image for vision models
if [ -n "${IMAGE_URL:-}" ]; then
  curl -L --retry 3 --retry-all-errors "$IMAGE_URL" -o "${MODEL_DIR}/test_image.jpg"
fi

ls -al
echo "::endgroup::"

echo "::group::Build $MODEL_NAME Runner"

if [ "$DEVICE" != "cuda" ] && [ "$DEVICE" != "metal" ] && [ "$DEVICE" != "xnnpack" ] && [ "$DEVICE" != "vulkan" ]; then
  echo "Error: Unsupported device '$DEVICE'. Must be 'cuda', 'metal', 'xnnpack', or 'vulkan'."
  exit 1
fi

# Map device to make target (xnnpack uses cpu target which includes XNNPACK)
if [ "$DEVICE" = "xnnpack" ]; then
  MAKE_TARGET="${RUNNER_PATH}-cpu"
else
  MAKE_TARGET="${RUNNER_PATH}-${DEVICE}"
fi
if [ -z "$PREBUILT_RUNNER" ]; then
  make "${MAKE_TARGET}"
fi
echo "::endgroup::"

echo "::group::Run $MODEL_NAME Runner"
set +e
if [ "$DEVICE" = "cuda" ]; then
  export LD_LIBRARY_PATH=/opt/conda/lib:$LD_LIBRARY_PATH
fi

# Build runner command with common arguments
RUNNER_BIN="${PREBUILT_RUNNER:-cmake-out/examples/models/$RUNNER_PATH/$RUNNER_TARGET}"
RUNNER_ARGS="--model_path ${MODEL_DIR}/model.pte --temperature 0"
# Patch absolute libomp install name from some torch nightlies to rpath-based
# lookup so the runner works on macOS images without /opt/llvm-openmp.
if [ "$(uname -s)" = "Darwin" ] && [ -f "$RUNNER_BIN" ]; then
  if otool -L "$RUNNER_BIN" | grep -q "/opt/llvm-openmp/lib/libomp.dylib"; then
    install_name_tool -change /opt/llvm-openmp/lib/libomp.dylib @rpath/libomp.dylib "$RUNNER_BIN"
  fi
fi
# For CUDA, add named data argument (Metal embeds data in .pte).
# Llama runner uses --data_paths, other runners use --data_path.
if [ "$DEVICE" = "cuda" ]; then
  if [ "$RUNNER_PATH" = "llama" ]; then
    RUNNER_ARGS="$RUNNER_ARGS --data_paths ${MODEL_DIR}/aoti_cuda_blob.ptd"
  else
    RUNNER_ARGS="$RUNNER_ARGS --data_path ${MODEL_DIR}/aoti_cuda_blob.ptd"
  fi
fi

# Add model-specific arguments
case "$MODEL_NAME" in
  voxtral)
    RUNNER_ARGS="$RUNNER_ARGS --tokenizer_path ${MODEL_DIR}/$TOKENIZER_FILE --audio_path ${MODEL_DIR}/$AUDIO_FILE --processor_path ${MODEL_DIR}/$PREPROCESSOR"
    ;;
  whisper-*)
    RUNNER_ARGS="$RUNNER_ARGS --tokenizer_path ${MODEL_DIR}/ --audio_path ${MODEL_DIR}/$AUDIO_FILE --processor_path ${MODEL_DIR}/$PREPROCESSOR"
    ;;
  gemma3)
    RUNNER_ARGS="$RUNNER_ARGS --tokenizer_path ${MODEL_DIR}/ --image_path $IMAGE_PATH"
    ;;
  qwen3)
    PROMPT_FILE="${MODEL_DIR}/qwen3_prompt.txt"
    cat > "${PROMPT_FILE}" << 'EOF'
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
EOF
    RUNNER_ARGS="$RUNNER_ARGS --tokenizer_path ${MODEL_DIR}/ --prompt_file ${PROMPT_FILE}"
    ;;
  parakeet)
    RUNNER_ARGS="--model_path ${MODEL_DIR}/model.pte --audio_path ${MODEL_DIR}/$AUDIO_FILE --tokenizer_path ${MODEL_DIR}/$TOKENIZER_FILE"
    # For CUDA, add data_path argument (Metal embeds data in .pte)
    if [ "$DEVICE" = "cuda" ]; then
      RUNNER_ARGS="$RUNNER_ARGS --data_path ${MODEL_DIR}/aoti_cuda_blob.ptd"
    fi
    ;;
  sortformer)
    RUNNER_ARGS="--model_path ${MODEL_DIR}/model.pte --audio_path ${MODEL_DIR}/$AUDIO_FILE"
    if [ "$DEVICE" = "cuda" ]; then
      RUNNER_ARGS="$RUNNER_ARGS --data_path ${MODEL_DIR}/aoti_cuda_blob.ptd"
    fi
    ;;
  dinov2)
    RUNNER_ARGS="--model_path ${MODEL_DIR}/model.pte --image_path ${MODEL_DIR}/test_image.jpg"
    if [ "$DEVICE" = "cuda" ]; then
      RUNNER_ARGS="$RUNNER_ARGS --data_path ${MODEL_DIR}/aoti_cuda_blob.ptd"
    fi
    ;;
  qwen3_5_moe)
    RUNNER_ARGS="$RUNNER_ARGS --tokenizer_path ${MODEL_DIR}/$TOKENIZER_FILE --prompt 'What is the capital of France?' --max_new_tokens 128 --temperature 0 --cuda_graph"
    ;;
  gemma4_31b)
    RUNNER_ARGS="$RUNNER_ARGS --tokenizer_path ${MODEL_DIR}/$TOKENIZER_FILE --prompt 'What is the capital of France?' --max_new_tokens 128 --temperature 0 --cuda_graph"
    ;;
  muse_glimmer)
    PROMPT_FILE="${MODEL_DIR}/muse_glimmer_prompt.txt"
    if [ -z "$IMAGE_URL" ]; then
      printf '%s' '<|start|>user<|message|>What is the capital of France?<|eot|><|start|>assistant' > "$PROMPT_FILE"
    else
      printf '%s' '<|start|>user<|message|>What animal is in this image? <img><|eot|><|start|>assistant' > "$PROMPT_FILE"
    fi
    RUNNER_ARGS="$RUNNER_ARGS --tokenizer_path ${MODEL_DIR}/$TOKENIZER_FILE --prompt_file \"$PROMPT_FILE\" --max_new_tokens 512"
    RUNNER_ARGS="$RUNNER_ARGS --cuda_graph"
    if [ "$RUNNER_TARGET" = "muse_glimmer_batching_runner" ]; then
      # The batching runner goes through ServingRuntime and takes its own flags;
      # pos_embed.bin is read from beside model.pte.
      RUNNER_ARGS="--pte ${MODEL_DIR}/model.pte --data_path ${MODEL_DIR}/aoti_cuda_blob.ptd --tokenizer ${MODEL_DIR}/$TOKENIZER_FILE --prompt \"\$(cat $PROMPT_FILE)\" --max_new_tokens 512 --temperature 0 --max_session_tokens 4096 $DFLASH_FLAG"
    fi
    if [ "$MODE" = "dflash-image" ] || [ "$MODE" = "dflash-image-batching" ]; then
      RUNNER_ARGS="$RUNNER_ARGS --image_path ${MODEL_DIR}/test_image.jpg"
    fi
    ;;
  voxtral_realtime)
    RUNNER_ARGS="--model_path ${MODEL_DIR}/model.pte --tokenizer_path ${MODEL_DIR}/$TOKENIZER_FILE --preprocessor_path ${MODEL_DIR}/$PREPROCESSOR --audio_path ${MODEL_DIR}/$AUDIO_FILE --temperature 0"
    # Add CUDA data path if present
    if [ "$DEVICE" = "cuda" ] && [ -f "${MODEL_DIR}/aoti_cuda_blob.ptd" ]; then
      RUNNER_ARGS="$RUNNER_ARGS --data_path ${MODEL_DIR}/aoti_cuda_blob.ptd"
    fi
    # Determine streaming mode based on MODE parameter
    USE_STREAMING="true"
    if [ "$MODE" = "vr-offline" ]; then
      USE_STREAMING="false"
    fi
    # Add streaming flag if needed
    if [ "$USE_STREAMING" = "true" ]; then
      RUNNER_ARGS="$RUNNER_ARGS --streaming"
    fi
    ;;
esac

# A mode that needs more than one runtime configuration sets RUNNER_VARIANTS to
# a space-separated list of extra args; each is run and validated on its own.
# Everything else runs once with no extra args.
run_and_validate() {
  VARIANT_ARGS="$1"
  if [ -n "$VARIANT_ARGS" ]; then
    echo "--- Runner pass: $VARIANT_ARGS ---"
  fi

  if [ "$MODEL_NAME" = "vulkan_llm" ]; then
    "$RUNNER_BIN" --model_path "$MODEL_DIR/model.pte" \
      --tokenizer_path "$MODEL_DIR/tokenizer.json" --prompt_file "$MODEL_DIR/prompt.txt" \
      --temperature 0 --max_new_tokens 50 \
      > "$MODEL_DIR/runner.stdout" 2> "$MODEL_DIR/runner.stderr" || exit $?
    set -e
    cat "$MODEL_DIR/runner.stdout"
    if ! grep -Fiw -- "$EXPECTED_OUTPUT" "$MODEL_DIR/runner.stdout" > /dev/null; then
      echo "Expected output '$EXPECTED_OUTPUT' not found in output"
      exit 1
    fi
    cp "$MODEL_DIR/runner.stdout" "$MODEL_DIR/response.txt"
    return
  fi

  set +e
  OUTPUT=$(eval $RUNNER_BIN $RUNNER_ARGS $VARIANT_ARGS 2>&1)
  EXIT_CODE=$?
  set -e

  echo "Runner output:"
  echo "$OUTPUT"

  if [ $EXIT_CODE -ne 0 ]; then
    echo "Unexpected exit code: $EXIT_CODE"
    exit $EXIT_CODE
  fi

  # Validate output for models that have expected output
  if [ -n "$EXPECTED_OUTPUT" ]; then
    if ! echo "$OUTPUT" | grep -iq "$EXPECTED_OUTPUT"; then
      echo "Expected output '$EXPECTED_OUTPUT' not found in output"
      exit 1
    else
      echo "Success: '$EXPECTED_OUTPUT' found in output"
    fi
  else
    echo "SUCCESS: Runner completed successfully"
  fi

  # Validate GPU peak memory usage for models with known memory budgets.
  # The runner prints "GPU peak memory usage: XXXX.X MiB" at the end.
  case "$MODEL_NAME" in
    qwen3_5_moe)
      MAX_MEMORY_MIB=20480  # 20 GB — must fit on a single GPU (e.g. 4090)
      PEAK_MEM=$(echo "$OUTPUT" | grep -oP 'GPU peak memory usage: \K[0-9.]+' || true)
      if [ -n "$PEAK_MEM" ]; then
        # Compare as integers (truncate decimals)
        PEAK_MEM_INT=${PEAK_MEM%%.*}
        if [ "$PEAK_MEM_INT" -gt "$MAX_MEMORY_MIB" ]; then
          echo "FAIL: GPU peak memory ${PEAK_MEM} MiB exceeds budget ${MAX_MEMORY_MIB} MiB"
          exit 1
        else
          echo "Success: GPU peak memory ${PEAK_MEM} MiB within budget (max ${MAX_MEMORY_MIB} MiB)"
        fi
      else
        echo "WARNING: GPU peak memory usage not found in output"
      fi
      ;;
  esac
}

if [ -z "${RUNNER_VARIANTS:-}" ]; then
  run_and_validate ""
else
  for VARIANT in $RUNNER_VARIANTS; do
    run_and_validate "$VARIANT"
  done
fi
echo "::endgroup::"

if [ "$DEVICE" = "cuda" ] && [ "$MODEL_NAME" = "muse_glimmer" ] && [ "$RUNNER_TARGET" = "muse_glimmer_batching_runner" ]; then
  echo "::group::Run $MODEL_NAME batching serving smoke"
  # The CI-only correctness tool is not part of the normal serving build.
  bash .ci/scripts/build_muse_glimmer_batching_smoke.sh
  # Concurrent staggered requests through ServingRuntime on the executor.
  cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_smoke \
    --pte "${MODEL_DIR}/model.pte" --data_path "${MODEL_DIR}/aoti_cuda_blob.ptd" \
    --tokenizer "${MODEL_DIR}/$TOKENIZER_FILE" --max_sessions 8 --max_session_tokens 2048 \
    $DFLASH_FLAG \
    --mode requests --requests 5 --prompt_tokens 600 --max_new_tokens 64 --stagger_ms 200

  pip install -r examples/llm_server/python/requirements.txt
  for f in tokenizer_config.json chat_template.jinja; do
    curl -fL --retry 3 --retry-all-errors "$TOKENIZER_URL/$f" -o "$MODEL_DIR/$f"
  done
  PORT=$(python - <<'PY'
import socket

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)
  SERVER_LOG=$(mktemp)
  python -u -m executorch.examples.models.muse_glimmer.serving.serve_batching \
    --backend cuda \
    --worker-bin cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker \
    --model-path "${MODEL_DIR}/model.pte" \
    --data-path "${MODEL_DIR}/aoti_cuda_blob.ptd" \
    --tokenizer-path "${MODEL_DIR}/$TOKENIZER_FILE" \
    --hf-tokenizer "${MODEL_DIR}" \
    --max-context 4096 \
    --prefix-cache-entries 2 \
    $DFLASH_FLAG \
    --host 127.0.0.1 \
    --port "$PORT" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  cleanup_mg_server() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill "$SERVER_PID" 2>/dev/null || true
      wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -f "$SERVER_LOG"
  }
  trap cleanup_mg_server EXIT

  if ! python - "$PORT" "$SERVER_LOG" "${IMAGE_URL:+${MODEL_DIR}/test_image.jpg}" <<'PY'
import base64
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

port, log_path, image_path = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"


def request(path, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read().decode("utf-8")


last = None
for _ in range(600):
    try:
        request("/health")
        break
    except Exception as e:
        last = e
        time.sleep(1)
else:
    print(open(log_path, encoding="utf-8", errors="replace").read())
    raise RuntimeError(f"server did not become healthy: {last}")

body = {
    "model": "muse_glimmer",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 128,
    "temperature": 0,
}
# The second identical request reuses the first one's prompt snapshot.
for attempt in range(2):
    resp = json.loads(request("/v1/chat/completions", body))
    message = resp["choices"][0]["message"]
    text = (message.get("content") or "") + (message.get("reasoning_content") or "")
    if "Paris" not in text:
        raise AssertionError(f"expected Paris in serving response, got: {message!r}")
    details = resp["usage"].get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    print(f"request {attempt}: prompt {resp['usage']['prompt_tokens']} cached {cached}")
if cached == 0:
    raise AssertionError("the repeated request reused no prompt tokens")

stream = request("/v1/chat/completions", dict(body, stream=True))
pieces = []
for line in stream.splitlines():
    if line.startswith("data: ") and line != "data: [DONE]":
        delta = json.loads(line[6:])["choices"][0]["delta"]
        pieces.append((delta.get("content") or "") + (delta.get("reasoning_content") or ""))
if len([p for p in pieces if p]) < 2 or "Paris" not in "".join(pieces):
    raise AssertionError(f"expected Paris streamed in several chunks, got: {pieces!r}")


def answer(payload):
    message = json.loads(request("/v1/chat/completions", payload))["choices"][0]["message"]
    return (message.get("content") or "") + (message.get("reasoning_content") or "")


if image_path:
    with open(image_path, "rb") as f:
        image_url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")
    image_body = {
        "model": "muse_glimmer",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What animal is in this image?"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        "max_tokens": 512,
        "temperature": 0,
    }
    # Image and text requests in flight together share DFlash executor steps.
    with ThreadPoolExecutor(max_workers=3) as pool:
        image_a, text, image_b = pool.map(answer, (image_body, body, image_body))
    for reply in (image_a, image_b):
        if "dog" not in reply.lower():
            raise AssertionError(f"expected dog in image response, got: {reply!r}")
    if "Paris" not in text:
        raise AssertionError(f"expected Paris beside image requests, got: {text!r}")
else:
    # Distinct prompts in flight together share executor steps; each keeps its
    # own answer.
    capitals = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo"}
    questions = [
        dict(body, messages=[{"role": "user", "content": f"What is the capital of {country}?"}])
        for country in capitals
    ]
    with ThreadPoolExecutor(max_workers=len(questions)) as pool:
        replies = list(pool.map(answer, questions))
    for city, reply in zip(capitals.values(), replies):
        if city not in reply:
            raise AssertionError(f"expected {city} among concurrent requests, got: {reply!r}")
print("Muse Glimmer CUDA batching serving smoke passed")
PY
  then
    echo "Muse Glimmer batching serving smoke failed; server log:"
    cat "$SERVER_LOG"
    exit 1
  fi

  cleanup_mg_server
  trap - EXIT
  echo "::endgroup::"
fi

if [ "$DEVICE" = "cuda" ] && [ "$MODEL_NAME" = "qwen3_5_moe" ]; then
  echo "::group::Run $MODEL_NAME OpenAI serving smoke"
  pip install -r examples/llm_server/python/requirements.txt "transformers==5.0.0rc1"
  python -m pip install --no-deps --no-build-isolation --editable . -v

  PORT=$(python - <<'PY'
import socket

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)
  SERVER_LOG=$(mktemp)
  WORKER_BIN="cmake-out/examples/models/qwen3_5_moe/qwen3_5_moe_worker"
  python -u -m executorch.examples.models.qwen3_5_moe.serve \
    --model-path "${MODEL_DIR}/model.pte" \
    --data-path "${MODEL_DIR}/aoti_cuda_blob.ptd" \
    --tokenizer-path "${MODEL_DIR}/tokenizer.json" \
    --hf-tokenizer "${MODEL_DIR}" \
    --model-id qwen3.5-moe \
    --max-context 4096 \
    --max-sessions 2 \
    --no-think \
    --worker-bin "$WORKER_BIN" \
    --host 127.0.0.1 \
    --port "$PORT" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!

  cleanup_qwen_server() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill "$SERVER_PID" 2>/dev/null || true
      wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -f "$SERVER_LOG"
  }
  trap cleanup_qwen_server EXIT

  if ! python - "$PORT" "$SERVER_LOG" <<'PY'
import json
import sys
import time
import urllib.request

port = sys.argv[1]
log_path = sys.argv[2]
base = f"http://127.0.0.1:{port}"


def request(path, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


last = None
for _ in range(180):
    try:
        request("/health")
        break
    except Exception as e:
        last = e
        time.sleep(1)
else:
    print(open(log_path, encoding="utf-8", errors="replace").read())
    raise RuntimeError(f"server did not become healthy: {last}")

models = request("/v1/models")
ids = {m["id"] for m in models["data"]}
if "qwen3.5-moe" not in ids:
    raise AssertionError(f"qwen3.5-moe missing from /v1/models: {ids}")

body = {
    "model": "qwen3.5-moe",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 32,
    "temperature": 0,
}
resp = request("/v1/chat/completions", body)
content = resp["choices"][0]["message"].get("content") or ""
if "Paris" not in content:
    raise AssertionError(f"expected Paris in serving response, got: {content!r}")

print("Qwen3.5-MoE serving smoke passed")
PY
  then
    echo "Qwen3.5-MoE serving smoke failed; server log:"
    cat "$SERVER_LOG"
    exit 1
  fi

  cleanup_qwen_server
  trap - EXIT
  echo "::endgroup::"
fi

popd
