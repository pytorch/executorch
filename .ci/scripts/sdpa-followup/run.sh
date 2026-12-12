#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

backend="${1:?expected rocm or cuda}"
probe_dir="${2:?expected extracted probe directory}"
work="$(mktemp -d /tmp/et-sdpa-runtime.XXXXXX)"
trap 'rm -rf -- "$work"' EXIT

unset ALL_SECRETS GITHUB_TOKEN GH_TOKEN SECRET_GITHUB_TOKEN
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL

# The checkout action is configured not to persist credentials. Fail closed.
config="$(git config --local --no-includes --name-only --list)"
if [[ "$config" == *extraheader* || "$config" == *credential.helper* ]]; then
  echo 'Unexpected persisted checkout credentials' >&2
  exit 1
fi

unset SCCACHE_BUCKET SCCACHE_MULTILEVEL_CHAIN SCCACHE_SERVER_PORT
export TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE=0
export TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE=0 TORCHINDUCTOR_COMPILE_THREADS=1
export SCCACHE_DIR="$work/sccache" SCCACHE_CONF="$work/sccache.toml"
: > "$SCCACHE_CONF"
export TORCHINDUCTOR_CACHE_DIR="$work/inductor" TRITON_CACHE_DIR="$work/triton"
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONOPTIMIZE=0
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export CUDA_VISIBLE_DEVICES=0

case "$backend" in
  rocm)
    eval "$(conda shell.bash hook)"
    conda create -p "$work/conda" python=3.11 -y
    conda activate "$work/conda"
    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_VISIBLE_DEVICES=0
    unset HSA_OVERRIDE_GFX_VERSION HSA_OVERRIDE_GFX_VERSION_0 TRITON_OVERRIDE_ARCH TRITON_KERNEL_OVERRIDE
    read -r torch_version torchao_version < <(python -c \
      'from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION; print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)')
    torchao_wheel="https://download.pytorch.org/whl/nightly/rocm7.2/torchao-${torchao_version}%2Brocm7.2-cp310-abi3-manylinux_2_28_x86_64.whl"
    python -m pip install "torch==${torch_version}" --index-url https://download.pytorch.org/whl/test/rocm7.2
    python -m pip install -r requirements-dev.txt "$torchao_wheel"
    EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation
    conda install -y -c conda-forge 'libstdcxx-ng>=12'
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${ROCM_PATH}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    ;;
  cuda)
    nvcc_version="$(nvcc --version)"
    printf '%s\n' "$nvcc_version"
    [[ "$nvcc_version" == *'release 13.2,'* ]] || { echo 'Expected CUDA 13.2 toolkit' >&2; exit 1; }
    unset TRITON_OVERRIDE_ARCH TRITON_KERNEL_OVERRIDE
    EXECUTORCH_BUILD_MINIMAL=1 bash ./install_executorch.sh --minimal --editable
    conda install -y -c conda-forge 'libstdcxx-ng>=12'
    export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    ;;
  *) echo "Unknown GPU backend: $backend" >&2; exit 2 ;;
esac

python - "$backend" <<'PY'
import sys
from pathlib import Path

import executorch.backends.cuda.triton.kernels.sdpa_varlen as sdpa
import torch
import torchao
import triton

assert Path(sdpa.__file__).resolve() == Path("backends/cuda/triton/kernels/sdpa_varlen.py").resolve()
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
device = torch.cuda.get_device_properties(0)
target = triton.runtime.driver.active.get_current_target()
if sys.argv[1] == "rocm":
    assert torch.version.hip and torch.version.hip.startswith("7.2."), torch.version.hip
    assert torch.version.cuda is None and "+rocm" in torchao.__version__, torchao.__version__
    arch = device.gcnArchName.split(":", 1)[0]
    assert arch == "gfx950" and device.warp_size == 64, device
    assert arch in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
    assert (target.backend, target.arch) == ("hip", arch), target
else:
    assert torch.version.hip is None and torch.version.cuda == "13.2", torch.__version__
    assert "A10G" in device.name and (device.major, device.minor) == (8, 6), device
    assert (target.backend, target.arch) == ("cuda", 86), target
print(f"target={target} torch={torch.__version__} HIP={torch.version.hip} CUDA={torch.version.cuda} "
      f"torchao={torchao.__version__} triton={triton.__version__}")
PY

case "$backend" in
  rocm)
    timeout --kill-after=10s 300s python -u "$probe_dir/probe_rocm_bf16_decode.py" --expect-arch gfx950 \
      --lengths 512 4096 32768 --batch 1 8 --heads 8:2 32:2 --samples 7 --iters 25
    timeout --kill-after=10s 120s python -u "$probe_dir/probe_rocm_bf16_decode.py" --expect-arch gfx950 \
      --lengths 512 --batch 2 --heads 8:2 --by-segment
    ;;
  cuda)
    timeout --kill-after=10s 180s python -u "$probe_dir/probe_cuda_q4_forced_split.py" --expect-device A10G --repeats 8
    ;;
esac
