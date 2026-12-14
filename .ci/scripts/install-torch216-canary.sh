#!/usr/bin/env bash
# Branch-only PyTorch 2.16 RC4 canary. Do not promote these test-channel pins.

install_torch216_canary() {
  local backend="$1"
  local torch_index=https://download.pytorch.org/whl/test
  local torch_wheel triton_wheel ao_wheel
  case "$backend" in
    rocm)
      [[ "${ROCM_VERSION:-}" == 10.1 ]] || return 1
      torch_wheel="${torch_index}/rocm10.1/torch-2.16.0%2Brocm10.1-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=6e8220b43c6efe04b35dd83344710d02365547928ebe994983541bf6c1db6d27"
      triton_wheel="${torch_index}/triton_rocm-3.9.0-cp311-cp311-linux_x86_64.whl#sha256=0da0d9c6147b2ccee4f29800cf8dfa62a9a3b09a07f909b92f2caf1a9a421b79"
      ao_wheel="https://download.pytorch.org/whl/nightly/rocm10.1/torchao-0.19.0.dev20261214%2Brocm10.1-py3-none-any.whl#sha256=37297ac118e1aa1cab234f64dbe9451104134aecfd97510aed6ffb79ed1fb865"
      ;;
    cuda)
      torch_wheel="${torch_index}/cu132/torch-2.16.0%2Bcu132-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=7d313e8fe6c887762325657e222e58377ca50f03d6d26c86bb18d5c0fdfbc9d6"
      triton_wheel="${torch_index}/triton-3.9.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl#sha256=6d788964c2bc4707ee4ea7f0659bee9d65c10b9d33798b7b2b8f5ffdd0cda2ee"
      ao_wheel="https://download.pytorch.org/whl/nightly/cu132/torchao-0.19.0.dev20261214%2Bcu132-cp310-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl#sha256=144b747274343eccde12521b60de4a1cc2fa57af2fc52b4198c0fe9e55082f60"
      ;;
    *) return 2 ;;
  esac
  python - <<'PY'
import os
import sys
from importlib.metadata import PackageNotFoundError, version

assert sys.version_info[:2] == (3, 11), sys.version
assert sys.prefix == os.environ.get('CONDA_PREFIX'), 'Use a fresh Python 3.11 conda env'
for name in ('torch', 'torchao', 'triton', 'triton-rocm', 'rocm'):
    try:
        existing = version(name)
    except PackageNotFoundError:
        continue
    raise SystemExit(f'Not a clean canary environment: {name}=={existing}')
PY
  conda install -y -c conda-forge 'libstdcxx-ng>=12'
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [[ "$backend" == rocm ]]; then
    # The image's SDK is in its base Python. Keep dependencies, headers and
    # runtime in the same fresh env as the wheel, not /opt/rocm or base conda.
    python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
      'rocm[libraries,devel,device-all]==10.1.0'
    "${CONDA_PREFIX}/bin/rocm-sdk" init
    ROCM_PATH="$("${CONDA_PREFIX}/bin/rocm-sdk" path --root)"
    ROCM_PATH="$(realpath "$ROCM_PATH")"
    [[ "$ROCM_PATH" == "${CONDA_PREFIX}/"* && -d "$ROCM_PATH/lib" ]] || return 1
    export ROCM_PATH
    export ROCM_HOME="$ROCM_PATH"
    export HIP_PATH="$ROCM_PATH"
    export hip_DIR="$ROCM_PATH/lib/cmake/hip"
    [[ -f "$hip_DIR/hip-config.cmake" ]] || return 1
    export PATH="$ROCM_PATH/bin:$PATH"
    export PYTORCH_ROCM_ARCH=gfx950
    hipcc --version
  fi
  case "$backend" in
    rocm) torch_index+=/rocm10.1 ;;
    cuda) torch_index+=/cu132 ;;
  esac
  python -m pip install --index-url "$torch_index" "$torch_wheel" "$triton_wheel"
  python -m pip install -r requirements-dev.txt "$ao_wheel"
}

verify_torch216_hip_cmake() {
  local cache="$1" found
  found="$(awk -F= '/^hip_DIR:PATH=/ {print substr($0, index($0, "=") + 1)}' "$cache")"
  if [[ -z "$found" || "$(realpath "$found")" != "$(realpath "$hip_DIR")" ]]; then
    echo "Wrong HIP CMake package in $cache (expected $hip_DIR, found $found)" >&2
    return 1
  fi
  echo "[torch216-canary] $cache uses $found"
}
