#!/usr/bin/env bash
# Disposable canary compiler profile, scoped to this editable wheel process.
set -euo pipefail
runtime_prefix=${CONDA_PREFIX:?}
export CONDA_AUTO_ACTIVATE_BASE=false
# Leave the existing runtime activation before adding compiler hooks. Those
# hooks will then run normally in this child without leaking to its caller.
set +u
eval "$(conda shell.bash hook)"
[[ "$CONDA_PREFIX" == "$runtime_prefix" ]]
conda deactivate
[[ "${CONDA_PREFIX:-}" != "$runtime_prefix" ]]
conda install -y --freeze-installed --override-channels \
  -c https://repo.anaconda.com/pkgs/main --strict-channel-priority -p "$runtime_prefix" \
  python=3.11.18=hd9cb797_0 libgcc=15.2.0=h69a1729_8 libstdcxx=15.2.0=h39759b7_8 \
  gcc_linux-64=15.2.0=h1ca4c6b_16 gxx_linux-64=15.2.0=h94d4220_16 \
  gcc_impl_linux-64=15.2.0=h36674fd_8 gxx_impl_linux-64=15.2.0=h6e002af_8 \
  libgcc-devel_linux-64=15.2.0=hcb64138_108 libstdcxx-devel_linux-64=15.2.0=hcb64138_108 \
  sysroot_linux-64=2.28=h3108a97_2 binutils_impl_linux-64=2.44=h78f17ca_3
conda activate "$runtime_prefix"
set -u
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cc=$(command -v "${CC:?}")
cxx=$(command -v "${CXX:?}")
[[ "$cc" == "${CONDA_PREFIX}/bin/"* && "$cxx" == "${CONDA_PREFIX}/bin/"* ]]
[[ "$("$cc" -dumpfullversion)" == 15.2.0 && "$("$cxx" -dumpfullversion)" == 15.2.0 ]]
sysroot=$(realpath -e "$("$cxx" -print-sysroot)")
link_lib=$(realpath -e "$("$cxx" -print-file-name=libstdc++.so)")
[[ "$sysroot" == "${CONDA_PREFIX}/"* && "$link_lib" == "${CONDA_PREFIX}/"* ]]
[[ "${CXXFLAGS:-}" == *-fvisibility-inlines-hidden* ]]
python -c 'import sys; assert sys.version_info[:3] == (3, 11, 18); print(sys.version)'
printf '[voxtral-compiler] CC=%s CXX=%s GCC=15.2.0 sysroot=%s libstdc++=%s\n' \
  "$cc" "$cxx" "$sysroot" "$link_lib"
CMAKE_ARGS="${CMAKE_ARGS:+${CMAKE_ARGS} }-DCMAKE_VERBOSE_MAKEFILE=ON -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON -DEXECUTORCH_BUILD_EXTENSION_TRAINING=ON" \
  EXECUTORCH_BUILD_MINIMAL=0 python -m pip install -v --editable . --no-build-isolation --no-deps
