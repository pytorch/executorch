---
oncalls: ['ai_infra_mobile_platform']
name: etvk-oss-model-validate-debug-benchmark-profile
description: >
  Use when exporting a model to the ExecuTorch Vulkan backend, or running an
  exported model file (*.pte, *.bpte, *.et) on a device or GPU host — to
  validate correctness, benchmark latency, profile per-op GPU timing, or debug
  export failures and wrong model outputs.
---

# Vulkan Delegate Model Validation / Benchmarking / Profiling

If the ET-VK core reference (`etvk-oss-dev-load`) is not loaded, invoke it first.

## Guides

- [exporting.md](exporting.md) — Export a model and analyze lowering
- [validation.md](validation.md) — Validate model correctness (`.bpte` or real-input comparison)
- [debug_correctness.md](debug_correctness.md) — Debug incorrect model outputs
- [benchmarking.md](benchmarking.md) — Benchmark end-to-end model latency
- [profiling.md](profiling.md) — Profile per-op GPU timing for models

## Runner

All guides run models with `executor_runner`
(`examples/portable/executor_runner/`). It loads `.pte` and `.bpte` files,
verifies bundled outputs, times executions, and writes ETDump traces.

Host (Linux / macOS) build, from the repository root:

```shell
cmake . -Bcmake-out -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_VULKAN=ON \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=ON \
  -DEXECUTORCH_ENABLE_BUNDLE_IO=ON \
  -DEXECUTORCH_ENABLE_LOGGING=ON && \
cmake --build cmake-out -j$(( $(nproc 2>/dev/null || sysctl -n hw.ncpu) + 1 )) \
  --target executor_runner
```

Android build (requires `ANDROID_NDK`):

```shell
cmake . -Bcmake-out-android -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DEXECUTORCH_BUILD_VULKAN=ON \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=ON \
  -DEXECUTORCH_ENABLE_BUNDLE_IO=ON \
  -DEXECUTORCH_ENABLE_LOGGING=ON && \
cmake --build cmake-out-android -j$(( $(nproc 2>/dev/null || sysctl -n hw.ncpu) + 1 )) \
  --target executor_runner
```

- `EXECUTORCH_ENABLE_LOGGING` defaults to off in Release builds; without it the
  runner prints no timings or verification results.
- Add `-DEXECUTORCH_BUILD_DEVTOOLS=ON -DEXECUTORCH_ENABLE_EVENT_TRACER=ON` only
  for profiling builds (see [profiling.md](profiling.md)). Event tracing adds
  per-dispatch overhead; never time a traced build.
- The Vulkan backend links the shared library
  `libexecutorch_vulkan_shared_runtime.so`
  (`<build dir>/backends/vulkan_shared/`). Keep it next to `executor_runner`
  (or on `LD_LIBRARY_PATH`) when running the binary outside the build tree.

Stage on Android:

```shell
DEVICE_DIR=/data/local/tmp/etvk
adb -s $SERIAL shell mkdir -p $DEVICE_DIR
adb -s $SERIAL push cmake-out-android/executor_runner \
  cmake-out-android/backends/vulkan_shared/libexecutorch_vulkan_shared_runtime.so \
  $DEVICE_DIR/
adb -s $SERIAL push ${MODEL_PATH} $DEVICE_DIR/
```

Run on device with `LD_LIBRARY_PATH=$DEVICE_DIR` so the shared runtime is found.
When several sessions share one phone, wrap device work in
`backends/vulkan/tools/android/with_device.sh` (see its header).
