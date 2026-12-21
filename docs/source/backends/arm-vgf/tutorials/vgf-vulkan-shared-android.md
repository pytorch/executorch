# Share a Vulkan device between VGF and Vulkan on Android

Run a mixed ExecuTorch model on an Arm&reg; GPU and check that the VGF and
Vulkan&reg; delegates use the same logical device and queue. Then remove one
piece of device metadata, observe exactly where initialization fails, and
recover without restarting the process.

The [example](https://github.com/pytorch/executorch/tree/main/examples/arm/vgf_vulkan_shared)
uses a small FP32 model so you can check the entire output. Two choices are
independent. **Placement** determines which backend runs each operation.
**Device sharing** determines how those backends obtain their Vulkan resources
when the application loads the model. You can change the second choice without
exporting another program.

## 1. Prepare the host and device

Use a Linux or macOS host with Bash, Python 3.12, a
[source installation of ExecuTorch](https://docs.pytorch.org/executorch/stable/using-executorch-building-from-source.html)
with its submodules, CMake 3.31 or later, Ninja and Git. Install Android
platform-tools and the Android NDK (r28c in this example). Set `ANDROID_NDK`
to the absolute path of the NDK. Use the host Vulkan SDK's `glslc` to compile
shaders.

You need an `arm64-v8a` device with a Vulkan 1.3 or newer driver that
supports tensors and data graphs. A working Vulkan compute app alone does
not establish VGF support. The [device checks](#check-a-device-created-by-your-application)
below also apply to the example. Host emulation layers do not add support to
the phone.

Run the following blocks in order in the same Bash shell, from the root of
your checkout with the Python environment active. Run the setup script once
if you have not completed [VGF setup](vgf-getting-started.md).

```bash
./examples/arm/setup.sh --disable-ethos-u-deps --enable-mlsdk-deps
source examples/arm/arm-scratch/setup_path.sh
command -v glslc
test -f "$ANDROID_NDK/build/cmake/android.toolchain.cmake"
adb devices -l
```

Select a serial marked `device` in the list. Stop if the device is offline
or unauthorized, or if the host tools above are missing.

```bash
read -r -p "Android serial: " ANDROID_SERIAL
export ANDROID_SERIAL
adb -s "$ANDROID_SERIAL" get-state
adb -s "$ANDROID_SERIAL" shell getprop ro.product.cpu.abi
```

## 2. Export the mixed program

The [exporter](https://github.com/pytorch/executorch/blob/main/examples/arm/vgf_vulkan_shared/export.py)
gives VGF first choice and reserves sigmoid for Vulkan using a partitioner
check. This is a deliberate placement decision. The exporter rejects a
different delegate order or any ExecuTorch CPU `KernelCall`.

```bash
OUT="$(mktemp -d "$PWD/cmake-out-shared-android.XXXXXX")"
MODEL="$OUT/model"
python3 -m examples.arm.vgf_vulkan_shared.export --output-dir "$MODEL"
cat "$MODEL/manifest.json"
```

Expect `VgfBackend -> VulkanBackend -> VgfBackend` and `"cpu_kernel_calls": []`.
VGF average-pools the `[1, 3, 8, 8]` input, Vulkan applies sigmoid and VGF
computes `x * x + 0.25`. The output is `[1, 3, 4, 4]`. Keep `input0.bin` and
`expected0.bin` with their `vgf_vulkan_vgf.pte`. The exporter records no
device handle or sharing options in the program.

## 3. Cross-compile the VGF decoder and the runner

Build the VGF decoder for the target ABI. The host Python package supplies
export tools. Linking its host library into an Android binary will fail.
This example uses VGF 0.11.0 to match the
[converter requirements](https://github.com/pytorch/executorch/blob/main/backends/arm/requirements-arm-vgf.txt).
If you already have the matching Android build, set `VGF_ROOT` to its install
prefix and skip the two clones and the decoder build. Keep the `ANDROID` array.

```bash
ANDROID=(
  -G Ninja
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28
  -DANDROID_STL=c++_shared -DCMAKE_BUILD_TYPE=Release
)
VGF_ROOT="$OUT/vgf-install"
git clone --depth 1 --branch v0.11.0 \
  https://github.com/arm/ai-ml-sdk-vgf-library.git "$OUT/vgf"
git clone --depth 1 --branch v25.2.10 \
  https://github.com/google/flatbuffers.git "$OUT/flatbuffers"
cmake -S "$OUT/vgf" -B "$OUT/vgf-build" "${ANDROID[@]}" \
  -DML_SDK_PACKAGE_VERSION=0.11.0 -DML_SDK_VGF_LIB_BUILD_TOOLS=OFF \
  -DFLATBUFFERS_PATH="$OUT/flatbuffers" \
  -DCMAKE_INSTALL_PREFIX="$VGF_ROOT" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$OUT/vgf-build" --target vgf vgf-utils --parallel 4
cmake --install "$OUT/vgf-build"
```

Build both backends into the same example. The shared runtime library gives
the delegates one process-wide device registry. Disable VGF zero-copy I/O
to isolate the sharing behavior.

```bash
test -f "$VGF_ROOT/lib/libvgf.a" && test -f "$VGF_ROOT/include/vgf/decoder.hpp"
BUILD="$OUT/executorch"
cmake -S . -B "$BUILD" "${ANDROID[@]}" \
  -DEXECUTORCH_VGF_ROOT="$VGF_ROOT" -DGLSLC_PATH="$(command -v glslc)" \
  -DEXECUTORCH_BUILD_VGF=ON -DEXECUTORCH_BUILD_VULKAN=ON \
  -DEXECUTORCH_BUILD_VGF_SHARED_EXAMPLE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_XNNPACK=OFF -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF \
  -DEXECUTORCH_ENABLE_LOGGING=ON -DEXECUTORCH_VGF_ZERO_COPY_IO=OFF \
  -DBUILD_SHARED_LIBS=OFF -DEXECUTORCH_VULKAN_SHADER_COMPILE_NTHREADS=4 \
  -DPYTHON_EXECUTABLE="$(command -v python3)" \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$BUILD" --target vgf_vulkan_shared_runner --parallel 4
```

## 4. Deploy and verify

Use the executable and `libexecutorch_vulkan_shared_runtime.so` from the
same build. Use the arm64 `libc++_shared.so` from the same NDK. The VGF
decoder is statically linked. The phone supplies its Vulkan driver.

```bash
RUNNER=$(find "$BUILD" -type f -name vgf_vulkan_shared_runner -print)
RUNTIME=$(find "$BUILD" -type f -name libexecutorch_vulkan_shared_runtime.so -print)
LIBCXX=$(find "$ANDROID_NDK/toolchains/llvm/prebuilt" -type f \
  -path '*/aarch64-linux-android/libc++_shared.so' -print)
D="/data/local/tmp/$(basename "$OUT")"
adb -s "$ANDROID_SERIAL" shell "mkdir '$D'"
adb -s "$ANDROID_SERIAL" push "$RUNNER" "$RUNTIME" "$LIBCXX" \
  "$MODEL/vgf_vulkan_vgf.pte" "$MODEL/input0.bin" "$MODEL/expected0.bin" "$D/"
adb -s "$ANDROID_SERIAL" shell "chmod 755 '$D/vgf_vulkan_shared_runner'"

run_shared_example() {
  adb -s "$ANDROID_SERIAL" shell \
    "cd '$D' && LD_LIBRARY_PATH='$D' ./vgf_vulkan_shared_runner . $1"
}
set -o pipefail
run_shared_example --shared 2>&1 | tee "$OUT/shared.log"
```

Look for two cycles like this one. Handles and numerical errors vary.

```text
Shared VkDevice verified: VGF=0x1234 Vulkan=0x1234
PASS iteration=0 max_abs_error=1.1920929e-07
PASS iteration=1 max_abs_error=1.1920929e-07
PASS iteration=2 max_abs_error=1.1920929e-07
PASS teardown cycle=0 mode=--shared
```

Compare the handles **within** a cycle. The runner checks that the Vulkan
adapter holds the same shared object and `VkDevice` as the VGF owner. That
object also owns access to the queue. An eagerly created default adapter may
have a different device. The runner checks all 48 FP32 values on each of six
forwards and must print teardown for cycles 0 and 1.

The runner overwrites `actual0.bin` on each forward. To check the **last**
result independently against the host's PyTorch reference, run the following.

```bash
adb -s "$ANDROID_SERIAL" pull "$D/actual0.bin" "$OUT/actual0.bin"
python3 - "$OUT" <<'PY'
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
ref = np.frombuffer((root / "model/expected0.bin").read_bytes(), dtype="<f4")
out = np.frombuffer((root / "actual0.bin").read_bytes(), dtype="<f4")
if out.size != 48 or ref.size != 48 or not np.isfinite([out, ref]).all():
    raise ValueError("Expected two sets of 48 finite FP32 values")
np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-5)
print("PASS final output, max_abs =", np.max(np.abs(out - ref)))
PY
```

## 5. Register one device before loading the method

In the [C++ runner](https://github.com/pytorch/executorch/blob/main/examples/arm/vgf_vulkan_shared/runner.cpp),
`run` creates and registers the device before either delegate initializes.
This avoids depending on which delegate the method loader encounters first.
The following example uses the runner's `check` helper and `Registration`
scope guard.

```cpp
vulkan_shared::SharedVulkanRuntimeConfig config;
config.device_name = "vgf-vulkan-e2e";
config.group_id = 7;
config.device_mode = vulkan_shared::SharedDeviceMode::kCreateOnly;
auto prepared = vgf::resolve_vgf_shared_device(config);
if (!prepared.ok()) {
  check(prepared.error(), "VGF-capable shared device creation");
}
Registration registration{
    {config.device_name, config.group_id}, prepared.get()};

executorch::runtime::BackendOptions<3> options;
check(options.set_option("vulkan_shared_device_name", "vgf-vulkan-e2e"), "name");
check(options.set_option("vulkan_shared_group_id", 7), "group");
check(options.set_option("vulkan_shared_device_mode", "lookup_only"), "mode");
executorch::runtime::LoadBackendOptionsMap backend_options;
check(backend_options.set_options("VgfBackend", options.view()), "VGF");
check(backend_options.set_options("VulkanBackend", options.view()), "Vulkan");

executorch::extension::Module module(directory + "/vgf_vulkan_vgf.pte");
check(module.load(backend_options), "Module::load");
check(module.load_method("forward"), "Module::load_method");
```

`kCreateOnly` publishes the owner. Each `lookup_only` request must find
the same name and integer group in that process. Keep the options and their
backing storage alive through method load. Pass the map to `Module::load`
before any call that could implicitly initialize the method.

- **Lifetime.** Keep the registration and the owning references alive while
  any module or adapter uses the device. An external registration needs a
  `lifetime_anchor` that keeps all borrowed Vulkan handles valid.
- **Queue access.** Submit application work through
  `registration.device->with_locked_queue(...)`. Use the `VkQueue` only
  inside the callback. Do not call `forward` while holding the queue lock.
  The lock serializes host access. GPU dependencies still need appropriate
  synchronization. Each delegate retains its own command pool.
- **Teardown.** Stop submissions and complete outstanding work. Destroy the
  modules and adapters, unregister just the key you own, then release the
  owner. The runner declares `Registration` before its consumers so its
  destructor also runs in the correct order on failure.

### Check a device created by your application

The runtime uses global instance-loaded Volk dispatch. Create the device
under the ExecuTorch Vulkan runtime's `VkInstance`. A device belonging to
another instance fails the [VGF compatibility checks](https://github.com/pytorch/executorch/blob/main/backends/arm/runtime/VGFSharedDevice.cpp),
even on the same physical GPU.

For `register_external_device`, report the extensions and features actually
enabled at `vkCreateDevice`. The [required feature predicate](https://github.com/pytorch/executorch/blob/main/backends/arm/runtime/VGFSharedDevice.h)
uses the following field names.

| Requirement | What to check |
| --- | --- |
| API and queue | Vulkan 1.3 or later. The selected queue family has at least one queue and both `VK_QUEUE_COMPUTE_BIT` and `VK_QUEUE_DATA_GRAPH_BIT_ARM`. |
| Enabled extensions | `VK_ARM_tensors`, `VK_ARM_data_graph`, `VK_KHR_maintenance5`, `VK_KHR_deferred_host_operations` |
| Tensors and graphs | `arm_tensors`, `arm_shader_tensor_access`, `arm_data_graph`, `arm_data_graph_shader_module` |
| Arithmetic and storage | `shader_int8`, `shader_int16`, `shader_int64`, `storage_buffer_8bit_access` |
| Execution and memory | `host_query_reset`, `synchronization2`, `maintenance4`, `pipeline_creation_cache_control`, `vulkan_memory_model` |

## 6. Reproduce an incompatible registration and recover

Keep the default export from step 2. In this single-threaded test the runner
first completes three forwards and releases the module. It retains the owner,
unregisters the key and temporarily registers the same handles with just
`arm_data_graph_shader_module` set to `false` in the metadata. The logical
device itself has not changed.

```bash
run_shared_example --check-registration 2>&1 | tee "$OUT/registration.log" &&
  echo "Runner exited successfully"
```

The registry accepts the borrowed entry and `Module::load` succeeds.
During `Module::load_method("forward")` the first VGF delegate checks the
record. Look for **both** the feature diagnostic and the expected error
code in each cycle. Logging prefixes are omitted here.

```text
VGF shared device lacks required ENABLED feature metadata; pre-create a VGF-capable device before loading both delegates
Init failed for backend VgfBackend: 0x30
PASS expected rejection: DelegateInvalidCompatibility (0x30), forwards=0
Recovery with restored registration
```

The runner destroys the failed module and temporary registration, restores
the original owner and loads a fresh module. Each cycle must complete three
more forwards on that owner. Check that the runner exited successfully,
then verify the totals.

```bash
python3 - "$OUT/registration.log" <<'PY'
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text()
for marker, expected in {
    "VGF shared device lacks required ENABLED feature metadata": 2,
    "Init failed for backend VgfBackend: 0x30": 2,
    "PASS expected rejection: DelegateInvalidCompatibility (0x30), forwards=0": 2,
    "Baseline with original registration": 2,
    "Recovery with restored registration": 2,
    "Shared VkDevice verified": 2,
    "PASS iteration=": 12,
    "PASS teardown cycle=0 mode=--check-registration": 1,
    "PASS teardown cycle=1 mode=--check-registration": 1,
}.items():
    if log.count(marker) != expected:
        raise RuntimeError(f"Expected {expected} occurrences of {marker!r}")
print("PASS two rejections, six baseline and six recovery forwards, two teardowns")
PY
```

A successful exercise exits with status zero. A crash, an absent key or a
pipeline creation failure is a different result. If your application sees
this diagnostic, compare its registration with the original device creation
parameters.

- If the feature was enabled, restore the accurate metadata after releasing
  consumers, then reload the method.
- If the feature was never enabled, create a new compatible device. Changing
  a metadata bit cannot enable a Vulkan feature.

## 7. Choose a split for DeiT-Tiny

For a larger example, start from the [DeiT-Tiny model and preprocessing](https://github.com/pytorch/executorch/blob/main/examples/arm/deit_tiny_quantization/experiment.py)
and use its FP32 path. One way to limit backend transitions is to keep all
12 transformer blocks together. With batch size one and a `224 × 224` image,
the intended split is as follows.

| Delegate | Work | Output shape |
| --- | --- | --- |
| VGF | Embed patches, prepend the class token and add positions | `[1, 197, 192]` |
| Vulkan | Execute the 12 transformer blocks and final LayerNorm | `[1, 197, 192]` |
| VGF | Select the class token and apply the classifier | `[1, 1000]` |

Use the [small exporter's partitioner check](https://github.com/pytorch/executorch/blob/main/examples/arm/vgf_vulkan_shared/export.py)
as a pattern. Reserve the `blocks` subtree, the final `norm` and its output
selection for Vulkan. Inspect the lowered graph to confirm the block coverage
and the classifier placement. Three delegate calls alone cannot tell you
where the boundaries fell.

The small runner hardcodes its tensor shapes. In your classifier runner,
use `[1, 3, 224, 224]` input and check all 1,000 finite logits and the top-1
class against eager PyTorch. For example, use `atol=0.001` and `rtol=0.001`
on the logits. Reuse the registration and load options from step 5.
For three images, two load cycles and three forwards per image in each
cycle, expect 18 reference checks per mode. Preserve the logits from each
forward if you also want to compare individual results across modes.

To measure the effect of sharing, use the **same** mixed program and inputs
in two fresh processes. In one, pass the shared options. In the other, call
`module.load()` without options, as the small runner does in `--legacy` mode.
Check the outputs before comparing latency. Warm up each process and time
only synchronous `Module::forward` calls on prepared inputs. For example,
alternate the order over five rounds, with 20 warm-ups and 200 timed calls
per process. Compare the median latency of each pair of processes. Report
method load separately. This example copies intermediate tensors, so sharing the
device does not imply zero-copy exchange or faster inference.

## Troubleshooting and cleanup

| Symptom | Next check |
| --- | --- |
| Android linker cannot find a library | Check both shared libraries, their arm64 ABI and `LD_LIBRARY_PATH` in the device shell. |
| The shared key is missing | Check the spelling and group on both backends, registration order and whether all consumers load the same shared runtime library. |
| VGF rejects the instance or queue | Check the runtime instance and queue family in step 5. |
| A data graph pipeline fails to initialize | Inspect the first driver or VGF error and verify model compatibility. The registration exercise fails earlier. |

Keep the logs and manifest in `$OUT`. Remove only the directory that this
session created on the device.

```bash
if [[ "$D" =~ ^/data/local/tmp/cmake-out-shared-android\.[a-zA-Z0-9]{6}$ ]]; then
  adb -s "$ANDROID_SERIAL" shell "rm -r '$D'"
fi
```
