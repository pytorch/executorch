# ExecuTorch desktop JVM

Desktop/server JVM support for the core ExecuTorch Java API. The
`executorch_jvm` module compiles the shared `Module`, `Tensor`, `EValue`, and
runtime sources from `extension/java` into a self-contained API jar.

The initial desktop native build supports portable-kernel inference through
`Module`. LLM, training, and ASR sources are excluded until their native JNI
registrations are included in the desktop build. `Module.readLogBuffer` returns
an empty array on desktop because the in-memory log buffer is Android-only.

## Native loading

Applications can call `Module.load` directly. No `System.loadLibrary` or
`NativeLoader` setup is required.

`DesktopNativeLoader` finds `natives/<classifier>/` entries on the classpath,
verifies each library against its SHA-256 sidecar, extracts `fbjni` and
`executorch` under their original file names, and loads them in dependency
order. Both libraries use the same per-process directory, allowing their
sibling RPATH entries to resolve without absolute build paths. Set
`executorch.jvm.extractionRoot` to override the parent of that directory.

## Build and test

Prerequisites: JDK 17 or newer, CMake 3.24 or newer, Ninja, and a Python
environment with PyTorch installed for kernel code generation. A host `flatc`
can be supplied through `FLATC_EXECUTABLE`; otherwise CMake builds it.

From the repository root:

```bash
export PYTHON_EXECUTABLE=/path/to/python
# Optional: export FLATC_EXECUTABLE=/path/to/flatc
extension/jvm/scripts/build_desktop_native.sh
extension/jvm/scripts/package_desktop_natives.sh
extension/jvm/smoke/run_smoke.sh
```

The packaging script stages the native classifier layout under
`cmake-out-desktop-jni/natives-out`. The smoke script builds the real API jar,
packages those natives into a temporary jar, resolves the declared runtime
dependencies through Gradle, and runs `ModuleAdd.pte`. On macOS it also checks
that both native libraries load from the extraction directory and none load
from the CMake build tree.

Run the JVM unit tests and formatting check with:

```bash
cd extension/jvm
./gradlew :executorch_jvm:test :executorch_jvm:spotlessCheck
```

## Layout

- `executorch_jvm/`: the core API jar, platform loading facade, native loader,
  and loader unit tests.
- `cmake/`: the host JNI build for macOS and Linux.
- `scripts/`: native build and classifier packaging helpers.
- `smoke/`: a plain Java consumer and its checked-in `ModuleAdd.pte` model.
