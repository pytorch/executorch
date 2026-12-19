# ExecuTorch desktop JVM

Desktop/server JVM support for the core ExecuTorch Java API. The
`executorch_jvm` module compiles the shared `Module`, `Tensor`, `EValue`, and
runtime sources from `extension/java` into a Java 17 API jar. Applications also
need the jar's declared runtime dependencies and the native classifier artifact
for their host platform.

The initial desktop native build supports portable-kernel inference through
`Module` on macOS and Linux. LLM, training, and ASR sources are excluded until
their native JNI registrations are included in the desktop build.
`Module.readLogBuffer` returns an empty array on desktop because the in-memory
log buffer is Android-only.

## Native loading

Applications can call `Module.load` directly. No `System.loadLibrary` or
`NativeLoader` setup is required. The desktop facade initializes fbjni's
destructor thread as a daemon, so command-line applications can exit normally
when `main` returns.

`DesktopNativeLoader` finds `natives/<classifier>/` entries on the classpath,
verifies each library against its SHA-256 sidecar, extracts `fbjni` and
`executorch` under their original file names, and loads them in dependency
order. Both libraries use the same per-classloader directory, allowing their
sibling RPATH entries to resolve without absolute build paths. Set
`executorch.jvm.extractionRoot` to override the parent of that directory. On
startup, stale extraction directories belonging to processes that are no longer
running are removed.

When ExecuTorch initializes `NativeLoader`, its delegate loads packaged
ExecuTorch libraries from the native artifact and falls back to
`System.loadLibrary` for unrelated libraries. If an application or another
fbjni-based library already owns `NativeLoader`, ExecuTorch asks that delegate
to load `fbjni`. A failure produces a `NativeLibraryLoadException` explaining
the conflict. Application-owned delegates can interoperate by routing `fbjni`
and `executorch` to `DesktopNativeLoader.loadLibrary` and routing their other
libraries normally. `DesktopNativeLoader` and `NativeLibraryLoadException` are
marked `@Experimental` because this coexistence API may evolve.

## Build and test

Prerequisites: JDK 17 or newer, CMake 3.24 or newer, Ninja or Make, and a
Python environment with PyTorch installed for kernel code generation and model
export. A host `flatc` can be supplied through `FLATC_EXECUTABLE`; otherwise
CMake builds it.

From the repository root:

```bash
export PYTHON_EXECUTABLE=/path/to/python
# Optional: export FLATC_EXECUTABLE=/path/to/flatc
# Optional: BUILD_DIR=/path/to/build; defaults to cmake-out-desktop-jni
BUILD_DIR=cmake-out-desktop-jni
extension/jvm/scripts/build_desktop_native.sh "$BUILD_DIR"
extension/jvm/scripts/package_desktop_natives.sh "$BUILD_DIR"
extension/jvm/smoke/run_smoke.sh "$BUILD_DIR"
```

The packaging script stages the native classifier layout under
`$BUILD_DIR/natives-out`. The smoke script generates `ModuleAdd.pte`, builds the
real API jar, packages those natives into a temporary jar, resolves the declared
runtime dependencies through Gradle, and runs without an application loader
setup or a forced `System.exit`. On macOS and Linux it also checks that both
native libraries load from the extraction directory and none load from the
CMake build tree.

Run the JVM unit tests and formatting check with:

```bash
cd extension/jvm
./gradlew :executorch_jvm:test :executorch_jvm:spotlessCheck
```

## Layout

- `executorch_jvm/`: the core API jar, platform loading facade, native loader,
  and loader and facade unit tests.
- `cmake/`: the host JNI build for macOS and Linux.
- `scripts/`: native build and classifier packaging helpers.
- `smoke/`: a plain Java consumer and its reproducible smoke script.
