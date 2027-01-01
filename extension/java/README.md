# ExecuTorch shared Java/Kotlin sources

This directory holds the **platform-neutral** Kotlin API sources
(`Module`, `Tensor`, `EValue`, `DType`, `LlmModule`, `AsrModule`, training,
…) that are shared by every Java-platform artifact.

## How the sources are consumed

These sources are **not** published as their own artifact. Each platform
build compiles them directly into its own, self-contained artifact by
referencing this directory as an additional source root:

- **Android** (`extension/android/executorch_android`) adds
  `../../java/src/main/java` via `java.srcDirs`, so the shipping AAR embeds
  the shared classes directly with no new transitive dependency, an unchanged
  bytecode target (Java 11), and an unchanged manifest. Android-only facades
  are compiled from the Android module.
- **Desktop JVM** (`extension/jvm/executorch_jvm`) compiles the core sources
  into its own jar. It substitutes a desktop `ExecuTorchRuntime` implementation
  that loads natives lazily while Android retains the original JNI contract.
  LLM, training, and ASR sources are excluded until the desktop native build
  registers their JNI methods.

## Contract for sources in this directory

1. **No platform APIs.** Sources here must not import `android.*`,
   `androidx.*`, `java.awt.*`, or any other platform-specific API. The only
   permitted dependencies are the JDK, the Kotlin standard library, fbjni,
   and soloader. The import rule is enforced by the `ETJAVANEUTRAL`
   lintrunner check (`.lintrunner.toml`).
2. **Logging goes through the `org.pytorch.executorch.Log` facade.** The
   facade is *not* defined in this directory; each platform artifact
   compiles exactly one implementation, so there is never a duplicate-class
   collision and each platform keeps its native logging behavior (Android:
   backed by `android.util.Log`). The required facade API is exactly
   `e(tag: String, msg: String): Int`. Files in the root package reference
   `Log` by simple name; files in subpackages (`training/`,
   `extension/llm/`, `extension/asr/`) import it explicitly.
3. **Native library loading.** The shared core call sites
   (`ExecuTorchRuntime` and `Module`) use the internal
   `org.pytorch.executorch.NativeLoaderFacade`. Each platform artifact
   compiles exactly one implementation with the shape
   `internal object NativeLoaderFacade { @JvmStatic fun loadExecuTorch() }`,
   following the same pattern as `Log`. Android initializes soloader's
   `NativeLoader` with `SystemDelegate` when needed and passes the constant
   `"executorch"` directly to `NativeLoader.loadLibrary`. Desktop handles
   application-owned delegates, loads `fbjni` before `executorch`, and requires
   no application setup for `Module.load`.
   `TrainingModule` and `SGD` retain their existing Android loading path;
   `AsrModule` retains its direct `System.loadLibrary` call. These APIs are
   not included in the initial desktop jar.

## Adding a source here

Android Gradle picks up files in the existing source directories through
`java.srcDirs` in `extension/android/executorch_android/build.gradle`. The
desktop jar uses an allowlist in `extension/jvm/executorch_jvm/build.gradle`:
only files in the root package and `annotations/` are included. New shared
subpackages stay out of desktop until their JNI registrations are available.

Buck uses the per-file `export_file` targets in `extension/java/BUCK` (one
target per file, named by its path, referenced directly in the Android targets'
`srcs`). The Buck globs are **not** recursive: a source added to any *new*
subpackage must also be added to a glob in `extension/java/BUCK` and to the
consuming target's `srcs` in `extension/android/BUCK`, otherwise it ships in
the AAR but is silently left out of the internal Buck build.

Keep every file ktfmt-formatted. The Android module's Spotless cannot
target this directory (Spotless requires all target files to live under
the module's project dir), so formatting is verified manually with the
pinned ktfmt release.

The ASR (`extension/asr/`) sources and the Android-only `ImageProcessor`
are Gradle/AAR-only today and intentionally have no Buck targets, matching
the pre-move state; add Buck targets for them when an internal build needs
them.
