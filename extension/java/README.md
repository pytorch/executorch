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
  the same classes it always has — no new transitive dependency, unchanged
  bytecode target (Java 11), unchanged manifest.
- A **desktop JVM** artifact is planned to compile the same sources into
  its own jar; tracked in https://github.com/pytorch/executorch/pull/20761.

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
3. **Native library loading.** `ExecuTorchRuntime` loads the native library
   through soloader's process-wide `NativeLoader`, initializing it with
   `SystemDelegate` if no delegate is set yet; `Module`, `TrainingModule`,
   `SGD` and `AsrModule` go through `ExecuTorchRuntime`. A platform that
   needs different loading must therefore initialize `NativeLoader` with its
   own delegate *before* any ExecuTorch class initializes. The desktop
   artifact will replace this with an explicit per-platform loading hook
   (same facade pattern as `Log`).
4. **Backends built as their own library go through the
   `org.pytorch.executorch.SplitBackends` facade.** Like `Log`, it is not
   defined here and each platform artifact compiles exactly one
   implementation. The required facade API is exactly `load()`, called once
   after the native library is loaded; a platform without split backends
   leaves it empty.

## Adding a source here

Files added to the directories already covered — the root package,
`annotations/`, `training/`, and `extension/llm/` — are picked up
automatically by both consumers: Gradle via `java.srcDirs` in
`extension/android/executorch_android/build.gradle`, and Buck via the
per-file `export_file` targets in `extension/java/BUCK` (one target per
file, named by its path, referenced directly in the Android targets'
`srcs`). The Buck globs are **not** recursive: a source added to any
*new* subpackage must also be added to a glob in `extension/java/BUCK`
and to the consuming target's `srcs` in `extension/android/BUCK`,
otherwise it ships in the AAR but is silently left out of the internal
Buck build.

Keep every file ktfmt-formatted. The Android module's Spotless cannot
target this directory (Spotless requires all target files to live under
the module's project dir), so formatting is verified manually with the
pinned ktfmt release.

The ASR (`extension/asr/`) sources and the Android-only `ImageProcessor`
are Gradle/AAR-only today and intentionally have no Buck targets, matching
the pre-move state; add Buck targets for them when an internal build needs
them.
