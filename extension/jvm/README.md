# ExecuTorch desktop JVM (step 2 — work in progress)

Desktop/server JVM artifact for ExecuTorch. This module compiles the shared
platform-neutral sources from `extension/java` (see the README there) into a
self-contained jar, and loads native libraries through
`org.pytorch.executorch.jvm.DesktopNativeLoader` instead of the Android
soloader path.

Tracked in https://github.com/pytorch/executorch/pull/20761. Depends on
step 1 (https://github.com/pytorch/executorch/pull/22338).

## Layout

- `executorch_jvm/` — the `executorch-jvm` jar: shared API sources +
  `DesktopNativeLoader`.
- Per-platform native classifier jars (`executorch-jvm-native-<classifier>`)
  are planned next; `DesktopNativeLoader` already resolves, verifies
  (SHA-256 sidecar), and extracts `natives/<classifier>/` entries from
  whichever classifier jar is on the classpath.

## Tests

```
./gradlew :executorch_jvm:test
```
