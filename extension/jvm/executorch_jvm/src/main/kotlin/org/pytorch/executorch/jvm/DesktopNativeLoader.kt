/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch.jvm

import java.io.InputStream
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap

/**
 * Thrown when a native library cannot be located, verified, or loaded on a desktop JVM. The message
 * always names the platform classifier and the artifact that provides it.
 */
class NativeLibraryLoadException(message: String, cause: Throwable? = null) :
    UnsatisfiedLinkError(message) {
  init {
    cause?.let(::initCause)
  }
}

/**
 * Loads ExecuTorch native libraries on desktop/server JVMs.
 *
 * Native binaries are packaged in per-platform classifier jars under `natives/<classifier>/`, each
 * accompanied by a `<library>.sha256` sidecar. [load] extracts the requested library into a
 * per-process temporary directory, verifies its SHA-256 against the sidecar, atomically moves it
 * into place, and loads it by absolute path. Extraction per library (rather than per jar) keeps
 * this usable for optional per-backend native artifacts later. Set `executorch.jvm.extractionRoot`
 * to choose the parent directory for the per-process extraction directory.
 *
 * This is the desktop counterpart of the Android loading path (soloader); see
 * extension/java/README.md rule 3.
 */
class DesktopNativeLoader
internal constructor(
    private val resourceProvider: (String) -> InputStream?,
    private val extractionRoot: Path,
    private val osName: String,
    private val osArch: String,
    private val systemLoad: (String) -> Unit,
    private val dependencies: Map<String, List<String>> = emptyMap(),
) {

  private val locks = ConcurrentHashMap<String, Any>()
  private val loaded = ConcurrentHashMap.newKeySet<String>()

  /**
   * Loads [libName] (e.g. `"executorch"`) for the current platform. Thread-safe and idempotent:
   * repeated calls with the same name are no-ops.
   *
   * @throws NativeLibraryLoadException if the platform is unsupported, the library or its checksum
   *   is missing from the classpath, the checksum does not match, or the library fails to load.
   */
  fun load(libName: String) {
    if (libName in loaded) return
    synchronized(locks.computeIfAbsent(libName) { Any() }) {
      if (libName in loaded) return
      dependencies[libName].orEmpty().forEach(::load)
      val classifier = classifier()
      val fileName = libraryFileName(classifier, libName)
      val resourcePath = "natives/$classifier/$fileName"
      val target = extractionRoot.resolve(fileName)

      if (!Files.exists(target)) {
        val bytes =
            readResource(resourcePath)
                ?: throw NativeLibraryLoadException(
                    "Native library '$libName' for platform '$classifier' is not on the" +
                        " classpath ($resourcePath). Add the native artifact for this platform" +
                        " to your dependencies."
                )
        val expectedSha256 =
            readResource("$resourcePath.sha256")
                ?.toString(Charsets.UTF_8)
                ?.trim()
                ?.split(Regex("\\s+"))
                ?.firstOrNull()
                ?.takeIf { it.isNotEmpty() }
                ?: throw NativeLibraryLoadException(
                    "Checksum manifest for '$libName' is missing or empty" +
                        " ($resourcePath.sha256). The native artifact for '$classifier' is" +
                        " incomplete or was repackaged; refusing to load an unverified library."
                )

        val tmp = Files.createTempFile(extractionRoot, "$fileName.", ".tmp")
        try {
          Files.write(tmp, bytes)
          val actualSha256 = sha256Hex(bytes)
          if (
              !MessageDigest.isEqual(
                  actualSha256.toByteArray(Charsets.UTF_8),
                  expectedSha256.lowercase().toByteArray(Charsets.UTF_8),
              )
          ) {
            throw NativeLibraryLoadException(
                "Checksum mismatch for '$libName' ($resourcePath): expected" +
                    " sha256=$expectedSha256 but extracted sha256=$actualSha256. The native" +
                    " artifact for '$classifier' may be corrupted; refusing to load."
            )
          }
          Files.move(tmp, target, StandardCopyOption.ATOMIC_MOVE)
          target.toFile().deleteOnExit()
        } finally {
          Files.deleteIfExists(tmp)
        }
      }

      try {
        systemLoad(target.toAbsolutePath().toString())
      } catch (e: UnsatisfiedLinkError) {
        throw NativeLibraryLoadException(
            "Failed to load '$libName' from $target for platform '$classifier': ${e.message}",
            e,
        )
      }
      loaded.add(libName)
    }
  }

  /** Maps os.name/os.arch to the artifact classifier, e.g. `linux-x86_64`. */
  internal fun classifier(): String {
    val os = osName.lowercase()
    val osPart =
        when {
          os.contains("linux") -> "linux"
          os.contains("mac") || os.contains("darwin") -> "macos"
          os.contains("windows") -> "windows"
          else ->
              throw NativeLibraryLoadException(
                  "Unsupported operating system '$osName'. Supported classifiers:" +
                      " linux-x86_64, linux-aarch64, macos-x86_64, macos-aarch64," +
                      " windows-x86_64."
              )
        }
    val arch =
        when (osArch.lowercase()) {
          "x86_64",
          "amd64",
          "x64" -> "x86_64"
          "aarch64",
          "arm64" -> "aarch64"
          else ->
              throw NativeLibraryLoadException(
                  "Unsupported CPU architecture '$osArch' for platform '$osPart'." +
                      " Supported architectures: x86_64, aarch64."
              )
        }
    return "$osPart-$arch"
  }

  private fun libraryFileName(classifier: String, libName: String): String =
      when {
        classifier.startsWith("windows") -> "$libName.dll"
        classifier.startsWith("macos") -> "lib$libName.dylib"
        else -> "lib$libName.so"
      }

  private fun readResource(path: String): ByteArray? =
      resourceProvider(path)?.use { it.readBytes() }

  private fun sha256Hex(bytes: ByteArray): String {
    val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
    return digest.joinToString("") { "%02x".format(it) }
  }

  companion object {
    private val instance: DesktopNativeLoader by lazy {
      DesktopNativeLoader(
          resourceProvider = { path ->
            DesktopNativeLoader::class.java.classLoader.getResourceAsStream(path)
          },
          extractionRoot = createExtractionRoot(),
          osName = System.getProperty("os.name"),
          osArch = System.getProperty("os.arch"),
          systemLoad = { path -> System.load(path) },
          dependencies = mapOf("executorch" to listOf("fbjni")),
      )
    }

    /** Loader instance scoped to this classloader. */
    @JvmStatic fun get(): DesktopNativeLoader = instance

    /** Loads [libName] using this classloader's instance. See [DesktopNativeLoader.load]. */
    @JvmStatic fun loadLibrary(libName: String) = instance.load(libName)

    private fun createExtractionRoot(): Path {
      // Per-process directory: concurrent processes or classloaders never
      // share extracted files, so they cannot observe a partial extraction
      // or delete each other's libraries.
      val prefix = "executorch-jvm-${ProcessHandle.current().pid()}-"
      val configuredRoot = System.getProperty("executorch.jvm.extractionRoot")
      val dir =
          if (configuredRoot.isNullOrBlank()) {
            Files.createTempDirectory(prefix)
          } else {
            val parent = Path.of(configuredRoot)
            Files.createDirectories(parent)
            Files.createTempDirectory(parent, prefix)
          }
      dir.toFile().deleteOnExit()
      return dir
    }
  }
}
