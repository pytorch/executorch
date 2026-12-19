/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch.jvm

import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.util.Collections
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import org.junit.After
import org.junit.Before
import org.junit.Test

class DesktopNativeLoaderTest {

  private lateinit var extractionRoot: Path
  private lateinit var loadedPaths: MutableList<String>

  @Before
  fun setUp() {
    extractionRoot = Files.createTempDirectory("loader-test-")
    loadedPaths = Collections.synchronizedList(mutableListOf())
  }

  @After
  fun tearDown() {
    Files.walk(extractionRoot).use { paths ->
      paths.sorted(Comparator.reverseOrder()).forEach { Files.deleteIfExists(it) }
    }
  }

  private fun sha256Hex(bytes: ByteArray): String =
      MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

  private fun fakeLoader(
      osName: String = "Mac OS X",
      osArch: String = "aarch64",
      resources: Map<String, ByteArray> = emptyMap(),
      dependencies: Map<String, List<String>> = emptyMap(),
      root: Path = extractionRoot,
  ) =
      DesktopNativeLoader(
          resourceProvider = { path -> resources[path]?.inputStream() },
          extractionRoot = root,
          osName = osName,
          osArch = osArch,
          systemLoad = { loadedPaths.add(it) },
          dependencies = dependencies,
      )

  private fun macArmLibrary(libName: String, libBytes: ByteArray): Map<String, ByteArray> =
      mapOf(
          "natives/macos-aarch64/lib$libName.dylib" to libBytes,
          "natives/macos-aarch64/lib$libName.dylib.sha256" to sha256Hex(libBytes).toByteArray(),
      )

  private fun macArmResources(libBytes: ByteArray): Map<String, ByteArray> =
      macArmLibrary("executorch", libBytes)

  @Test
  fun `loads a library after verifying its checksum`() {
    val libBytes = byteArrayOf(1, 2, 3, 4, 5)
    fakeLoader(resources = macArmResources(libBytes)).load("executorch")

    assertEquals(1, loadedPaths.size)
    val loadedPath = Path.of(loadedPaths[0])
    assertTrue(Files.exists(loadedPath))
    assertTrue(loadedPath.startsWith(extractionRoot))
    assertEquals("libexecutorch.dylib", loadedPath.fileName.toString())
    assertTrue(libBytes.contentEquals(Files.readAllBytes(loadedPath)))
  }

  @Test
  fun `repeated load is a no-op`() {
    val loader = fakeLoader(resources = macArmResources(byteArrayOf(9)))
    loader.load("executorch")
    loader.load("executorch")
    assertEquals(1, loadedPaths.size)
  }

  @Test
  fun `dependencies load first into the same extraction root`() {
    val resources = macArmResources(byteArrayOf(1)) + macArmLibrary("fbjni", byteArrayOf(2))
    fakeLoader(
            resources = resources,
            dependencies = mapOf("executorch" to listOf("fbjni")),
        )
        .load("executorch")

    assertEquals(2, loadedPaths.size)
    assertTrue(loadedPaths[0].endsWith("libfbjni.dylib"), loadedPaths[0])
    assertTrue(loadedPaths[1].endsWith("libexecutorch.dylib"), loadedPaths[1])
    assertEquals(Path.of(loadedPaths[0]).parent, Path.of(loadedPaths[1]).parent)
  }

  @Test
  fun `concurrent loads extract and load only once`() {
    val loader = fakeLoader(resources = macArmResources(byteArrayOf(9)))
    val executor = Executors.newFixedThreadPool(4)
    try {
      val futures = (1..8).map { executor.submit { loader.load("executorch") } }
      futures.forEach { it.get(10, TimeUnit.SECONDS) }
    } finally {
      executor.shutdownNow()
    }
    assertEquals(1, loadedPaths.size)
  }

  @Test
  fun `missing library fails naming the platform`() {
    val e = assertFailsWith<UnsatisfiedLinkError> { fakeLoader().load("executorch") }
    assertTrue(e.message!!.contains("macos-aarch64"), e.message)
    assertTrue(loadedPaths.isEmpty())
  }

  @Test
  fun `missing checksum sidecar is rejected`() {
    val resources = mapOf("natives/macos-aarch64/libexecutorch.dylib" to byteArrayOf(1))
    val e =
        assertFailsWith<NativeLibraryLoadException> {
          fakeLoader(resources = resources).load("executorch")
        }
    assertTrue(e.message!!.contains("sha256"), e.message)
    assertTrue(loadedPaths.isEmpty())
  }

  @Test
  fun `blank checksum sidecar is reported as missing`() {
    val resources =
        mapOf(
            "natives/macos-aarch64/libexecutorch.dylib" to byteArrayOf(1),
            "natives/macos-aarch64/libexecutorch.dylib.sha256" to " \n".toByteArray(),
        )
    val e =
        assertFailsWith<NativeLibraryLoadException> {
          fakeLoader(resources = resources).load("executorch")
        }
    assertTrue(e.message!!.contains("missing or empty"), e.message)
    assertTrue(loadedPaths.isEmpty())
  }

  @Test
  fun `checksum mismatch is rejected and nothing is loaded`() {
    val resources =
        mapOf(
            "natives/macos-aarch64/libexecutorch.dylib" to byteArrayOf(1, 2, 3),
            "natives/macos-aarch64/libexecutorch.dylib.sha256" to
                sha256Hex(byteArrayOf(7, 7, 7)).toByteArray(),
        )
    val e =
        assertFailsWith<NativeLibraryLoadException> {
          fakeLoader(resources = resources).load("executorch")
        }
    assertTrue(e.message!!.contains("Checksum mismatch"), e.message)
    assertTrue(loadedPaths.isEmpty())
    // The rejected bytes must not remain in the extraction directory.
    assertTrue(Files.list(extractionRoot).use { it.count() } == 0L)
  }

  @Test
  fun `classifier mapping covers the supported platforms`() {
    val cases =
        mapOf(
            ("Linux" to "amd64") to "linux-x86_64",
            ("Linux" to "aarch64") to "linux-aarch64",
            ("Mac OS X" to "x86_64") to "macos-x86_64",
            ("Mac OS X" to "aarch64") to "macos-aarch64",
        )
    for ((platform, expected) in cases) {
      val (os, arch) = platform
      assertEquals(expected, fakeLoader(os, arch).classifier(), "$os/$arch")
    }
  }

  @Test
  fun `unsupported os names the supported classifiers`() {
    val e =
        assertFailsWith<NativeLibraryLoadException> {
          fakeLoader(osName = "SunOS").load("executorch")
        }
    assertTrue(e.message!!.contains("linux-x86_64"), e.message)
  }

  @Test
  fun `unsupported arch fails clearly`() {
    val e =
        assertFailsWith<NativeLibraryLoadException> {
          fakeLoader(osArch = "riscv64").load("executorch")
        }
    assertTrue(e.message!!.contains("riscv64"), e.message)
  }

  @Test
  fun `extraction IO failures use the documented exception`() {
    val invalidRoot = Files.createFile(extractionRoot.resolve("not-a-directory"))
    val e =
        assertFailsWith<NativeLibraryLoadException> {
          fakeLoader(resources = macArmResources(byteArrayOf(1)), root = invalidRoot)
              .load("executorch")
        }
    assertTrue(e.message!!.contains(invalidRoot.toString()), e.message)
  }

  @Test
  fun `extraction root creation wraps IO failures`() {
    val invalidRoot = Files.createFile(extractionRoot.resolve("not-a-directory"))
    val e =
        assertFailsWith<NativeLibraryLoadException> {
          DesktopNativeLoader.createExtractionRoot(invalidRoot.toString(), extractionRoot)
        }
    assertTrue(e.message!!.contains(invalidRoot.toString()), e.message)
  }

  @Test
  fun `unreadable stale directory does not block fresh extraction`() {
    val stale = Files.createDirectories(extractionRoot.resolve("executorch-jvm-999999999-stale"))
    Files.writeString(stale.resolve("libstale.so"), "stale")
    val permissions = Files.getPosixFilePermissions(stale)
    Files.setPosixFilePermissions(stale, emptySet())

    try {
      val created = DesktopNativeLoader.createExtractionRoot(null, extractionRoot)

      assertTrue(Files.isDirectory(created))
      assertTrue(created.parent == extractionRoot)
    } finally {
      Files.setPosixFilePermissions(stale, permissions)
    }
  }

  @Test
  fun `stale extraction directories are removed but live ones are kept`() {
    val stale = Files.createDirectories(extractionRoot.resolve("executorch-jvm-999999999-stale"))
    Files.writeString(stale.resolve("libstale.so"), "stale")
    val live =
        Files.createDirectories(
            extractionRoot.resolve("executorch-jvm-${ProcessHandle.current().pid()}-live")
        )

    val created = DesktopNativeLoader.createExtractionRoot(null, extractionRoot)

    assertTrue(!Files.exists(stale))
    assertTrue(Files.isDirectory(live))
    assertTrue(Files.isDirectory(created))
    assertTrue(created.parent == extractionRoot)
  }
}
