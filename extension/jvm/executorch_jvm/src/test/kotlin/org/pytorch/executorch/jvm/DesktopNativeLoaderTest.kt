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
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import org.junit.Before
import org.junit.Test

class DesktopNativeLoaderTest {

  private lateinit var extractionRoot: Path
  private lateinit var loadedPaths: MutableList<String>

  @Before
  fun setUp() {
    extractionRoot = Files.createTempDirectory("loader-test-")
    loadedPaths = mutableListOf()
  }

  private fun sha256Hex(bytes: ByteArray): String =
      MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

  private fun fakeLoader(
      osName: String = "Mac OS X",
      osArch: String = "aarch64",
      resources: Map<String, ByteArray> = emptyMap(),
  ) =
      DesktopNativeLoader(
          resourceProvider = { path -> resources[path]?.inputStream() },
          extractionRoot = extractionRoot,
          osName = osName,
          osArch = osArch,
          systemLoad = { loadedPaths.add(it) },
      )

  private fun macArmResources(libBytes: ByteArray): Map<String, ByteArray> =
      mapOf(
          "natives/macos-aarch64/libexecutorch.dylib" to libBytes,
          "natives/macos-aarch64/libexecutorch.dylib.sha256" to sha256Hex(libBytes).toByteArray(),
      )

  @Test
  fun `loads a library after verifying its checksum`() {
    val libBytes = byteArrayOf(1, 2, 3, 4, 5)
    fakeLoader(resources = macArmResources(libBytes)).load("executorch")

    assertEquals(1, loadedPaths.size)
    val loadedPath = Path.of(loadedPaths[0])
    assertTrue(Files.exists(loadedPath))
    assertTrue(loadedPath.startsWith(extractionRoot))
    assertEquals("macos-aarch64-libexecutorch.dylib", loadedPath.fileName.toString())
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
  fun `missing library fails naming the platform artifact`() {
    val e = assertFailsWith<NativeLibraryLoadException> { fakeLoader().load("executorch") }
    assertTrue(e.message!!.contains("executorch-jvm-native-macos-aarch64"), e.message)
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
            ("Windows 11" to "amd64") to "windows-x86_64",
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
  fun `windows libraries use the dll naming convention`() {
    val libBytes = byteArrayOf(42)
    val resources =
        mapOf(
            "natives/windows-x86_64/executorch.dll" to libBytes,
            "natives/windows-x86_64/executorch.dll.sha256" to sha256Hex(libBytes).toByteArray(),
        )
    fakeLoader(osName = "Windows 11", osArch = "amd64", resources = resources).load("executorch")
    assertTrue(loadedPaths[0].endsWith("windows-x86_64-executorch.dll"), loadedPaths[0])
  }
}
