/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch

import com.facebook.soloader.nativeloader.NativeLoaderDelegate
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import org.junit.After
import org.junit.Before
import org.junit.Test
import org.pytorch.executorch.jvm.DesktopNativeLoader
import org.pytorch.executorch.jvm.NativeLibraryLoadException

class NativeLoaderFacadeTest {
  private lateinit var extractionRoot: Path
  private lateinit var loadedPaths: MutableList<String>

  @Before
  fun setUp() {
    extractionRoot = Files.createTempDirectory("facade-test-")
    loadedPaths = mutableListOf()
  }

  @After
  fun tearDown() {
    Files.walk(extractionRoot).use { paths ->
      paths.sorted(Comparator.reverseOrder()).forEach { Files.deleteIfExists(it) }
    }
  }

  private fun library(libName: String, bytes: ByteArray): Map<String, ByteArray> {
    val sha256 =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
    return mapOf(
        "natives/macos-aarch64/lib$libName.dylib" to bytes,
        "natives/macos-aarch64/lib$libName.dylib.sha256" to sha256.toByteArray(),
    )
  }

  private fun fakeLoader() =
      DesktopNativeLoader(
          resourceProvider = { path ->
            (library("fbjni", byteArrayOf(1)) + library("executorch", byteArrayOf(2)))[path]
                ?.inputStream()
          },
          extractionRoot = extractionRoot,
          osName = "Mac OS X",
          osArch = "aarch64",
          systemLoad = { loadedPaths.add(it) },
          dependencies = mapOf("executorch" to listOf("fbjni")),
      )

  private fun facade(
      loader: DesktopNativeLoader,
      initialized: () -> Boolean,
      initialize: (NativeLoaderDelegate) -> Unit,
      nativeLoad: () -> Boolean,
  ) =
      DesktopNativeLoaderFacade(
          loader = loader,
          isNativeLoaderInitialized = initialized,
          initializeNativeLoader = initialize,
          nativeLoaderLoad = nativeLoad,
          initializeDestructorThread = {},
      )

  @Test
  fun `ExecuTorch-first initialization installs the artifact delegate`() {
    var installed: NativeLoaderDelegate? = null
    val facade =
        facade(
            loader = fakeLoader(),
            initialized = { false },
            initialize = { installed = it },
            nativeLoad = { error("The existing delegate must not be used") },
        )

    facade.loadExecuTorch()

    assertNotNull(installed)
    assertEquals(2, loadedPaths.size)
    assertTrue(loadedPaths[0].endsWith("libfbjni.dylib"))
    assertTrue(loadedPaths[1].endsWith("libexecutorch.dylib"))
  }

  @Test
  fun `concurrent NativeLoader initialization uses the winning delegate`() {
    var initialized = false
    val nativeLoads = mutableListOf<String>()
    val facade =
        facade(
            loader = fakeLoader(),
            initialized = { initialized },
            initialize = {
              initialized = true
              throw IllegalStateException("Cannot re-initialize NativeLoader")
            },
            nativeLoad = { nativeLoads.add("fbjni") },
        )

    facade.loadExecuTorch()

    assertEquals(listOf("fbjni"), nativeLoads)
    assertEquals(1, loadedPaths.size)
    assertTrue(loadedPaths[0].endsWith("libexecutorch.dylib"))
  }

  @Test
  fun `existing NativeLoader loads fbjni without loading a second copy`() {
    val nativeLoads = mutableListOf<String>()
    val facade =
        facade(
            loader = fakeLoader(),
            initialized = { true },
            initialize = { error("NativeLoader must not be initialized again") },
            nativeLoad = { nativeLoads.add("fbjni") },
        )

    facade.loadExecuTorch()

    assertEquals(listOf("fbjni"), nativeLoads)
    assertEquals(1, loadedPaths.size)
    assertTrue(loadedPaths[0].endsWith("libexecutorch.dylib"))
  }

  @Test
  fun `existing NativeLoader accepts fbjni loaded by an earlier call`() {
    val nativeLoads = mutableListOf<String>()
    val facade =
        facade(
            loader = fakeLoader(),
            initialized = { true },
            initialize = { error("NativeLoader must not be initialized again") },
            nativeLoad = {
              nativeLoads.add("fbjni")
              false
            },
        )

    facade.loadExecuTorch()

    assertEquals(listOf("fbjni"), nativeLoads)
    assertEquals(1, loadedPaths.size)
    assertTrue(loadedPaths[0].endsWith("libexecutorch.dylib"))
  }

  @Test
  fun `existing NativeLoader failure explains the delegate conflict`() {
    val facade =
        facade(
            loader = fakeLoader(),
            initialized = { true },
            initialize = {},
            nativeLoad = { throw UnsatisfiedLinkError("no fbjni in java.library.path") },
        )

    val error = assertFailsWith<NativeLibraryLoadException> { facade.loadExecuTorch() }
    assertTrue(error.message!!.contains("initialized before ExecuTorch"))
    assertTrue(error.message!!.contains("DesktopNativeLoader.loadLibrary"))
    assertTrue(loadedPaths.isEmpty())
  }

  @Test
  fun `existing NativeLoader preserves packaged loader failures`() {
    val failure = NativeLibraryLoadException("checksum mismatch")
    val facade =
        facade(
            loader = fakeLoader(),
            initialized = { true },
            initialize = {},
            nativeLoad = { throw failure },
        )

    val error = assertFailsWith<NativeLibraryLoadException> { facade.loadExecuTorch() }
    assertSame(failure, error)
  }

  @Test
  fun `delegate falls back to the system loader for unrelated libraries`() {
    val systemLoads = mutableListOf<String>()
    val delegate = DesktopNativeLoaderDelegate(fakeLoader()) { systemLoads.add(it) }

    assertTrue(delegate.loadLibrary("another-library", 0))
    delegate.loadLibrary("fbjni", 0)

    assertEquals(listOf("another-library"), systemLoads)
    assertEquals(1, loadedPaths.size)
    assertTrue(loadedPaths[0].endsWith("libfbjni.dylib"))
  }

  @Test
  fun `interrupted caller completes fbjni initialization and stays interrupted`() {
    Thread.currentThread().interrupt()
    try {
      initializeFbjniDestructorThread()
      assertTrue(Thread.interrupted())
    } finally {
      Thread.interrupted()
    }
  }

  @Test
  fun `fbjni destructor thread inherits daemon status`() {
    initializeFbjniDestructorThread()

    val destructor =
        Thread.getAllStackTraces().keys.firstOrNull { it.name == "HybridData DestructorThread" }
    assertNotNull(destructor)
    assertTrue(destructor.isDaemon)
  }
}
