/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch

import com.facebook.soloader.nativeloader.NativeLoader
import com.facebook.soloader.nativeloader.NativeLoaderDelegate
import java.util.concurrent.atomic.AtomicReference
import org.pytorch.executorch.jvm.DesktopNativeLoader
import org.pytorch.executorch.jvm.NativeLibraryLoadException

internal class DesktopNativeLoaderDelegate(
    private val loader: DesktopNativeLoader,
    private val systemLoadLibrary: (String) -> Unit = { System.loadLibrary(it) },
) : NativeLoaderDelegate {
  override fun loadLibrary(shortName: String, flags: Int): Boolean {
    val packaged =
        try {
          loader.isPackaged(shortName)
        } catch (_: NativeLibraryLoadException) {
          false
        }
    if (packaged) {
      loader.load(shortName)
    } else {
      systemLoadLibrary(shortName)
    }
    return true
  }

  override fun getLibraryPath(libName: String): String? = null

  override fun getSoSourcesVersion(): Int = 0
}

internal class DesktopNativeLoaderFacade(
    private val loader: DesktopNativeLoader,
    private val isNativeLoaderInitialized: () -> Boolean,
    private val initializeNativeLoader: (NativeLoaderDelegate) -> Unit,
    private val nativeLoaderLoad: (String) -> Boolean,
    private val initializeDestructorThread: () -> Unit,
) {
  private val delegate = DesktopNativeLoaderDelegate(loader)
  private var nativeLoaderPrepared = false

  @Synchronized
  fun loadExecuTorch() {
    if (!nativeLoaderPrepared) {
      initializeDestructorThread()
      if (isNativeLoaderInitialized()) {
        val loaded =
            try {
              nativeLoaderLoad("fbjni")
            } catch (e: UnsatisfiedLinkError) {
              throw existingLoaderConflict(e)
            }
        if (!loaded) throw existingLoaderConflict()
        loader.markLoaded("fbjni")
      } else {
        initializeNativeLoader(delegate)
      }
      nativeLoaderPrepared = true
    }
    loader.load("executorch")
  }

  private fun existingLoaderConflict(cause: Throwable? = null) =
      NativeLibraryLoadException(
          "NativeLoader was initialized before ExecuTorch, but its delegate could not load" +
              " 'fbjni'. Configure that delegate to route 'fbjni' and 'executorch' to" +
              " DesktopNativeLoader.loadLibrary(), or initialize ExecuTorch before other" +
              " NativeLoader users.",
          cause,
      )
}

internal fun initializeFbjniDestructorThread() {
  val failure = AtomicReference<Throwable?>()
  val thread =
      Thread(
          {
            try {
              Class.forName("com.facebook.jni.DestructorThread")
            } catch (t: Throwable) {
              failure.set(t)
            }
          },
          "executorch-jvm-fbjni-init",
      )
  thread.isDaemon = true
  try {
    thread.start()
    thread.join()
  } catch (e: InterruptedException) {
    Thread.currentThread().interrupt()
    throw NativeLibraryLoadException("Interrupted while initializing fbjni", e)
  }
  failure.get()?.let {
    throw NativeLibraryLoadException("Failed to initialize fbjni's destructor thread", it)
  }
}

/** Desktop native loading used by the shared core sources. */
internal object NativeLoaderFacade {
  private val facade =
      DesktopNativeLoaderFacade(
          loader = DesktopNativeLoader.get(),
          isNativeLoaderInitialized = { NativeLoader.isInitialized() },
          initializeNativeLoader = { NativeLoader.init(it) },
          nativeLoaderLoad = { NativeLoader.loadLibrary(it) },
          initializeDestructorThread = ::initializeFbjniDestructorThread,
      )

  @JvmStatic fun loadExecuTorch() = facade.loadExecuTorch()
}
