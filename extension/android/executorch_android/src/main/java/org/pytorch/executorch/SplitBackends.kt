/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch

import com.facebook.soloader.nativeloader.NativeLoader
import dalvik.system.BaseDexClassLoader

/**
 * Android implementation of the split backend loader that [ExecuTorchRuntime] calls (see
 * `extension/java/README.md` for the facade contract).
 *
 * A split backend (EXECUTORCH_BUILD_XNNPACK_BACKEND_SHARED /
 * EXECUTORCH_BUILD_VULKAN_BACKEND_SHARED) links the runtime dynamically, so loading it here pulls
 * libexecutorch.so in through DT_NEEDED and its `register_backend` call resolves to the one
 * registry the runtime reads. Nothing links to the backend itself, so it has to be named explicitly
 * for it to be loaded at all.
 */
internal object SplitBackends {
  private const val TAG = "ExecuTorchRuntime"

  /**
   * Loads the backends that were built as their own shared library.
   *
   * A library that is not packaged is the normal case and not an error: the default build links the
   * backend into libexecutorch.so instead. A library that is packaged but fails to load is a
   * different thing entirely, so the two are distinguished rather than both being swallowed.
   */
  @JvmStatic
  fun load() {
    // Keep each NativeLoader.loadLibrary argument a string literal: some builds trace it back to
    // a constant to decide which .so files can be stripped.
    try {
      NativeLoader.loadLibrary("xnnpack_executorch_backend")
    } catch (e: UnsatisfiedLinkError) {
      logLoadFailure("xnnpack_executorch_backend", e)
    }
    try {
      NativeLoader.loadLibrary("vulkan_executorch_backend")
    } catch (e: UnsatisfiedLinkError) {
      logLoadFailure("vulkan_executorch_backend", e)
    }
  }

  private fun logLoadFailure(name: String, e: UnsatisfiedLinkError) {
    val path = packagedLibraryPath(name)
    if (path == null) {
      android.util.Log.d(
          TAG,
          "No lib$name.so in this build; the backend it provides is either linked into " +
              "libexecutorch.so or not included",
      )
    } else {
      // Packaged but unloadable, typically an unresolved symbol or a dependency mismatch.
      // Swallowing this would leave the delegate unavailable at run time with nothing to point at.
      android.util.Log.e(
          TAG,
          "Failed to load $path; the backend it provides will be unavailable",
          e,
      )
    }
  }

  /**
   * The path of lib[name].so in this APK, or null when it is not packaged.
   *
   * Returns null for a class loader that cannot be asked, which no Android application has, so an
   * unexpected loader reports "not packaged" rather than failing the load.
   */
  private fun packagedLibraryPath(name: String): String? =
      (SplitBackends::class.java.classLoader as? BaseDexClassLoader)?.findLibrary(name)
}
