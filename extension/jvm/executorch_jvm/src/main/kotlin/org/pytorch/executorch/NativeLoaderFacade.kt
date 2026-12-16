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
import org.pytorch.executorch.jvm.DesktopNativeLoader

/** Desktop native loading used by the shared core sources. */
internal object NativeLoaderFacade {
  init {
    if (!NativeLoader.isInitialized()) {
      NativeLoader.init(
          object : NativeLoaderDelegate {
            override fun loadLibrary(shortName: String, flags: Int): Boolean {
              DesktopNativeLoader.loadLibrary(shortName)
              return true
            }

            override fun getLibraryPath(libName: String): String? = null

            override fun getSoSourcesVersion(): Int = 0
          }
      )
    }
  }

  @JvmStatic
  fun loadLibrary(libraryName: String) {
    DesktopNativeLoader.loadLibrary(libraryName)
  }
}
