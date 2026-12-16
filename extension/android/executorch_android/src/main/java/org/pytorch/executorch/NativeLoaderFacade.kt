/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch

import com.facebook.soloader.nativeloader.NativeLoader
import com.facebook.soloader.nativeloader.SystemDelegate

/** Android native loading used by the shared core sources. */
internal object NativeLoaderFacade {
  @JvmStatic
  fun loadLibrary(libraryName: String) {
    if (!NativeLoader.isInitialized()) {
      NativeLoader.init(SystemDelegate())
    }
    NativeLoader.loadLibrary(libraryName)
  }
}
