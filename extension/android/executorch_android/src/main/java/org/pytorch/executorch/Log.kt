/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch

/**
 * Android implementation of the logging facade used by the shared sources in `extension/java` (see
 * the README there for the facade contract).
 *
 * Delegates to [android.util.Log], so logcat output is identical to logging directly from the
 * caller. `internal` because the only caller (`Tensor.kt`) is compiled in the same Gradle module
 * and Buck target; not public API.
 */
internal object Log {
  @JvmStatic fun e(tag: String, msg: String): Int = android.util.Log.e(tag, msg)
}
