/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch

/**
 * Desktop JVM implementation of the logging facade used by the shared sources in `extension/java`
 * (see the README there for the facade contract).
 *
 * Console-backed: messages go to stderr with an `E/<tag>:` prefix, mirroring logcat formatting.
 * `internal` because the only caller (`Tensor.kt`) is compiled in the same Gradle module; not
 * public API.
 */
internal object Log {
  @JvmStatic
  fun e(tag: String, msg: String): Int {
    System.err.println("E/$tag: $msg")
    return 0
  }
}
