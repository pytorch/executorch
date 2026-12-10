/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package org.pytorch.executorch

import org.pytorch.executorch.annotations.Experimental

/** A single backend option: an integer [value] for [key]. */
@Experimental class BackendOption(val key: String, val value: Int)

/**
 * A map of backend name -> backend options, passed to [Module.load] to configure ExecuTorch
 * backends at model-load (delegate-init) time. Mirrors the iOS `BackendOptionsMap`.
 *
 * Because the options travel with the load, this is per-model and ordering-safe (no process-global
 * setter to sequence before the load). Example:
 * ```
 * val options = BackendOptionsMap().setInt("XnnpackBackend", "workspace_sharing_mode", 2)
 * val module = Module.load(path, options)
 * ```
 *
 * Warning: These APIs are experimental and subject to change without notice.
 */
@Experimental
class BackendOptionsMap {

  private val options = mutableMapOf<String, MutableList<Pair<String, Any>>>()

  /** Set an integer-valued option [key] on [backendName]. */
  fun setInt(backendName: String, key: String, value: Int): BackendOptionsMap =
      set(backendName, key, value)

  /** Set a boolean-valued option [key] on [backendName]. */
  fun setBool(backendName: String, key: String, value: Boolean): BackendOptionsMap =
      set(backendName, key, value)

  /**
   * Set a string-valued option [key] on [backendName]. [Module.load] rejects a value of 256 or more
   * UTF-8 bytes rather than truncating it.
   */
  fun setString(backendName: String, key: String, value: String): BackendOptionsMap =
      set(backendName, key, value)

  /** True if no options have been set. */
  fun isEmpty(): Boolean = options.isEmpty()

  private fun set(backendName: String, key: String, value: Any): BackendOptionsMap {
    options.getOrPut(backendName) { mutableListOf() }.add(key to value)
    return this
  }

  // Flatten to parallel arrays for the JNI boundary in a single pass, so they are element-aligned
  // by construction (the native side regroups them by backend). Bools travel as 0/1 in intValues
  // and strings in stringValues; types tags each entry.
  internal fun toJniArrays(): JniArrays {
    val backends = mutableListOf<String>()
    val keys = mutableListOf<String>()
    val types = mutableListOf<Int>()
    val intValues = mutableListOf<Int>()
    val stringValues = mutableListOf<String>()
    for ((backend, opts) in options) {
      for ((key, value) in opts) {
        backends.add(backend)
        keys.add(key)
        when (value) {
          is Int -> {
            types.add(TYPE_INT)
            intValues.add(value)
            stringValues.add("")
          }
          is Boolean -> {
            types.add(TYPE_BOOL)
            intValues.add(if (value) 1 else 0)
            stringValues.add("")
          }
          else -> {
            types.add(TYPE_STRING)
            intValues.add(0)
            stringValues.add(value as String)
          }
        }
      }
    }
    return JniArrays(
        backends.toTypedArray(),
        keys.toTypedArray(),
        types.toIntArray(),
        intValues.toIntArray(),
        stringValues.toTypedArray(),
    )
  }

  internal class JniArrays(
      val backends: Array<String>,
      val keys: Array<String>,
      val types: IntArray,
      val intValues: IntArray,
      val stringValues: Array<String>,
  ) {
    val isIntOnly: Boolean
      get() = types.all { it == TYPE_INT }
  }

  private companion object {
    // Must match the type tags in jni_layer.cpp.
    const val TYPE_INT = 0
    const val TYPE_BOOL = 1
    const val TYPE_STRING = 2
  }
}
