/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
package org.pytorch.executorch

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

/** Unit tests for [BackendOptionsMap]. */
@RunWith(JUnit4::class)
class BackendOptionsMapTest {
  @Test
  fun testIntOnlyOptionsKeepTheIntEntry() {
    val jni =
        BackendOptionsMap()
            .setInt("XnnpackBackend", "workspace_sharing_mode", 2)
            .setInt("OtherBackend", "num_threads", 4)
            .toJniArrays()
    assertTrue(jni.isIntOnly)
    assertArrayEquals(arrayOf("XnnpackBackend", "OtherBackend"), jni.backends)
    assertArrayEquals(arrayOf("workspace_sharing_mode", "num_threads"), jni.keys)
    assertArrayEquals(intArrayOf(2, 4), jni.intValues)
  }

  @Test
  fun testBoolTravelsAsOneOrZero() {
    val jni =
        BackendOptionsMap()
            .setBool("XnnpackBackend", "weight_cache_enabled", true)
            .setBool("XnnpackBackend", "save_weight_cache_on_disk", false)
            .toJniArrays()
    assertFalse(jni.isIntOnly)
    assertArrayEquals(intArrayOf(1, 1), jni.types)
    assertArrayEquals(intArrayOf(1, 0), jni.intValues)
  }

  @Test
  fun testStringTravelsInTheStringArray() {
    val jni =
        BackendOptionsMap()
            .setString("XnnpackBackend", "packed_cache_path", "/data/cache/model.bin")
            .toJniArrays()
    assertFalse(jni.isIntOnly)
    assertArrayEquals(intArrayOf(2), jni.types)
    assertArrayEquals(arrayOf("/data/cache/model.bin"), jni.stringValues)
  }

  @Test
  fun testMixedOptionsStayAlignedInInsertionOrder() {
    val jni =
        BackendOptionsMap()
            .setBool("XnnpackBackend", "weight_cache_enabled", true)
            .setInt("OtherBackend", "num_threads", 4)
            .setString("XnnpackBackend", "packed_cache_path", "/tmp/c.bin")
            .setInt("XnnpackBackend", "workspace_sharing_mode", 1)
            .toJniArrays()
    assertArrayEquals(
        arrayOf("XnnpackBackend", "XnnpackBackend", "XnnpackBackend", "OtherBackend"),
        jni.backends,
    )
    assertArrayEquals(
        arrayOf(
            "weight_cache_enabled",
            "packed_cache_path",
            "workspace_sharing_mode",
            "num_threads",
        ),
        jni.keys,
    )
    assertArrayEquals(intArrayOf(1, 2, 0, 0), jni.types)
    assertArrayEquals(intArrayOf(1, 0, 1, 4), jni.intValues)
    assertArrayEquals(arrayOf("", "/tmp/c.bin", "", ""), jni.stringValues)
  }

  @Test
  fun testEmptyMap() {
    val options = BackendOptionsMap()
    assertTrue(options.isEmpty())
    assertEquals(0, options.toJniArrays().backends.size)
  }
}
