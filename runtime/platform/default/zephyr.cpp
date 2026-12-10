/* Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/runtime/platform/compiler.h>
#include <executorch/runtime/platform/platform.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log_ctrl.h>
#include <zephyr/sys/printk.h>
#include <cstdio>
#include <cstdlib>

void et_pal_init(void) {}

ET_NORETURN void et_pal_abort(void) {
#if defined(CONFIG_LOG_PRINTK) && !defined(CONFIG_LOG_MODE_MINIMAL)
  // Make printk synchronous before exiting, even with deferred logging.
  log_panic();
#endif
  printk("ExecuTorch abort\n");
  _Exit(-1);
}

et_timestamp_t et_pal_current_ticks(void) {
  // Report nanoseconds using the cycle counter when Zephyr has a 64-bit one.
  // Otherwise use uptime ticks at the kernel timer's resolution.
#if defined(CONFIG_TIMER_HAS_64BIT_CYCLE_COUNTER)
  return k_cyc_to_ns_floor64(k_cycle_get_64());
#else
  return k_ticks_to_ns_floor64(k_uptime_ticks());
#endif
}

et_tick_ratio_t et_pal_ticks_to_ns_multiplier(void) {
  return {1, 1};
}

/**
 * Emit a log message via platform output (serial port, console, etc).
 */
void et_pal_emit_log_message(
    et_timestamp_t timestamp,
    et_pal_log_level_t level,
    const char* filename,
    const char* function,
    size_t line,
    const char* message,
    size_t length) {
  fprintf(
      stderr,
      "%c [executorch:%s:%zu %s()] %s\n",
      level,
      filename,
      line,
      function,
      message);
}

void* et_pal_allocate(size_t size) {
  return k_malloc(size);
}

void et_pal_free(void* ptr) {
  k_free(ptr);
}
