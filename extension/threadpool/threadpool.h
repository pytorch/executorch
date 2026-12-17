/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>

#include <executorch/runtime/core/function_ref.h>

// The pip package does not ship pthreadpool.h, so the pool type is declared
// here. Where the header is available, it is still included, because existing
// code calls pthreadpool functions through this header.
struct pthreadpool;
typedef struct pthreadpool* pthreadpool_t;
#if __has_include(<pthreadpool.h>)
#include <pthreadpool.h>
#endif

/*
 * Threadpool Options:
 *
 * Threadpool size has a sizble affect on performance. By default, the
 * threadpool will be sized according to the number of performance cores. This
 * behavior can be overriden with the following build-time options. Note that
 * these options are mutually exclusive.
 *
 * - EXECUTORCH_THREADPOOL_USE_PERFORMANCE_CORES (flag) - Sizes the threadpool
 * equal to the number of performance cores on the system. This is the default
 * behavior.
 * - EXECUTORCH_THREADPOOL_USE_ALL_LOGICAL_CORES (flag) - Sizes the threadpool
 * equal to the number of logical cores on system. This is the historical
 * behavior.
 *
 * On Linux other than Android, the threadpool starts with no more threads than
 * the CPUs in the affinity mask of the thread that first calls
 * get_threadpool(). taskset and cgroup cpusets shrink that mask, CPU quotas do
 * not. The mask also sizes the threadpool when the performance core count is
 * unknown, as on x86. It is read once: the threadpool does not follow later
 * changes to the mask, and a child created by fork() keeps its parent's size.
 * If the mask can grow later, set the thread count you need with
 * _unsafe_reset_threadpool() before loading any model.
 */

namespace executorch::extension::threadpool {

class ThreadPool final {
 public:
  explicit ThreadPool(size_t thread_count = 0);
  ~ThreadPool() = default;

  // Make threadpool non copyable
  // Non-copyable: threadpool cannot be copied because it will
  // effectively require cloning of threadpool.
  // Cloning can be done by just calling create_thread_pool.
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Make threadpool non-movable.
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;

  /**
   * Returns the number of threads in the threadpool. This number does not
   * reflect temporary lowering via UseNThreadsThreadPoolGuard.
   */
  size_t get_thread_count() const;

  /**
   * INTERNAL: Resets the threadpool by creating a new threadpool with requested
   * # of threads. This is not a thread safe call. When calling this method,
   * threads of the threadpool might be doing some work. If the reset replaces
   * the threadpool, a pointer returned by get_pthreadpool() is no longer
   * valid, while one returned by get_shared_pthreadpool() keeps the old
   * threadpool alive until it is released. So the XNNPACK parts of a method
   * loaded before this call keep the old thread count until the method is
   * destroyed, and its CpuBackend parts fail to run. Resetting while a
   * CpuBackend part is loading or running is not safe. This method is a
   * private API, which will later be replaced by something that allows
   * creating of threadpool with requested size and use such a threadpool with
   * backend delegates, custom ops or optimized lib.
   * For Meta internal use, there is
   * executorch::extension::threadpool::UseNThreadsThreadPoolGuard API that
   * provides a safer way to select a subset of threads, from threadpool, to run
   * the model on.
   *
   * @returns false if creating the new threadpool fails, keeping the current
   *     one if there is one; true otherwise. If worker threads fail to start,
   *     it still returns true with the requested thread count, and destroying
   *     that threadpool later, including at process exit, can crash. Some
   *     older pthreadpool versions hang in the reset instead. On 32-bit
   *     builds, a huge thread count can crash inside pthreadpool instead.
   */
  [[deprecated(
      "This API is experimental and may change without notice. Consider using UseNThreadsThreadPoolGuard")]]
  bool _unsafe_reset_threadpool(uint32_t num_threads);

  /**
   * INTERNAL: Destroys the threadpool. This is not a thread safe call. When
   * calling this method, threads of the threadpool might be doing some work.
   * As with _unsafe_reset_threadpool(), a pointer returned by get_pthreadpool()
   * is no longer valid, while one returned by get_shared_pthreadpool() keeps
   * the threadpool alive until it is released.
   */
  [[deprecated("This API is experimental and may change without notice.")]]
  void _unsafe_destroy_threadpool();

  /**
   * Run, in parallel, function fn(task_id) over task_id in range [0, range).
   * This function is blocking.  All input is processed by the time it returns.
   * NoThreadPoolGuard (see threadpool_guard.h) can used to disable use of
   * multiple threads with the scope of the guard When NoThreadPoolGuard is not
   * used all calls to run method are serialized.
   */
  void run(runtime::FunctionRef<void(size_t)> fn, size_t range);

 private:
  friend pthreadpool_t get_pthreadpool();
  friend std::shared_ptr<pthreadpool> get_shared_pthreadpool();

 private:
  // Held to change threadpool_ and thread_count_. run() holds it for the whole
  // parallel call, so that a reset or destroy cannot free the pool mid-run.
  std::mutex mutex_;
  // Held with mutex_ to change threadpool_, and alone to read it in the
  // getters, so that they do not wait for run().
  std::mutex threadpool_mutex_;
  std::shared_ptr<pthreadpool> threadpool_;
  // Changed under both locks and read without either, since a forked child
  // reads it to replace its threadpool, and a thread that held one at fork()
  // is gone.
  std::atomic<size_t> thread_count_;
};

/**
 * Returns the singleton instance of ThreadPool for ATen/TH multithreading.
 * If get_threadpool() returned in the parent before fork(), the child replaces
 * the inherited threadpool on its first call. The first get_threadpool() call
 * registers a fork handler for this, and forked children inherit it. A child
 * fork handler registered before that one can still get the inherited
 * threadpool. In a child of a forked child, such a handler's get_threadpool()
 * call can also hang if another thread was replacing the threadpool at fork().
 */
ThreadPool* get_threadpool();

/**
 * Returns the underlying pthreadpool instance used by the implementation of
 * ThreadPool returned by `get_threadpool()`. Only for use in external libraries
 * so as to unify threading across internal (i.e. ATen, etc.) and external (e.g.
 * NNPACK, QNNPACK, XNNPACK) use cases. The pointer is no longer valid after the
 * next ThreadPool::_unsafe_reset_threadpool() that replaces the threadpool, or
 * ThreadPool::_unsafe_destroy_threadpool(), so a caller that keeps the instance
 * should use get_shared_pthreadpool().
 */
pthreadpool_t get_pthreadpool();

/**
 * Same as get_pthreadpool(), but the caller shares ownership of the instance,
 * so it stays valid while the returned pointer is held, even after
 * ThreadPool::_unsafe_reset_threadpool() or
 * ThreadPool::_unsafe_destroy_threadpool(). For external libraries that keep
 * the instance, such as an XNNPACK runtime. Safe to call while another thread
 * resets or destroys the threadpool.
 */
std::shared_ptr<pthreadpool> get_shared_pthreadpool();

} // namespace executorch::extension::threadpool

namespace torch::executorch::threadpool { // DEPRECATED
// TODO(T197294990): Remove these deprecated aliases once all users have moved
// to the new `::executorch` namespaces. Note that threadpool incorrectly used
// the namespace `torch::executorch` instead of `torch::executor`.
using ::executorch::extension::threadpool::get_pthreadpool; // DEPRECATED
using ::executorch::extension::threadpool::get_threadpool; // DEPRECATED
using ::executorch::extension::threadpool::ThreadPool; // DEPRECATED
} // namespace torch::executorch::threadpool
