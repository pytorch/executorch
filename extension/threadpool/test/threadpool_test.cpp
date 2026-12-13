/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/threadpool/cpuinfo_utils.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/platform/log.h>
#include <executorch/runtime/platform/platform.h>
#include <executorch/runtime/platform/runtime.h>

#include <atomic>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

#include <executorch/extension/threadpool/threadpool_guard.h>

#include <gtest/gtest.h>

#if defined(__linux__) && !defined(__ANDROID__)
#include <sched.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#endif

using namespace ::testing;

namespace {

size_t div_round_up(const size_t divident, const size_t divisor) {
  return (divident + divisor - 1) / divisor;
}

void resize_and_fill_vector(std::vector<int32_t>& a, const size_t size) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<> distrib(1, size * 2);
  a.resize(size);
  auto generator = [&distrib, &gen]() { return distrib(gen); };
  std::generate(a.begin(), a.end(), generator);
}

void generate_add_test_inputs(
    std::vector<int32_t>& a,
    std::vector<int32_t>& b,
    std::vector<int32_t>& c_ref,
    std::vector<int32_t>& c,
    size_t vector_size) {
  resize_and_fill_vector(a, vector_size);
  resize_and_fill_vector(b, vector_size);
  resize_and_fill_vector(c, vector_size);
  resize_and_fill_vector(c_ref, vector_size);
  for (size_t i = 0, size = a.size(); i < size; ++i) {
    c_ref[i] = a[i] + b[i];
  }
}

void generate_reduce_test_inputs(
    std::vector<int32_t>& a,
    int32_t& c_ref,
    size_t vector_size) {
  resize_and_fill_vector(a, vector_size);
  c_ref = 0;
  for (size_t i = 0, size = a.size(); i < size; ++i) {
    c_ref += a[i];
  }
}

void run_lambda_with_size(
    std::function<void(size_t)> f,
    size_t range,
    size_t grain_size) {
  size_t num_grains = div_round_up(range, grain_size);

  auto threadpool = ::executorch::extension::threadpool::get_threadpool();
  threadpool->run(f, range);
}

// The pool has no more threads than the CPUs this process may run on.
bool may_use_more_than_one_cpu() {
#if defined(__linux__) && !defined(__ANDROID__)
  // Grows the mask as get_num_allowed_cpus() does, for kernels with more
  // possible CPUs than a cpu_set_t holds.
  for (int num_cpus = CPU_SETSIZE; num_cpus <= (1 << 20); num_cpus *= 2) {
    std::unique_ptr<cpu_set_t, void (*)(cpu_set_t*)> cpus(
        CPU_ALLOC(num_cpus), [](cpu_set_t* set) { CPU_FREE(set); });
    if (!cpus) {
      break;
    }
    const size_t size = CPU_ALLOC_SIZE(num_cpus);
    if (sched_getaffinity(0, size, cpus.get()) == 0) {
      return CPU_COUNT_S(size, cpus.get()) > 1;
    }
    if (errno != EINVAL) {
      break;
    }
  }
#endif
  return true;
}

#if defined(__linux__) && !defined(__ANDROID__)
// Limits this thread to the CPU it runs on, then prints the default pool size
// and the performance core count for the test to match. Failing to set the
// limit aborts instead.
[[noreturn]] void print_counts_on_one_cpu() {
  const int cpu = sched_getcpu();
  if (cpu < 0) {
    std::abort();
  }
  std::unique_ptr<cpu_set_t, void (*)(cpu_set_t*)> cpus(
      CPU_ALLOC(cpu + 1), [](cpu_set_t* set) { CPU_FREE(set); });
  if (!cpus) {
    std::abort();
  }
  const size_t size = CPU_ALLOC_SIZE(cpu + 1);
  CPU_ZERO_S(size, cpus.get());
  CPU_SET_S(cpu, size, cpus.get());
  if (sched_setaffinity(0, size, cpus.get()) != 0) {
    std::abort();
  }
  std::fprintf(
      stderr,
      "pool %zu perf %u end\n",
      ::executorch::extension::threadpool::get_threadpool()->get_thread_count(),
      static_cast<unsigned>(
          ::executorch::extension::cpuinfo::get_num_performant_cores()));
  std::exit(EXIT_SUCCESS);
}

// Counted, so that a test can tell that logging reached the callback.
int query_threadpool_log_calls = 0;

// A log callback that queries the threadpool, which deadlocks any threadpool
// call that logs while it holds the lock that get_pthreadpool() takes.
void query_threadpool_on_log(
    et_timestamp_t,
    et_pal_log_level_t,
    const char*,
    const char*,
    size_t,
    const char*,
    size_t) {
  ++query_threadpool_log_calls;
  ::executorch::extension::threadpool::get_pthreadpool();
}

// Resets and destroys log at Info, which logging can compile out.
constexpr bool kInfoLogsReachCallback = ET_LOG_ENABLED &&
    ::executorch::runtime::LogLevel::ET_MIN_LOG_LEVEL <=
        ::executorch::runtime::LogLevel::Info;
#endif

// Puts back the thread count a test changed, also when the test fails early.
struct RestoreThreadCount {
  ::executorch::extension::threadpool::ThreadPool* threadpool;
  uint32_t threads;
  ~RestoreThreadCount() {
    // @lint-ignore CLANGTIDY facebook-hte-Deprecated
    threadpool->_unsafe_reset_threadpool(threads);
  }
};
} // namespace

TEST(ThreadPoolTest, ParallelAdd) {
  executorch::runtime::runtime_init();

  std::vector<int32_t> a, b, c, c_ref;
  size_t vector_size = 100;
  size_t grain_size = 10;

  auto add_lambda = [&](size_t i) {
    size_t start_index = i * grain_size;
    size_t end_index = start_index + grain_size;
    end_index = std::min(end_index, vector_size);
    for (size_t j = start_index; j < end_index; ++j) {
      c[j] = a[j] + b[j];
    }
  };

  auto threadpool = ::executorch::extension::threadpool::get_threadpool();
  if (may_use_more_than_one_cpu()) {
    EXPECT_GT(threadpool->get_thread_count(), 1);
  }

  generate_add_test_inputs(a, b, c_ref, c, vector_size);
  run_lambda_with_size(add_lambda, vector_size, grain_size);
  EXPECT_EQ(c, c_ref);

  // Try smaller grain size
  grain_size = 5;
  generate_add_test_inputs(a, b, c_ref, c, vector_size);
  run_lambda_with_size(add_lambda, vector_size, grain_size);
  EXPECT_EQ(c, c_ref);

  vector_size = 7;
  generate_add_test_inputs(a, b, c_ref, c, vector_size);
  run_lambda_with_size(add_lambda, vector_size, grain_size);
  EXPECT_EQ(c, c_ref);

  vector_size = 7;
  grain_size = 5;
  generate_add_test_inputs(a, b, c_ref, c, vector_size);
  run_lambda_with_size(add_lambda, vector_size, grain_size);
  EXPECT_EQ(c, c_ref);
}

// Test parallel reduction where we acquire lock within lambda
TEST(ThreadPoolTest, ParallelReduce) {
  executorch::runtime::runtime_init();

  std::vector<int32_t> a;
  int32_t c = 0, c_ref = 0;
  size_t vector_size = 100;
  size_t grain_size = 11;
  std::mutex m;

  auto reduce_lambda = [&](size_t i) {
    size_t start_index = i * grain_size;
    size_t end_index = start_index + grain_size;
    end_index = std::min(end_index, vector_size);
    std::lock_guard<std::mutex> lock(m);
    for (size_t j = start_index; j < end_index; ++j) {
      c += a[j];
    }
  };

  auto threadpool = ::executorch::extension::threadpool::get_threadpool();
  if (may_use_more_than_one_cpu()) {
    EXPECT_GT(threadpool->get_thread_count(), 1);
  }

  generate_reduce_test_inputs(a, c_ref, vector_size);
  run_lambda_with_size(reduce_lambda, vector_size, grain_size);
  EXPECT_EQ(c, c_ref);

  vector_size = 7;
  c = c_ref = 0;
  generate_reduce_test_inputs(a, c_ref, vector_size);
  run_lambda_with_size(reduce_lambda, vector_size, grain_size);
  EXPECT_EQ(c, c_ref);
}

// Copied from
// caffe2/aten/src/ATen/test/test_thread_pool_guard.cp
TEST(TestNoThreadPoolGuard, TestThreadPoolGuard) {
  executorch::runtime::runtime_init();

  auto threadpool_ptr = ::executorch::extension::threadpool::get_pthreadpool();

  ASSERT_NE(threadpool_ptr, nullptr);
  {
    ::executorch::extension::threadpool::NoThreadPoolGuard g1;
    auto threadpool_ptr1 =
        ::executorch::extension::threadpool::get_pthreadpool();
    ASSERT_EQ(threadpool_ptr1, nullptr);

    {
      ::executorch::extension::threadpool::NoThreadPoolGuard g2;
      auto threadpool_ptr2 =
          ::executorch::extension::threadpool::get_pthreadpool();
      ASSERT_EQ(threadpool_ptr2, nullptr);
    }

    // Guard should restore prev value (nullptr)
    auto threadpool_ptr3 =
        ::executorch::extension::threadpool::get_pthreadpool();
    ASSERT_EQ(threadpool_ptr3, nullptr);
  }

  // Guard should restore prev value (pthreadpool_)
  auto threadpool_ptr4 = ::executorch::extension::threadpool::get_pthreadpool();
  ASSERT_NE(threadpool_ptr4, nullptr);
  ASSERT_EQ(threadpool_ptr4, threadpool_ptr);
}

TEST(TestNoThreadPoolGuard, TestRunWithGuard) {
  executorch::runtime::runtime_init();

  const std::vector<int64_t> array = {1, 2, 3};

  auto pool = ::executorch::extension::threadpool::get_threadpool();
  int64_t inner = 0;
  {
    // Run on same thread
    ::executorch::extension::threadpool::NoThreadPoolGuard g1;
    auto fn = [&array, &inner](const size_t task_id) {
      inner += array[task_id];
    };
    pool->run(fn, 3);

    // confirm the guard is on
    auto threadpool_ptr =
        ::executorch::extension::threadpool::get_pthreadpool();
    ASSERT_EQ(threadpool_ptr, nullptr);
  }
  ASSERT_EQ(inner, 6);
}

TEST(ThreadPoolTest, ResetKeepsSharedPthreadpoolUntilReleased) {
  executorch::runtime::runtime_init();
  auto* threadpool = ::executorch::extension::threadpool::get_threadpool();
  const RestoreThreadCount restore{
      threadpool, static_cast<uint32_t>(threadpool->get_thread_count())};
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  ASSERT_TRUE(threadpool->_unsafe_reset_threadpool(2));
  auto held = ::executorch::extension::threadpool::get_shared_pthreadpool();
  ASSERT_EQ(held.get(), ::executorch::extension::threadpool::get_pthreadpool());
  EXPECT_EQ(held.use_count(), 2);
  const std::weak_ptr<pthreadpool> released = held;

  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  ASSERT_TRUE(threadpool->_unsafe_reset_threadpool(3));
  EXPECT_NE(
      ::executorch::extension::threadpool::get_shared_pthreadpool().get(),
      held.get());
  std::vector<uint8_t> ran(64);
  pthreadpool_parallelize_1d(
      held.get(),
      [](void* context, size_t item) {
        static_cast<uint8_t*>(context)[item] = 1;
      },
      ran.data(),
      ran.size(),
      0);
  EXPECT_EQ(ran, std::vector<uint8_t>(64, 1));

  held.reset();
  EXPECT_TRUE(released.expired());
}

TEST(ThreadPoolTest, PthreadpoolGettersDuringReset) {
  executorch::runtime::runtime_init();
  auto* threadpool = ::executorch::extension::threadpool::get_threadpool();
  const RestoreThreadCount restore{
      threadpool, static_cast<uint32_t>(threadpool->get_thread_count())};
  // Reads the pool on other threads, as delegate loads do, during resets.
  std::atomic<bool> done{false};
  std::thread shared_loader([&done] {
    while (!done) {
      ::executorch::extension::threadpool::get_shared_pthreadpool();
    }
  });
  std::thread raw_loader([&done] {
    while (!done) {
      ::executorch::extension::threadpool::get_pthreadpool();
    }
  });
  for (uint32_t i = 0; i < 100; ++i) {
    // @lint-ignore CLANGTIDY facebook-hte-Deprecated
    EXPECT_TRUE(threadpool->_unsafe_reset_threadpool(2 + i % 2));
  }
  done = true;
  shared_loader.join();
  raw_loader.join();
}

#if defined(__linux__) && !defined(__ANDROID__)
// gtest runs death tests before the other tests, so the forked child creates
// the pool itself, and the CPU limit it sets does not reach the other tests.
TEST(ThreadPoolDeathTest, DefaultSizeHonorsCpuAffinity) {
  // A later run, as with --gtest_repeat, forks after the other tests created
  // the pool, and the child keeps that pool's size.
  static int runs = 0;
  if (runs++ > 0) {
    GTEST_SKIP() << "The pool may already exist in this process";
  }
  executorch::runtime::runtime_init();

  // A known performance core count drops to 1, and an unknown one stays 0.
  const char* expected =
      ::executorch::extension::cpuinfo::get_num_performant_cores() > 0
      ? "pool 1 perf 1 end"
      : "pool 1 perf 0 end";
  EXPECT_EXIT(
      print_counts_on_one_cpu(), ExitedWithCode(EXIT_SUCCESS), expected);
}

TEST(ThreadPoolTest, ForkedChildReleasesInheritedSharedPthreadpool) {
  executorch::runtime::runtime_init();
  auto* threadpool = ::executorch::extension::threadpool::get_threadpool();
  const RestoreThreadCount restore{
      threadpool, static_cast<uint32_t>(threadpool->get_thread_count())};
  // Destroying an inherited pool crashes once its thread stacks overflow
  // glibc's 40 MiB stack cache; 32 threads do with stacks as small as 1 MiB.
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  ASSERT_TRUE(threadpool->_unsafe_reset_threadpool(32));
  auto held = ::executorch::extension::threadpool::get_shared_pthreadpool();
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  ASSERT_TRUE(threadpool->_unsafe_reset_threadpool(2));
  // The child holds the last reference to a threadpool whose threads stayed
  // in the parent. Not a death test, whose "threadsafe" style would start the
  // child over with a threadpool of its own.
  const pid_t child = fork();
  ASSERT_NE(child, -1);
  if (child == 0) {
    held.reset();
    std::_Exit(EXIT_SUCCESS);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS)
      << "wait status " << status;
}

// Clang and GCC 14 or newer report all of these through __has_feature. Older
// GCC defines __SANITIZE_*__ only for address, thread and hwaddress, so with
// -fsanitize=leak alone the test runs there and fails, because LeakSanitizer
// reports the huge allocation as an error instead of returning null.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    defined(__SANITIZE_HWADDRESS__)
#define THREADPOOL_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) || __has_feature(leak_sanitizer) ||    \
    __has_feature(hwaddress_sanitizer)
#define THREADPOOL_TEST_SANITIZED 1
#endif
#endif

TEST(ThreadPoolTest, FailedResetKeepsTheThreadpool) {
#if defined(THREADPOOL_TEST_SANITIZED)
  GTEST_SKIP()
      << "sanitizers reserve too much address space or abort on huge allocations";
#endif
  constexpr uint64_t kAddressSpace = 32ull << 30;
  if (sizeof(void*) < 8) {
    GTEST_SKIP() << "needs a 64-bit address space";
  }
  executorch::runtime::runtime_init();
  const size_t count =
      ::executorch::extension::threadpool::get_threadpool()->get_thread_count();
  constexpr int kLimitNotSet = 2;
  // In a child, so the address space limit that makes the new threadpool fail
  // to allocate stays out of this process.
  const pid_t child = fork();
  ASSERT_NE(child, -1);
  if (child == 0) {
    // The first call in a child replaces the inherited threadpool.
    auto* threadpool = ::executorch::extension::threadpool::get_threadpool();
    // Held, so that a replacement threadpool cannot reuse its address.
    const auto kept =
        ::executorch::extension::threadpool::get_shared_pthreadpool();
    rlimit limit{};
    if (getrlimit(RLIMIT_AS, &limit) != 0) {
      std::_Exit(kLimitNotSet);
    }
    // Lower only the soft limit, so an inherited lower hard limit still works.
    limit.rlim_cur =
        std::min(limit.rlim_cur, static_cast<rlim_t>(kAddressSpace));
    if (setrlimit(RLIMIT_AS, &limit) != 0) {
      std::_Exit(kLimitNotSet);
    }
    executorch::runtime::register_pal(executorch::runtime::PalImpl::create(
        query_threadpool_on_log, __FILE__));
    // Ends the child if the reset deadlocks.
    alarm(10);
    // @lint-ignore CLANGTIDY facebook-hte-Deprecated
    const bool reset = threadpool->_unsafe_reset_threadpool(UINT32_MAX);
    // With Info logs compiled in, the callback runs at the start and failure.
    std::_Exit(
        !reset && threadpool->get_thread_count() == count &&
                ::executorch::extension::threadpool::get_pthreadpool() ==
                    kept.get() &&
                query_threadpool_log_calls >= (kInfoLogsReachCallback ? 2 : 0)
            ? EXIT_SUCCESS
            : EXIT_FAILURE);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "wait status " << status;
  if (WEXITSTATUS(status) == kLimitNotSet) {
    GTEST_SKIP() << "could not limit the address space";
  }
  EXPECT_EQ(WEXITSTATUS(status), EXIT_SUCCESS);
}

TEST(ThreadPoolTest, ResetAndDestroyDoNotLogUnderTheirLocks) {
  if (!kInfoLogsReachCallback) {
    GTEST_SKIP() << "needs Info logs, which call the log callback";
  }
  executorch::runtime::runtime_init();
  auto* threadpool = ::executorch::extension::threadpool::get_threadpool();
  const RestoreThreadCount restore{
      threadpool, static_cast<uint32_t>(threadpool->get_thread_count())};
  // 1 thread starts no workers, and ThreadSanitizer lets a forked child start
  // threads only if its parent had none.
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  ASSERT_TRUE(threadpool->_unsafe_reset_threadpool(1));
  // In a child, so the log callback and the destroyed threadpool stay out of
  // this process.
  const pid_t child = fork();
  ASSERT_NE(child, -1);
  if (child == 0) {
    // The first call in a child replaces the inherited threadpool.
    threadpool = ::executorch::extension::threadpool::get_threadpool();
    // Held, so that the reset also logs that the old threadpool is in use.
    const auto kept =
        ::executorch::extension::threadpool::get_shared_pthreadpool();
    const auto count =
        static_cast<uint32_t>(threadpool->get_thread_count() + 1);
    executorch::runtime::register_pal(executorch::runtime::PalImpl::create(
        query_threadpool_on_log, __FILE__));
    // Ends the child if the reset or the destroy deadlocks.
    alarm(10);
    // @lint-ignore CLANGTIDY facebook-hte-Deprecated
    const bool reset = threadpool->_unsafe_reset_threadpool(count);
    const bool resized = threadpool->get_thread_count() == count;
    // @lint-ignore CLANGTIDY facebook-hte-Deprecated
    threadpool->_unsafe_destroy_threadpool();
    // The reset start, the note about the old threadpool, and the destroy.
    std::_Exit(
        reset && resized && query_threadpool_log_calls >= 3 ? EXIT_SUCCESS
                                                            : EXIT_FAILURE);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS)
      << "wait status " << status;
}

#if defined(__SANITIZE_THREAD__)
#define THREADPOOL_TEST_THREAD_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define THREADPOOL_TEST_THREAD_SANITIZED 1
#endif
#endif

TEST(ThreadPoolTest, ForkedChildReplacesThreadpoolThatIsRunning) {
#if defined(THREADPOOL_TEST_THREAD_SANITIZED)
  GTEST_SKIP()
      << "ThreadSanitizer lets a forked child start threads only if its parent had none";
#endif
  executorch::runtime::runtime_init();
  auto* threadpool = ::executorch::extension::threadpool::get_threadpool();
  std::atomic<bool> running{false};
  std::atomic<bool> forked{false};
  std::thread runner([&] {
    threadpool->run(
        [&](size_t) {
          running = true;
          while (!forked) {
          }
        },
        1);
  });
  while (!running) {
  }
  const pid_t child = fork();
  if (child == 0) {
    // Ends the child if the replacement waits for the parent's run.
    alarm(10);
    auto* replaced = ::executorch::extension::threadpool::get_threadpool();
    std::_Exit(
        replaced != nullptr && replaced != threadpool ? EXIT_SUCCESS
                                                      : EXIT_FAILURE);
  }
  forked = true;
  runner.join();
  ASSERT_NE(child, -1);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS)
      << "wait status " << status;
}
#endif
