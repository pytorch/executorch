/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <executorch/extension/cuda/runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__) && !defined(EXECUTORCH_USE_HIP)
#include <dlfcn.h>
#endif

#include <executorch/backends/cuda/runtime/cuda_allocator.h>
#include <executorch/backends/cuda/runtime/cuda_delegate_handle.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/platform/platform.h>

using executorch::backends::cuda::CudaAllocator;
using executorch::backends::cuda::CudaGraphPhase;
using executorch::backends::cuda::CudaGraphState;
using executorch::runtime::Error;
using executorch::runtime::etensor::DeviceIndex;

#if defined(__linux__) && !defined(EXECUTORCH_USE_HIP)
// Force rounding independently of how the GPU packs its allocations.
namespace {
alignas(4096) thread_local char fake_storage[16384];
thread_local void* fake_block = fake_storage + 256;
thread_local int fake_malloc_remaining = 0;
thread_local void* freed_fake_block = nullptr;
thread_local size_t fake_malloc_size = 0;
thread_local int fake_free_count = 0;
// While set, records each cudaFreeAsync and cudaStreamSynchronize on this
// thread, with the pointer it frees and its stream.
using StreamCall = std::tuple<std::string, void*, cudaStream_t>;
thread_local std::vector<StreamCall>* stream_calls = nullptr;
// While set, each cudaFreeAsync on this thread fails instead of freeing.
thread_local bool refuse_free_async = false;
// While set, each cudaStreamCreate on this thread fails, as on a full GPU.
thread_local bool refuse_stream_create = false;
// Calls of cudaStreamCreate on any thread, refused ones included.
std::atomic<int> stream_creates{0};
// Stages of a race of two first checks of a device: once armed, the first
// cudaStreamCreate waits for both checks to query the device and then fails,
// and the second waits until the first check has returned.
enum RaceStage : int { kNoRace, kRaceArmed, kFirstCreateFailed, kRaceDone };
std::atomic<int> race_stage{kNoRace};
std::atomic<int> race_pool_queries{0};
std::atomic<bool> race_first_check_returned{false};

// Gives up after a few seconds, so a broken race fails instead of hanging.
template <typename Condition>
void wait_until(const Condition& condition) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!condition() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
}
} // namespace

// Weak, so the real ones win if a static CUDA runtime is linked in. The linker
// can still leave them out, and then a stand-in has nothing to call.
extern "C" __attribute__((weak)) cudaError_t
cudaMalloc(void** ptr, size_t size) {
  if (fake_malloc_remaining > 0) {
    --fake_malloc_remaining;
    *ptr = fake_block;
    fake_malloc_size = size;
    return cudaSuccess;
  }
  static const auto real = reinterpret_cast<cudaError_t (*)(void**, size_t)>(
      dlsym(RTLD_NEXT, "cudaMalloc"));
  if (real == nullptr) {
    ADD_FAILURE() << "the test replaced cudaMalloc but found no real one";
    return cudaErrorUnknown;
  }
  return real(ptr, size);
}

extern "C" __attribute__((weak)) cudaError_t cudaFree(void* ptr) {
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  const auto begin = reinterpret_cast<uintptr_t>(fake_storage);
  if (address >= begin && address < begin + sizeof(fake_storage)) {
    freed_fake_block = ptr;
    ++fake_free_count;
    return cudaSuccess;
  }
  static const auto real =
      reinterpret_cast<cudaError_t (*)(void*)>(dlsym(RTLD_NEXT, "cudaFree"));
  if (real == nullptr) {
    ADD_FAILURE() << "the test replaced cudaFree but found no real one";
    return cudaErrorUnknown;
  }
  return real(ptr);
}

extern "C" __attribute__((weak)) cudaError_t
cudaFreeAsync(void* ptr, cudaStream_t stream) {
  if (stream_calls != nullptr) {
    stream_calls->emplace_back("cudaFreeAsync", ptr, stream);
  }
  if (refuse_free_async) {
    return cudaErrorStreamCaptureImplicit;
  }
  static const auto real =
      reinterpret_cast<cudaError_t (*)(void*, cudaStream_t)>(
          dlsym(RTLD_NEXT, "cudaFreeAsync"));
  if (real == nullptr) {
    ADD_FAILURE() << "the test replaced cudaFreeAsync but found no real one";
    return cudaErrorUnknown;
  }
  return real(ptr, stream);
}

extern "C" __attribute__((weak)) cudaError_t
cudaStreamSynchronize(cudaStream_t stream) {
  if (stream_calls != nullptr) {
    stream_calls->emplace_back("cudaStreamSynchronize", nullptr, stream);
  }
  static const auto real = reinterpret_cast<cudaError_t (*)(cudaStream_t)>(
      dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
  if (real == nullptr) {
    ADD_FAILURE()
        << "the test replaced cudaStreamSynchronize but found no real one";
    return cudaErrorUnknown;
  }
  return real(stream);
}

extern "C" __attribute__((weak)) cudaError_t
cudaStreamCreate(cudaStream_t* stream) {
  ++stream_creates;
  if (refuse_stream_create) {
    return cudaErrorMemoryAllocation;
  }
  int armed = kRaceArmed;
  if (race_stage.compare_exchange_strong(armed, kFirstCreateFailed)) {
    wait_until([] { return race_pool_queries >= 2; });
    return cudaErrorMemoryAllocation;
  }
  int failed = kFirstCreateFailed;
  if (race_stage.compare_exchange_strong(failed, kRaceDone)) {
    wait_until([] { return race_first_check_returned.load(); });
  }
  static const auto real = reinterpret_cast<cudaError_t (*)(cudaStream_t*)>(
      dlsym(RTLD_NEXT, "cudaStreamCreate"));
  if (real == nullptr) {
    ADD_FAILURE() << "the test replaced cudaStreamCreate but found no real one";
    return cudaErrorUnknown;
  }
  return real(stream);
}

extern "C" __attribute__((weak)) cudaError_t
cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) {
  if (attribute == cudaDevAttrMemoryPoolsSupported && race_stage != kNoRace) {
    ++race_pool_queries;
  }
  static const auto real =
      reinterpret_cast<cudaError_t (*)(int*, cudaDeviceAttr, int)>(
          dlsym(RTLD_NEXT, "cudaDeviceGetAttribute"));
  if (real == nullptr) {
    ADD_FAILURE()
        << "the test replaced cudaDeviceGetAttribute but found no real one";
    return cudaErrorUnknown;
  }
  return real(value, attribute, device);
}
#endif

class CudaAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {
    et_pal_init();

    cudaError_t err = cudaGetDeviceCount(&device_count_);
    if (err != cudaSuccess || device_count_ == 0) {
      // A job that requires a device without memory pools requires a device:
      // skipping here would leave the fallback untested while the job passes.
      if (std::getenv("EXECUTORCH_CUDA_TEST_REQUIRE_NO_MEMORY_POOLS") !=
          nullptr) {
        FAIL() << "this job expects a CUDA device, but none is available";
      }
      GTEST_SKIP() << "CUDA not available";
    }
  }

  // The pool is meant to stay warm, so without this a test that measured
  // reserved bytes would see whatever an earlier one left behind, and the order
  // would matter.
  void TearDown() override {
    if (device_count_ > 0) {
      CudaAllocator::release_cached_memory(-1);
    }
  }

  // One past the last valid device ordinal, so switching to it always fails.
  // Only the tests that need such an ordinal call this, so the fit check lives
  // here rather than in SetUp, where it would also skip the device-0 tests.
  DeviceIndex missing_device() const {
    return static_cast<DeviceIndex>(device_count_);
  }

  // missing_device() has to stay a valid-but-absent ordinal. DeviceIndex is
  // int8_t, so on a host with more than 127 visible GPUs the count wraps to a
  // negative index (which the >= -1 argument check rejects for a different
  // reason) or, at 256, back onto real device 0.
  bool missing_device_fits() const {
    return device_count_ <= std::numeric_limits<DeviceIndex>::max();
  }

  int device_count_ = 0;
};

// A distinct backend class would bring back a second allocator singleton.
static_assert(
    std::is_same_v<CudaAllocator, executorch::extension::cuda::CudaAllocator>);

TEST(CudaAllocatorCompatibilityTest, OnlyTheSingletonCanBeConstructed) {
  EXPECT_FALSE(std::is_default_constructible_v<CudaAllocator>);
  EXPECT_FALSE(std::is_copy_constructible_v<CudaAllocator>);
  EXPECT_FALSE(std::is_move_constructible_v<CudaAllocator>);
  EXPECT_FALSE(std::is_copy_assignable_v<CudaAllocator>);
  EXPECT_FALSE(std::is_move_assignable_v<CudaAllocator>);
}

TEST_F(CudaAllocatorTest, CopyRoundtrip) {
  CudaAllocator& a = CudaAllocator::instance();
  constexpr size_t N = 1024;
  auto res = a.allocate(N, 0);
  ASSERT_TRUE(res.ok());
  void* dptr = res.get();

  std::vector<uint8_t> h_src(N, 42), h_dst(N, 0);
  ASSERT_EQ(a.copy_host_to_device(dptr, h_src.data(), N, 0), Error::Ok);
  EXPECT_EQ(a.copy_device_to_host(h_dst.data(), dptr, N, 0), Error::Ok);
  EXPECT_EQ(h_src, h_dst);

  a.deallocate(dptr, 0);
}

TEST_F(CudaAllocatorTest, CopyRoundtripWithCallerStream) {
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(device, 0) << "test assumes single GPU device 0";
  // TODO: validate caller stream device matches index once CallerStreamGuard
  // exposes device. For now assert single-GPU case.
  cudaStream_t s;
  ASSERT_EQ(cudaStreamCreate(&s), cudaSuccess);
  {
    executorch::extension::cuda::CallerStreamGuard g(s);

    CudaAllocator& a = CudaAllocator::instance();
    auto res = a.allocate(256, 0);
    ASSERT_TRUE(res.ok());
    void* d = res.get();
    std::vector<uint8_t> h_src(256, 5), h_dst(256, 0);
    ASSERT_EQ(a.copy_host_to_device(d, h_src.data(), 256, 0), Error::Ok);
    EXPECT_EQ(a.copy_device_to_host(h_dst.data(), d, 256, 0), Error::Ok);
    EXPECT_EQ(h_src, h_dst);
    EXPECT_EQ(cudaStreamSynchronize(s), cudaSuccess);

    a.deallocate(d, 0);
  }
  ASSERT_EQ(cudaStreamDestroy(s), cudaSuccess);
}

// The compatibility header has no HIP names for non-blocking streams or host
// callbacks.
#if !defined(EXECUTORCH_USE_HIP)
// A method can be loaded on one stream and run on another that is not ordered
// after it, so synchronize() has to wait for the stream the copies used: the
// caller stream when one is set, otherwise the default stream.
TEST_F(CudaAllocatorTest, SynchronizeWaitsForTheCopyStream) {
  const cudaHostFn_t hold = [](void* flag) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    static_cast<std::atomic<bool>*>(flag)->store(true);
  };
  cudaStream_t caller;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&caller, cudaStreamNonBlocking), cudaSuccess);
  for (cudaStream_t s : {caller, cudaStream_t{nullptr}}) {
    std::optional<executorch::extension::cuda::CallerStreamGuard> g;
    if (s != nullptr) {
      g.emplace(s);
    }
    std::atomic<bool> done{false};
    ASSERT_EQ(cudaLaunchHostFunc(s, hold, &done), cudaSuccess);
    EXPECT_EQ(CudaAllocator::instance().synchronize(0), Error::Ok);
    EXPECT_TRUE(done.load())
        << (s != nullptr ? "caller" : "default") << " stream";
    // If synchronize() did not wait, the callback must still finish before
    // `done` goes out of scope.
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(caller), cudaSuccess);

  // A caller stream of nullptr names the default stream of the current
  // device, so with another device current, synchronize(0) still has to wait
  // for device 0.
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count < 2) {
    return;
  }
  std::atomic<bool> done{false};
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaLaunchHostFunc(nullptr, hold, &done), cudaSuccess);
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  {
    executorch::extension::cuda::CallerStreamGuard g(nullptr);
    EXPECT_EQ(CudaAllocator::instance().synchronize(0), Error::Ok);
  }
  EXPECT_TRUE(done.load()) << "default stream of device 0, device 1 current";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
}
#endif // !EXECUTORCH_USE_HIP

TEST_F(CudaAllocatorTest, CopyHostToDeviceNullDstReturnsInvalidArgument) {
  CudaAllocator& a = CudaAllocator::instance();
  // null dst should fail gracefully not CHECK abort
  std::vector<uint8_t> h(8, 1);
  Error e = a.copy_host_to_device(nullptr, h.data(), 8, 0);
  EXPECT_EQ(e, Error::InvalidArgument)
      << "expected InvalidArgument for null dst, got "
      << static_cast<uint32_t>(e);
}

TEST_F(CudaAllocatorTest, CopyHostToDeviceNullSrcReturnsInvalidArgument) {
  CudaAllocator& a = CudaAllocator::instance();
  void* dummy_dst = reinterpret_cast<void*>(0x1);
  Error e = a.copy_host_to_device(dummy_dst, nullptr, 8, 0);
  EXPECT_EQ(e, Error::InvalidArgument)
      << "expected InvalidArgument for null src, got "
      << static_cast<uint32_t>(e);
}

TEST_F(CudaAllocatorTest, CopyDeviceToHostNullDstReturnsInvalidArgument) {
  CudaAllocator& a = CudaAllocator::instance();
  void* dummy_src = reinterpret_cast<void*>(0x1);
  Error e = a.copy_device_to_host(nullptr, dummy_src, 8, 0);
  EXPECT_EQ(e, Error::InvalidArgument)
      << "expected InvalidArgument for null dst, got "
      << static_cast<uint32_t>(e);
}

TEST_F(CudaAllocatorTest, CopyDeviceToHostNullSrcReturnsInvalidArgument) {
  CudaAllocator& a = CudaAllocator::instance();
  std::vector<uint8_t> h(8, 1);
  // null src should fail gracefully not CHECK abort
  Error e = a.copy_device_to_host(h.data(), nullptr, 8, 0);
  EXPECT_EQ(e, Error::InvalidArgument)
      << "expected InvalidArgument for null src, got "
      << static_cast<uint32_t>(e);
}

TEST_F(CudaAllocatorTest, AllocateOnMissingDeviceFails) {
  if (!missing_device_fits()) {
    GTEST_SKIP() << "device count " << device_count_
                 << " leaves no absent ordinal in DeviceIndex";
  }
  CudaAllocator& a = CudaAllocator::instance();
  (void)cudaGetLastError();
  auto res = a.allocate(1024, missing_device());
  ASSERT_FALSE(res.ok()) << "allocate must not report success for device "
                         << static_cast<int>(missing_device())
                         << ", which does not exist";
  EXPECT_EQ(res.error(), Error::Internal);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(CudaAllocatorTest, FailedAllocationLeavesNoPendingCudaError) {
  // Far beyond any device, so every allocation entry point fails in the CUDA
  // runtime rather than in an argument check.
  constexpr size_t kImpossible = size_t{1} << 50;
  CudaAllocator& a = CudaAllocator::instance();
  (void)cudaGetLastError();

  auto sync = a.allocate(kImpossible, 0);
  if (sync.ok()) {
    a.deallocate(sync.get(), 0);
  }
  ASSERT_FALSE(sync.ok());
  EXPECT_EQ(sync.error(), Error::MemoryAllocationFailed);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  auto async =
      CudaAllocator::allocate_async(kImpossible, 0, cudaStreamPerThread);
  if (async.ok()) {
    CudaAllocator::deallocate_async(async.get(), 0, cudaStreamPerThread);
  }
  ASSERT_FALSE(async.ok());
  EXPECT_EQ(async.error(), Error::MemoryAllocationFailed);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  auto ordered = CudaAllocator::allocate_stream_ordered(
      kImpossible, 0, cudaStreamPerThread);
  if (ordered.ok()) {
    (void)CudaAllocator::deallocate_stream_ordered(
        ordered.get(), 0, cudaStreamPerThread);
  }
  ASSERT_FALSE(ordered.ok());
  EXPECT_EQ(ordered.error(), Error::MemoryAllocationFailed);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(CudaAllocatorTest, LargeAlignmentsWithLiveBlocksRoundtrip) {
  (void)cudaGetLastError();
  CudaAllocator& a = CudaAllocator::instance();
  for (int cycle = 0; cycle < 64; ++cycle) {
    std::vector<void*> live;
    for (size_t alignment : {512, 4096}) {
      for (size_t nbytes : {1, 256, 512, 1000, 2048, 8192, 65536}) {
        SCOPED_TRACE(
            testing::Message() << cycle << ": " << alignment << ", " << nbytes);
        auto res = a.allocate(nbytes, 0, alignment);
        EXPECT_TRUE(res.ok());
        if (!res.ok()) {
          for (void* ptr : live) {
            a.deallocate(ptr, 0);
          }
          return;
        }
        void* ptr = res.get();
        live.push_back(ptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % alignment, 0u);
        std::vector<uint8_t> src(nbytes, cycle + live.size()), dst(nbytes, 0);
        EXPECT_EQ(a.copy_host_to_device(ptr, src.data(), nbytes, 0), Error::Ok);
        EXPECT_EQ(a.copy_device_to_host(dst.data(), ptr, nbytes, 0), Error::Ok);
        EXPECT_EQ(src, dst);
      }
    }
    for (void* ptr : live) {
      a.deallocate(ptr, 0);
      EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }
  }
}

TEST_F(CudaAllocatorTest, ConcurrentAlignedAllocations) {
  std::vector<std::thread> threads;
  threads.reserve(4);
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([] {
      CudaAllocator& a = CudaAllocator::instance();
      for (int cycle = 0; cycle < 32; ++cycle) {
        for (size_t alignment : {256, 4096}) {
          auto res = a.allocate(1000, 0, alignment);
          ASSERT_TRUE(res.ok());
          EXPECT_EQ(reinterpret_cast<uintptr_t>(res.get()) % alignment, 0u);
          a.deallocate(res.get(), 0);
          EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

// A device call would fail with Internal instead of the size validation error.
TEST_F(CudaAllocatorTest, PaddingOverflowFailsBeforeAnyCudaCall) {
  if (!missing_device_fits()) {
    GTEST_SKIP() << "device count " << device_count_
                 << " leaves no absent ordinal in DeviceIndex";
  }
  CudaAllocator& a = CudaAllocator::instance();
  for (size_t alignment : {512, 4096}) {
    const size_t largest = std::numeric_limits<size_t>::max() - (alignment - 1);
    auto overflow = a.allocate(largest + 1, missing_device(), alignment);
    ASSERT_FALSE(overflow.ok());
    EXPECT_EQ(overflow.error(), Error::InvalidArgument);

    auto fits = a.allocate(largest, missing_device(), alignment);
    ASSERT_FALSE(fits.ok());
    EXPECT_EQ(fits.error(), Error::Internal);
  }
}

#if defined(__linux__) && !defined(EXECUTORCH_USE_HIP)
class CudaAllocatorStandInTest : public CudaAllocatorTest {
 protected:
  void SetUp() override {
    CudaAllocatorTest::SetUp();
    if (IsSkipped()) {
      return;
    }
    auto& a = CudaAllocator::instance();
    fake_block = fake_storage + 256;
    fake_malloc_remaining = 1;
    freed_fake_block = nullptr;
    auto probe = a.allocate(1024, 0);
    const bool malloc_replaced = fake_malloc_remaining == 0;
    fake_malloc_remaining = 0;
    if (probe.ok()) {
      a.deallocate(probe.get(), 0);
    }
    if (!malloc_replaced || freed_fake_block != fake_block) {
      GTEST_SKIP()
          << "cudaMalloc and cudaFree cannot be replaced in this build";
    }
    fake_malloc_size = 0;
    fake_free_count = 0;
  }

  void TearDown() override {
    fake_malloc_remaining = 0;
    CudaAllocatorTest::TearDown();
  }
};

// A free inside allocate() would wait for all work queued on the device.
TEST_F(CudaAllocatorStandInTest, AllocateMakesOneCallAndNeverFrees) {
  auto& a = CudaAllocator::instance();
  for (size_t alignment : {64, 256, 512, 4096}) {
    for (size_t offset : {0, 256}) {
      SCOPED_TRACE(testing::Message() << alignment << ", " << offset);
      fake_block = fake_storage + offset;
      fake_malloc_remaining = 1;
      fake_malloc_size = 0;
      fake_free_count = 0;
      auto res = a.allocate(1024, 0, alignment);
      ASSERT_TRUE(res.ok());
      EXPECT_EQ(fake_malloc_remaining, 0);
      EXPECT_EQ(fake_free_count, 0);
      EXPECT_EQ(
          fake_malloc_size, alignment > 256 ? 1024 + alignment - 1 : 1024);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(res.get()) % alignment, 0u);
      a.deallocate(res.get(), 0);
      EXPECT_EQ(freed_fake_block, fake_block);
      EXPECT_EQ(fake_free_count, 1);
    }
  }
}

// cudaMalloc promises 256 bytes, so a block that misses a smaller alignment
// is a broken runtime, not something padding should hide.
TEST_F(CudaAllocatorStandInTest, MisalignedBlockAtSmallAlignmentIsRefused) {
  auto& a = CudaAllocator::instance();
  fake_block = fake_storage + 128;
  fake_malloc_remaining = 1;
  fake_malloc_size = 0;
  fake_free_count = 0;
  auto res = a.allocate(1024, 0, 256);
  ASSERT_FALSE(res.ok());
  EXPECT_EQ(res.error(), Error::NotSupported);
  EXPECT_EQ(fake_malloc_size, 1024u);
  EXPECT_EQ(fake_free_count, 1);
  EXPECT_EQ(freed_fake_block, fake_block);
}

TEST_F(CudaAllocatorStandInTest, RoundedAllocationFreesOriginalPointer) {
  auto& a = CudaAllocator::instance();
  for (size_t alignment : {512, 4096}) {
    for (int cycle = 0; cycle < 64; ++cycle) {
      fake_block = fake_storage + 256;
      fake_malloc_remaining = 1;
      fake_free_count = 0;
      auto res = a.allocate(1024, 0, alignment);
      ASSERT_TRUE(res.ok());
      EXPECT_EQ(res.get(), fake_storage + alignment);
      a.deallocate(res.get(), 0);
      EXPECT_EQ(freed_fake_block, fake_block);
      EXPECT_EQ(fake_free_count, 1);
    }

    // A second live rounded block keeps the lock-free path from skipping the
    // lookup, so a stale entry for the reused address would be found.
    fake_block = fake_storage + alignment + 256;
    fake_malloc_remaining = 1;
    auto live = a.allocate(1024, 0, alignment);
    ASSERT_TRUE(live.ok());
    fake_block = fake_storage + alignment;
    fake_malloc_remaining = 1;
    auto reused = a.allocate(1024, 0, alignment);
    ASSERT_TRUE(reused.ok());
    EXPECT_EQ(reused.get(), fake_block);
    a.deallocate(reused.get(), 0);
    EXPECT_EQ(freed_fake_block, fake_block);
    a.deallocate(live.get(), 0);
    EXPECT_EQ(freed_fake_block, fake_storage + alignment + 256);
  }
}
#endif

TEST_F(CudaAllocatorTest, CopyHostToDeviceOnMissingDeviceFails) {
  if (!missing_device_fits()) {
    GTEST_SKIP() << "device count " << device_count_
                 << " leaves no absent ordinal in DeviceIndex";
  }
  CudaAllocator& a = CudaAllocator::instance();
  constexpr size_t N = 64;
  auto res = a.allocate(N, 0);
  ASSERT_TRUE(res.ok());
  void* dptr = res.get();

  std::vector<uint8_t> h(N, 7);
  EXPECT_EQ(
      a.copy_host_to_device(dptr, h.data(), N, missing_device()),
      Error::Internal);

  a.deallocate(dptr, 0);
}

TEST_F(CudaAllocatorTest, CopyDeviceToHostOnMissingDeviceFails) {
  if (!missing_device_fits()) {
    GTEST_SKIP() << "device count " << device_count_
                 << " leaves no absent ordinal in DeviceIndex";
  }
  CudaAllocator& a = CudaAllocator::instance();
  constexpr size_t N = 64;
  auto res = a.allocate(N, 0);
  ASSERT_TRUE(res.ok());
  void* dptr = res.get();

  std::vector<uint8_t> h(N, 0);
  EXPECT_EQ(
      a.copy_device_to_host(h.data(), dptr, N, missing_device()),
      Error::Internal);

  a.deallocate(dptr, 0);
}

// The pool attributes these exercise have no HIP equivalent in the
// compatibility header, and the allocator's pool code is compiled out on ROCm
// for the same reason, so there is nothing to test there.
#if !defined(EXECUTORCH_USE_HIP)

namespace {
uint64_t reserved_bytes(cudaMemPool_t pool) {
  uint64_t reserved = 0;
  EXPECT_EQ(
      cudaMemPoolGetAttribute(
          pool, cudaMemPoolAttrReservedMemCurrent, &reserved),
      cudaSuccess);
  return reserved;
}

bool device_supports_memory_pools(int device) {
  int value = 0;
  return cudaDeviceGetAttribute(
             &value, cudaDevAttrMemoryPoolsSupported, device) == cudaSuccess &&
      value != 0;
}
} // namespace

// The fallback tests only mean something on a device without memory pools,
// and skip elsewhere. A job whose runner is meant to have no pools sets this
// variable, so a runner that gains them fails instead of skipping and leaving
// the fallback untested while the job stays green.
class CudaAllocatorNoPoolTest : public CudaAllocatorTest {
 protected:
  void SetUp() override {
    CudaAllocatorTest::SetUp();
    if (IsSkipped() || !device_supports_memory_pools(0)) {
      return;
    }
    if (std::getenv("EXECUTORCH_CUDA_TEST_REQUIRE_NO_MEMORY_POOLS") !=
        nullptr) {
      FAIL() << "this job expects a device without memory pools, but device 0 "
                "supports them, so the fallback would go untested";
    }
    GTEST_SKIP() << "device 0 supports memory pools; covered by the pool tests";
  }
};

// The pool tests below only mean something on a device with memory pools.
// Data-center GPUs in TCC mode on Windows have none, and there the allocator
// takes the synchronous path the CudaAllocatorNoPoolTest cases check.
class CudaAllocatorPoolTest : public CudaAllocatorTest {
 protected:
  void SetUp() override {
    CudaAllocatorTest::SetUp();
    if (!IsSkipped() && !device_supports_memory_pools(0)) {
      GTEST_SKIP() << "device 0 does not support memory pools";
    }
  }
};

// Works on every device: with memory pools through the pool, without them
// through cudaMalloc. This is what failed on a device without pools, where
// cudaMallocAsync returned cudaErrorNotSupported and nothing fell back.
TEST_F(CudaAllocatorTest, AllocateAsyncRoundtrip) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  constexpr size_t kBytes = 1u << 20;
  auto res = CudaAllocator::allocate_async(kBytes, 0, stream);
  ASSERT_TRUE(res.ok()) << "allocate_async failed on device 0";
  std::vector<uint8_t> h_src(kBytes, 9), h_dst(kBytes, 0);
  ASSERT_EQ(
      cudaMemcpyAsync(
          res.get(), h_src.data(), kBytes, cudaMemcpyHostToDevice, stream),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpyAsync(
          h_dst.data(), res.get(), kBytes, cudaMemcpyDeviceToHost, stream),
      cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(h_src, h_dst);

  CudaAllocator::deallocate_async(res.get(), 0, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Without memory pools the allocation comes from cudaMalloc, and the matching
// free has to release it with cudaFree: cudaFreeAsync on that memory fails and
// leaves the block allocated, and a free skipped by mistake leaks it.
TEST_F(CudaAllocatorNoPoolTest, FallsBackWithoutMemoryPools) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  auto res = CudaAllocator::allocate_async(4096, -1, stream);
  ASSERT_TRUE(res.ok());
  EXPECT_EQ(cudaMemsetAsync(res.get(), 0, 4096, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  CudaAllocator::deallocate_async(res.get(), -1, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, res.get()), cudaSuccess);
  EXPECT_NE(attributes.type, cudaMemoryTypeDevice)
      << "the fallback allocation was not released by deallocate_async";

  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// The fallback must not run inside a graph capture. In relaxed mode cudaMalloc
// and cudaFree succeed there, so a block freed during capture would be handed
// out again while every replay of the graph still writes to it. Refusing keeps
// the loud failure the stream-ordered call gave before.
TEST_F(CudaAllocatorNoPoolTest, FallbackRefusesWhileCapturing) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  auto backend = CudaAllocator::allocate_async(4096, 0, stream);
  auto scratch = CudaAllocator::allocate_stream_ordered(4096, 0, stream);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  EXPECT_FALSE(backend.ok()) << "allocate_async fell back inside a capture";
  EXPECT_FALSE(scratch.ok())
      << "allocate_stream_ordered fell back inside a capture";
  if (graph != nullptr) {
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// The other half: a block freed while a capture records work that uses it
// must stay allocated, or the next allocation can get the same memory while
// every replay still writes to it. Both free paths, through a replay.
TEST_F(CudaAllocatorNoPoolTest, FallbackKeepsBlocksFreedWhileCapturing) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  constexpr size_t kBytes = 4096;
  auto backend = CudaAllocator::allocate_async(kBytes, 0, stream);
  auto scratch = CudaAllocator::allocate_stream_ordered(kBytes, 0, stream);
  ASSERT_TRUE(backend.ok());
  ASSERT_TRUE(scratch.ok());

  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(backend.get(), 0x5a, kBytes, stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(scratch.get(), 0x5a, kBytes, stream), cudaSuccess);
  CudaAllocator::deallocate_async(backend.get(), 0, stream);
  EXPECT_EQ(
      CudaAllocator::deallocate_stream_ordered(scratch.get(), 0, stream),
      Error::NotSupported)
      << "a block kept during capture must be reported, not freed silently";
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  cudaGraphExec_t graph_exec = nullptr;
  ASSERT_EQ(
      cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
      cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(graph_exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  for (void* block : {backend.get(), scratch.get()}) {
    cudaPointerAttributes attributes{};
    ASSERT_EQ(cudaPointerGetAttributes(&attributes, block), cudaSuccess);
    EXPECT_EQ(attributes.type, cudaMemoryTypeDevice)
        << "a block freed during capture was released while the graph uses it";
    std::vector<uint8_t> host(kBytes, 0);
    ASSERT_EQ(
        cudaMemcpy(host.data(), block, kBytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(host, std::vector<uint8_t>(kBytes, 0x5a));
  }

  ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  CudaAllocator::deallocate_async(backend.get(), 0, stream);
  EXPECT_EQ(
      CudaAllocator::deallocate_stream_ordered(scratch.get(), 0, stream),
      Error::Ok);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// A method that asks for a CUDA graph must run without one on such a device:
// its allocations would hit the capture refusal above and abort the process.
TEST_F(CudaAllocatorNoPoolTest, CudaGraphStaysOffWithoutMemoryPools) {
  CudaGraphState state;
  EXPECT_FALSE(state.start_warmup());
  EXPECT_EQ(state.phase, CudaGraphPhase::Disabled);
}

namespace {
// Takes nearly all free memory on the current device while it lives, so an
// allocation can only succeed with memory given back.
class FreeMemoryTaken {
 public:
  FreeMemoryTaken() {
    size_t free = 0;
    size_t total = 0;
    EXPECT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
    for (size_t size = free; size >= (1u << 20);) {
      void* block = nullptr;
      if (cudaMalloc(&block, size) == cudaSuccess) {
        blocks_.push_back(block);
      } else {
        (void)cudaGetLastError();
        size /= 2;
      }
    }
  }
  ~FreeMemoryTaken() {
    for (void* block : blocks_) {
      EXPECT_EQ(cudaFree(block), cudaSuccess);
    }
  }

 private:
  std::vector<void*> blocks_;
};

void CUDART_CB wait_for_release(void* released) {
  static_cast<std::shared_future<void>*>(released)->wait();
}

void CUDART_CB sleep_a_while(void*) {
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

void CUDART_CB set_flag(void* flag) {
  static_cast<std::atomic<bool>*>(flag)->store(true);
}

// Writes `ptr` on `stream` a while from now and then sets `done`, so only a
// wait for the device makes the memory safe to hand out again.
void write_later(
    void* ptr,
    size_t nbytes,
    cudaStream_t stream,
    std::atomic<bool>& done) {
  EXPECT_EQ(cudaLaunchHostFunc(stream, sleep_a_while, nullptr), cudaSuccess);
  EXPECT_EQ(cudaMemsetAsync(ptr, 0, nbytes, stream), cudaSuccess);
  EXPECT_EQ(cudaLaunchHostFunc(stream, set_flag, &done), cudaSuccess);
}
} // namespace

// Memory queued by deallocate_after_device_wait() may be all that is left. An
// allocation that runs out waits for the device, frees it and tries once more,
// on every allocation path.
TEST_F(CudaAllocatorTest, FullDeviceTakesBackMemoryAfterDeviceWait) {
  constexpr size_t kBytes = 64u << 20;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  for (const char* path :
       {"allocate_async", "allocate_stream_ordered", "allocate"}) {
    const std::string name = path;
    auto queued = CudaAllocator::allocate_async(kBytes, 0, nullptr);
    ASSERT_TRUE(queued.ok());
    // Static, as write_later() may still set it after a failed check.
    static std::atomic<bool> done;
    done = false;
    bool waited = false;
    auto again = [&] {
      const FreeMemoryTaken taken;
      write_later(queued.get(), kBytes, stream, done);
      CudaAllocator::deallocate_after_device_wait(queued.get(), 0);
      auto allocation = name == "allocate_async"
          ? CudaAllocator::allocate_async(kBytes, 0, nullptr)
          : name == "allocate_stream_ordered"
          ? CudaAllocator::allocate_stream_ordered(kBytes, 0, nullptr)
          : CudaAllocator::instance().allocate(kBytes, 0);
      // Read before `taken` frees its memory, which waits for the device.
      waited = done.load();
      return allocation;
    }();
    ASSERT_TRUE(again.ok()) << name << " did not take back the queued memory";
    EXPECT_TRUE(waited) << name
                        << " took back the memory before the work on it ended";
    EXPECT_FALSE(CudaAllocator::has_memory_after_device_wait(0));
    if (name == "allocate") {
      CudaAllocator::instance().deallocate(again.get(), 0);
    } else {
      CudaAllocator::deallocate_async(again.get(), 0, nullptr);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    CudaAllocator::release_cached_memory(-1);
  }
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// A free pass takes the queued memory off the list before it waits for the
// device, and frees it after. An allocation that runs out in between waits for
// that pass instead of failing.
TEST_F(CudaAllocatorTest, AllocationWaitsForAFreePassInProgress) {
  constexpr size_t kBytes = 64u << 20;
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  auto queued = CudaAllocator::allocate_async(kBytes, 0, nullptr);
  ASSERT_TRUE(queued.ok());
  auto again = [&] {
    const FreeMemoryTaken taken;
    CudaAllocator::deallocate_after_device_wait(queued.get(), 0);
    std::promise<void> release;
    std::shared_future<void> released = release.get_future().share();
    // Keeps the pass in its device wait until released.
    EXPECT_EQ(
        cudaLaunchHostFunc(stream, wait_for_release, &released), cudaSuccess);
    std::thread pass([] { (void)CudaAllocator::synchronize_device(0); });
    while (CudaAllocator::has_memory_after_device_wait(0)) {
      std::this_thread::yield();
    }
    std::thread releaser([&release] {
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
      release.set_value();
    });
    auto allocation = CudaAllocator::allocate_async(kBytes, 0, nullptr);
    releaser.join();
    pass.join();
    return allocation;
  }();
  EXPECT_TRUE(again.ok()) << "the allocation did not wait for the free pass";
  if (again.ok()) {
    CudaAllocator::deallocate_async(again.get(), 0, nullptr);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Each device has its own queue and free pass. A wait for device 1, and an
// allocation there that runs out with nothing queued for it, do not wait for a
// pass on device 0.
TEST_F(CudaAllocatorTest, DeviceWaitDoesNotWaitForAPassOnAnotherDevice) {
  if (device_count_ < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  auto queued = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
  ASSERT_TRUE(queued.ok());
  CudaAllocator::deallocate_after_device_wait(queued.get(), 0);
  std::promise<void> release;
  std::shared_future<void> released = release.get_future().share();
  // Keeps the pass on device 0 in its device wait until released.
  ASSERT_EQ(
      cudaLaunchHostFunc(stream, wait_for_release, &released), cudaSuccess);
  std::thread pass([] { (void)CudaAllocator::synchronize_device(0); });
  while (CudaAllocator::has_memory_after_device_wait(0)) {
    std::this_thread::yield();
  }
  auto on_device_1 = std::async(std::launch::async, [] {
    const cudaError_t waited = CudaAllocator::synchronize_device(1);
    EXPECT_EQ(cudaSetDevice(1), cudaSuccess);
    auto too_big = CudaAllocator::allocate_async(size_t{1} << 40, 1, nullptr);
    return waited == cudaSuccess && !too_big.ok();
  });
  const bool returned = on_device_1.wait_for(std::chrono::seconds(5)) ==
      std::future_status::ready;
  release.set_value();
  pass.join();
  EXPECT_TRUE(returned) << "device 1 waited for the pass on device 0";
  EXPECT_TRUE(on_device_1.get());
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// A free pass with nothing queued frees nothing, so an allocation that runs out
// meanwhile fails at once instead of waiting for that pass.
TEST_F(CudaAllocatorTest, AllocationDoesNotWaitForAnEmptyFreePass) {
  ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  std::promise<void> release;
  std::shared_future<void> released = release.get_future().share();
  // Keeps the pass in its device wait until released.
  ASSERT_EQ(
      cudaLaunchHostFunc(stream, wait_for_release, &released), cudaSuccess);
  std::thread pass([] { (void)CudaAllocator::synchronize_device(0); });
  // Nothing shows when the pass has begun its wait, so it gets time to.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  auto too_big = std::async(std::launch::async, [] {
    return CudaAllocator::instance().allocate(size_t{1} << 40, 0).ok();
  });
  const bool returned =
      too_big.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  release.set_value();
  pass.join();
  EXPECT_TRUE(returned)
      << "the allocation waited for a pass that frees nothing";
  EXPECT_FALSE(too_big.get());
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// While the allocating stream captures, an allocation that runs out does not
// wait for the device, which would end the capture. A device wait that fails,
// here because of the capture, keeps the queued memory queued.
TEST_F(CudaAllocatorTest, CaptureKeepsQueuedMemoryQueued) {
  ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  auto queued = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
  ASSERT_TRUE(queued.ok());
  CudaAllocator::deallocate_after_device_wait(queued.get(), 0);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  cudaGraph_t graph = nullptr;
  {
    executorch::extension::cuda::CallerStreamGuard caller(stream);
    // Relaxed, so the cudaMalloc in allocate() may run during the capture.
    ASSERT_EQ(
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
        cudaSuccess);
    EXPECT_FALSE(CudaAllocator::instance().allocate(size_t{1} << 40, 0).ok());
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    EXPECT_EQ(cudaStreamIsCapturing(stream, &status), cudaSuccess);
    EXPECT_EQ(status, cudaStreamCaptureStatusActive)
        << "the allocation waited for the device during the capture";
    EXPECT_NE(CudaAllocator::synchronize_device(0), cudaSuccess);
    EXPECT_TRUE(CudaAllocator::has_memory_after_device_wait(0))
        << "the failed device wait did not keep the queued memory";
    (void)cudaStreamEndCapture(stream, &graph);
  }
  if (graph != nullptr) {
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  (void)cudaGetLastError();
  ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  EXPECT_FALSE(CudaAllocator::has_memory_after_device_wait(0));
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// The frees and the wait for them run on the allocator's deallocation stream,
// so a capture that another thread began on a blocking stream after the device
// wait, such as the cudaStreamPerThread capture of the CUDA delegate, stays
// intact, also when an allocation that runs out of memory waits. Here a free
// function on this thread begins the capture in place of that thread: in global
// mode for synchronize_device(), and in relaxed mode, as the delegate does, for
// the retry, so that the allocation can still run here. On the legacy default
// stream, the capture would refuse the free and end.
TEST_F(CudaAllocatorPoolTest, FreesLeaveACaptureOnABlockingStreamIntact) {
  ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  static cudaStream_t blocking = nullptr;
  ASSERT_EQ(cudaStreamCreate(&blocking), cudaSuccess);
  for (const bool retry : {false, true}) {
    auto queued = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
    ASSERT_TRUE(queued.ok());
    static int begin = 0;
    static cudaError_t begun = cudaErrorUnknown;
    static cudaStreamCaptureMode mode = cudaStreamCaptureModeGlobal;
    begun = cudaErrorUnknown;
    mode = retry ? cudaStreamCaptureModeRelaxed : cudaStreamCaptureModeGlobal;
    CudaAllocator::deallocate_after_device_wait(&begin, 0, [](void*) {
      begun = cudaStreamBeginCapture(blocking, mode);
    });
    CudaAllocator::deallocate_after_device_wait(queued.get(), 0);
    if (retry) {
      // On the CUDA delegate's stream. On the legacy default stream, the
      // allocation itself would end the capture.
      EXPECT_FALSE(
          CudaAllocator::allocate_async(size_t{1} << 40, 0, cudaStreamPerThread)
              .ok());
    } else {
      EXPECT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
    }
    const bool still_queued = CudaAllocator::has_memory_after_device_wait(0);
    cudaGraph_t graph = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(blocking, &graph);
    if (graph != nullptr) {
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
    (void)cudaGetLastError();
    const char* caller =
        retry ? "the out-of-memory retry" : "synchronize_device()";
    ASSERT_EQ(begun, cudaSuccess) << "the capture did not begin";
    EXPECT_FALSE(still_queued) << "the capture refused a free of " << caller;
    EXPECT_EQ(ended, cudaSuccess)
        << "the frees of " << caller << " ended the capture";
    ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamDestroy(blocking), cudaSuccess);
}

// Without memory pools a queued block from allocate_async() came from
// cudaMalloc, so the pass releases it with cudaFree, which relaxed mode lets
// run during a capture, even one in global mode. Nothing waits after it, so the
// capture that began after the device wait stays intact.
TEST_F(CudaAllocatorNoPoolTest, FreesLeaveACaptureOnABlockingStreamIntact) {
  ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  static cudaStream_t blocking = nullptr;
  ASSERT_EQ(cudaStreamCreate(&blocking), cudaSuccess);
  auto queued = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
  ASSERT_TRUE(queued.ok());
  static int begin = 0;
  static cudaError_t begun = cudaErrorUnknown;
  begun = cudaErrorUnknown;
  CudaAllocator::deallocate_after_device_wait(&begin, 0, [](void*) {
    begun = cudaStreamBeginCapture(blocking, cudaStreamCaptureModeGlobal);
  });
  CudaAllocator::deallocate_after_device_wait(queued.get(), 0);
  const cudaError_t waited = CudaAllocator::synchronize_device(0);
  cudaGraph_t graph = nullptr;
  const cudaError_t ended = cudaStreamEndCapture(blocking, &graph);
  if (graph != nullptr) {
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
  (void)cudaGetLastError();
  ASSERT_EQ(begun, cudaSuccess) << "the capture did not begin";
  EXPECT_EQ(waited, cudaSuccess);
  EXPECT_EQ(ended, cudaSuccess) << "the wait for the frees ended the capture";
  EXPECT_FALSE(CudaAllocator::has_memory_after_device_wait(0))
      << "the released block stayed queued";
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, queued.get()), cudaSuccess);
  EXPECT_NE(attributes.type, cudaMemoryTypeDevice)
      << "the pass did not release the block";
  ASSERT_EQ(cudaStreamDestroy(blocking), cudaSuccess);
}

// The frees run in relaxed capture mode, so a capture in global mode that
// begins after the device wait, here from the first free, neither refuses a
// free function nor ends because of it.
TEST_F(CudaAllocatorTest, CaptureBegunAfterTheWaitLetsAFreeRun) {
  ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  static cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  void* block = nullptr;
  ASSERT_EQ(cudaMalloc(&block, 1u << 20), cudaSuccess);
  static int begin = 0;
  static int end = 0;
  static cudaError_t freed = cudaErrorUnknown;
  static cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  CudaAllocator::deallocate_after_device_wait(&begin, 0, [](void*) {
    (void)cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  });
  CudaAllocator::deallocate_after_device_wait(
      block, 0, [](void* ptr) { freed = cudaFree(ptr); });
  CudaAllocator::deallocate_after_device_wait(&end, 0, [](void*) {
    (void)cudaStreamIsCapturing(stream, &status);
    cudaGraph_t graph = nullptr;
    (void)cudaStreamEndCapture(stream, &graph);
    if (graph != nullptr) {
      (void)cudaGraphDestroy(graph);
    }
  });
  EXPECT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  EXPECT_EQ(freed, cudaSuccess) << "the capture refused the free";
  EXPECT_EQ(status, cudaStreamCaptureStatusActive)
      << "the free ended the capture";
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

#if defined(__linux__)
// The tests below read or fail CUDA calls through the stand-ins above. They
// skip when the stand-ins cannot replace the functions of the CUDA runtime, as
// with a static runtime.
namespace {
bool stand_ins_replace_cuda() {
  std::vector<StreamCall> calls;
  stream_calls = &calls;
  (void)CudaAllocator::instance().synchronize(0);
  stream_calls = nullptr;
  return !calls.empty();
}
} // namespace

class CudaAllocatorStreamCallTest : public CudaAllocatorPoolTest {
 protected:
  void SetUp() override {
    CudaAllocatorPoolTest::SetUp();
    if (IsSkipped()) {
      return;
    }
    if (!stand_ins_replace_cuda()) {
      GTEST_SKIP() << "the stand-ins cannot replace CUDA functions in this "
                      "build";
    }
    ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  }
};

// A pass frees pool memory on the allocator's deallocation stream and then
// waits on that stream once, and a pass with only free functions waits on no
// stream. An allocation that runs out of memory and a caller that selected a
// stream get the same.
TEST_F(CudaAllocatorStreamCallTest, FreesAndWaitsRunOnTheDeallocationStream) {
  cudaStream_t selected = nullptr;
  ASSERT_EQ(cudaStreamCreate(&selected), cudaSuccess);
  auto first = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
  auto second = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
  ASSERT_TRUE(first.ok() && second.ok());
  static int marker = 0;
  const auto record_free = [](void* ptr) {
    if (stream_calls != nullptr) {
      stream_calls->emplace_back("free", ptr, nullptr);
    }
  };
  const cudaStream_t free_stream =
      CudaAllocator::deallocation_stream_for_device(0);
  ASSERT_NE(free_stream, nullptr);
  // Blocking, so a free runs after copies on the legacy default stream.
  unsigned int flags = cudaStreamNonBlocking;
  ASSERT_EQ(cudaStreamGetFlags(free_stream, &flags), cudaSuccess);
  EXPECT_EQ(flags, cudaStreamDefault);
  std::vector<StreamCall> calls;
  CudaAllocator::deallocate_after_device_wait(first.get(), 0);
  {
    const executorch::extension::cuda::CallerStreamGuard caller(selected);
    stream_calls = &calls;
    EXPECT_FALSE(
        CudaAllocator::allocate_async(size_t{1} << 40, 0, selected).ok());
    CudaAllocator::deallocate_after_device_wait(&marker, 0, record_free);
    CudaAllocator::deallocate_after_device_wait(second.get(), 0);
    EXPECT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
    CudaAllocator::deallocate_after_device_wait(&marker, 0, record_free);
    EXPECT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
    stream_calls = nullptr;
  }
  const std::vector<StreamCall> expected = {
      {"cudaFreeAsync", first.get(), free_stream},
      {"cudaStreamSynchronize", nullptr, free_stream},
      {"free", &marker, nullptr},
      {"cudaFreeAsync", second.get(), free_stream},
      {"cudaStreamSynchronize", nullptr, free_stream},
      {"free", &marker, nullptr},
  };
  EXPECT_EQ(calls, expected);
  ASSERT_EQ(cudaStreamDestroy(selected), cudaSuccess);
}

namespace {
// Exits 0 if, while cudaStreamCreate fails, a capture that another thread
// begins on a blocking stream during a pass stays intact, both when the pass
// has only a free function and when it also has memory from allocate_async(),
// and if that memory is freed. If the device's first allocation came before
// the failures, it made the deallocation stream. Otherwise the device allocates
// with cudaMalloc, as one without memory pools does, and the pass frees with
// cudaFree.
[[noreturn]] void capture_during_passes_while_streams_fail(bool pool_first) {
  static cudaStream_t blocking = nullptr;
  static cudaError_t begun = cudaErrorUnknown;
  bool ok = cudaStreamCreate(&blocking) == cudaSuccess;
  if (pool_first) {
    auto made = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
    ok = ok && made.ok();
    CudaAllocator::deallocate_async(
        made.ok() ? made.get() : nullptr, 0, nullptr);
  }
  refuse_stream_create = true;
  for (const bool with_memory : {false, true}) {
    void* memory = nullptr;
    if (with_memory) {
      auto queued = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
      memory = queued.ok() ? queued.get() : nullptr;
    }
    begun = cudaErrorUnknown;
    const int creates = stream_creates;
    CudaAllocator::deallocate_after_device_wait(&begun, 0, [](void*) {
      std::thread([] {
        begun = cudaStreamBeginCapture(blocking, cudaStreamCaptureModeRelaxed);
      }).join();
    });
    CudaAllocator::deallocate_after_device_wait(memory, 0);
    const cudaError_t waited = CudaAllocator::synchronize_device(0);
    cudaGraph_t graph = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(blocking, &graph);
    const bool destroyed =
        graph == nullptr || cudaGraphDestroy(graph) == cudaSuccess;
    (void)cudaGetLastError();
    const bool queued = CudaAllocator::has_memory_after_device_wait(0);
    if (!with_memory && stream_creates != creates) {
      std::fprintf(stderr, "a pass with only a free function made a stream\n");
      ok = false;
    }
    if (begun != cudaSuccess || waited != cudaSuccess || ended != cudaSuccess ||
        !destroyed || queued) {
      std::fprintf(
          stderr,
          "pass %s memory to free: begin %s, wait %s, end %s, memory %s\n",
          with_memory ? "with" : "without",
          cudaGetErrorName(begun),
          cudaGetErrorName(waited),
          cudaGetErrorName(ended),
          queued ? "queued" : "not queued");
      ok = false;
    }
  }
  refuse_stream_create = false;
  if (CudaAllocator::memory_pools_supported(0) != pool_first) {
    std::fprintf(stderr, "the device took the wrong path\n");
    ok = false;
  }
  if (CudaAllocator::deallocation_stream_for_device(0) == nullptr) {
    std::fprintf(stderr, "a later call did not make the stream\n");
    ok = false;
  }
  std::exit(ok ? 0 : 1);
}
} // namespace

// A device whose deallocation stream cannot be made at its first allocation
// allocates with cudaMalloc, so a pass frees its memory with cudaFree, and a
// capture that another thread began on a blocking stream after the device wait
// stays intact. The stream is made once per process, so the checks run in a
// re-executed child, where nothing has made it yet.
TEST_F(
    CudaAllocatorStreamCallTest,
    PassWithoutTheDeallocationStreamLeavesACaptureIntact) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      capture_during_passes_while_streams_fail(false),
      ::testing::ExitedWithCode(0),
      "");
}

// The device's first allocation, before the GPU filled up, made the stream, so
// the pass frees pool memory on it during the capture.
TEST_F(CudaAllocatorStreamCallTest, StreamMadeWithThePoolFreesDuringACapture) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      capture_during_passes_while_streams_fail(true),
      ::testing::ExitedWithCode(0),
      "");
}

// The same on a device without memory pools, where the memory is freed.
TEST_F(
    CudaAllocatorNoPoolTest,
    PassWithoutTheDeallocationStreamLeavesACaptureIntact) {
  if (!stand_ins_replace_cuda()) {
    GTEST_SKIP() << "the stand-ins cannot replace CUDA functions in this build";
  }
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      capture_during_passes_while_streams_fail(false),
      ::testing::ExitedWithCode(0),
      "");
}

namespace {
// Exits 0 if two first checks of device 0 that race get the same answer when
// the stream cannot be made for the first one and can for the second.
[[noreturn]] void race_first_checks_of_the_device() {
  race_stage = kRaceArmed;
  bool answers[2] = {};
  std::vector<std::thread> threads;
  for (bool& answer : answers) {
    threads.emplace_back([&answer] {
      answer = CudaAllocator::memory_pools_supported(0);
      race_first_check_returned = true;
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  if (race_stage != kRaceDone || answers[0] != answers[1]) {
    std::fprintf(
        stderr,
        "race %s, answers %d and %d\n",
        race_stage == kRaceDone ? "ran" : "did not run",
        answers[0],
        answers[1]);
    std::exit(1);
  }
  std::exit(0);
}
} // namespace

// Otherwise memory one thread allocated from the pool could be freed with
// cudaFree, or the reverse. The device is checked once per process, so the
// race runs in a re-executed child.
TEST_F(CudaAllocatorStreamCallTest, RacingFirstChecksOfADeviceAgree) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      race_first_checks_of_the_device(), ::testing::ExitedWithCode(0), "");
}

// A pool free that fails after the device wait keeps its memory queued for the
// next wait. The wait itself succeeded, so it reports success.
TEST_F(CudaAllocatorStreamCallTest, RejectedFreeKeepsItsMemoryQueued) {
  auto queued = CudaAllocator::allocate_async(1u << 20, 0, nullptr);
  ASSERT_TRUE(queued.ok());
  CudaAllocator::deallocate_after_device_wait(queued.get(), 0);
  refuse_free_async = true;
  const cudaError_t waited = CudaAllocator::synchronize_device(0);
  refuse_free_async = false;
  EXPECT_EQ(waited, cudaSuccess);
  EXPECT_TRUE(CudaAllocator::has_memory_after_device_wait(0))
      << "the rejected free lost its memory";
  ASSERT_EQ(CudaAllocator::synchronize_device(0), cudaSuccess);
  EXPECT_FALSE(CudaAllocator::has_memory_after_device_wait(0));
}
#endif

// allocate_async() and allocate_stream_ordered() do not switch devices. With
// device 0 current, one that runs out on device 1 waits for device 1, whose
// queue holds the memory it can get back.
TEST_F(CudaAllocatorTest, RetryWaitsForTheDeviceOfTheAllocation) {
  if (device_count_ < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  for (const bool stream_ordered : {false, true}) {
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    auto queued = CudaAllocator::allocate_async(1u << 20, 1, stream);
    ASSERT_TRUE(queued.ok());
    static std::atomic<bool> done;
    done = false;
    write_later(queued.get(), 1u << 20, stream, done);
    CudaAllocator::deallocate_after_device_wait(queued.get(), 1);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    const auto too_big = stream_ordered
        ? CudaAllocator::allocate_stream_ordered(size_t{1} << 40, 1, stream)
        : CudaAllocator::allocate_async(size_t{1} << 40, 1, stream);
    EXPECT_FALSE(too_big.ok());
    EXPECT_TRUE(done.load() && !CudaAllocator::has_memory_after_device_wait(1))
        << (stream_ordered ? "allocate_stream_ordered" : "allocate_async")
        << " did not wait for device 1";
  }
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
}

// The scratch path keeps working outside a capture on every device.
TEST_F(CudaAllocatorTest, StreamOrderedScratchRoundtrip) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  auto res = CudaAllocator::allocate_stream_ordered(4096, 0, stream);
  ASSERT_TRUE(res.ok());
  EXPECT_EQ(cudaMemsetAsync(res.get(), 0, 4096, stream), cudaSuccess);
  EXPECT_EQ(
      CudaAllocator::deallocate_stream_ordered(res.get(), 0, stream),
      Error::Ok);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// With memory pools a method that asks for a CUDA graph gets one.
TEST_F(CudaAllocatorPoolTest, CudaGraphStartsWithMemoryPools) {
  CudaGraphState state;
  EXPECT_TRUE(state.start_warmup());
  EXPECT_EQ(state.phase, CudaGraphPhase::Warmup);
  EXPECT_GT(state.warmup_remaining, 0);
}

// The delegate allocates from a pool it owns, so its retained memory must not
// land in the device default pool that other users of the async allocator
// share.
// The retention threshold is the whole point of owning a pool: at the default
// of zero the driver empties it on every synchronize. Nothing else in this
// suite notices a smaller value, so it is asserted directly.
TEST_F(CudaAllocatorPoolTest, PoolRetainsMemoryWithoutLimit) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  auto res = CudaAllocator::allocate_async(8u << 20, 0, stream);
  ASSERT_TRUE(res.ok());

  cudaMemPool_t pool = CudaAllocator::pool_for_device(0);
  ASSERT_NE(pool, nullptr);

  uint64_t threshold = 0;
  ASSERT_EQ(
      cudaMemPoolGetAttribute(
          pool, cudaMemPoolAttrReleaseThreshold, &threshold),
      cudaSuccess);
  EXPECT_EQ(threshold, UINT64_MAX)
      << "the pool must hold on to freed memory rather than return it";

  CudaAllocator::deallocate_async(res.get(), 0, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(CudaAllocatorPoolTest, AllocatesFromItsOwnPool) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  constexpr size_t kBytes = 8u << 20;
  auto res = CudaAllocator::allocate_async(kBytes, 0, stream);
  ASSERT_TRUE(res.ok());

  cudaMemPool_t owned = CudaAllocator::pool_for_device(0);
  ASSERT_NE(owned, nullptr) << "the allocator should have created its own pool";
  cudaMemPool_t default_pool = nullptr;
  ASSERT_EQ(cudaDeviceGetMemPool(&default_pool, 0), cudaSuccess);
  EXPECT_NE(owned, default_pool) << "the pool must not be the device default";

  // The live block is reserved in the owned pool, which is what identifies it
  // as the pool actually serving this allocation.
  EXPECT_GE(reserved_bytes(owned), kBytes);

  CudaAllocator::deallocate_async(res.get(), 0, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Freed memory is kept so repeated allocation stays cheap, which means a plain
// free no longer shrinks the pool. Without an explicit release a long lived
// process would hold that memory after every program was gone.
TEST_F(CudaAllocatorPoolTest, ReleaseCachedMemoryReturnsPoolMemory) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  constexpr size_t kBytes = 8u << 20;
  auto res = CudaAllocator::allocate_async(kBytes, 0, stream);
  ASSERT_TRUE(res.ok());
  CudaAllocator::deallocate_async(res.get(), 0, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  cudaMemPool_t owned = CudaAllocator::pool_for_device(0);
  ASSERT_NE(owned, nullptr);
  // Freed and synchronized, and still held, which is the point of the change.
  ASSERT_GT(reserved_bytes(owned), 0u)
      << "the pool should hold the freed block for reuse";

  CudaAllocator::release_cached_memory(0);

  EXPECT_EQ(reserved_bytes(owned), 0u)
      << "released memory should go back to the driver";

  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Releasing must not disturb allocations that are still in use.
TEST_F(CudaAllocatorPoolTest, ReleaseCachedMemoryKeepsLiveAllocations) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  // Large enough that the two blocks land in separate driver reservations. At a
  // few megabytes they share one, so nothing can be released while either is
  // live.
  constexpr size_t kBytes = 64u << 20;
  auto live = CudaAllocator::allocate_async(kBytes, 0, stream);
  ASSERT_TRUE(live.ok());
  auto temp = CudaAllocator::allocate_async(kBytes, 0, stream);
  ASSERT_TRUE(temp.ok());
  CudaAllocator::deallocate_async(temp.get(), 0, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  cudaMemPool_t owned = CudaAllocator::pool_for_device(0);
  ASSERT_NE(owned, nullptr);
  const uint64_t before = reserved_bytes(owned);

  CudaAllocator::release_cached_memory(0);

  // The freed block goes back and the live one stays reserved, so the pool
  // gives up only what is not in use.
  const uint64_t after = reserved_bytes(owned);
  EXPECT_LT(after, before) << "the freed block should have been released";
  EXPECT_GE(after, kBytes) << "the live block must still be reserved";

  EXPECT_EQ(cudaMemsetAsync(live.get(), 0, kBytes, stream), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  CudaAllocator::deallocate_async(live.get(), 0, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// A negative index releases every device this backend has allocated on, not the
// current one. This runner has a single GPU, so the two cannot be told apart
// here; what it pins is that the sentinel is resolved rather than passed to the
// driver.
TEST_F(CudaAllocatorPoolTest, ReleaseCachedMemoryAcceptsTheAllDevicesSentinel) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  constexpr size_t kBytes = 8u << 20;
  auto res = CudaAllocator::allocate_async(kBytes, 0, stream);
  ASSERT_TRUE(res.ok());
  CudaAllocator::deallocate_async(res.get(), 0, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  cudaMemPool_t owned = CudaAllocator::pool_for_device(-1);
  ASSERT_NE(owned, nullptr) << "the sentinel should resolve to this device";
  ASSERT_GT(reserved_bytes(owned), 0u)
      << "the pool should hold the freed block for reuse";

  CudaAllocator::release_cached_memory(-1);

  EXPECT_EQ(reserved_bytes(owned), 0u);

  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Memory allocated during a graph capture goes to the device graph pool, which
// the pool trim cannot reach, so releasing has to trim that too. Without the
// graph trim this is the only new test that fails.
TEST_F(CudaAllocatorPoolTest, ReleaseCachedMemoryReturnsGraphMemory) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  constexpr size_t kBytes = 64u << 20;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  ASSERT_EQ(
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
      cudaSuccess);
  auto captured = CudaAllocator::allocate_async(kBytes, 0, stream);
  ASSERT_TRUE(captured.ok());
  CudaAllocator::deallocate_async(captured.get(), 0, stream);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(
      cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
      cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(graph_exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  size_t reserved = 0;
  ASSERT_EQ(
      cudaDeviceGetGraphMemAttribute(
          0, cudaGraphMemAttrReservedMemCurrent, &reserved),
      cudaSuccess);
  ASSERT_GT(reserved, 0u) << "the capture should have reserved graph memory";

  ASSERT_EQ(cudaGraphExecDestroy(graph_exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);

  CudaAllocator::release_cached_memory(0);

  ASSERT_EQ(
      cudaDeviceGetGraphMemAttribute(
          0, cudaGraphMemAttrReservedMemCurrent, &reserved),
      cudaSuccess);
  EXPECT_EQ(reserved, 0u) << "graph memory should go back to the driver";

  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

#endif // !EXECUTORCH_USE_HIP
