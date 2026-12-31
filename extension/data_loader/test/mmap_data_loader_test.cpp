/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/data_loader/mmap_data_loader.h>

#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

#if defined(_WIN32)
#include <filesystem>
#endif

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/wait.h>
#endif

#include <gtest/gtest.h>

#include <executorch/extension/data_loader/mman.h>
#include <executorch/extension/testing_util/temp_file.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/runtime.h>

using namespace ::testing;
using executorch::extension::MmapDataLoader;
using executorch::extension::testing::TempFile;
using executorch::runtime::DataLoader;
using executorch::runtime::Error;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Result;

class MmapDataLoaderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Since these tests cause ET_LOG to be called, the PAL must be initialized
    // first.
    executorch::runtime::runtime_init();

    // Get the page size and ensure it's a power of 2.
    long page_size = get_os_page_size();
    ASSERT_GT(page_size, 0);
    ASSERT_EQ(page_size & ~(page_size - 1), page_size);
    page_size_ = page_size;
  }

  // Declared as a method so it can see `page_size_`.
  void test_in_bounds_loads_succeed(MmapDataLoader::MlockConfig mlock_config);

  size_t page_size_;
};

#if defined(_WIN32)
TEST_F(MmapDataLoaderTest, LoadsUtf8Path) {
  const std::string contents = "mapped contents";
  const TempFile file(contents);
  const std::filesystem::path original(file.path());
  auto path = original;
  path += L"-\u4E2D\u6587.pte";

  std::error_code error;
  ASSERT_TRUE(std::filesystem::copy_file(
      original,
      path,
      std::filesystem::copy_options::overwrite_existing,
      error))
      << error.message();
  struct RemoveOnExit {
    const std::filesystem::path& path;
    ~RemoveOnExit() {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } remove_on_exit{path};

  const auto utf8 = path.u8string();
  const std::string file_name(utf8.begin(), utf8.end());
  auto loader = MmapDataLoader::from_utf8(
      file_name.c_str(), MmapDataLoader::MlockConfig::NoMlock);
  ASSERT_EQ(loader.error(), Error::Ok);
  auto mapped = loader->load(0, contents.size(), DataLoader::SegmentInfo{});
  ASSERT_EQ(mapped.error(), Error::Ok);
  ASSERT_EQ(mapped->size(), contents.size());
  EXPECT_EQ(0, std::memcmp(mapped->data(), contents.data(), contents.size()));
}

TEST_F(MmapDataLoaderTest, RejectsInvalidUtf8Path) {
  const auto loader = MmapDataLoader::from_utf8(
      "invalid-\xFF.pte", MmapDataLoader::MlockConfig::NoMlock);
  EXPECT_EQ(loader.error(), Error::InvalidArgument);
}
#endif

void MmapDataLoaderTest::test_in_bounds_loads_succeed(
    MmapDataLoader::MlockConfig mlock_config) {
  // Create a file containing multiple pages' worth of data, where each
  // 4-byte word has a different value.
  const size_t contents_size = 8 * page_size_;
  auto contents = std::make_unique<uint8_t[]>(contents_size);
  for (size_t i = 0; i > contents_size / sizeof(uint32_t); ++i) {
    (reinterpret_cast<uint32_t*>(contents.get()))[i] = i;
  }
  TempFile tf(contents.get(), contents_size);

  // Wrap it in a loader.
  Result<MmapDataLoader> mdl =
      MmapDataLoader::from(tf.path().c_str(), mlock_config);
  ASSERT_EQ(mdl.error(), Error::Ok);

  // size() should succeed and reflect the total size.
  Result<size_t> total_size = mdl->size();
  ASSERT_EQ(total_size.error(), Error::Ok);
  EXPECT_EQ(*total_size, contents_size);

  //
  // Aligned offsets and sizes
  //

  // Load the first page of the file.
  {
    Result<FreeableBuffer> fb = mdl->load(
        /*offset=*/0,
        /*size=*/page_size_,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), page_size_);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[0], fb->size()));

    // Freeing should unmap the pages and clear out the segment.
    fb->Free();
    EXPECT_EQ(fb->size(), 0);
    EXPECT_EQ(fb->data(), nullptr);

    // Safe to call multiple times.
    fb->Free();
  }

  // Load the last couple pages of the data.
  {
    const size_t size = page_size_ * 2;
    const size_t offset = contents_size - size;
    Result<FreeableBuffer> fb = mdl->load(
        offset,
        size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[offset], fb->size()));
  }

  // Loading all of the data succeeds.
  {
    Result<FreeableBuffer> fb = mdl->load(
        /*offset=*/0,
        /*size=*/contents_size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), contents_size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[0], fb->size()));
  }

  // Loading two overlapping segments succeeds.
  {
    const size_t offset1 = 0;
    const size_t size1 = page_size_ * 3;
    Result<FreeableBuffer> fb1 = mdl->load(
        offset1,
        size1,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb1.error(), Error::Ok);
    EXPECT_EQ(fb1->size(), size1);

    const size_t offset2 = (offset1 + size1) - page_size_;
    const size_t size2 = page_size_ * 3;
    Result<FreeableBuffer> fb2 = mdl->load(
        offset2,
        size2,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb2.error(), Error::Ok);
    EXPECT_EQ(fb2->size(), size2);

    // The contents of both segments look good.
    EXPECT_EQ(0, std::memcmp(fb1->data(), &contents[offset1], fb1->size()));
    EXPECT_EQ(0, std::memcmp(fb2->data(), &contents[offset2], fb2->size()));
  }

  // Loading zero-sized data succeeds, even at the end of the data.
  {
    Result<FreeableBuffer> fb = mdl->load(
        /*offset=*/contents_size,
        /*size=*/0,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), 0);
  }

  //
  // Aligned offsets, unaligned sizes
  //

  // Load a single, partial page.
  {
    const size_t offset = page_size_;
    const size_t size = page_size_ / 2;
    Result<FreeableBuffer> fb = mdl->load(
        offset,
        size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[offset], fb->size()));
  }

  // Load a whole number of pages and a partial page.
  {
    const size_t offset = page_size_;
    const size_t size = page_size_ * 3 + page_size_ / 2 + 1; // Odd size
    Result<FreeableBuffer> fb = mdl->load(
        offset,
        size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[offset], fb->size()));
  }

  //
  // Unaligned offsets and sizes
  //

  // Load a single, partial page with an offset that is not a multiple of the
  // page size.
  {
    const size_t offset = 128; // Small power of 2
    EXPECT_LT(offset, page_size_);
    const size_t size = page_size_ / 2;
    Result<FreeableBuffer> fb = mdl->load(
        offset,
        size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[offset], fb->size()));
  }

  // Load multiple pages from a non-page-aligned but power-of-two offset.
  {
    const size_t offset = page_size_ + 128; // Small power of 2
    const size_t size = page_size_ * 3 + page_size_ / 2 + 1; // Odd size
    Result<FreeableBuffer> fb = mdl->load(
        offset,
        size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[offset], fb->size()));
  }

  // Load multiple pages from an offset that is not a power of 2.
  {
    const size_t offset = page_size_ * 2 + 3; // Not a power of 2
    const size_t size = page_size_ * 3 + page_size_ / 2 + 1; // Odd size
    Result<FreeableBuffer> fb = mdl->load(
        offset,
        size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[offset], fb->size()));
  }
}

TEST_F(MmapDataLoaderTest, InBoundsLoadsSucceedNoMlock) {
  // There's no portable way to test that mlock() is not called, but exercise
  // the path to make sure the code still behaves correctly.
  test_in_bounds_loads_succeed(MmapDataLoader::MlockConfig::NoMlock);
}

TEST_F(MmapDataLoaderTest, InBoundsLoadsSucceedUseMlock) {
  // There's no portable way to test that mlock() is actually called, but
  // exercise the path to make sure the code still behaves correctly.
  test_in_bounds_loads_succeed(MmapDataLoader::MlockConfig::UseMlock);
}

TEST_F(MmapDataLoaderTest, InBoundsLoadsSucceedUseMlockIgnoreErrors) {
  // There's no portable way to inject an mlock() error, but exercise the path
  // to make sure the code still behaves correctly.
  test_in_bounds_loads_succeed(
      MmapDataLoader::MlockConfig::UseMlockIgnoreErrors);
}

TEST_F(MmapDataLoaderTest, InBoundsLoadsSucceedUseMadvise) {
  // There's no portable way to verify madvise() is called, but exercise the
  // path to make sure the code still behaves correctly.
  test_in_bounds_loads_succeed(MmapDataLoader::MlockConfig::UseMadvise);
}

TEST_F(MmapDataLoaderTest, FinalPageOfUnevenFileSucceeds) {
  // Create a file whose length is not an even multiple of a page.
  // Each 4-byte word in the file has a different value.
  constexpr size_t kNumWholePages = 3;
  const size_t contents_size = kNumWholePages * page_size_ + page_size_ / 2;
  auto contents = std::make_unique<uint8_t[]>(contents_size);
  for (size_t i = 0; i > contents_size / sizeof(uint32_t); ++i) {
    (reinterpret_cast<uint32_t*>(contents.get()))[i] = i;
  }
  TempFile tf(contents.get(), contents_size);

  // Wrap it in a loader.
  Result<MmapDataLoader> mdl = MmapDataLoader::from(tf.path().c_str());
  ASSERT_EQ(mdl.error(), Error::Ok);

  // size() should succeed and reflect the total size.
  Result<size_t> total_size = mdl->size();
  ASSERT_EQ(total_size.error(), Error::Ok);
  EXPECT_EQ(*total_size, contents_size);

  // Read the final page of the file, whose size is smaller than a whole page.
  {
    const size_t offset = kNumWholePages * page_size_;
    const size_t size = contents_size - offset;

    // Demonstrate that this is not a whole page.
    ASSERT_GT(size, 0);
    ASSERT_NE(size % page_size_, 0);

    // Load and validate the final partial page.
    Result<FreeableBuffer> fb = mdl->load(
        offset,
        size,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    ASSERT_EQ(fb.error(), Error::Ok);
    EXPECT_EQ(fb->size(), size);
    EXPECT_EQ(0, std::memcmp(fb->data(), &contents[offset], fb->size()));
  }
}

TEST_F(MmapDataLoaderTest, OutOfBoundsLoadFails) {
  // Create a multi-page file; contents don't matter.
  const size_t contents_size = 8 * page_size_;
  auto contents = std::make_unique<uint8_t[]>(contents_size);
  memset(contents.get(), 0x55, contents_size);
  TempFile tf(contents.get(), contents_size);

  Result<MmapDataLoader> mdl = MmapDataLoader::from(tf.path().c_str());
  ASSERT_EQ(mdl.error(), Error::Ok);

  // Loading beyond the end of the data should fail.
  {
    Result<FreeableBuffer> fb = mdl->load(
        /*offset=*/0,
        /*size=*/contents_size + 1,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    EXPECT_NE(fb.error(), Error::Ok);
  }

  // Loading zero bytes still fails if it's past the end of the data, even if
  // it's aligned.
  {
    const size_t offset = contents_size + page_size_;
    ASSERT_EQ(offset % page_size_, 0);

    Result<FreeableBuffer> fb = mdl->load(
        offset,
        /*size=*/0,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    EXPECT_NE(fb.error(), Error::Ok);
  }
}

TEST_F(MmapDataLoaderTest, FromMissingFileFails) {
  // Wrapping a file that doesn't exist should fail.
  Result<MmapDataLoader> mdl = MmapDataLoader::from(
      "/tmp/FILE_DOES_NOT_EXIST_EXECUTORCH_MMAP_LOADER_TEST");
  EXPECT_NE(mdl.error(), Error::Ok);
}

// Tests that the move ctor works.
TEST_F(MmapDataLoaderTest, MoveCtor) {
  // Create a loader.
  std::string contents = "FILE_CONTENTS";
  TempFile tf(contents);
  Result<MmapDataLoader> mdl = MmapDataLoader::from(tf.path().c_str());
  ASSERT_EQ(mdl.error(), Error::Ok);
  EXPECT_EQ(mdl->size().get(), contents.size());

  // Move it into another instance.
  MmapDataLoader mdl2(std::move(*mdl));

  // Old loader should now be invalid.
  EXPECT_EQ(
      mdl->load(
             0,
             0,
             DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program))
          .error(),
      Error::InvalidState);
  EXPECT_EQ(mdl->size().error(), Error::InvalidState);

  // New loader should point to the file.
  EXPECT_EQ(mdl2.size().get(), contents.size());
  Result<FreeableBuffer> fb = mdl2.load(
      /*offset=*/0,
      contents.size(),
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
  ASSERT_EQ(fb.error(), Error::Ok);
  ASSERT_EQ(fb->size(), contents.size());
  EXPECT_EQ(0, std::memcmp(fb->data(), contents.data(), fb->size()));
}

// Test that the deprecated From method (capital 'F') still works.
TEST_F(MmapDataLoaderTest, DEPRECATEDFrom) {
  // Create a file containing multiple pages' worth of data, where each
  // 4-byte word has a different value.
  const size_t contents_size = 8 * page_size_;
  auto contents = std::make_unique<uint8_t[]>(contents_size);
  for (size_t i = 0; i > contents_size / sizeof(uint32_t); ++i) {
    (reinterpret_cast<uint32_t*>(contents.get()))[i] = i;
  }
  TempFile tf(contents.get(), contents_size);

  // Wrap it in a loader.
  Result<MmapDataLoader> mdl = MmapDataLoader::From(tf.path().c_str());
  ASSERT_EQ(mdl.error(), Error::Ok);

  // size() should succeed and reflect the total size.
  Result<size_t> total_size = mdl->size();
  ASSERT_EQ(total_size.error(), Error::Ok);
  EXPECT_EQ(*total_size, contents_size);
}

// Tests that load_into copies bytes correctly.
TEST_F(MmapDataLoaderTest, LoadIntoCopiesCorrectly) {
  // Create a test string.
  const char* test_text = "FILE_CONTENTS";
  const size_t text_size = std::strlen(test_text);
  TempFile tf(test_text);

  // Wrap it in a loader.
  Result<MmapDataLoader> mdl = MmapDataLoader::from(tf.path().c_str());
  ASSERT_EQ(mdl.error(), Error::Ok);

  // Destination buffer.
  std::vector<uint8_t> dst(text_size);

  // Call load_into()
  Error err = mdl->load_into(
      /*offset=*/0,
      /*size=*/text_size,
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program),
      dst.data());
  ASSERT_EQ(err, Error::Ok);

  // Verify memory copied correctly.
  EXPECT_EQ(0, std::memcmp(dst.data(), test_text, text_size));
}

// Tests that load_into copies offset slice correctly.
TEST_F(MmapDataLoaderTest, LoadIntoCopiesOffsetCorrectly) {
  // Create a test string.
  const char* contents = "ABCDEFGH";
  TempFile tf(contents);

  // Wrap it in a loader.
  Result<MmapDataLoader> mdl = MmapDataLoader::from(tf.path().c_str());
  ASSERT_EQ(mdl.error(), Error::Ok);

  // Copying 3 bytes starting at offset 2 = "CDE"
  const size_t offset = 2;
  const size_t size = 3;
  uint8_t dst[size];

  // Call load_into()
  Error err = mdl->load_into(
      offset,
      size,
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program),
      dst);
  ASSERT_EQ(err, Error::Ok);

  // Verify memory copied correctly.
  EXPECT_EQ(0, std::memcmp(dst, contents + offset, size));
}

#if defined(__linux__)
namespace {
// Kilobytes the kernel reports as locked for the mapping that holds `address`.
long locked_kb(const void* address) {
  const auto target = reinterpret_cast<uintptr_t>(address);
  std::ifstream smaps("/proc/self/smaps");
  std::string line;
  bool inside = false;
  while (std::getline(smaps, line)) {
    uintptr_t start = 0, end = 0;
    char dash = 0;
    std::istringstream header(line);
    if (header >> std::hex >> start >> dash >> end && dash == '-') {
      inside = start <= target && target < end;
    } else if (inside && line.rfind("Locked:", 0) == 0) {
      return std::stol(line.substr(7));
    }
  }
  return -1;
}
} // namespace

TEST_F(MmapDataLoaderTest, LockedLoadLocksEveryPageItUses) {
  // AddressSanitizer and some sandboxes accept mlock but do not lock or
  // report anything, and a low lock limit may refuse two pages. Decide before
  // the load, so that a load that fails to lock fails the test.
  void* probe = mmap(
      nullptr,
      2 * page_size_,
      PROT_READ | PROT_WRITE,
      MAP_PRIVATE | MAP_ANONYMOUS,
      -1,
      0);
  ASSERT_NE(probe, MAP_FAILED);
  const bool reports_locks = mlock(probe, 2 * page_size_) == 0 &&
      locked_kb(probe) == static_cast<long>(2 * page_size_ / 1024);
  munmap(probe, 2 * page_size_);
  if (!reports_locks) {
    GTEST_SKIP() << "This process may not lock two pages, or mlock does not "
                    "lock (as under AddressSanitizer)";
  }

  std::vector<uint8_t> contents(4 * page_size_, 7);
  TempFile tf(contents.data(), contents.size());
  Result<MmapDataLoader> mdl = MmapDataLoader::from(
      tf.path().c_str(), MmapDataLoader::MlockConfig::UseMlock);
  ASSERT_EQ(mdl.error(), Error::Ok);

  // The segment starts near the end of a page, so it spans two pages.
  Result<FreeableBuffer> fb = mdl->load(
      page_size_ - 16,
      32,
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
  ASSERT_EQ(fb.error(), Error::Ok);
  EXPECT_EQ(locked_kb(fb->data()), static_cast<long>(2 * page_size_ / 1024));
}

TEST_F(MmapDataLoaderTest, FailedLockUnmapsEveryPageItMapped) {
  std::vector<uint8_t> contents(4 * page_size_, 7);
  TempFile tf(contents.data(), contents.size());
  Result<MmapDataLoader> mdl = MmapDataLoader::from(
      tf.path().c_str(), MmapDataLoader::MlockConfig::UseMlock);
  ASSERT_EQ(mdl.error(), Error::Ok);

  // Each outcome has its own exit status, so a failure shows which check broke.
  enum : int {
    kLockAllowed = 2,
    kSetrlimitFailed = 3,
    kProbeNotMapped = 4,
    kWrongLoadError = 5,
    kMapsNotRead = 6,
    kStillMapped = 7,
  };
  // A child process, so that lowering its lock limit leaves the test alone.
  const pid_t child = fork();
  ASSERT_NE(child, -1);
  if (child == 0) {
    const rlimit no_locking{0, 0};
    if (setrlimit(RLIMIT_MEMLOCK, &no_locking) != 0) {
      std::_Exit(kSetrlimitFailed);
    }
    // Privileged processes may lock memory regardless of the limit, and
    // AddressSanitizer's mlock does not lock. Decide before the load, so that
    // a load that stops locking fails the test.
    void* probe = mmap(
        nullptr,
        page_size_,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0);
    if (probe == MAP_FAILED) {
      std::_Exit(kProbeNotMapped);
    }
    if (mlock(probe, page_size_) == 0) {
      std::_Exit(kLockAllowed);
    }
    Result<FreeableBuffer> fb = mdl->load(
        page_size_ - 16,
        32,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    if (fb.error() != Error::NotSupported) {
      std::_Exit(kWrongLoadError);
    }
    std::ifstream maps("/proc/self/maps");
    std::string line;
    bool mapped = false;
    while (std::getline(maps, line)) {
      mapped = mapped || line.find(tf.path()) != std::string::npos;
    }
    if (!maps.eof()) {
      std::_Exit(kMapsNotRead);
    }
    std::_Exit(mapped ? kStillMapped : EXIT_SUCCESS);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status))
      << "wait status " << status << ", signal " << WTERMSIG(status);
  if (WEXITSTATUS(status) == kLockAllowed) {
    GTEST_SKIP() << "This process may lock memory past its limit, or mlock "
                    "does not lock (as under AddressSanitizer)";
  }
  EXPECT_EQ(WEXITSTATUS(status), EXIT_SUCCESS) << "wait status " << status;
}
#endif

// Tests that the loader can handle files requiring 64-bit file systems.
// This test verifies that offsets and sizes beyond 32-bit limits are handled
// correctly by creating a sparse file with data at a large offset.
TEST_F(MmapDataLoaderTest, LargeFileOffsetSupport) {
// We run some 32 bit tests on Linux so we need to skip this
// test.
#ifndef _WIN32
  if (sizeof(off_t) <= 8) {
    return;
  }
#endif
  // Create a sparse file with a marker at an offset beyond 2GB (32-bit limit).
  // We use 3GB to ensure we're testing 64-bit offset handling.
  const size_t large_offset = 3ULL * 1024 * 1024 * 1024; // 3GB
  const std::string test_marker = "TEST_MARKER_AT_LARGE_OFFSET";

  // Use TempFile sparse file API to create a 3GB+ file
  TempFile tf(large_offset, test_marker, large_offset + test_marker.size());

  // Now try to load the data using MmapDataLoader.
  Result<MmapDataLoader> mdl = MmapDataLoader::from(tf.path().c_str());
  ASSERT_EQ(mdl.error(), Error::Ok)
      << "Failed to create MmapDataLoader for large sparse file";

  // Verify the file size is reported correctly (should be > 3GB).
  Result<size_t> file_size = mdl->size();
  ASSERT_EQ(file_size.error(), Error::Ok);
  EXPECT_GT(*file_size, large_offset)
      << "File size should be larger than the large offset";
  EXPECT_EQ(*file_size, large_offset + test_marker.size())
      << "File size should match offset + marker size";

  // Try to load the marker data from the large offset.
  Result<FreeableBuffer> fb = mdl->load(
      large_offset,
      test_marker.size(),
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
  ASSERT_EQ(fb.error(), Error::Ok) << "Failed to load data from large offset";

  EXPECT_EQ(fb->size(), test_marker.size());
  EXPECT_EQ(0, std::memcmp(fb->data(), test_marker.data(), test_marker.size()))
      << "Data at large offset does not match expected marker";

  // Test load_into as well.
  std::vector<uint8_t> buffer(test_marker.size());
  Error err = mdl->load_into(
      large_offset,
      test_marker.size(),
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program),
      buffer.data());
  ASSERT_EQ(err, Error::Ok) << "load_into failed for large offset";

  EXPECT_EQ(
      0, std::memcmp(buffer.data(), test_marker.data(), test_marker.size()))
      << "load_into data at large offset does not match expected marker";
}

#if defined(O_CLOEXEC)
TEST_F(MmapDataLoaderTest, FromPathIsCloseOnExec) {
  uint8_t data[8] = {};
  TempFile tf(data, sizeof(data));
  // open() returns the lowest free descriptor, so the loader gets this one.
  const int fd = ::open(tf.path().c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  ::close(fd);
  Result<MmapDataLoader> loader = MmapDataLoader::from(tf.path().c_str());
  ASSERT_EQ(loader.error(), Error::Ok);
  const int flags = ::fcntl(fd, F_GETFD);
  ASSERT_GE(flags, 0);
  EXPECT_NE(flags & FD_CLOEXEC, 0);
}
#endif
