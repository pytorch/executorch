/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <cuda_runtime.h>
#include <executorch/examples/models/muse-glimmer/runtime/cuda_dflash_executor.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>

using executorch::extension::from_blob;
namespace aten = executorch::aten;

namespace df = executorch::extension::llm::cuda_dflash_detail;
using executorch::extension::llm::batching::Token;

#if ET_HAS_EXCEPTIONS
TEST(CudaDFlash, MaskLaneResourceFailureKeepsSerialPreparation) {
  std::optional<std::unique_ptr<int>> slot;
  int attempts = 0;
  auto unavailable = [&]() -> std::unique_ptr<int> {
    ++attempts;
    throw std::system_error(
        std::make_error_code(std::errc::resource_unavailable_try_again));
  };
  EXPECT_EQ(df::try_start_mask_lane(slot, unavailable), nullptr);
  EXPECT_EQ(df::try_start_mask_lane(slot, unavailable), nullptr);
  EXPECT_EQ(attempts, 1);
}
#endif

TEST(CudaDFlash, IdleCompactionKeepsPollingTheLaterCache) {
  using executorch::extension::llm::batching::IdleMaintenanceResult;
  for (const bool target_fails_first : {false, true}) {
    SCOPED_TRACE(target_fails_first);
    df::IdleCompaction maintenance;
    bool fail = true;
    int failed_side_attempts = 0;
    auto failing_side = [&] {
      ++failed_side_attempts;
      return !fail;
    };
    int tick = 0;
    int later_side_actual_compactions = 0;
    auto later_side = [&] {
      if (tick >= 2 && later_side_actual_compactions == 0) {
        ++later_side_actual_compactions;
      }
      return true;
    };
    auto idle = [&] {
      return target_fails_first ? maintenance.poll(failing_side, later_side)
                                : maintenance.poll(later_side, failing_side);
    };
    EXPECT_EQ(idle(), IdleMaintenanceResult::FailedKeepPolling);
    EXPECT_EQ(failed_side_attempts, 1);
    EXPECT_EQ(later_side_actual_compactions, 0);
    ++tick;
    EXPECT_EQ(idle(), IdleMaintenanceResult::Ok);
    EXPECT_EQ(later_side_actual_compactions, 0);
    ++tick;
    EXPECT_EQ(idle(), IdleMaintenanceResult::Ok);
    EXPECT_EQ(later_side_actual_compactions, 1);
    EXPECT_EQ(idle(), IdleMaintenanceResult::Ok);
    EXPECT_EQ(failed_side_attempts, 1);
    EXPECT_EQ(later_side_actual_compactions, 1);

    fail = false;
    maintenance.resume();
    EXPECT_EQ(idle(), IdleMaintenanceResult::Ok);
    EXPECT_EQ(failed_side_attempts, 2);
  }
}

TEST(CudaDFlash, IdleCompactionReportsOncePerFailedPoll) {
  using executorch::extension::llm::batching::IdleMaintenanceResult;
  for (bool same_poll : {false, true}) {
    SCOPED_TRACE(same_poll);
    df::IdleCompaction maintenance;
    int failed_polls = 0;
    int target_attempts = 0;
    int draft_attempts = 0;
    auto target = [&] {
      ++target_attempts;
      return false;
    };
    bool draft_fails = same_poll;
    auto draft = [&] {
      ++draft_attempts;
      return !draft_fails;
    };
    auto poll = [&] {
      const auto result = maintenance.poll(target, draft);
      failed_polls += (result != IdleMaintenanceResult::Ok);
      return result;
    };
    EXPECT_EQ(poll(), IdleMaintenanceResult::FailedKeepPolling);
    draft_fails = true;
    EXPECT_EQ(
        poll(),
        same_poll ? IdleMaintenanceResult::Ok
                  : IdleMaintenanceResult::FailedKeepPolling);
    EXPECT_EQ(poll(), IdleMaintenanceResult::Ok);
    EXPECT_EQ(failed_polls, same_poll ? 1 : 2);
    EXPECT_EQ(target_attempts, 1);
    EXPECT_EQ(draft_attempts, same_poll ? 1 : 2);

    maintenance.resume_target();
    EXPECT_EQ(poll(), IdleMaintenanceResult::FailedKeepPolling);
    EXPECT_EQ(target_attempts, 2);
    EXPECT_EQ(draft_attempts, same_poll ? 1 : 2);
  }
}

TEST(CudaDFlash, FirstRejectionReturnsOnlyCorrection) {
  const auto burst = df::make_burst({11, 12, 13}, 0, 21, 64);
  ASSERT_TRUE(burst);
  EXPECT_EQ(burst->tokens, std::vector<Token>({21}));
  EXPECT_EQ(burst->accepted, 0);
  EXPECT_FALSE(burst->bonus);
}

TEST(CudaDFlash, PartialAcceptanceEndsWithCorrection) {
  const auto burst = df::make_burst({11, 12, 13}, 1, 22, 64);
  ASSERT_TRUE(burst);
  EXPECT_EQ(burst->tokens, std::vector<Token>({11, 22}));
  EXPECT_EQ(burst->accepted, 1);
  EXPECT_FALSE(burst->bonus);
}

TEST(CudaDFlash, FullAcceptanceAddsOneBonus) {
  const auto burst = df::make_burst({11, 12, 13}, 3, 14, 64);
  ASSERT_TRUE(burst);
  EXPECT_EQ(burst->tokens, std::vector<Token>({11, 12, 13, 14}));
  EXPECT_EQ(burst->accepted, 3);
  EXPECT_TRUE(burst->bonus);
}

TEST(CudaDFlash, InvalidVerificationRejected) {
  EXPECT_FALSE(df::make_burst({}, 0, 1, 64));
  EXPECT_FALSE(df::make_burst({1, 2}, -1, 1, 64));
  EXPECT_FALSE(df::make_burst({1, 2}, 3, 1, 64));
  EXPECT_FALSE(df::make_burst({1, 2}, 1, 64, 64));
  EXPECT_FALSE(df::make_burst({1, 2}, 1, -1, 64));
}

TEST(CudaDFlash, PositionalUniformsAreSeededAndIndependentOfBatching) {
  const float u = df::positional_uniform(7, 100, 2);
  EXPECT_EQ(u, df::positional_uniform(7, 100, 2));
  EXPECT_GE(u, 0.0f);
  EXPECT_LT(u, 1.0f);
  EXPECT_NE(u, df::positional_uniform(8, 100, 2));
  EXPECT_NE(u, df::positional_uniform(7, 101, 2));
  EXPECT_NE(u, df::positional_uniform(7, 100, 3));
}

TEST(CudaDFlash, ExplicitSequenceLimitCapsDraftBackingRows) {
  constexpr int kExported = 1024;
  constexpr int kMaxWrite = 96;
  constexpr int kRuntime = 47;
  const auto limited =
      df::draft_cache_config(kExported, kMaxWrite, 4, kRuntime);
  EXPECT_EQ(limited.capacity, kRuntime);
  EXPECT_EQ(limited.initial_capacity, kRuntime);
  EXPECT_EQ(limited.max_write, kMaxWrite);
  EXPECT_EQ(limited.max_seqs, 4);

  const auto automatic = df::draft_cache_config(kExported, kMaxWrite, 4, 0);
  EXPECT_EQ(automatic.capacity, kExported);
  EXPECT_EQ(automatic.initial_capacity, 512);
  EXPECT_EQ(automatic.max_write, kMaxWrite);
  EXPECT_EQ(automatic.max_seqs, 4);
  const auto small_export = df::draft_cache_config(128, kMaxWrite, 4, 0);
  EXPECT_EQ(small_export.capacity, 128);
  EXPECT_EQ(small_export.initial_capacity, 128);
  EXPECT_EQ(small_export.max_write, kMaxWrite);
  EXPECT_EQ(small_export.max_seqs, 4);
  const auto shared =
      df::draft_cache_config(kExported, kMaxWrite, std::nullopt, kRuntime);
  EXPECT_EQ(shared.capacity, kExported);
  EXPECT_EQ(shared.initial_capacity, 512);
  EXPECT_EQ(shared.max_write, kMaxWrite);
  EXPECT_FALSE(shared.max_seqs);
}

namespace {
bool cuda_available() {
  int devices = 0;
  return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

std::vector<std::uint8_t> read_rows(const df::DeviceRows& rows) {
  std::vector<std::uint8_t> bytes(rows.rows() * rows.row_bytes());
  if (!bytes.empty()) {
    EXPECT_EQ(
        cudaMemcpy(
            bytes.data(), rows.data(), bytes.size(), cudaMemcpyDeviceToHost),
        cudaSuccess);
  }
  return bytes;
}
} // namespace

TEST(CudaDFlash, StaticPaddingPutsUnusedContextAfterEveryBlock) {
  const std::vector<std::uint8_t> a{1, 1, 2, 2}, b{3, 3};
  auto plan = df::pack_draft(
      {{9, 10, 70, a.data(), 2, 2}, {3, 20, 80, b.data(), 1, 1}}, 4, 99, 3, 64);
  ASSERT_TRUE(plan);
  const auto ids = plan->ids;
  ASSERT_TRUE(df::pad_to_static(*plan, 2, 4));
  EXPECT_EQ(plan->ids, ids);
  EXPECT_EQ(plan->context, 3);
  EXPECT_EQ(plan->padding, 5);
  EXPECT_FALSE(df::pad_to_static(*plan, 2, 4));
  // Context rows 0..2, padding 3..7, queries 8..15.
  EXPECT_EQ(
      plan->positions,
      std::vector<std::int64_t>(
          {10, 11, 20, 0, 0, 0, 0, 0, 12, 13, 14, 15, 21, 22, 23, 24}));
  EXPECT_EQ(
      plan->kv_order,
      std::vector<std::int64_t>(
          {0, 1, 8, 9, 10, 11, 2, 12, 13, 14, 15, 3, 4, 5, 6, 7}));
}

TEST(CudaDFlash, StaticPaddingRejectsLongContext) {
  const std::vector<std::uint8_t> a(2 * 5, 1);
  auto plan = df::pack_draft({{9, 10, 70, a.data(), 5, 5}}, 4, 99, 5, 64);
  ASSERT_TRUE(plan);
  EXPECT_FALSE(df::pad_to_static(*plan, 1, 4));
}

TEST(CudaDFlash, NewPreambleAnchorIsRetainedOnce) {
  // The input token (7) has already committed. The regular preamble predicts
  // 10, then verification consumes 10 and predicts the accepted/corrected tail.
  for (const auto& predictions : std::vector<std::vector<Token>>{
           {21, 12, 13, 14}, {11, 22, 13, 14}, {11, 12, 13, 14}}) {
    const auto accepted = static_cast<std::int64_t>(
        std::mismatch(
            predictions.begin(),
            predictions.begin() + 3,
            std::vector<Token>({11, 12, 13}).begin())
            .first -
        predictions.begin());
    auto burst =
        df::make_burst({11, 12, 13}, accepted, predictions[accepted], 64);
    ASSERT_TRUE(burst);
    std::vector<Token> output{10};
    output.insert(output.end(), burst->tokens.begin(), burst->tokens.end());
    EXPECT_EQ(output.front(), 10);
    EXPECT_EQ(std::count(output.begin(), output.end(), 10), 1);
    EXPECT_EQ(std::count(output.begin(), output.end(), 7), 0);
    // Verification commits the anchor plus accepted proposals, never the
    // correction/bonus. This matches the runner's end + out.size() - 1 rule.
    EXPECT_EQ(output.size() - 1, burst->accepted + 1);
  }
}

TEST(CudaDFlash, BudgetRewindTrimsOnlyCommittedRows) {
  const auto burst = df::make_burst({11, 12, 13}, 3, 14, 64);
  ASSERT_TRUE(burst);
  // Draft has warmed through input.end=100; target verified four rows.
  for (int kept = 1; kept <= 4; ++kept) {
    EXPECT_EQ(df::kept_hidden_rows(4, 100, 100 + kept - 1), kept - 1);
  }
}

TEST(CudaDFlash, RewindBeforeDraftFrontierDropsFreshRows) {
  EXPECT_EQ(df::kept_hidden_rows(2, 10, 8), 0);
}

TEST(CudaDFlash, InvalidHiddenExtentRejected) {
  EXPECT_FALSE(df::kept_hidden_rows(3, -1, 1));
  EXPECT_FALSE(df::kept_hidden_rows(3, 0, -1));
  EXPECT_FALSE(df::kept_hidden_rows(3, 0, 4));
}

TEST(CudaDFlash, PackingUsesExactKAndOriginalOwnerQueryOrder) {
  std::vector<std::uint8_t> a{1, 2, 3, 4}, b{5, 6};
  const auto plan = df::pack_draft(
      {{9, 10, 70, a.data(), 2, 2}, {3, 20, 80, b.data(), 1, 1}}, 4, 99, 3, 64);
  ASSERT_TRUE(plan);
  EXPECT_EQ(
      plan->tokens,
      std::vector<std::int64_t>({70, 99, 99, 99, 80, 99, 99, 99}));
  EXPECT_EQ(
      plan->positions,
      std::vector<std::int64_t>({10, 11, 20, 12, 13, 14, 15, 21, 22, 23, 24}));
  EXPECT_EQ(
      plan->kv_order,
      std::vector<std::int64_t>({0, 1, 3, 4, 5, 6, 2, 7, 8, 9, 10}));
  EXPECT_EQ(
      plan->ids, std::vector<std::int32_t>({9, 9, 9, 9, 9, 9, 3, 3, 3, 3, 3}));
  EXPECT_EQ(
      plan->hidden,
      (std::vector<std::pair<const std::uint8_t*, int>>{
          {a.data(), 2}, {b.data(), 1}}));
  EXPECT_EQ(plan->context, 3);
  EXPECT_EQ(plan->padding, 0);
  EXPECT_EQ(plan->ends, std::vector<int>({12, 21}));
  EXPECT_EQ(plan->ids.size(), plan->tokens.size() + plan->context);
}

TEST(CudaDFlash, ZeroFreshContextHasNoQueryPadding) {
  const auto plan = df::pack_draft({{4, 10, 70, nullptr, 0, 0}}, 4, 99, 0, 64);
  ASSERT_TRUE(plan);
  EXPECT_TRUE(plan->hidden.empty());
  EXPECT_EQ(plan->context, 0);
  EXPECT_EQ(plan->ids.size(), 4);
  EXPECT_EQ(plan->positions, std::vector<std::int64_t>({10, 11, 12, 13}));
  EXPECT_EQ(plan->kv_order, std::vector<std::int64_t>({0, 1, 2, 3}));
}

TEST(CudaDFlash, NearContextLimitRequiresWholeTrainedBlock) {
  std::vector<std::uint8_t> hidden{1, 2};
  EXPECT_TRUE(df::pack_draft({{4, 59, 70, hidden.data(), 1, 1}}, 4, 99, 1, 64));
  EXPECT_FALSE(
      df::pack_draft({{4, 60, 70, hidden.data(), 1, 1}}, 4, 99, 1, 64));
}

TEST(CudaDFlash, EveryProposalMismatchKeepsOnlyConsumedPrefix) {
  const std::vector<Token> proposals{11, 12, 13, 14};
  for (std::size_t rejected = 0; rejected <= proposals.size(); ++rejected) {
    const auto burst = df::make_burst(
        proposals,
        static_cast<std::int64_t>(rejected),
        rejected == proposals.size() ? 90 : 80,
        128);
    ASSERT_TRUE(burst);
    std::vector<Token> expected(
        proposals.begin(), proposals.begin() + rejected);
    expected.push_back(rejected == proposals.size() ? 90 : 80);
    EXPECT_EQ(burst->tokens, expected);
    EXPECT_EQ(burst->accepted, rejected);
    EXPECT_EQ(burst->bonus, rejected == proposals.size());
  }
}

TEST(CudaDFlashCuda, HostSnapshotPartialRowsAndInvalidExtents) {
  if (!cuda_available()) {
    GTEST_SKIP() << "CUDA device required";
  }
  df::HiddenSnapshot snapshot;
  std::vector<std::uint8_t> source{1, 2, 3, 4, 5, 6, 99, 99};
  auto taps = from_blob(source.data(), {1, 4, 2});
  ASSERT_TRUE(snapshot.begin(3, 2));
  EXPECT_FALSE(snapshot.capture(*taps, 1, 3));
  ASSERT_TRUE(snapshot.capture(*taps, 0, 3));
  std::fill(source.begin(), source.end(), 0);
  df::DeviceRows kept(2);
  const std::vector<std::uint8_t> first{7, 8};
  ASSERT_TRUE(kept.append(first.data(), 1, cudaStreamPerThread));
  EXPECT_FALSE(snapshot.copy_rows(kept, 2, 2));
  ASSERT_TRUE(snapshot.copy_rows(kept, 1, 2));
  ASSERT_TRUE(snapshot.fence());
  EXPECT_EQ(read_rows(kept), std::vector<std::uint8_t>({7, 8, 3, 4, 5, 6}));
  df::DeviceRows wide(4);
  EXPECT_FALSE(snapshot.copy_rows(wide, 0, 1));
  EXPECT_FALSE(snapshot.begin(0, 2));
  EXPECT_FALSE(snapshot.begin(1, 0));
  ASSERT_TRUE(snapshot.begin(1, 2));
  EXPECT_FALSE(snapshot.copy_rows(kept, 0, 1));
}

TEST(CudaDFlashCuda, SnapshotSurvivesOverwritesSlicesAndFourUnequalPrefixes) {
  if (!cuda_available()) {
    GTEST_SKIP() << "CUDA device required";
  }
  void* borrowed = nullptr;
  ASSERT_EQ(cudaMalloc(&borrowed, 20), cudaSuccess);
  auto taps = from_blob(
      borrowed,
      {1, 5, 4},
      aten::ScalarType::Byte,
      aten::Device(aten::DeviceType::CUDA, 0),
      [](void* data) { (void)cudaFree(data); });
  cudaStream_t stream;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  {
    executorch::extension::cuda::CallerStreamGuard guard(stream);
    df::HiddenSnapshot snapshot;
    // Grow, shrink, then reuse capacity across independent verification calls.
    for (int total : {16, 8, 16}) {
      ASSERT_TRUE(snapshot.begin(total, 4));
      for (int offset = 0; offset < total; offset += 3) {
        const int rows = std::min(3, total - offset);
        std::vector<std::uint8_t> source(20, 255); // static padding sentinel
        for (int byte = 0; byte < rows * 4; ++byte) {
          source[byte] = offset * 4 + byte + 1;
        }
        ASSERT_EQ(
            cudaMemcpyAsync(
                borrowed, source.data(), 20, cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_TRUE(snapshot.capture(*taps, offset, rows));
        // Model the sampler/next Module call overwriting graph-owned output.
        ASSERT_EQ(cudaMemsetAsync(borrowed, 0, 20, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      }
      std::vector<df::DeviceRows> kept;
      const int owners = total / 4;
      const std::vector<std::uint8_t> first{200, 201, 202, 203};
      for (int owner = 0; owner < owners; ++owner) {
        kept.emplace_back(4);
        ASSERT_TRUE(kept.back().append(first.data(), 1, stream));
        ASSERT_TRUE(snapshot.copy_rows(kept.back(), owner * 4, owner + 1));
      }
      ASSERT_TRUE(snapshot.fence());
      for (int owner = 0; owner < owners; ++owner) {
        std::vector<std::uint8_t> expected = first;
        for (int byte = 0; byte < (owner + 1) * 4; ++byte) {
          expected.push_back(owner * 16 + byte + 1);
        }
        EXPECT_EQ(read_rows(kept[owner]), expected);
      }
    }
  }
  // A successfully fenced snapshot must not retain a live-stream requirement.
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaDFlash, PackingRejectsDuplicateOwnersAndOversizedContext) {
  std::vector<std::uint8_t> hidden{1, 2};
  const auto* rows = hidden.data();
  EXPECT_FALSE(
      df::pack_draft(
          {{4, 0, 70, rows, 1, 1}, {4, 0, 80, rows, 1, 1}}, 4, 99, 2, 64));
  EXPECT_FALSE(df::pack_draft({{4, 0, 70, rows, 1, 2}}, 4, 99, 2, 64));
  EXPECT_FALSE(df::pack_draft({{4, 0, 70, rows, 1, 1}}, 4, 99, 0, 64));
  EXPECT_FALSE(df::pack_draft({{4, 0, 70, nullptr, 1, 1}}, 4, 99, 1, 64));
}

TEST(CudaDFlashCuda, DeviceRowsGrowAppendAndTruncate) {
  if (!cuda_available()) {
    GTEST_SKIP() << "CUDA device required";
  }
  void* borrowed = nullptr;
  ASSERT_EQ(cudaMalloc(&borrowed, 6), cudaSuccess);
  const std::vector<std::uint8_t> device_bytes{7, 8, 9, 10, 11, 12};
  ASSERT_EQ(
      cudaMemcpy(borrowed, device_bytes.data(), 6, cudaMemcpyHostToDevice),
      cudaSuccess);
  df::DeviceRows rows(2);
  const std::vector<std::uint8_t> host{1, 2, 3, 4};
  ASSERT_TRUE(rows.append(host.data(), 2, cudaStreamPerThread));
  // Growing past the first allocation keeps the rows already appended.
  ASSERT_TRUE(rows.append(borrowed, 3, cudaStreamPerThread));
  EXPECT_EQ(rows.rows(), 5);
  EXPECT_EQ(
      read_rows(rows),
      std::vector<std::uint8_t>({1, 2, 3, 4, 7, 8, 9, 10, 11, 12}));
  rows.truncate(1);
  ASSERT_TRUE(rows.append(borrowed, 1, cudaStreamPerThread));
  EXPECT_EQ(read_rows(rows), std::vector<std::uint8_t>({1, 2, 7, 8}));
  df::DeviceRows moved(std::move(rows));
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_EQ(rows.rows(), 0);
  EXPECT_EQ(read_rows(moved), std::vector<std::uint8_t>({1, 2, 7, 8}));
  EXPECT_FALSE(moved.append(nullptr, 1, cudaStreamPerThread));
  ASSERT_EQ(cudaFree(borrowed), cudaSuccess);
}

TEST(CudaDFlashCuda, GatherPacksDeviceContextsAndZeroPadding) {
  if (!cuda_available()) {
    GTEST_SKIP() << "CUDA device required";
  }
  df::DeviceRows a(2), b(2);
  const std::vector<std::uint8_t> a_bytes{1, 1, 2, 2}, b_bytes{3, 3};
  ASSERT_TRUE(a.append(a_bytes.data(), 2, cudaStreamPerThread));
  ASSERT_TRUE(b.append(b_bytes.data(), 1, cudaStreamPerThread));
  auto plan = df::pack_draft(
      {{9, 10, 70, a.data(), 2, 2}, {3, 20, 80, b.data(), 1, 1}}, 4, 99, 3, 64);
  ASSERT_TRUE(plan);
  ASSERT_TRUE(df::pad_to_static(*plan, 2, 4));
  const std::vector<std::uint8_t> expected{
      1, 1, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<std::uint8_t> host(16, 255);
  ASSERT_TRUE(
      df::gather_hidden(*plan, 2, host.data(), false, cudaStreamPerThread));
  ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  EXPECT_EQ(host, expected);
  df::DeviceRows device(2);
  ASSERT_TRUE(device.append(
      std::vector<std::uint8_t>(16, 255).data(), 8, cudaStreamPerThread));
  ASSERT_TRUE(
      df::gather_hidden(*plan, 2, device.data(), true, cudaStreamPerThread));
  EXPECT_EQ(read_rows(device), expected);
}

#if !defined(EXECUTORCH_USE_HIP)
namespace {
std::uint64_t pool_attribute(cudaMemPoolAttr attribute) {
  std::uint64_t value = 0;
  const auto pool =
      executorch::extension::cuda::CudaAllocator::pool_for_device(-1);
  EXPECT_NE(pool, nullptr);
  if (pool) {
    EXPECT_EQ(cudaMemPoolGetAttribute(pool, attribute, &value), cudaSuccess);
  }
  return value;
}
} // namespace

// The rows, staging and snapshot of a session come from the CUDA allocator's
// retaining pool in stream order, so sessions after the first reuse its memory
// instead of allocating, and freeing waits for nothing.
TEST(CudaDFlashCuda, DeviceBuffersReuseTheAllocatorPool) {
  if (!cuda_available()) {
    GTEST_SKIP() << "CUDA device required";
  }
  if (!executorch::extension::cuda::CudaAllocator::memory_pools_supported(-1)) {
    GTEST_SKIP() << "CUDA memory pools required";
  }
  constexpr std::size_t kRows = 256, kRowBytes = 4096,
                        kBytes = kRows * kRowBytes;
  void* borrowed = nullptr;
  ASSERT_EQ(cudaMalloc(&borrowed, kBytes), cudaSuccess);
  auto taps = from_blob(
      borrowed,
      {1, static_cast<int>(kRows), static_cast<int>(kRowBytes)},
      aten::ScalarType::Byte,
      aten::Device(aten::DeviceType::CUDA, 0),
      [](void* data) { (void)cudaFree(data); });
  const std::vector<std::uint8_t> host(kBytes, 7);
  cudaStream_t stream;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  {
    executorch::extension::cuda::CallerStreamGuard guard(stream);
    std::uint64_t reserved = 0, high = 0, idle = 0;
    for (int session = 0; session < 4; ++session) {
      SCOPED_TRACE(::testing::Message() << "session " << session);
      std::uint64_t used = 0;
      {
        df::DeviceRows rows(kRowBytes);
        df::DeviceStaging staging;
        df::HiddenSnapshot snapshot;
        ASSERT_TRUE(rows.append(host.data(), kRows, stream));
        ASSERT_TRUE(staging.upload({{host.data(), kBytes}}, stream));
        ASSERT_TRUE(snapshot.begin(kRows, kRowBytes));
        ASSERT_TRUE(snapshot.capture(*taps, 0, kRows));
        // Grows the rows to 2 * kRows, freeing the first allocation.
        ASSERT_TRUE(snapshot.copy_rows(rows, 0, kRows));
        ASSERT_TRUE(snapshot.fence());
        used = pool_attribute(cudaMemPoolAttrUsedMemCurrent);
      }
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const auto closed = pool_attribute(cudaMemPoolAttrUsedMemCurrent);
      // Rows of 2 * kRows, the staging and the snapshot.
      ASSERT_GE(used, closed);
      EXPECT_GE(used - closed, 4 * kBytes);
      if (session == 0) {
        reserved = pool_attribute(cudaMemPoolAttrReservedMemCurrent);
        high = pool_attribute(cudaMemPoolAttrReservedMemHigh);
        idle = closed;
        continue;
      }
      EXPECT_EQ(closed, idle);
      EXPECT_EQ(pool_attribute(cudaMemPoolAttrReservedMemCurrent), reserved);
      EXPECT_EQ(pool_attribute(cudaMemPoolAttrReservedMemHigh), high);
    }
  }
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
#endif // !EXECUTORCH_USE_HIP
