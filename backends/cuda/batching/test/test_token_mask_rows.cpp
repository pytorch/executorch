/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cuda/batching/draft_mask.h>
#include <executorch/extension/tensor/tensor_ptr.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace {
namespace cb = executorch::backends::cuda::batching;
namespace ext = executorch::extension;
using ext::llm::batching::Token;
using ext::llm::batching::TokenConstraint;

// Two words per row, with a partial last word.
constexpr int kVocab = 35;
constexpr int kAny = -1;
constexpr int kFillError = -2;

// A script entry names a legal token, an unrestricted row, or a failed fill.
// Its end is terminal. This base uses the default unrestricted_next.
class Cursor : public TokenConstraint {
 public:
  explicit Cursor(std::vector<int> steps) : steps_(std::move(steps)) {}
  std::unique_ptr<TokenConstraint> fork() const override {
    return std::make_unique<Cursor>(*this);
  }
  bool terminated() const override {
    return pos_ == steps_.size();
  }
  bool accept(Token t) override {
    if (reject_accept || terminated() || t >= kVocab ||
        (steps_[pos_] != kAny && steps_[pos_] != static_cast<int>(t))) {
      return false;
    }
    ++pos_;
    return true;
  }
  bool fill_mask(int32_t* out, size_t n) const override {
    ++fills;
    if (terminated() || n != 2) {
      return false;
    }
    const int token = steps_[pos_];
    if (token == kFillError) {
      std::fill_n(out, n, -1); // No output bits are usable on failure.
      return false;
    }
    std::fill_n(out, n, token == kAny ? -1 : 0);
    if (token != kAny) {
      out[token / 32] |= uint32_t{1} << (token % 32);
    }
    return true;
  }
  bool reject_accept = false;
  mutable size_t fills = 0;

 protected:
  std::vector<int> steps_;
  size_t pos_ = 0;
};

class FreeAwareCursor : public Cursor {
 public:
  using Cursor::Cursor;
  bool unrestricted_next() const noexcept override {
    return !terminated() && steps_[pos_] == kAny;
  }
  std::unique_ptr<TokenConstraint> fork() const override {
    return std::make_unique<FreeAwareCursor>(*this);
  }
};

TEST(TokenMaskRowsTest, FreeProposalsAdvanceWithoutAllocatingAMask) {
  cb::TokenMaskRows rows(3, kVocab);
  FreeAwareCursor cursor({kAny, kAny, kAny});
  auto prefix = cb::prepare_draft_masks(rows, 0, cursor, {1, 2});
  EXPECT_EQ(prefix.legal, 2u);
  EXPECT_FALSE(prefix.terminal);
  EXPECT_EQ(cursor.fills, 0u);
  EXPECT_TRUE(rows.empty());
  EXPECT_TRUE(rows.allows(2, kVocab - 1));
  EXPECT_FALSE(rows.allows(2, kVocab));
  EXPECT_FALSE(rows.allows(3, 0));
  auto logits =
      ext::make_tensor_ptr({3, kVocab}, std::vector<float>(3 * kVocab, 2.f));
  ext::TensorPtr masked;
  ASSERT_TRUE(rows.apply(*logits, masked));
  EXPECT_FALSE(masked); // The caller uses the original logits.
}

template <typename T>
class HostMaskTest : public ::testing::Test {};
using LogitTypes =
    ::testing::Types<float, executorch::aten::Half, executorch::aten::BFloat16>;
TYPED_TEST_SUITE(HostMaskTest, LogitTypes);

TYPED_TEST(HostMaskTest, MasksOnlyRestrictedRowsAndPreservesBorrowedLogits) {
  using T = TypeParam;
  cb::TokenMaskRows rows(4, kVocab);
  Cursor legacy({kAny, 34});
  FreeAwareCursor free({kAny});
  ASSERT_TRUE(rows.fill(0, nullptr));
  ASSERT_TRUE(rows.fill(1, &legacy));
  ASSERT_TRUE(legacy.accept(2));
  ASSERT_TRUE(rows.fill(2, &legacy));
  ASSERT_TRUE(rows.fill(3, &free));
  EXPECT_EQ(legacy.fills, 2u);
  EXPECT_EQ(free.fills, 0u);
  auto logits =
      ext::make_tensor_ptr({4, kVocab}, std::vector<T>(4 * kVocab, T(2.f)));
  ext::TensorPtr masked;
  ASSERT_TRUE(rows.apply(*logits, masked));
  ASSERT_TRUE(masked);
  EXPECT_EQ(masked->scalar_type(), logits->scalar_type());
  for (int i = 0; i < 4 * kVocab; ++i) {
    const float expected = (i / kVocab != 2 || i % kVocab == 34)
        ? 2.f
        : -std::numeric_limits<float>::infinity();
    EXPECT_EQ(float(masked->template const_data_ptr<T>()[i]), expected) << i;
    EXPECT_EQ(float(logits->template const_data_ptr<T>()[i]), 2.f) << i;
  }
}

TEST(TokenMaskRowsTest, TerminalProposalDiscardsUnreachableSuffix) {
  cb::TokenMaskRows rows(3, kVocab);
  FreeAwareCursor cursor({kAny});
  auto prefix = cb::prepare_draft_masks(rows, 0, cursor, {7, 8});
  EXPECT_EQ(prefix.legal, 1u);
  EXPECT_TRUE(prefix.terminal);
  EXPECT_EQ(cursor.fills, 0u);
  EXPECT_TRUE(rows.discarded(1));
  EXPECT_TRUE(rows.discarded(2));
  auto logits =
      ext::make_tensor_ptr({3, kVocab}, std::vector<float>(3 * kVocab, 1.f));
  std::fill_n(
      logits->mutable_data_ptr<float>() + kVocab,
      2 * kVocab,
      std::numeric_limits<float>::quiet_NaN());
  ext::TensorPtr masked;
  ASSERT_TRUE(rows.apply(*logits, masked, /*tentative=*/true));
  ASSERT_TRUE(masked);
  EXPECT_TRUE(rows.valid_prefix(0, 1));
  EXPECT_FALSE(rows.valid_prefix(0, 2));
  EXPECT_EQ(
      cb::check_draft_masks(rows, 0, prefix, 0, 9),
      cb::DraftMaskResult::Sampled);
  // A terminal proposal has no bonus distribution.
  EXPECT_EQ(
      cb::check_draft_masks(rows, 0, prefix, 2, kVocab),
      cb::DraftMaskResult::Terminated);
  for (int i = 0; i < 3 * kVocab; ++i) {
    EXPECT_EQ(masked->const_data_ptr<float>()[i], i < kVocab ? 1.f : 0.f) << i;
  }
}

TEST(TokenMaskRowsTest, ChecksCorrectionAndBonusAtTheirOwnDraftPrefix) {
  using Result = cb::DraftMaskResult;
  cb::TokenMaskRows rows(6, kVocab);
  FreeAwareCursor accepted({kAny, 33, 7}), rejected({kAny, 32});
  auto a = cb::prepare_draft_masks(rows, 0, accepted, {5, 33});
  auto b = cb::prepare_draft_masks(rows, 3, rejected, {6, 31});
  ASSERT_EQ(a.legal, 2u);
  ASSERT_EQ(b.legal, 1u);
  EXPECT_FALSE(a.terminal);
  EXPECT_FALSE(b.terminal);
  EXPECT_EQ(accepted.fills, 2u); // Recheck after accepting the free proposal.
  EXPECT_EQ(rejected.fills, 1u);
  EXPECT_EQ(cb::check_draft_masks(rows, 0, a, 2, 7), Result::Sampled);
  EXPECT_EQ(cb::check_draft_masks(rows, 0, a, 2, 32), Result::Invalid);
  EXPECT_EQ(cb::check_draft_masks(rows, 3, b, 1, 32), Result::Sampled);
  EXPECT_EQ(cb::check_draft_masks(rows, 3, b, 1, 7), Result::Invalid);
  EXPECT_EQ(cb::check_draft_masks(rows, 3, b, 2, 32), Result::Invalid);
}

TEST(TokenMaskRowsTest, ContradictedFreeRowCannotSupplyCorrection) {
  cb::TokenMaskRows rows(2, kVocab);
  FreeAwareCursor cursor({kAny});
  cursor.reject_accept = true;
  auto prefix = cb::prepare_draft_masks(rows, 0, cursor, {1});
  EXPECT_EQ(cursor.fills, 0u);
  EXPECT_EQ(prefix.legal, 0u);
  EXPECT_FALSE(prefix.terminal);
  EXPECT_FALSE(rows.valid_prefix(0, 1));
  EXPECT_TRUE(rows.discarded(1));
  EXPECT_EQ(
      cb::check_draft_masks(rows, 0, prefix, 0, 1),
      cb::DraftMaskResult::Unavailable);
}

TEST(TokenMaskRowsTest, UnusableBonusDoesNotInvalidateEarlierCorrection) {
  cb::TokenMaskRows rows(2, kVocab);
  FreeAwareCursor cursor({kAny, 34});
  auto prefix = cb::prepare_draft_masks(rows, 0, cursor, {5});
  auto logits =
      ext::make_tensor_ptr({2, kVocab}, std::vector<float>(2 * kVocab, 1.f));
  logits->mutable_data_ptr<float>()[kVocab + 34] =
      std::numeric_limits<float>::quiet_NaN();
  ext::TensorPtr masked;
  EXPECT_FALSE(rows.apply(*logits, masked));
  ASSERT_TRUE(rows.apply(*logits, masked, /*tentative=*/true));
  EXPECT_EQ(
      cb::check_draft_masks(rows, 0, prefix, 0, 9),
      cb::DraftMaskResult::Sampled);
  EXPECT_EQ(
      cb::check_draft_masks(rows, 0, prefix, 1, 34),
      cb::DraftMaskResult::Unavailable);
}

TEST(TokenMaskRowsTest, FailedTargetFillDoesNotMaskPeerDistribution) {
  for (size_t failed : {0u, 1u}) {
    SCOPED_TRACE(failed);
    const size_t peer = 1 - failed;
    cb::TokenMaskRows rows(2, kVocab);
    Cursor bad({kFillError}), good({34});
    for (size_t r = 0; r < 2; ++r) {
      EXPECT_EQ(rows.fill(r, r == failed ? &bad : &good), r == peer);
    }
    auto logits =
        ext::make_tensor_ptr({2, kVocab}, std::vector<float>(2 * kVocab, 1.f));
    ext::TensorPtr masked;
    ASSERT_TRUE(rows.apply(*logits, masked, /*tentative=*/true));
    ASSERT_TRUE(masked);
    EXPECT_TRUE(rows.row_failed(failed));
    EXPECT_FALSE(rows.row_failed(peer));
    for (int t = 0; t < kVocab; ++t) {
      EXPECT_FALSE(rows.allows(failed, t));
      EXPECT_EQ(rows.allows(peer, t), t == 34);
      EXPECT_EQ(masked->const_data_ptr<float>()[failed * kVocab + t], 0.f);
      EXPECT_EQ(
          masked->const_data_ptr<float>()[peer * kVocab + t],
          t == 34 ? 1.f : -std::numeric_limits<float>::infinity());
    }
  }
}

TEST(TokenMaskRowsTest, FailedDraftFillOnlyAffectsDecisionsReachingIt) {
  using Result = cb::DraftMaskResult;
  constexpr size_t width = 3; // Two proposals and a bonus.
  for (size_t failed : {0u, 1u}) {
    SCOPED_TRACE(failed);
    const size_t peer = 1 - failed;
    cb::TokenMaskRows rows(2 * width, kVocab);
    Cursor bad({1, kFillError}), good({1, 2, 34});
    cb::DraftMaskPrefix prefixes[2];
    for (size_t owner = 0; owner < 2; ++owner) {
      prefixes[owner] = cb::prepare_draft_masks(
          rows, owner * width, owner == failed ? bad : good, {1, 2});
    }
    auto logits =
        ext::make_tensor_ptr({6, kVocab}, std::vector<float>(6 * kVocab, 1.f));
    ext::TensorPtr masked;
    ASSERT_TRUE(rows.apply(*logits, masked, /*tentative=*/true));
    EXPECT_EQ(prefixes[failed].legal, 1u);
    EXPECT_TRUE(rows.row_failed(failed * width + 1));
    EXPECT_TRUE(rows.discarded(failed * width + 2));
    EXPECT_EQ(
        cb::check_draft_masks(rows, failed * width, prefixes[failed], 0, 1),
        Result::Sampled);
    // Even a verifier count beyond the failed row cannot use its dummy logits.
    for (size_t accepted : {1u, 2u}) {
      EXPECT_EQ(
          cb::check_draft_masks(
              rows, failed * width, prefixes[failed], accepted, 2),
          Result::Unavailable);
    }
    EXPECT_EQ(
        cb::check_draft_masks(rows, peer * width, prefixes[peer], 2, 34),
        Result::Sampled);
    EXPECT_EQ(
        cb::check_draft_masks(rows, peer * width, prefixes[peer], 2, 33),
        Result::Invalid);
  }
}

} // namespace
