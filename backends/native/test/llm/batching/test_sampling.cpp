// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/llm/batching/sampling.h>
#include <executorch/extension/llm/batching/test/script_constraint.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>

namespace {
namespace b = executorch::extension::llm::batching;
using b::testing::ScriptConstraint;
using ptn::detail::sample_output;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// Cppcheck parses this file without the GoogleTest TEST macro definition.
// cppcheck-suppress syntaxError
TEST(NativeSamplingTest, RefusesOnlyTheUnavailableOwnerWithoutDrawing) {
  for (size_t failed : {0u, 1u}) {
    for (bool refuse_fill : {false, true}) {
      SCOPED_TRACE(
          ::testing::Message()
          << "failed=" << failed << " refuse_fill=" << refuse_fill);
      b::TokenMask scratch;
      ScriptConstraint bad({2}), good({1});
      bad.fail_fill = refuse_fill;
      for (size_t owner = 0; owner < 2; ++owner) {
        // The bad owner either refuses to fill, or permits only -inf.
        std::array<float, 3> row = {3.f, 1.f, kNegInf};
        bool drew = false;
        auto output = sample_output(
            owner,
            owner == failed ? &bad : &good,
            scratch,
            row.data(),
            row.size(),
            [&]() -> std::optional<b::Token> {
              drew = true;
              return std::max_element(row.begin(), row.end()) - row.begin();
            });
        ASSERT_TRUE(output);
        EXPECT_EQ(output->sid, owner);
        EXPECT_EQ(drew, owner != failed);
        EXPECT_EQ(output->constraint_failed, owner == failed);
        if (owner == failed) {
          EXPECT_TRUE(output->tokens.empty());
        } else {
          EXPECT_EQ(output->tokens, (std::vector<b::Token>{1}));
        }
      }
    }
  }
}

TEST(NativeSamplingTest, SelectsTheMaskForThisPrefixOnly) {
  ScriptConstraint cursor({1, 2, 1});
  // Also advertise free at the end: termination must win before drawing.
  cursor.free_positions = {1, 3};
  b::TokenMask scratch;
  for (const b::Token expected : {1, 2, 1}) {
    const auto pos = cursor.position;
    std::array<float, 3> row = {1.f, 2.f, 3.f};
    const auto output = sample_output(
        4,
        &cursor,
        scratch,
        row.data(),
        row.size(),
        [&]() -> std::optional<b::Token> {
          return std::max_element(row.begin(), row.end()) - row.begin();
        });
    ASSERT_TRUE(output);
    ASSERT_EQ(output->tokens, (std::vector<b::Token>{expected}));
    EXPECT_EQ(pos, cursor.position);
    ASSERT_TRUE(cursor.accept(expected));
  }
  std::array<float, 3> row = {1.f, 2.f, 3.f};
  const auto terminal = sample_output(
      4,
      &cursor,
      scratch,
      row.data(),
      row.size(),
      []() -> std::optional<b::Token> {
        ADD_FAILURE() << "terminal cursor reached the sampler";
        return 0;
      });
  ASSERT_TRUE(terminal);
  EXPECT_TRUE(terminal->constraint_failed);
  EXPECT_TRUE(terminal->tokens.empty());
}

TEST(NativeSamplingTest, MalformedSourceRowIsNotAConstraintRefusal) {
  ScriptConstraint only_second({1});
  b::TokenMask scratch;
  for (float first :
       {std::numeric_limits<float>::quiet_NaN(), -kNegInf, kNegInf}) {
    std::array<float, 2> row = {first, kNegInf};
    EXPECT_FALSE(sample_output(
        4,
        &only_second,
        scratch,
        row.data(),
        row.size(),
        []() -> std::optional<b::Token> {
          ADD_FAILURE() << "sampler reached on an invalid source row";
          return 1;
        }));
  }
}

TEST(NativeSamplingTest, SamplerFailureIsNotAConstraintRefusal) {
  ScriptConstraint only_second({1});
  b::TokenMask scratch;
  for (const auto drawn :
       {std::optional<b::Token>{},
        std::optional<b::Token>{0},
        std::optional<b::Token>{2}}) {
    std::array<float, 2> row = {3.f, 1.f};
    EXPECT_FALSE(sample_output(
        4, &only_second, scratch, row.data(), row.size(), [drawn] {
          return drawn;
        }));
  }
  std::array<float, 2> row = {3.f, 1.f};
  EXPECT_THROW(
      sample_output(
          4,
          &only_second,
          scratch,
          row.data(),
          row.size(),
          []() -> std::optional<b::Token> {
            throw std::runtime_error("scripted sampler failure");
          }),
      std::runtime_error);
}
} // namespace
