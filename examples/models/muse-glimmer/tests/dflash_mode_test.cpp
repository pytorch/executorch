/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/dflash_mode.h>

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <tuple>

namespace {

namespace llm = executorch::extension::llm;
using executorch::runtime::Error;
using llm::DFlashBackendKind;

llm::DFlashTreeCapability pairtree_program() {
  return {true, true, 255};
}

llm::DFlashMode resolve(
    std::optional<int> budget,
    bool serial_only = false,
    llm::DFlashTreeCapability capability = pairtree_program(),
    DFlashBackendKind backend = DFlashBackendKind::kCuda,
    int max_decode_sequences = 4) {
  return llm::resolve_dflash_mode(
      {budget, serial_only, backend, max_decode_sequences}, capability);
}

bool says(const llm::DFlashMode& mode, const char* text) {
  return std::string(mode.reason).find(text) != std::string::npos;
}

TEST(DFlashModeResolution, DefaultBudgetPerBackend) {
  EXPECT_EQ(llm::default_tree_budget(DFlashBackendKind::kCuda, 1), 31);
  EXPECT_EQ(llm::default_tree_budget(DFlashBackendKind::kCuda, 2), 15);
  EXPECT_EQ(llm::default_tree_budget(DFlashBackendKind::kCuda, 16), 15);
  EXPECT_EQ(llm::default_tree_budget(DFlashBackendKind::kMlx, 1), 15);
  EXPECT_EQ(llm::default_tree_budget(DFlashBackendKind::kMlx, 4), 15);
  for (const auto& [backend, sequences, budget] :
       {std::tuple{DFlashBackendKind::kCuda, 1, 31},
        std::tuple{DFlashBackendKind::kCuda, 4, 15},
        std::tuple{DFlashBackendKind::kMlx, 1, 15}}) {
    const auto mode =
        resolve(std::nullopt, false, pairtree_program(), backend, sequences);
    EXPECT_EQ(mode.error, Error::Ok);
    EXPECT_EQ(mode.tree_budget, budget);
  }
}

TEST(DFlashModeResolution, DefaultIsCappedByTheWidestTreeVerify) {
  auto narrow = pairtree_program();
  narrow.max_budget = 7;
  const auto mode =
      resolve(std::nullopt, false, narrow, DFlashBackendKind::kCuda, 1);
  EXPECT_EQ(mode.tree_budget, 7);
  EXPECT_TRUE(says(mode, "capped"));
  narrow.max_budget = 0;
  EXPECT_EQ(resolve(std::nullopt, false, narrow).tree_budget, 0);
  EXPECT_EQ(resolve(std::nullopt, false, narrow).error, Error::Ok);
}

TEST(DFlashModeResolution, ExplicitBudgetOverridesTheDefault) {
  EXPECT_EQ(resolve(7).tree_budget, 7);
  EXPECT_EQ(resolve(63).tree_budget, 63);
  const auto zero = resolve(0);
  EXPECT_EQ(zero.error, Error::Ok);
  EXPECT_EQ(zero.tree_budget, 0);
  EXPECT_EQ(resolve(-1).error, Error::InvalidArgument);
  EXPECT_EQ(resolve(256).error, Error::InvalidArgument);
}

TEST(DFlashModeResolution, SerialOnlyRunsSerialAndRefusesANonzeroBudget) {
  for (const std::optional<int> budget :
       {std::optional<int>{}, std::optional<int>{0}}) {
    const auto mode = resolve(budget, true);
    EXPECT_EQ(mode.error, Error::Ok);
    EXPECT_EQ(mode.tree_budget, 0);
  }
  const auto conflict = resolve(15, true);
  EXPECT_EQ(conflict.error, Error::InvalidArgument);
  EXPECT_TRUE(says(conflict, "dflash_serial_only"));
}

TEST(DFlashModeResolution, ProgramWithoutThePairTreeMethodRunsSerial) {
  auto plain = pairtree_program();
  plain.pairtree_method = false;
  const auto mode = resolve(std::nullopt, false, plain);
  EXPECT_EQ(mode.error, Error::Ok);
  EXPECT_EQ(mode.tree_budget, 0);
  EXPECT_TRUE(says(mode, "--dflash2-pairtree"));
  EXPECT_EQ(resolve(0, false, plain).tree_budget, 0);
  // An explicit nonzero budget keeps the startup refusal.
  const auto refused = resolve(31, false, plain);
  EXPECT_EQ(refused.error, Error::InvalidProgram);
  EXPECT_TRUE(says(refused, "--dflash2-pairtree"));
}

TEST(DFlashModeResolution, TargetWithoutTreeVerifyRunsSerialUnlessAsked) {
  auto sequence = pairtree_program();
  sequence.tree_verify = false;
  const auto mode = resolve(std::nullopt, false, sequence);
  EXPECT_EQ(mode.error, Error::Ok);
  EXPECT_EQ(mode.tree_budget, 0);
  EXPECT_EQ(resolve(15, false, sequence).error, Error::InvalidProgram);
}

} // namespace
