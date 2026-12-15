// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/llm/dflash/NativeDFlashDrafter.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/backends/native/llm/batching/native_executor.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

// The tests use the experimental API they test, as cache_test.cpp does.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

// cppcheck-suppress-begin syntaxError
namespace {

namespace batching = executorch::extension::llm::batching;
namespace spec = batching::speculative;
using batching::Token;

bool on_gpu() {
  const char* device = std::getenv("ET_NATIVE_DFLASH_DEVICE");
  return device != nullptr && std::string(device) == "gpu";
}

std::unique_ptr<ptn::EngineHost> make_host() {
  return ptn::GgmlEngineHost::create(ptn::GgmlEngineOptions{
      .device = on_gpu() ? ptn::GgmlDevice::Gpu : ptn::GgmlDevice::Cpu});
}

// Proposals of one context, read in other calls. Exact on the CPU; a GPU's
// default numerics vary with a call's shape, which may flip a near-tie of
// the random drafts, so there only their length must match, and how far
// they agree is reported.
void expect_same_proposals(
    const std::vector<Token>& got,
    const std::vector<Token>& want) {
  if (!on_gpu()) {
    EXPECT_EQ(got, want);
    return;
  }
  ASSERT_EQ(got.size(), want.size());
  const auto agree = std::mismatch(got.begin(), got.end(), want.begin());
  std::printf(
      "proposals agree on %td of %zu tokens\n",
      agree.first - got.begin(),
      want.size());
}

// Forwards to `inner`, failing rows buffers or row copies on request, as a
// device out of memory would.
class FlakyRowsHost final : public ptn::EngineHost {
 public:
  explicit FlakyRowsHost(ptn::EngineHost& inner) : inner_(inner) {}

  const std::string& name() const override {
    return inner_.name();
  }
  const std::string& device_name() const override {
    return inner_.device_name();
  }
  ptn::ScalarType default_kv_dtype() const override {
    return inner_.default_kv_dtype();
  }
  std::unique_ptr<ptn::EngineContext> create_context(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package) override {
    return inner_.create_context(std::move(program), std::move(package));
  }
  std::unique_ptr<ptn::EngineContext> create_context_with_options(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options) override {
    return inner_.create_context_with_options(
        std::move(program), std::move(package), options);
  }
  void validate_execution_policy(
      const ptn::EngineExecutionPolicy& policy,
      std::optional<ptn::ScalarType> offgraph_kv_dtype) const override {
    inner_.validate_execution_policy(policy, offgraph_kv_dtype);
  }
  std::unique_ptr<ptn::EngineContext> create_context_with_policy(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& bindings,
      const ptn::EngineExecutionPolicy& policy) override {
    return inner_.create_context_with_policy(
        std::move(program), std::move(package), bindings, policy);
  }
  std::shared_ptr<ptn::RowsBuffer> create_rows_buffer(
      ptn::ScalarType dtype,
      int64_t rows,
      int64_t row_elements) override {
    if (fail_rows_buffers) {
      throw std::runtime_error("out of device memory");
    }
    return inner_.create_rows_buffer(dtype, rows, row_elements);
  }
  void copy_rows(
      const ptn::RowsBuffer& from,
      ptn::RowRange rows,
      ptn::RowsBuffer& to,
      int64_t first_row) override {
    if (fail_copies) {
      throw std::runtime_error("device copy failed");
    }
    inner_.copy_rows(from, rows, to, first_row);
  }
  std::unique_ptr<ptn::EngineContext> create_context_sharing_constants(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options,
      ptn::SharedConstantCandidates candidates) override {
    return inner_.create_context_sharing_constants(
        std::move(program), std::move(package), options, std::move(candidates));
  }
  std::unique_ptr<ptn::EngineContext>
  create_context_sharing_constants_with_policy(
      std::shared_ptr<const ptn::Program> program,
      std::shared_ptr<const ptn::Package> package,
      const ptn::EngineContextOptions& options,
      ptn::SharedConstantCandidates candidates,
      const ptn::EngineExecutionPolicy& policy) override {
    return inner_.create_context_sharing_constants_with_policy(
        std::move(program),
        std::move(package),
        options,
        std::move(candidates),
        policy);
  }

  bool fail_rows_buffers = false;
  bool fail_copies = false;

 private:
  ptn::EngineHost& inner_;
};

std::vector<Token> prompt(int count) {
  std::vector<Token> tokens;
  tokens.reserve(count);
  for (int i = 0; i < count; ++i) {
    tokens.push_back(7 * i + 3);
  }
  return tokens;
}

class NativeDFlashDrafterTest : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
    const char* root = std::getenv("ET_NATIVE_DFLASH_FIXTURES");
    if (root == nullptr) {
      GTEST_SKIP() << "ET_NATIVE_DFLASH_FIXTURES is unset; it names the "
                      "directory export_dflash_fixtures.py writes";
    }
    root_ = root;
    draft_path_ = root_ + "/" + GetParam() + ".ptn";
    ptn::register_ggml_cache_builders();
  }

  // The base target, tapping what the draft reads.
  std::unique_ptr<ptn::NativeExecutor> make_target(bool taps_on_host = false) {
    auto created = ptn::NativeExecutor::create(
        {.model_path = root_ + "/target.ptn",
         .make_host = make_host,
         .cache_backend_id = ptn::kGgmlCacheBackendId,
         .max_sessions = 4,
         .max_session_tokens = 128,
         .tap_names = ptn::DFlashDraft::target_requirements(draft_path_).taps,
         .taps_on_host = taps_on_host});
    EXPECT_TRUE(created.ok());
    if (!created.ok()) {
      return nullptr;
    }
    auto target = std::move(created.get());
    EXPECT_TRUE(target->initialize());
    base_ = target->import_base();
    return target;
  }

  ptn::NativeDFlashDrafterConfig config(bool context_on_host = false) const {
    return {
        .draft_path = draft_path_,
        .cache_backend_id = ptn::kGgmlCacheBackendId,
        .max_sessions = 4,
        .max_session_tokens = 128,
        .half = false,
        .import_base = base_,
        .context_on_host = context_on_host};
  }

  // Runs `tokens` as one input of a fresh session and returns its next
  // token and the lease of its taps.
  Token run_prompt(
      ptn::NativeExecutor& target,
      const std::vector<Token>& tokens,
      spec::TapLease& lease) {
    const auto sid = target.open_session();
    EXPECT_TRUE(sid.has_value());
    target.set_sampling(*sid, batching::SamplingParams{}, 0);
    batching::Input input;
    input.sid = *sid;
    input.size = tokens.size();
    input.offset = 0;
    input.payload = std::make_shared<const std::vector<Token>>(tokens);
    input.position = 0;
    input.produce_output = true;
    batching::BatchOutput out;
    EXPECT_TRUE(target.run(batching::BatchInput{{input}}, out, lease));
    EXPECT_EQ(lease.map.size(), tokens.size());
    return out.outputs.at(0)->tokens.at(0);
  }

  static spec::ProposeRequest request(
      spec::DraftHandle draft,
      batching::Position start,
      std::vector<Token> tokens,
      spec::ContextRows taps,
      Token anchor) {
    spec::ProposeRequest r;
    r.context = {draft, start, std::move(tokens), std::move(taps)};
    r.anchor = anchor;
    r.max_n = 15;
    return r;
  }

  // What a fresh handle proposes after the whole prompt in one request.
  std::vector<Token> fresh_proposals(
      ptn::NativeDFlashDrafter& drafter,
      const spec::TapLease& lease,
      const std::vector<Token>& tokens,
      Token anchor) {
    const auto handle = drafter.open();
    EXPECT_TRUE(handle.has_value());
    std::vector<spec::Proposal> out;
    EXPECT_TRUE(drafter.propose(
        {request(*handle, 0, tokens, {lease.taps, 0, tokens.size()}, anchor)},
        out));
    drafter.close(*handle);
    EXPECT_EQ(out.size(), 1);
    return out.empty() ? std::vector<Token>{} : out[0].tokens;
  }

  std::string root_;
  std::string draft_path_;
  // The last target's package, which the draft imports constants from.
  ptn::ImportBase base_;
};

// A handle that observes a prompt, in context-only calls of at most the
// draft's 32 rows, holds back its last row: a proposal with no new context
// after it reads that row, and proposes what one request over the whole
// prompt does.
TEST_P(NativeDFlashDrafterTest, ProposesAfterAnObservedPromptWithNoNewContext) {
  auto target = make_target();
  auto drafter =
      ptn::NativeDFlashDrafter::create(target->engine_host(), config());
  EXPECT_TRUE(drafter->on_device());
  const std::vector<Token> tokens = prompt(40);
  spec::TapLease lease;
  const Token anchor = run_prompt(*target, tokens, lease);
  const std::vector<Token> want =
      fresh_proposals(*drafter, lease, tokens, anchor);
  ASSERT_EQ(want.size(), 15);

  const auto observed = drafter->open();
  ASSERT_TRUE(observed.has_value());
  const size_t calls = drafter->draft_calls();
  ASSERT_TRUE(drafter->observe({{*observed, 0, tokens, {lease.taps, 0, 40}}}));
  EXPECT_EQ(drafter->draft_calls() - calls, 2);
  EXPECT_EQ(drafter->pos(*observed), 40);
  std::vector<spec::Proposal> out;
  ASSERT_TRUE(drafter->propose({request(*observed, 40, {}, {}, anchor)}, out));
  expect_same_proposals(out.at(0).tokens, want);
  EXPECT_EQ(drafter->pos(*observed), 40);
}

// A clone at the observed end keeps the held row; a shorter clone, and the
// source rewound past its held row, read the rest from new context; each
// proposes as a fresh handle does. Clones count against the handles a
// drafter holds.
TEST_P(NativeDFlashDrafterTest, ClonesAndRewindsKeepTheObservedContext) {
  auto target = make_target();
  auto cfg = config();
  cfg.max_sessions = 3;
  auto drafter =
      ptn::NativeDFlashDrafter::create(target->engine_host(), std::move(cfg));
  const std::vector<Token> tokens = prompt(40);
  spec::TapLease lease;
  const Token anchor = run_prompt(*target, tokens, lease);
  const std::vector<Token> want =
      fresh_proposals(*drafter, lease, tokens, anchor);

  const auto source = drafter->open();
  ASSERT_TRUE(source.has_value());
  ASSERT_TRUE(drafter->observe({{*source, 0, tokens, {lease.taps, 0, 40}}}));
  const auto whole = drafter->clone(*source, 40);
  const auto half = drafter->clone(*source, 20);
  ASSERT_TRUE(whole.has_value());
  ASSERT_TRUE(half.has_value());
  EXPECT_EQ(drafter->pos(*whole), 40);
  EXPECT_EQ(drafter->pos(*half), 20);
  EXPECT_FALSE(drafter->open().has_value());
  ASSERT_TRUE(drafter->rewind(*source, 39));
  EXPECT_EQ(drafter->pos(*source), 39);
  EXPECT_FALSE(drafter->rewind(*source, 40));

  const std::vector<Token> rest(tokens.begin() + 20, tokens.end());
  std::vector<spec::Proposal> out;
  ASSERT_TRUE(drafter->propose(
      {request(*whole, 40, {}, {}, anchor),
       request(*half, 20, rest, {lease.taps, 20, 20}, anchor),
       request(*source, 39, {tokens.back()}, {lease.taps, 39, 1}, anchor)},
      out));
  for (const spec::Proposal& proposal : out) {
    expect_same_proposals(proposal.tokens, want);
  }
}

// A failed draft call resets the drafter: the epoch moves on, and every
// handle of the old one is refused, for drafting as for its position, rewinds
// and clones. New handles take ids never handed out and draft again.
TEST_P(NativeDFlashDrafterTest, AFailedDraftCallRefusesTheOldEpoch) {
  auto target = make_target();
  bool fail = false;
  auto cfg = config();
  cfg.before_draft_call_for_testing = [&fail] {
    if (fail) {
      throw std::runtime_error("injected draft failure");
    }
  };
  auto drafter =
      ptn::NativeDFlashDrafter::create(target->engine_host(), std::move(cfg));
  const std::vector<Token> tokens = prompt(12);
  spec::TapLease lease;
  const Token anchor = run_prompt(*target, tokens, lease);
  const std::vector<Token> want =
      fresh_proposals(*drafter, lease, tokens, anchor);

  const auto first = drafter->open();
  const auto second = drafter->open();
  ASSERT_TRUE(first.has_value() && second.has_value());
  EXPECT_EQ(first->epoch, 0);
  EXPECT_GT(second->id, first->id);
  fail = true;
  std::vector<spec::Proposal> out;
  EXPECT_FALSE(drafter->propose(
      {request(*first, 0, tokens, {lease.taps, 0, 12}, anchor)}, out));
  fail = false;
  EXPECT_EQ(drafter->epoch(), 1);
  for (const spec::DraftHandle old : {*first, *second}) {
    EXPECT_FALSE(drafter->pos(old).has_value());
    EXPECT_FALSE(drafter->rewind(old, 0));
    EXPECT_FALSE(drafter->clone(old, 0).has_value());
    EXPECT_FALSE(drafter->observe({{old, 0, tokens, {lease.taps, 0, 12}}}));
    drafter->close(old);
  }
  EXPECT_EQ(drafter->epoch(), 1);

  const auto fresh = drafter->open();
  ASSERT_TRUE(fresh.has_value());
  EXPECT_EQ(fresh->epoch, 1);
  EXPECT_GT(fresh->id, second->id);
  ASSERT_TRUE(drafter->propose(
      {request(*fresh, 0, tokens, {lease.taps, 0, 12}, anchor)}, out));
  EXPECT_EQ(out.at(0).tokens, want);
}

// Taps a target copies through host memory reach a drafter reading them
// there, which proposes what it does from the device.
TEST_P(NativeDFlashDrafterTest, ReadsTapsThroughHostMemory) {
  const std::vector<Token> tokens = prompt(40);
  std::vector<Token> want;
  {
    auto target = make_target();
    auto drafter =
        ptn::NativeDFlashDrafter::create(target->engine_host(), config());
    spec::TapLease lease;
    const Token anchor = run_prompt(*target, tokens, lease);
    want = fresh_proposals(*drafter, lease, tokens, anchor);
  }
  auto target = make_target(true);
  auto drafter =
      ptn::NativeDFlashDrafter::create(target->engine_host(), config(true));
  EXPECT_FALSE(drafter->on_device());
  spec::TapLease lease;
  const Token anchor = run_prompt(*target, tokens, lease);
  const auto observed = drafter->open();
  ASSERT_TRUE(drafter->observe({{*observed, 0, tokens, {lease.taps, 0, 40}}}));
  std::vector<spec::Proposal> out;
  ASSERT_TRUE(drafter->propose({request(*observed, 40, {}, {}, anchor)}, out));
  expect_same_proposals(out.at(0).tokens, want);
  // A device drafter refuses host taps.
  auto device =
      ptn::NativeDFlashDrafter::create(target->engine_host(), config());
  const auto handle = device->open();
  EXPECT_FALSE(device->observe({{*handle, 0, tokens, {lease.taps, 0, 40}}}));
}

// The draft runs under the execution policy it is given: on its CPU
// threads, and with F32 attention inputs only over an F32 cache on the CPU.
TEST_P(NativeDFlashDrafterTest, TheDraftRunsUnderItsExecutionPolicy) {
  auto target = make_target();
  auto cfg = config();
  cfg.execution_policy.cpu_threads = 3;
  const auto threads = [](const ptn::NativeDFlashDrafter& drafter) {
    return dynamic_cast<const ptn::GgmlEngineContext&>(
               drafter.draft().context())
        .cpu_threads();
  };
  EXPECT_EQ(
      threads(*ptn::NativeDFlashDrafter::create(target->engine_host(), cfg)),
      3);
  EXPECT_EQ(
      threads(
          *ptn::NativeDFlashDrafter::create(target->engine_host(), config())),
      0);
  cfg.execution_policy.f32_attention_kv_for_testing = true;
  cfg.half = true;
  try {
    ptn::NativeDFlashDrafter::create(target->engine_host(), cfg);
    ADD_FAILURE() << "F32 attention inputs ran over an F16 draft cache";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("F32 attention inputs require CPU and an off-graph FP32"),
        std::string::npos)
        << error.what();
  }
  cfg.half = false;
  if (on_gpu()) {
    EXPECT_THROW(
        ptn::NativeDFlashDrafter::create(target->engine_host(), cfg),
        std::runtime_error);
  } else {
    EXPECT_NE(
        ptn::NativeDFlashDrafter::create(target->engine_host(), cfg), nullptr);
  }
}

// A rows buffer the engine fails to allocate fails the drafter, which does
// not take it for an engine without rows buffers and read host rows the
// target does not lease.
TEST_P(NativeDFlashDrafterTest, AFailedRowsBufferFailsTheDrafter) {
  auto target = make_target();
  FlakyRowsHost host(target->engine_host());
  host.fail_rows_buffers = true;
  EXPECT_THROW(
      ptn::NativeDFlashDrafter::create(host, config()), std::runtime_error);
  EXPECT_FALSE(
      ptn::NativeDFlashDrafter::create(host, config(true))->on_device());
}

// A clone whose held row fails to copy is closed again, so it holds no
// handle.
TEST_P(NativeDFlashDrafterTest, AFailedHeldRowCopyClosesTheClone) {
  auto target = make_target();
  FlakyRowsHost host(target->engine_host());
  auto cfg = config();
  cfg.max_sessions = 2;
  auto drafter = ptn::NativeDFlashDrafter::create(host, std::move(cfg));
  ASSERT_TRUE(drafter->on_device());
  const std::vector<Token> tokens = prompt(12);
  spec::TapLease lease;
  run_prompt(*target, tokens, lease);
  const auto source = drafter->open();
  ASSERT_TRUE(source.has_value());
  ASSERT_TRUE(drafter->observe({{*source, 0, tokens, {lease.taps, 0, 12}}}));
  host.fail_copies = true;
  EXPECT_THROW(drafter->clone(*source, 12), std::runtime_error);
  host.fail_copies = false;
  EXPECT_TRUE(drafter->open().has_value());
}

// A handle that fails to be recorded gives back its slot and its draft
// sequence: with one session, the next open succeeds without a reset.
TEST_P(NativeDFlashDrafterTest, AFailedOpenLeaksNoSlotOrSequence) {
  auto target = make_target();
  int failures = 1;
  auto cfg = config();
  cfg.max_sessions = 1;
  cfg.before_publish_for_testing = [&failures] {
    if (failures > 0) {
      --failures;
      throw std::runtime_error("injected publish failure");
    }
  };
  auto drafter =
      ptn::NativeDFlashDrafter::create(target->engine_host(), std::move(cfg));
  EXPECT_FALSE(drafter->open().has_value());
  EXPECT_EQ(drafter->epoch(), 0);
  const auto opened = drafter->open();
  ASSERT_TRUE(opened.has_value());
  const std::vector<Token> tokens = prompt(12);
  spec::TapLease lease;
  run_prompt(*target, tokens, lease);
  EXPECT_TRUE(drafter->observe({{*opened, 0, tokens, {lease.taps, 0, 12}}}));
  EXPECT_EQ(drafter->pos(*opened), 12);
}

// A draft takes calls of at most the owners draft_forward was compiled for,
// however many sequences its cache holds.
TEST_P(NativeDFlashDrafterTest, DraftsOnlyTheOwnersOfItsGraph) {
  auto target = make_target();
  auto draft = ptn::DFlashDraft::load(
      target->engine_host(),
      draft_path_,
      ptn::kGgmlCacheBackendId,
      1024,
      false,
      base_);
  ASSERT_EQ(draft->max_owners(), 4);
  ASSERT_GT(draft->max_seqs(), 4);
  std::vector<ptn::DFlashDraft::Owner> owners;
  for (int i = 0; i < 5; ++i) {
    owners.push_back({.seq = draft->seq_new(), .context_count = 1});
  }
  EXPECT_FALSE(draft->can_draft(owners, 1));
  owners.pop_back();
  EXPECT_TRUE(draft->can_draft(owners, 1));
}

// A block whose cells would overflow is refused when the drafter is created.
TEST_P(NativeDFlashDrafterTest, RefusesABlockPastItsLimit) {
  auto target = make_target();
  auto cfg = config();
  cfg.draft_path = root_ + "/" + GetParam() + "_huge_block.ptn";
  try {
    ptn::NativeDFlashDrafter::create(target->engine_host(), cfg);
    ADD_FAILURE() << "a block of INT64_MAX rows was accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what()).find("dflash.block_size"), std::string::npos)
        << error.what();
  }
}

INSTANTIATE_TEST_SUITE_P(
    Drafts,
    NativeDFlashDrafterTest,
    ::testing::Values("draft", "draft2"));

} // namespace
// cppcheck-suppress-end syntaxError

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
