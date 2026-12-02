/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <cuda_runtime.h>
#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
#include <executorch/examples/models/muse-glimmer/runtime/cuda_dflash_executor.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/llm/batching/prefix_cache.h>
#include <executorch/extension/llm/batching/runner.h>
#include <executorch/extension/llm/runner/model_metadata.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <utility>

namespace llm = executorch::extension::llm;
namespace b = llm::batching;
namespace cb = executorch::backends::cuda::batching;
namespace c = llm::cache;
namespace rt = executorch::runtime;
namespace aten = executorch::aten;
using DFlash = llm::MuseGlimmerCudaDFlashExecutor;
using Tokens = std::vector<b::Token>;
using executorch::extension::Module;
using executorch::extension::TensorPtr;

namespace executorch::extension::llm {
// Tiny artifacts cannot pass Muse's special-token vocabulary check. Keep the
// production factory unchanged and construct only the validated tiny geometry.
struct CudaDFlashTestPeer {
  static std::unique_ptr<DFlash> create(
      std::unique_ptr<Module> module,
      int proposals,
      bool draft_graphs,
      int max_sessions = 4,
      std::optional<std::chrono::milliseconds> column_compaction_delay =
          std::chrono::milliseconds{0},
      int max_session_tokens = 96) {
    // Capture the static drafts in CUDA graphs, as the production create does.
    cb::CudaExecutorOptions options;
    for (int n = 1; draft_graphs && n <= cuda_dflash_detail::kOwnerLimit; ++n) {
      options.additional_cuda_graph_methods.push_back(
          cuda_dflash_detail::kStaticForwardPrefix + std::to_string(n));
    }
    auto target = cb::CudaExecutor::create(
        std::move(module),
        max_sessions,
        max_session_tokens,
        static_cast<int>(aten::ScalarType::BFloat16),
        /*initial_capacity=*/512,
        std::move(options),
        column_compaction_delay);
    EXPECT_EQ(target.error(), rt::Error::Ok);
    if (!target.ok()) {
      return nullptr;
    }
    return assemble(
        std::move(target.get()), proposals, max_sessions, max_session_tokens);
  }
  // The same over the fixture's files, with a chosen rollback margin for a
  // paged target and draft (nullopt for other layouts).
  static std::unique_ptr<DFlash> create_from_files(
      const std::string& dir,
      int proposals,
      int max_sessions,
      int max_session_tokens,
      std::optional<int> rollback_margin) {
    cb::CudaExecutorConfig config;
    config.model_path = dir + "/model.pte";
    config.data_files = {dir + "/aoti_cuda_blob.ptd"};
    config.max_sessions = max_sessions;
    config.max_session_tokens = max_session_tokens;
    config.initial_capacity = 512;
    config.kv_column_compaction_delay = std::nullopt;
    config.kv_rollback_margin = rollback_margin;
    for (int n = 1; n <= cuda_dflash_detail::kOwnerLimit; ++n) {
      config.options.additional_cuda_graph_methods.push_back(
          cuda_dflash_detail::kStaticForwardPrefix + std::to_string(n));
    }
    auto target = cb::CudaExecutor::create(config);
    EXPECT_EQ(target.error(), rt::Error::Ok);
    if (!target.ok()) {
      return nullptr;
    }
    return assemble(
        std::move(target.get()),
        proposals,
        max_sessions,
        max_session_tokens,
        rollback_margin);
  }
  static std::unique_ptr<DFlash> assemble(
      std::unique_ptr<cb::CudaExecutor> target,
      int proposals,
      int max_sessions,
      int max_session_tokens,
      std::optional<int> rollback_margin = std::nullopt) {
    EXPECT_EQ(target->vocab_size(), 256);
    EXPECT_EQ(target->preferred_batch_tokens(), 32);
    auto& program = target->module();
    auto mask = detail::read_int_method(program, "get_mask_token_id");
    auto layers = detail::read_int_method(program, "get_draft_n_caches");
    auto heads = detail::read_int_tensor_method(program, "get_draft_kv_heads");
    auto dims = detail::read_int_tensor_method(program, "get_draft_head_dims");
    auto windows = detail::read_int_tensor_method(program, "get_draft_windows");
    if (!mask.ok() || !*mask || !layers.ok() || !*layers || !heads.ok() ||
        !dims.ok() || !windows.ok()) {
      return nullptr;
    }
    EXPECT_EQ(**layers, heads->size());
    c::CacheGeometry geometry;
    geometry.dflash_block_size = 16;
    for (std::size_t i = 0; i < heads->size(); ++i) {
      geometry.layers.push_back(
          {{(*windows)[i] ? c::LayerPolicy::Kind::Ring
                          : c::LayerPolicy::Kind::Flat,
            (*windows)[i]},
           (*heads)[i],
           (*dims)[i]});
    }
    c::CacheConfig config{};
    config.capacity = 512;
    config.max_write = 96;
    config.kv_dtype = static_cast<int>(aten::ScalarType::BFloat16);
    auto sequence_count =
        detail::read_int_method(program, cuda_dflash_detail::kMaxSeqs);
    if (!sequence_count.ok()) {
      return nullptr;
    }
    if (*sequence_count) {
      auto capacity =
          detail::read_int_method(program, cuda_dflash_detail::kSeqCapacity);
      if (!capacity.ok() || !*capacity) {
        return nullptr;
      }
      config.capacity = static_cast<int>(**capacity);
      config.max_seqs = static_cast<int>(**sequence_count);
      config.initial_capacity =
          std::min(config.initial_capacity, config.capacity);
    }
    // A paged draft takes its paged geometry from the program, as the
    // production create does.
    auto page_size =
        detail::read_int_method(program, cuda_dflash_detail::kPageSize);
    if (!page_size.ok()) {
      return nullptr;
    }
    if (*page_size) {
      const auto configured = b::configure_paged_cache(
          [&program](const char* name) {
            const std::string draft = std::string("get_draft_") + (name + 4);
            return detail::read_int_method(program, draft.c_str());
          },
          "test draft",
          geometry,
          rollback_margin,
          4,
          0,
          config);
      EXPECT_EQ(configured, rt::Error::Ok);
      if (configured != rt::Error::Ok) {
        return nullptr;
      }
    }
    auto draft = c::CacheFactory::global().build(
        executorch::backends::cuda::kCudaBackendId,
        *page_size            ? c::kind::kBatchedPaged
            : *sequence_count ? c::kind::kBatchedSequence
                              : c::kind::kBatchedCell,
        geometry,
        config);
    EXPECT_EQ(draft.error(), rt::Error::Ok);
    if (!draft.ok()) {
      return nullptr;
    }
    return std::unique_ptr<DFlash>(new DFlash(
        std::move(target),
        std::move(draft.get()),
        16,
        proposals,
        static_cast<b::Token>(**mask),
        4,
        32,
        max_sessions,
        max_session_tokens,
        128,
        0));
  }
  static int frontier(DFlash& executor, b::SessionId sid) {
    return executor.sessions_.at(sid).frontier;
  }
  static int draft_position(DFlash& executor, b::SessionId sid) {
    return executor.draft_ctl_->pos(executor.sessions_.at(sid).draft_id);
  }
  static const std::vector<std::uint8_t>& hidden(
      DFlash& executor,
      b::SessionId sid) {
    return executor.sessions_.at(sid).hidden;
  }
  static std::optional<b::Token> pending(DFlash& executor, b::SessionId sid) {
    return executor.sessions_.at(sid).pending;
  }
  static void check(DFlash& executor, b::SessionId sid, int expected) {
    const auto& state = executor.sessions_.at(sid);
    EXPECT_FALSE(state.poisoned);
    EXPECT_EQ(state.frontier, expected);
    EXPECT_EQ(executor.target_->cache_control().pos(state.target_id), expected);
    const int draft = executor.draft_ctl_->pos(state.draft_id);
    ASSERT_GE(draft, 0);
    ASSERT_LE(draft, expected);
    EXPECT_EQ(state.hidden.size(), (expected - draft) * executor.row_bytes_);
  }
  static bool rewind(DFlash& executor, b::SessionId sid, int position) {
    return executor.rewind(executor.sessions_.at(sid), position);
  }
  static auto target_metrics(DFlash& executor) {
    return executor.target_->kv_metrics();
  }
  static auto draft_metrics(DFlash& executor) {
    return executor.draft_cache_
        ->as<::executorch::backends::cuda::CudaKVCache>()
        ->metrics();
  }
  // Graph counters of the single-owner static draft, which the survivor runs
  // alone after compaction.
  static auto draft_graph_metrics(DFlash& executor) {
    return executor.draft_cache_
        ->as<::executorch::backends::cuda::CudaKVCache>()
        ->graph_metrics(
            std::string(cuda_dflash_detail::kStaticForwardPrefix) + "1");
  }
  static bool draft_is_paged(DFlash& executor) {
    return executor.draft_cache_->as<c::PagedStepper>() != nullptr;
  }
  // The draft cache's control verbs, which a test may wrap.
  static c::BatchControl* draft_control(DFlash& executor) {
    return executor.draft_ctl_;
  }
  static void set_draft_control(DFlash& executor, c::BatchControl* control) {
    executor.draft_ctl_ = control;
  }
  static rt::Error compact_target(DFlash& executor) {
    return executor.target_->compact_kv_columns(0);
  }
  static bool poisoned(DFlash& executor, b::SessionId sid) {
    return executor.sessions_.at(sid).poisoned;
  }
  static std::optional<std::uint64_t> sampling_seed(
      DFlash& executor,
      b::SessionId sid) {
    return executor.sessions_.at(sid).seed;
  }
  static std::vector<float>
  verify_params(DFlash& executor, b::SessionId sid, b::Position first) {
    return executor.verify_params(executor.sessions_.at(sid), first);
  }
};
} // namespace executorch::extension::llm
using Peer = llm::CudaDFlashTestPeer;

namespace {
// Independent greedy fixture: prediction at absolute position p is 20+p.
// Hidden row p has finite BF16 values with bits 0x3f00 + 8*(p%16) + column%8.
// Real tiny CUDA target/draft methods still run and commit their actual caches;
// deterministic replacement outputs isolate adapter acceptance/lifetime logic
// from the tiny model's known numerical parity caveat.
b::Token prediction(int position) {
  return 20 + position;
}
std::vector<std::uint8_t> hidden_rows(int start, int rows) {
  std::vector<std::uint8_t> bytes(rows * 256);
  for (int row = 0; row < rows; ++row) {
    for (int column = 0; column < 128; ++column) {
      const std::uint16_t bits = 0x3f00 + 8 * ((start + row) % 16) + column % 8;
      std::memcpy(bytes.data() + row * 256 + column * 2, &bits, 2);
    }
  }
  return bytes;
}
b::Input
input(b::SessionId sid, int position, Tokens tokens, bool output = true) {
  const auto size = tokens.size();
  return {
      sid,
      output,
      0,
      size,
      std::make_shared<const Tokens>(std::move(tokens)),
      position};
}
Tokens predictions(int start, int count) {
  Tokens result(count);
  std::iota(result.begin(), result.end(), prediction(start));
  return result;
}

class FixtureModule final : public Module {
 public:
  FixtureModule(const std::string& dir, bool deterministic)
      : Module(
            dir + "/model.pte",
            std::vector<std::string>{dir + "/aoti_cuda_blob.ptd"}),
        deterministic_(deterministic) {}
  ~FixtureModule() override {
    if (taps_) {
      cudaFree(taps_);
    }
  }
  std::array<int, 4> rejected{15, 15, 15, 15};
  bool fail_target_sampler = false;
  bool require_finite_logits = false;
  std::vector<std::vector<float>> observed_logits;
  rt::Result<std::vector<rt::EValue>> execute(
      const std::string& name,
      const std::vector<rt::EValue>& inputs) override {
    auto actual = Module::execute(name, inputs);
    if (!actual.ok()) {
      return actual.error();
    }
    const auto stream = executorch::extension::cuda::getCallerStream().value_or(
        cudaStreamPerThread);
    // Verification samples through the device verifier, preambles through
    // sample_argmax; either is the target sampler.
    if (name == "sample_argmax" || name == "dflash_verify_argmax") {
      if (taps_ && cudaMemsetAsync(taps_, 0, 32 * 256, stream) != cudaSuccess) {
        return rt::Error::Internal;
      }
      if (target_output_ && fail_target_sampler) {
        fail_target_sampler = false;
        return rt::Error::Internal;
      }
      return actual;
    }
    const bool draft = name.rfind("draft_forward", 0) == 0;
    if (!draft && name.rfind("forward_", 0) != 0) {
      return actual;
    }
    target_output_ = !draft;
    if (require_finite_logits) {
      const auto& logits = actual.get()[0].toTensor();
      if (logits.scalar_type() != aten::ScalarType::Float) {
        ADD_FAILURE() << "This tiny fixture requires Float logits";
        return rt::Error::Internal;
      }
      std::vector<float> values(logits.numel());
      if (cudaMemcpyAsync(
              values.data(),
              logits.const_data_ptr<float>(),
              values.size() * sizeof(float),
              cudaMemcpyDeviceToHost,
              stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess ||
          !std::all_of(values.begin(), values.end(), [](float value) {
            return std::isfinite(value);
          })) {
        ADD_FAILURE() << "Nonfinite or unreadable native DFlash logits";
        return rt::Error::Internal;
      }
      observed_logits.push_back(std::move(values));
    }
    if (!deterministic_) {
      return actual;
    }
    const auto& positions = inputs[target_output_ ? 1 : 2].toTensor();
    const auto* p = positions.const_data_ptr<std::int64_t>();
    const auto& tokens = inputs[0].toTensor();
    const int width = tokens.size(1);
    const auto& selector = inputs[target_output_ ? 2 : 0].toTensor();
    // Draft tokens are [owners, block]; every draft query row returns logits.
    const int rows = target_output_ ? selector.numel() : tokens.numel();
    std::vector<float> logits(rows * 256, -100.0f);
    const int context = target_output_ ? 0 : inputs[1].toTensor().size(1);
    for (int row = 0; row < rows; ++row) {
      const int position = target_output_
          ? p[selector.const_data_ptr<std::int64_t>()[row]]
          : p[context + row] - 1;
      int token = static_cast<int>(prediction(position));
      if (!target_output_ && row % 16 == rejected[row / 16] + 1) {
        token += 100;
      }
      logits[row * 256 + token] = 100.0f;
    }
    logits_ = device_tensor(
        logits.data(),
        logits.size() * sizeof(float),
        {1, rows, 256},
        aten::ScalarType::Float);
    if (!logits_) {
      return rt::Error::Internal;
    }
    if (!target_output_) {
      return std::vector<rt::EValue>{logits_};
    }
    if (!taps_ && cudaMalloc(&taps_, 32 * 256) != cudaSuccess) {
      return rt::Error::MemoryAllocationFailed;
    }
    std::vector<std::uint8_t> bytes(width * 256, 255);
    for (int row = 0; row < width; ++row) {
      auto value = hidden_rows(p[row], 1);
      std::copy(value.begin(), value.end(), bytes.begin() + row * 256);
    }
    if (cudaMemcpyAsync(
            taps_,
            bytes.data(),
            bytes.size(),
            cudaMemcpyHostToDevice,
            stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      return rt::Error::Internal;
    }
    tap_view_ = executorch::extension::from_blob(
        taps_,
        {1, width, 128},
        aten::ScalarType::BFloat16,
        aten::Device(aten::DeviceType::CUDA, 0));
    return std::vector<rt::EValue>{logits_, tap_view_};
  }

 private:
  static TensorPtr device_tensor(
      const void* data,
      std::size_t bytes,
      std::vector<aten::SizesType> sizes,
      aten::ScalarType type) {
    void* device = nullptr;
    if (cudaMalloc(&device, bytes) != cudaSuccess) {
      return nullptr;
    }
    const auto stream = executorch::extension::cuda::getCallerStream().value_or(
        cudaStreamPerThread);
    if (cudaMemcpyAsync(device, data, bytes, cudaMemcpyHostToDevice, stream) !=
            cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      cudaFree(device);
      return nullptr;
    }
    return executorch::extension::from_blob(
        device,
        std::move(sizes),
        type,
        aten::Device(aten::DeviceType::CUDA, 0),
        [](void* pointer) { cudaFree(pointer); });
  }
  bool deterministic_, target_output_ = false;
  void* taps_ = nullptr;
  TensorPtr logits_, tap_view_;
};

class CudaDFlashNative : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* dir = std::getenv("ET_MUSE_DFLASH_TINY_DIR");
    if (!dir || !*dir) {
      GTEST_SKIP() << "Set ET_MUSE_DFLASH_TINY_DIR to the output of "
                      "tests/export_cuda_dflash_tiny.py";
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      GTEST_SKIP() << "CUDA device required";
    }
    rt::runtime_init();
    dir_ = dir;
  }
  void create(
      bool deterministic = true,
      int proposals = 15,
      bool draft_graphs = true) {
    auto module = std::make_unique<FixtureModule>(dir_, deterministic);
    fixture_ = module.get();
    executor_ = Peer::create(std::move(module), proposals, draft_graphs);
    ASSERT_TRUE(executor_);
    ASSERT_TRUE(executor_->initialize());
  }
  b::SessionId open() {
    auto sid = executor_->open_session();
    EXPECT_TRUE(sid);
    if (!sid) {
      return -1;
    }
    executor_->set_sampling(*sid, {}, 0);
    return *sid;
  }
  void seed(b::SessionId sid, int rows) {
    b::BatchOutput out;
    ASSERT_TRUE(
        executor_->execute({{input(sid, 0, Tokens(rows, 1), false)}}, out));
    Peer::check(*executor_, sid, rows);
    EXPECT_FALSE(Peer::pending(*executor_, sid));
    EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(0, rows));
  }
  std::string dir_;
  FixtureModule* fixture_ = nullptr;
  std::unique_ptr<DFlash> executor_;
};

rt::Result<llm::MuseGlimmerBackend> create_dflash2_fixture(
    const std::string& dir,
    std::optional<int> n_draft,
    int max_sessions = 2,
    std::optional<std::chrono::milliseconds> kv_column_compaction_delay =
        llm::MuseGlimmerBackendConfig{}.kv_column_compaction_delay) {
  llm::MuseGlimmerBackendConfig config;
  config.backend = "cuda";
  config.kv_column_compaction_delay = kv_column_compaction_delay;
  config.model_path = dir + "/model.pte";
  config.data_path = dir + "/aoti_cuda_blob.ptd";
  config.use_dflash = n_draft.has_value();
  config.dflash_n_draft = n_draft.value_or(0);
  config.max_sessions = max_sessions;
  config.max_session_tokens = 48;
  return llm::create_muse_glimmer_backend(config);
}

// The --dflash2 fixtures in the default cell layout, and exported with
// --kv-layout sequence, whose target KV columns grow and compact at runtime.
constexpr char kDFlash2Fixture[] = "ET_MUSE_DFLASH2_TINY_DIR";
constexpr char kDFlash2SequenceFixture[] = "ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR";
// Exported with --kv-layout paged: the target and the draft both keep their
// histories in pages.
constexpr char kDFlash2PagedFixture[] = "ET_MUSE_DFLASH2_PAGED_TINY_DIR";

const char* fixture_dir(const char* variable) {
  const char* dir = std::getenv(variable);
  return dir && *dir ? dir : nullptr;
}

#define SKIP_WITHOUT_DFLASH2_FIXTURE(dir, variable)                    \
  const char* dir = fixture_dir(variable);                             \
  if (!dir) {                                                          \
    GTEST_SKIP() << "Set " << variable << " to the --dflash2 fixture " \
                 << "export_cuda_dflash_tiny.py writes";               \
  }

// Exercise the production factory (including metadata validation) and the real
// quantized candidate selector. Compare two packed owners with target-only
// greedy decoding across repeated rounds and a sliding-window boundary.
void check_packed_greedy_matches_target_only(const std::string& dir) {
  rt::runtime_init();
  constexpr int kMaxProposals = 16 - 1; // Exclude the anchor.
  auto generate = [&](std::optional<int> n_draft,
                      std::vector<Tokens>& generated) {
    auto backend = create_dflash2_fixture(dir, n_draft);
    ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
    auto& executor = *backend.get().executor;
    ASSERT_TRUE(executor.initialize());
    std::vector<b::SessionId> owners;
    const std::vector<Tokens> prompts{{1, 7, 2}, {5, 2, 9, 11, 6, 4}};
    b::BatchInput batch;
    for (const auto& prompt : prompts) {
      auto owner = executor.open_session();
      ASSERT_TRUE(owner);
      owners.push_back(*owner);
      executor.set_sampling(*owner, {}, 0);
      batch.inputs.push_back(input(*owner, 0, prompt));
    }
    generated.resize(owners.size());
    while (!batch.inputs.empty()) {
      b::BatchOutput out;
      ASSERT_TRUE(executor.execute(batch, out));
      ASSERT_EQ(out.outputs.size(), batch.inputs.size());
      b::BatchInput next;
      for (std::size_t i = 0; i < out.outputs.size(); ++i) {
        const auto owner = batch.inputs[i].sid;
        const auto idx = owner == owners[0] ? 0 : 1;
        ASSERT_TRUE(out.outputs[i]);
        const auto& tokens = out.outputs[i]->tokens;
        ASSERT_FALSE(tokens.empty());
        auto& seq = generated[idx];
        seq.insert(seq.end(), tokens.begin(), tokens.end());
        if (seq.size() < 18) {
          next.inputs.push_back(
              input(owner, prompts[idx].size() + seq.size() - 1, {seq.back()}));
        } else {
          seq.resize(18);
        }
      }
      batch = std::move(next);
    }
    if (n_draft.has_value()) {
      const auto& stats = static_cast<DFlash&>(executor).stats();
      const int effective_proposals = *n_draft == 0 ? kMaxProposals : *n_draft;
      EXPECT_GT(stats.cycles, 0u);
      EXPECT_EQ(stats.proposed, stats.cycles * effective_proposals);
      EXPECT_GT(stats.draft_forwards, 0u);
    }
  };
  std::vector<Tokens> expected;
  ASSERT_NO_FATAL_FAILURE(generate(std::nullopt, expected));
  for (const int proposals : {3, 7, kMaxProposals, 0}) {
    SCOPED_TRACE(::testing::Message() << "dflash_n_draft=" << proposals);
    std::vector<Tokens> actual;
    ASSERT_NO_FATAL_FAILURE(generate(proposals, actual));
    EXPECT_EQ(actual, expected);
  }
}

// A program without a draft (here the CUDA batching toy decoder exported with
// --layout paged) is refused under --dflash with InvalidProgram, and the
// startup error says which programs --dflash serves without the executor log.
TEST(CudaDFlashPagedProgram, DFlashRefusesAProgramWithoutADraft) {
  const char* dir = std::getenv("ET_MUSE_PAGED_TOY_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_PAGED_TOY_DIR to the output of "
                    "export_toy_decoder.py --layout paged";
  }
  rt::runtime_init();
  llm::MuseGlimmerBackendConfig config;
  config.backend = "cuda";
  config.use_dflash = true;
  config.model_path = std::string(dir) + "/dense/model.pte";
  config.data_path = std::string(dir) + "/dense/aoti_cuda_blob.ptd";
  config.max_sessions = 2;
  auto backend = llm::create_muse_glimmer_backend(config);
  ASSERT_FALSE(backend.ok());
  EXPECT_EQ(backend.error(), rt::Error::InvalidProgram);
  const std::string text = llm::backend_creation_error(config, backend.error());
  EXPECT_NE(
      text.find("--dflash needs a program exported by export_dflash.py"),
      std::string::npos)
      << text;
}

TEST(CudaDFlash2Native, PackedGreedyMatchesTargetOnly) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2Fixture);
  check_packed_greedy_matches_target_only(dir);
}

TEST(CudaDFlash2Native, SequencePackedGreedyMatchesTargetOnly) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  check_packed_greedy_matches_target_only(dir);
}

TEST(CudaDFlash2Native, PagedPackedGreedyMatchesTargetOnly) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2PagedFixture);
  check_packed_greedy_matches_target_only(dir);
}

void check_owners_commit_different_accepted_prefixes(const std::string& dir) {
  rt::runtime_init();
  auto backend = create_dflash2_fixture(dir + "/controlled", 3);
  ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
  auto& executor = static_cast<DFlash&>(*backend.get().executor);
  ASSERT_TRUE(executor.initialize());
  const auto partial = executor.open_session();
  const auto full = executor.open_session();
  ASSERT_TRUE(partial && full);
  executor.set_sampling(*partial, {}, 0);
  executor.set_sampling(*full, {}, 0);

  // Anchor 7 drafts [7, 8, 8] and anchor 8 drafts [8, 8, 8].
  // Prefill emits the anchor, then the accepted prefix and correction or bonus.
  b::BatchOutput out;
  ASSERT_TRUE(executor.execute(
      {{input(*partial, 0, {1, 7}), input(*full, 0, {2, 3, 8})}}, out));
  ASSERT_EQ(out.outputs.size(), 2u);
  ASSERT_TRUE(out.outputs[0] && out.outputs[1]);
  EXPECT_EQ(out.outputs[0]->tokens, (Tokens{7, 7, 7}));
  EXPECT_EQ(out.outputs[1]->tokens, (Tokens{8, 8, 8, 8, 8}));
  Peer::check(executor, *partial, 4);
  Peer::check(executor, *full, 7);
  const auto first = executor.stats();
  EXPECT_EQ(first.proposed, 6u);
  EXPECT_EQ(first.accepted, 4u);
  EXPECT_EQ(first.bonuses, 1u);

  // Reverse the packed rows and refeed only the uncommitted correction/bonus.
  ASSERT_TRUE(
      executor.execute({{input(*full, 7, {8}), input(*partial, 4, {7})}}, out));
  ASSERT_EQ(out.outputs.size(), 2u);
  ASSERT_TRUE(out.outputs[0] && out.outputs[1]);
  EXPECT_EQ(out.outputs[0]->tokens, (Tokens{8, 8, 8, 8}));
  EXPECT_EQ(out.outputs[1]->tokens, (Tokens{7, 7}));
  Peer::check(executor, *full, 11);
  Peer::check(executor, *partial, 6);
  const auto second = executor.stats();
  EXPECT_EQ(second.proposed - first.proposed, 6u);
  EXPECT_EQ(second.accepted - first.accepted, 4u);
  EXPECT_EQ(second.bonuses - first.bonuses, 1u);
}

TEST(CudaDFlash2Native, PackedOwnersCommitDifferentAcceptedPrefixes) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2Fixture);
  check_owners_commit_different_accepted_prefixes(dir);
}

TEST(CudaDFlash2Native, SequencePackedOwnersCommitDifferentAcceptedPrefixes) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  check_owners_commit_different_accepted_prefixes(dir);
}

TEST(CudaDFlash2Native, PagedPackedOwnersCommitDifferentAcceptedPrefixes) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2PagedFixture);
  check_owners_commit_different_accepted_prefixes(dir);
}

void check_non_finite_score_fails_only_the_scheduled_batch(
    const std::string& dir) {
  rt::runtime_init();
  auto backend = create_dflash2_fixture(dir + "/controlled", 3, 4);
  ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
  auto& executor = static_cast<DFlash&>(*backend.get().executor);
  ASSERT_TRUE(executor.initialize());
  const auto idle = executor.open_session();
  const auto healthy = executor.open_session();
  const auto bad = executor.open_session();
  ASSERT_TRUE(idle && healthy && bad);
  for (auto session : {*idle, *healthy, *bad}) {
    executor.set_sampling(session, {}, 0);
  }
  b::BatchOutput out;
  ASSERT_TRUE(executor.execute({{input(*idle, 0, {1, 7})}}, out));
  ASSERT_TRUE(out.outputs.at(0));
  EXPECT_EQ(out.outputs[0]->tokens, (Tokens{7, 7, 7}));
  Peer::check(executor, *idle, 4);

  // Only anchor 9 has a NaN in its selected predecessor row.
  EXPECT_FALSE(executor.execute(
      {{input(*healthy, 0, {2, 8}), input(*bad, 0, {2, 9})}}, out));
  ASSERT_EQ(out.outputs.size(), 2u);
  EXPECT_FALSE(out.outputs[0]);
  EXPECT_FALSE(out.outputs[1]);
  EXPECT_TRUE(Peer::poisoned(executor, *bad));
  EXPECT_TRUE(Peer::poisoned(executor, *healthy));
  EXPECT_EQ(executor.stats().failed_batches, 1u);
  EXPECT_FALSE(executor.execute({{input(*healthy, 0, {2, 8})}}, out));

  Peer::check(executor, *idle, 4);
  ASSERT_TRUE(executor.execute({{input(*idle, 4, {7})}}, out));
  ASSERT_TRUE(out.outputs.at(0));
  EXPECT_EQ(out.outputs[0]->tokens, (Tokens{7, 7}));
  Peer::check(executor, *idle, 6);

  const auto fresh = executor.open_session();
  ASSERT_TRUE(fresh);
  executor.set_sampling(*fresh, {}, 0);
  executor.close_session(*healthy);
  executor.close_session(*bad);
  ASSERT_TRUE(executor.execute({{input(*fresh, 0, {1, 8})}}, out));
  ASSERT_TRUE(out.outputs.at(0));
  EXPECT_EQ(out.outputs[0]->tokens, (Tokens{8, 8, 8, 8, 8}));
  Peer::check(executor, *fresh, 6);
}

TEST(CudaDFlash2Native, NonFiniteScoreFailsOnlyTheScheduledBatch) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2Fixture);
  check_non_finite_score_fails_only_the_scheduled_batch(dir);
}

TEST(CudaDFlash2Native, SequenceNonFiniteScoreFailsOnlyTheScheduledBatch) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  check_non_finite_score_fails_only_the_scheduled_batch(dir);
}

TEST(CudaDFlash2Native, PagedNonFiniteScoreFailsOnlyTheScheduledBatch) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2PagedFixture);
  check_non_finite_score_fails_only_the_scheduled_batch(dir);
}

// Paged target and draft: sessions open while DFlash2 speculates (their
// pages map at admission), all but one close, and idle maintenance runs while
// the survivor is still decoding. Every session decodes exactly as
// target-only greedy decoding does, with exact target and draft positions, at
// 3, 7 and 15 proposals. This fixture's pools are held whole; the wide paged
// fixture checks that idle release unmaps pages
// (CudaDFlashPaged.IdleReleaseUnmapsBothCaches).
TEST(CudaDFlash2Native, PagedSessionsGrowCloseAndReleaseIdlePages) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2PagedFixture);
  rt::runtime_init();
  const std::vector<Tokens> prompts{
      {1, 7, 2}, {5, 2, 9, 11, 6, 4}, {3, 8}, {6, 6, 1, 4}, {2, 9, 5}};
  constexpr std::size_t kSurvivorTokens = 24, kShortTokens = 6;
  constexpr std::size_t kSurvivorPause = 12;
  struct Run {
    std::vector<Tokens> generated;
    std::int64_t target_live_before = 0, target_live_after = 0;
    std::int64_t draft_live_before = 0, draft_live_after = 0;
    std::int64_t target_mapped_after = 0, draft_mapped_after = 0;
    llm::CudaDFlashStats at_release, final_stats;
  };
  auto run = [&](std::optional<int> n_draft, Run& result) {
    const auto count = prompts.size();
    auto backend = create_dflash2_fixture(
        dir, n_draft, static_cast<int>(count), std::chrono::milliseconds{0});
    ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
    auto& executor = *backend.get().executor;
    ASSERT_TRUE(executor.initialize());
    auto* dflash = n_draft ? static_cast<DFlash*>(&executor) : nullptr;
    std::vector<std::optional<b::SessionId>> sids(count);
    std::vector<Tokens> emitted(count);
    std::vector<bool> done(count, false);
    result.generated.assign(count, {});
    auto limit = [&](std::size_t i) {
      return i == 0 ? kSurvivorTokens : kShortTokens;
    };
    auto frontier = [&](std::size_t i) {
      return static_cast<int>(prompts[i].size() + emitted[i].size()) - 1;
    };
    std::size_t admitted = 0;
    auto admit = [&]() {
      auto sid = executor.open_session();
      ASSERT_TRUE(sid);
      executor.set_sampling(*sid, {}, 0);
      sids[admitted++] = *sid;
    };
    ASSERT_NO_FATAL_FAILURE(admit());
    bool released = false;
    for (int step = 0; step < 64 && !done[0]; ++step) {
      if (admitted < count && !emitted[0].empty()) {
        ASSERT_NO_FATAL_FAILURE(admit());
      }
      b::BatchInput batch;
      for (std::size_t i = 0; i < admitted; ++i) {
        if (done[i] ||
            (i == 0 && !released && emitted[0].size() >= kSurvivorPause)) {
          continue;
        }
        batch.inputs.push_back(
            emitted[i].empty()
                ? input(*sids[i], 0, prompts[i])
                : input(*sids[i], frontier(i), {emitted[i].back()}));
      }
      ASSERT_FALSE(batch.inputs.empty());
      b::BatchOutput out;
      ASSERT_TRUE(executor.execute(batch, out));
      ASSERT_EQ(out.outputs.size(), batch.inputs.size());
      for (std::size_t j = 0; j < out.outputs.size(); ++j) {
        const auto i = static_cast<std::size_t>(
            std::find(sids.begin(), sids.end(), batch.inputs[j].sid) -
            sids.begin());
        ASSERT_LT(i, count);
        ASSERT_TRUE(out.outputs[j]);
        const auto& tokens = out.outputs[j]->tokens;
        ASSERT_FALSE(tokens.empty());
        emitted[i].insert(emitted[i].end(), tokens.begin(), tokens.end());
        if (dflash) {
          Peer::check(*dflash, *sids[i], frontier(i));
        }
        if (emitted[i].size() >= limit(i)) {
          done[i] = true;
          result.generated[i].assign(
              emitted[i].begin(), emitted[i].begin() + limit(i));
        }
      }
      if (released || admitted < count ||
          !std::all_of(
              done.begin() + 1, done.end(), [](bool d) { return d; })) {
        continue;
      }
      ASSERT_FALSE(done[0]) << "The survivor finished before the release";
      if (dflash) {
        result.target_live_before = Peer::target_metrics(*dflash).live_pages;
        result.draft_live_before = Peer::draft_metrics(*dflash).live_pages;
      }
      for (std::size_t i = 1; i < count; ++i) {
        executor.close_session(*sids[i]);
      }
      EXPECT_TRUE(executor.on_idle());
      released = true;
      if (dflash) {
        const auto target = Peer::target_metrics(*dflash);
        const auto draft = Peer::draft_metrics(*dflash);
        result.target_live_after = target.live_pages;
        result.draft_live_after = draft.live_pages;
        result.target_mapped_after = target.mapped_pages;
        result.draft_mapped_after = draft.mapped_pages;
        EXPECT_EQ(target.live_sequences, 1);
        Peer::check(*dflash, *sids[0], frontier(0));
        result.at_release = dflash->stats();
      }
    }
    ASSERT_TRUE(released);
    ASSERT_TRUE(done[0]);
    if (dflash) {
      result.final_stats = dflash->stats();
      EXPECT_EQ(result.final_stats.failed_batches, 0u);
    }
  };
  Run expected;
  ASSERT_NO_FATAL_FAILURE(run(std::nullopt, expected));
  for (const int proposals : {3, 7, 15}) {
    SCOPED_TRACE(::testing::Message() << "dflash_n_draft=" << proposals);
    Run actual;
    ASSERT_NO_FATAL_FAILURE(run(proposals, actual));
    EXPECT_EQ(actual.generated, expected.generated);
    // Closing four of five sessions gives back their pages in both caches.
    EXPECT_LT(actual.target_live_after, actual.target_live_before);
    EXPECT_LT(actual.draft_live_after, actual.draft_live_before);
    EXPECT_GT(actual.draft_live_after, 0);
    // The survivor kept speculating after the release.
    EXPECT_GT(actual.final_stats.cycles, actual.at_release.cycles);
  }
}

// One run of the grow-and-compact scenario: sessions are admitted one per step
// once the first is decoding, so the target's and the draft's physical KV
// columns grow while speculation runs (with DFlash). The last one admitted, in
// column 4 of both caches, survives. Once the four short sessions finish they
// close together, idle maintenance compacts both caches, moving the survivor
// to column 0, and it keeps decoding. With DFlash, target and draft positions
// are checked after every step.
struct GrowCompactRun {
  std::vector<Tokens> generated;
  // Tokens each step emitted per session: the draft's accepted prefixes.
  std::vector<std::vector<std::size_t>> chunks;
  // Physical columns after each admission and after compaction.
  std::vector<std::int64_t> target_columns, draft_columns;
  // Admissions that widened a cache while speculation was under way.
  int target_growth = 0, draft_growth = 0;
  llm::CudaDFlashStats at_compaction, final_stats;
  // Single-owner static draft graph counters at compaction and at the end.
  ::executorch::backends::cuda::CudaGraphMetrics draft_graph_at_compaction,
      draft_graph_final;
};

const std::vector<Tokens> kGrowCompactPrompts{
    {1, 7, 2},
    {5, 2, 9, 11, 6, 4},
    {3, 8},
    {6, 6, 1, 4},
    {2, 9, 5}};

// With `prewiden`, every session is admitted and closed before the first
// forward, so both caches start at full width and no admission resizes them.
void run_grow_and_compact(
    b::Executor& executor,
    DFlash* dflash,
    GrowCompactRun& result,
    bool prewiden = false) {
  using Metrics = executorch::backends::cuda::OffGraphKVMetrics;
  // The survivor pauses at kPause tokens until the short sessions close.
  constexpr std::size_t kSurvivorTokens = 24, kShortTokens = 6, kPause = 12;
  const auto& prompts = kGrowCompactPrompts;
  const auto count = prompts.size();
  const std::size_t survivor = count - 1;
  std::vector<std::optional<b::SessionId>> sids(count);
  std::vector<Tokens> emitted(count);
  std::vector<bool> done(count, false);
  result.generated.assign(count, {});
  result.chunks.assign(count, {});
  if (prewiden) {
    std::vector<b::SessionId> early;
    for (std::size_t i = 0; i < count; ++i) {
      auto sid = executor.open_session();
      ASSERT_TRUE(sid);
      early.push_back(*sid);
    }
    for (const auto sid : early) {
      executor.close_session(sid);
    }
  }
  auto limit = [&](std::size_t i) {
    return i == survivor ? kSurvivorTokens : kShortTokens;
  };
  auto frontier = [&](std::size_t i) {
    return static_cast<int>(prompts[i].size() + emitted[i].size()) - 1;
  };
  auto record = [&](const Metrics& before_target, const Metrics& before_draft) {
    const auto target = Peer::target_metrics(*dflash);
    const auto draft = Peer::draft_metrics(*dflash);
    result.target_columns.push_back(target.physical_columns);
    result.draft_columns.push_back(draft.physical_columns);
    const bool speculating = dflash->stats().cycles > 0;
    if (speculating &&
        target.physical_columns > before_target.physical_columns) {
      EXPECT_EQ(
          target.column_resize_count, before_target.column_resize_count + 1);
      ++result.target_growth;
    }
    if (speculating && draft.physical_columns > before_draft.physical_columns) {
      EXPECT_EQ(
          draft.column_resize_count, before_draft.column_resize_count + 1);
      ++result.draft_growth;
    }
  };
  std::size_t admitted = 0;
  auto admit = [&]() {
    const auto target = dflash ? Peer::target_metrics(*dflash) : Metrics{};
    const auto draft = dflash ? Peer::draft_metrics(*dflash) : Metrics{};
    auto sid = executor.open_session();
    ASSERT_TRUE(sid);
    executor.set_sampling(*sid, {}, 0);
    sids[admitted++] = *sid;
    if (dflash) {
      record(target, draft);
    }
  };
  ASSERT_NO_FATAL_FAILURE(admit());
  bool compacted = false;
  for (int step = 0; step < 64 && !done[survivor]; ++step) {
    // Admit one more session per step once the first is decoding.
    if (admitted < count && !emitted[0].empty()) {
      ASSERT_NO_FATAL_FAILURE(admit());
    }
    b::BatchInput batch;
    for (std::size_t i = 0; i < admitted; ++i) {
      if (done[i] ||
          (i == survivor && !compacted && emitted[i].size() >= kPause)) {
        continue;
      }
      batch.inputs.push_back(
          emitted[i].empty()
              ? input(*sids[i], 0, prompts[i])
              : input(*sids[i], frontier(i), {emitted[i].back()}));
    }
    ASSERT_FALSE(batch.inputs.empty());
    b::BatchOutput out;
    ASSERT_TRUE(executor.execute(batch, out));
    ASSERT_EQ(out.outputs.size(), batch.inputs.size());
    for (std::size_t j = 0; j < out.outputs.size(); ++j) {
      const auto i = static_cast<std::size_t>(
          std::find(sids.begin(), sids.end(), batch.inputs[j].sid) -
          sids.begin());
      ASSERT_LT(i, count);
      ASSERT_TRUE(out.outputs[j]);
      const auto& tokens = out.outputs[j]->tokens;
      ASSERT_FALSE(tokens.empty());
      emitted[i].insert(emitted[i].end(), tokens.begin(), tokens.end());
      if (!done[i]) {
        result.chunks[i].push_back(tokens.size());
      }
      if (dflash) {
        Peer::check(*dflash, *sids[i], frontier(i));
      }
      if (emitted[i].size() >= limit(i)) {
        done[i] = true;
        result.generated[i].assign(
            emitted[i].begin(), emitted[i].begin() + limit(i));
      }
    }
    // Short sessions stay open until all have finished, so the last
    // admission still finds every other session resident.
    if (compacted || admitted < count ||
        !std::all_of(
            done.begin(), done.begin() + survivor, [](bool d) { return d; })) {
      continue;
    }
    ASSERT_FALSE(done[survivor]) << "The survivor finished before compaction";
    for (std::size_t i = 0; i < survivor; ++i) {
      executor.close_session(*sids[i]);
    }
    const auto target = dflash ? Peer::target_metrics(*dflash) : Metrics{};
    const auto draft = dflash ? Peer::draft_metrics(*dflash) : Metrics{};
    EXPECT_TRUE(executor.on_idle());
    compacted = true;
    // A prewidened run never compacts.
    if (dflash && !prewiden) {
      for (const auto& [before, after] :
           {std::pair{target, Peer::target_metrics(*dflash)},
            std::pair{draft, Peer::draft_metrics(*dflash)}}) {
        EXPECT_LT(after.physical_columns, before.physical_columns);
        EXPECT_EQ(after.column_resize_count, before.column_resize_count + 1);
        EXPECT_EQ(after.live_sequences, 1);
      }
      result.target_columns.push_back(
          Peer::target_metrics(*dflash).physical_columns);
      result.draft_columns.push_back(
          Peer::draft_metrics(*dflash).physical_columns);
      Peer::check(*dflash, *sids[survivor], frontier(survivor));
      result.at_compaction = dflash->stats();
      result.draft_graph_at_compaction = Peer::draft_graph_metrics(*dflash);
    }
  }
  ASSERT_TRUE(compacted);
  ASSERT_TRUE(done[survivor]);
  if (dflash) {
    result.final_stats = dflash->stats();
    result.draft_graph_final = Peer::draft_graph_metrics(*dflash);
    EXPECT_EQ(result.final_stats.failed_batches, 0u);
  }
}

// What every speculative run of the scenario must show: the tokens of the
// target-only reference, which never compacts, and the proposal counts and
// accepted prefixes of a speculative run whose caches never resize. The tiny
// drafts rarely get a proposal accepted, so only the original DFlash test,
// which compares logits, detects corrupted draft KV. Both caches grow on the
// second, third and fifth admissions (to 3, 5 and 9 columns with eight
// sequences declared) and compact the survivor to itself, one spare and the
// scratch column while it keeps speculating.
void expect_grow_and_compact(
    const GrowCompactRun& actual,
    const GrowCompactRun& expected,
    const GrowCompactRun& unmoved) {
  EXPECT_EQ(actual.generated, expected.generated);
  EXPECT_EQ(unmoved.generated, expected.generated);
  EXPECT_EQ(actual.chunks, unmoved.chunks);
  EXPECT_EQ(actual.final_stats.proposed, unmoved.final_stats.proposed);
  EXPECT_EQ(actual.final_stats.accepted, unmoved.final_stats.accepted);
  EXPECT_EQ(unmoved.target_columns, std::vector<std::int64_t>(5, 9));
  EXPECT_EQ(unmoved.draft_columns, std::vector<std::int64_t>(5, 9));
  const std::vector<std::int64_t> columns{2, 3, 5, 5, 9, 3};
  EXPECT_EQ(actual.target_columns, columns);
  EXPECT_EQ(actual.draft_columns, columns);
  EXPECT_EQ(actual.target_growth, 3);
  EXPECT_EQ(actual.draft_growth, 3);
  EXPECT_GT(actual.final_stats.cycles, actual.at_compaction.cycles);
  EXPECT_GT(actual.final_stats.proposed, actual.at_compaction.proposed);
}

TEST(CudaDFlash2Native, SequenceColumnsGrowAndCompactDuringSpeculation) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  rt::runtime_init();
  const int sessions = static_cast<int>(kGrowCompactPrompts.size());
  GrowCompactRun expected;
  {
    auto backend =
        create_dflash2_fixture(dir, std::nullopt, sessions, std::nullopt);
    ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
    ASSERT_TRUE(backend.get().executor->initialize());
    ASSERT_NO_FATAL_FAILURE(
        run_grow_and_compact(*backend.get().executor, nullptr, expected));
  }
  for (const int proposals : {3, 7, 15}) {
    SCOPED_TRACE(::testing::Message() << "dflash_n_draft=" << proposals);
    GrowCompactRun runs[2];
    for (const bool moves : {false, true}) {
      auto backend = create_dflash2_fixture(
          dir,
          proposals,
          sessions,
          moves ? std::optional{std::chrono::milliseconds{0}} : std::nullopt);
      ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
      auto& executor = static_cast<DFlash&>(*backend.get().executor);
      ASSERT_TRUE(executor.initialize());
      ASSERT_NO_FATAL_FAILURE(
          run_grow_and_compact(executor, &executor, runs[moves], !moves));
    }
    expect_grow_and_compact(runs[1], expected, runs[0]);
  }
}

TEST_F(
    CudaDFlashNative,
    SamplingInitializesMissingSeedAndPreservesExplicitZero) {
  create();
  ASSERT_TRUE(executor_);
  const auto sid = open();
  executor_->set_sampling(sid, {0.8f, 0.9f, 7}, std::nullopt);
  EXPECT_TRUE(Peer::sampling_seed(*executor_, sid));
  executor_->set_sampling(sid, {0.8f, 0.9f, 7}, 0);
  ASSERT_TRUE(Peer::sampling_seed(*executor_, sid));
  EXPECT_EQ(*Peer::sampling_seed(*executor_, sid), 0);
  const auto params = Peer::verify_params(*executor_, sid, 100);
  ASSERT_EQ(params.size(), 19);
  EXPECT_EQ(params[3], llm::cuda_dflash_detail::positional_uniform(0, 100, 2));
  EXPECT_EQ(
      params.back(), llm::cuda_dflash_detail::positional_uniform(0, 100, 3));
  executor_->set_sampling(sid, {0.8f, 0.9f, 7}, 42);
  ASSERT_TRUE(Peer::sampling_seed(*executor_, sid));
  EXPECT_EQ(*Peer::sampling_seed(*executor_, sid), 42);
  executor_->set_sampling(sid, {0.8f, 0.9f, 7}, std::nullopt);
  EXPECT_TRUE(Peer::sampling_seed(*executor_, sid));
}

TEST_F(CudaDFlashNative, MixedOwnerVerifyParamsSkipOnlyGreedyCoins) {
  create();
  ASSERT_TRUE(executor_);
  const std::array<b::SamplingParams, 4> sampling{
      b::SamplingParams{0.0f, 1.0f, 1},
      b::SamplingParams{0.8f, 0.9f, 7},
      b::SamplingParams{0.0f, 0.5f, 3},
      b::SamplingParams{1.2f, 0.8f, 5}};
  const std::array<std::uint64_t, 4> seeds{0, 42, 19, 17};
  const std::array<b::Position, 4> positions{10, 100, 50, 200};
  std::array<b::SessionId, 4> owners;
  for (int owner = 0; owner < 4; ++owner) {
    owners[owner] = open();
    executor_->set_sampling(owners[owner], sampling[owner], seeds[owner]);
  }
  for (const int owner : {3, 0, 2, 1, 3}) {
    const auto params =
        Peer::verify_params(*executor_, owners[owner], positions[owner]);
    ASSERT_EQ(params.size(), 19);
    EXPECT_EQ(params[0], sampling[owner].temperature);
    EXPECT_EQ(params[1], sampling[owner].top_k);
    EXPECT_EQ(params[2], sampling[owner].top_p);
    for (int proposal = 0; proposal < 15; ++proposal) {
      const float expected = sampling[owner].temperature > 0.0f
          ? llm::cuda_dflash_detail::positional_uniform(
                seeds[owner], positions[owner] + proposal, 2)
          : 0.0f;
      EXPECT_EQ(params[3 + proposal], expected);
    }
    const float correction = sampling[owner].temperature > 0.0f
        ? llm::cuda_dflash_detail::positional_uniform(
              seeds[owner], positions[owner], 3)
        : 0.0f;
    EXPECT_EQ(params.back(), correction);
  }
}

TEST_F(CudaDFlashNative, EveryRejectionPositionAndFullBonus) {
  create();
  ASSERT_TRUE(executor_);
  for (int rejected = 0; rejected <= 15; ++rejected) {
    SCOPED_TRACE(rejected);
    const auto sid = open();
    seed(sid, 3);
    fixture_->rejected.fill(rejected);
    b::BatchOutput preamble;
    ASSERT_TRUE(executor_->execute({{input(sid, 3, {1})}}, preamble));
    ASSERT_TRUE(preamble.outputs[0]);
    EXPECT_EQ(preamble.outputs[0]->tokens, predictions(3, rejected + 2));
    const int start = 5 + rejected;
    Peer::check(*executor_, sid, start);
    EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(4, rejected + 1));
    const auto before = executor_->stats();
    b::BatchOutput decode;
    ASSERT_TRUE(executor_->execute(
        {{input(sid, start, {prediction(start - 1)})}}, decode));
    ASSERT_TRUE(decode.outputs[0]);
    EXPECT_EQ(decode.outputs[0]->tokens, predictions(start, rejected + 1));
    Peer::check(*executor_, sid, start + rejected + 1);
    EXPECT_EQ(Peer::draft_position(*executor_, sid), start);
    EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(start, rejected + 1));
    EXPECT_EQ(Peer::pending(*executor_, sid), prediction(start + rejected));
    const auto after = executor_->stats();
    EXPECT_EQ(after.target_preamble_calls, before.target_preamble_calls);
    EXPECT_EQ(after.target_verify_calls - before.target_verify_calls, 1);
    EXPECT_EQ(after.pending_decode_owners - before.pending_decode_owners, 1);
    EXPECT_EQ(after.draft_forwards - before.draft_forwards, 1);
    EXPECT_EQ(after.static_draft_forwards - before.static_draft_forwards, 1);
    EXPECT_EQ(after.cycles - before.cycles, 1);
    EXPECT_EQ(after.proposed - before.proposed, 15);
    EXPECT_EQ(after.accepted - before.accepted, rejected);
    EXPECT_EQ(after.bonuses - before.bonuses, rejected == 15);
    EXPECT_EQ(after.rejected - before.rejected, rejected != 15);
    EXPECT_EQ(after.hidden_rows_d2d - before.hidden_rows_d2d, 16);
    EXPECT_EQ(after.hidden_rows_d2h - before.hidden_rows_d2h, rejected + 1);
    EXPECT_EQ(
        after.hidden_bytes_d2h - before.hidden_bytes_d2h,
        (rejected + 1) * 256u);
    executor_->close_session(sid);
  }
}

TEST_F(CudaDFlashNative, FourUnequalOwnersSplitCallbacksAndMixedFallback) {
  create();
  ASSERT_TRUE(executor_);
  std::array<b::SessionId, 4> owners;
  std::array<int, 4> starts;
  const std::array<int, 4> rejected{0, 2, 7, 15};
  for (int owner = 0; owner < 4; ++owner) {
    owners[owner] = open();
    seed(owners[owner], owner + 2);
    fixture_->rejected.fill(rejected[owner]);
    b::BatchOutput out;
    ASSERT_TRUE(
        executor_->execute({{input(owners[owner], owner + 2, {1})}}, out));
    ASSERT_TRUE(out.outputs[0]);
    EXPECT_EQ(
        out.outputs[0]->tokens, predictions(owner + 2, rejected[owner] + 2));
    starts[owner] = owner + 4 + rejected[owner];
  }
  fixture_->rejected = rejected;
  const auto before = executor_->stats();
  b::BatchInput batch;
  for (int owner = 0; owner < 4; ++owner) {
    batch.inputs.push_back(
        input(owners[owner], starts[owner], {prediction(starts[owner] - 1)}));
  }
  b::BatchOutput out;
  ASSERT_TRUE(executor_->execute(batch, out));
  for (int owner = 0; owner < 4; ++owner) {
    ASSERT_TRUE(out.outputs[owner]);
    EXPECT_EQ(out.outputs[owner]->sid, owners[owner]);
    EXPECT_EQ(
        out.outputs[owner]->tokens,
        predictions(starts[owner], rejected[owner] + 1));
    Peer::check(*executor_, owners[owner], starts[owner] + rejected[owner] + 1);
    EXPECT_EQ(
        Peer::hidden(*executor_, owners[owner]),
        hidden_rows(starts[owner], rejected[owner] + 1));
  }
  const auto after = executor_->stats();
  EXPECT_EQ(after.target_preamble_calls, before.target_preamble_calls);
  EXPECT_EQ(after.target_verify_calls - before.target_verify_calls, 1);
  EXPECT_EQ(after.target_verify_forwards - before.target_verify_forwards, 2);
  EXPECT_EQ(after.hidden_rows_d2d - before.hidden_rows_d2d, 64);
  EXPECT_EQ(after.hidden_rows_d2h - before.hidden_rows_d2h, 28);
  // A decode owner sharing a batch with new prompt rows retains the preamble.
  const int position0 = starts[0] + 1;
  const int position1 = starts[1] + 3;
  const auto idle_hidden = Peer::hidden(*executor_, owners[3]);
  const int idle_position = Peer::frontier(*executor_, owners[3]);
  fixture_->rejected.fill(0);
  ASSERT_TRUE(executor_->execute(
      {{input(owners[0], position0, {prediction(position0 - 1)}),
        input(owners[1], position1, {1, 2})}},
      out));
  EXPECT_EQ(
      executor_->stats().target_preamble_calls - after.target_preamble_calls,
      1);
  EXPECT_EQ(
      executor_->stats().pending_decode_batches, after.pending_decode_batches);
  EXPECT_EQ(out.outputs[0]->tokens, predictions(position0, 2));
  EXPECT_EQ(out.outputs[1]->tokens, predictions(position1 + 1, 2));
  EXPECT_EQ(Peer::hidden(*executor_, owners[3]), idle_hidden);
  Peer::check(*executor_, owners[3], idle_position);
}

TEST_F(CudaDFlashNative, PartialVerificationWidthExcludesStaticPadding) {
  create(true, 5);
  ASSERT_TRUE(executor_);
  for (int rejected : {2, 5}) {
    const auto sid = open();
    seed(sid, 3);
    fixture_->rejected.fill(rejected);
    b::BatchOutput out;
    ASSERT_TRUE(executor_->execute({{input(sid, 3, {1})}}, out));
    ASSERT_TRUE(out.outputs[0]);
    EXPECT_EQ(out.outputs[0]->tokens, predictions(3, rejected + 2));
    const int start = rejected + 5;
    const auto before = executor_->stats();
    ASSERT_TRUE(executor_->execute(
        {{input(sid, start, {prediction(start - 1)})}}, out));
    ASSERT_TRUE(out.outputs[0]);
    EXPECT_EQ(out.outputs[0]->tokens, predictions(start, rejected + 1));
    EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(start, rejected + 1));
    Peer::check(*executor_, sid, start + rejected + 1);
    const auto after = executor_->stats();
    EXPECT_EQ(after.target_verify_forwards - before.target_verify_forwards, 1);
    EXPECT_EQ(after.hidden_rows_d2d - before.hidden_rows_d2d, 6);
    EXPECT_EQ(after.hidden_rows_d2h - before.hidden_rows_d2h, rejected + 1);
    executor_->close_session(sid);
  }
}

TEST_F(CudaDFlashNative, WrongFeedbackAndNonOutputSlicesKeepPreamble) {
  create();
  ASSERT_TRUE(executor_);
  const auto sid = open();
  seed(sid, 3);
  fixture_->rejected.fill(0);
  b::BatchOutput out;
  ASSERT_TRUE(executor_->execute({{input(sid, 3, {1})}}, out));
  Peer::check(*executor_, sid, 5);
  const auto before = executor_->stats();
  ASSERT_TRUE(executor_->execute({{input(sid, 5, {1})}}, out));
  ASSERT_TRUE(out.outputs[0]);
  EXPECT_EQ(out.outputs[0]->tokens, predictions(5, 2));
  EXPECT_EQ(
      executor_->stats().pending_decode_batches, before.pending_decode_batches);
  EXPECT_EQ(
      executor_->stats().target_preamble_calls - before.target_preamble_calls,
      1);
  ASSERT_TRUE(
      executor_->execute({{input(sid, 7, {prediction(6)}, false)}}, out));
  EXPECT_FALSE(out.outputs[0]);
  EXPECT_FALSE(Peer::pending(*executor_, sid));
  Peer::check(*executor_, sid, 8);
  ASSERT_TRUE(executor_->execute({{input(sid, 8, {1})}}, out));
  EXPECT_EQ(
      executor_->stats().pending_decode_batches, before.pending_decode_batches);
  EXPECT_EQ(
      executor_->stats().target_preamble_calls - before.target_preamble_calls,
      3);
  // An invalid temperature is refused before a forward, without poisoning.
  executor_->set_sampling(sid, {-0.5f, 1.0f, 0}, 0);
  const auto valid = executor_->stats();
  EXPECT_FALSE(executor_->execute({{input(sid, 10, {prediction(9)})}}, out));
  EXPECT_FALSE(out.outputs[0]);
  EXPECT_EQ(
      executor_->stats().target_preamble_calls, valid.target_preamble_calls);
  EXPECT_EQ(executor_->stats().target_verify_calls, valid.target_verify_calls);
  EXPECT_EQ(executor_->stats().failed_batches, valid.failed_batches);
  EXPECT_FALSE(Peer::poisoned(*executor_, sid));
}

TEST_F(CudaDFlashNative, FinalWholeBlockFitsExactlyAndPreservesAllPrefillRows) {
  create();
  ASSERT_TRUE(executor_);
  const auto sid = open();
  b::BatchOutput out;
  const auto start = executor_->stats();
  ASSERT_TRUE(executor_->execute({{input(sid, 0, Tokens(78, 1), false)}}, out));
  Peer::check(*executor_, sid, 78);
  EXPECT_EQ(executor_->stats().hidden_rows_d2h, 78);
  // 78 prefill rows exceed the fresh context, so the prefill itself drains
  // them through the dynamic draft.
  const auto prefilled = executor_->stats();
  EXPECT_GT(prefilled.draft_forwards - start.draft_forwards, 0);
  EXPECT_EQ(prefilled.static_draft_forwards, start.static_draft_forwards);
  fixture_->rejected.fill(0);
  ASSERT_TRUE(executor_->execute({{input(sid, 78, {1})}}, out));
  EXPECT_EQ(out.outputs[0]->tokens, predictions(78, 2));
  Peer::check(*executor_, sid, 80);
  // The drained remainder fits one block: the decode drafts statically.
  const auto drafted = executor_->stats();
  EXPECT_EQ(drafted.draft_forwards - prefilled.draft_forwards, 1);
  EXPECT_EQ(drafted.static_draft_forwards - prefilled.static_draft_forwards, 1);
  fixture_->rejected.fill(15);
  const auto before = executor_->stats();
  ASSERT_TRUE(executor_->execute({{input(sid, 80, {prediction(79)})}}, out));
  EXPECT_EQ(out.outputs[0]->tokens, predictions(80, 16));
  EXPECT_EQ(
      executor_->stats().target_preamble_calls, before.target_preamble_calls);
  Peer::check(*executor_, sid, 96);
  EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(80, 16));
}

TEST_F(CudaDFlashNative, CloneBudgetRewindCapacityAndFailureAreClosed) {
  create();
  ASSERT_TRUE(executor_);
  const auto sid = open();
  seed(sid, 3);
  b::BatchOutput out;
  ASSERT_TRUE(executor_->execute({{input(sid, 3, {1})}}, out));
  Peer::check(*executor_, sid, 20);
  auto full = executor_->clone(sid, 20);
  auto clipped = executor_->clone(sid, 7);
  ASSERT_TRUE(full);
  ASSERT_TRUE(clipped);
  Peer::check(*executor_, *full, 20);
  Peer::check(*executor_, *clipped, 7);
  EXPECT_EQ(Peer::hidden(*executor_, *clipped), hidden_rows(4, 3));
  EXPECT_EQ(Peer::pending(*executor_, *full), prediction(19));
  EXPECT_FALSE(Peer::pending(*executor_, *clipped));
  EXPECT_FALSE(executor_->clone(sid, 21));
  executor_->set_sampling(*full, {}, 0);
  executor_->set_sampling(*clipped, {}, 0);
  fixture_->rejected.fill(0);
  const auto before = executor_->stats();
  ASSERT_TRUE(executor_->execute({{input(*full, 20, {prediction(19)})}}, out));
  EXPECT_EQ(out.outputs[0]->tokens, Tokens({prediction(20)}));
  EXPECT_EQ(
      executor_->stats().target_preamble_calls, before.target_preamble_calls);
  Peer::check(*executor_, sid, 20);
  ASSERT_TRUE(Peer::rewind(*executor_, sid, 7));
  EXPECT_FALSE(Peer::pending(*executor_, sid));
  EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(4, 3));
  ASSERT_TRUE(executor_->execute({{input(sid, 7, {prediction(6)})}}, out));
  EXPECT_EQ(
      executor_->stats().target_preamble_calls - before.target_preamble_calls,
      1);
  EXPECT_EQ(out.outputs[0]->tokens, predictions(7, 2));
  // Refill without output to the final trained-block boundary, then decode.
  ASSERT_TRUE(executor_->execute({{input(sid, 9, Tokens(72, 1), false)}}, out));
  Peer::check(*executor_, sid, 81);
  const auto capacity_before = executor_->stats();
  ASSERT_TRUE(executor_->execute({{input(sid, 81, {1})}}, out));
  EXPECT_EQ(out.outputs[0]->tokens, Tokens({prediction(81)}));
  Peer::check(*executor_, sid, 82);
  EXPECT_EQ(
      executor_->stats().target_verify_calls,
      capacity_before.target_verify_calls);
  EXPECT_EQ(
      executor_->stats().pending_decode_batches,
      capacity_before.pending_decode_batches);
  // Fail the target sampler after its forward and snapshot have already run.
  fixture_->fail_target_sampler = true;
  EXPECT_FALSE(executor_->execute({{input(*full, 21, {prediction(20)})}}, out));
  EXPECT_FALSE(out.outputs[0]);
  EXPECT_EQ(executor_->stats().failed_batches, 1);
  for (const auto owner : {sid, *full, *clipped}) {
    EXPECT_TRUE(Peer::poisoned(*executor_, owner));
    EXPECT_TRUE(Peer::hidden(*executor_, owner).empty());
    EXPECT_FALSE(Peer::pending(*executor_, owner));
  }
  EXPECT_FALSE(executor_->open_session());
  EXPECT_FALSE(executor_->clone(*full, 0));
  EXPECT_FALSE(executor_->initialize());
}

TEST_F(CudaDFlashNative, UnmodifiedOldArtifactRunsSoloAndFourOwnerDecode) {
  create(false);
  ASSERT_TRUE(executor_);
  std::array<b::SessionId, 4> owners;
  b::BatchInput batch;
  for (int owner = 0; owner < 4; ++owner) {
    owners[owner] = open();
    Tokens prompt(owner + 3);
    std::iota(prompt.begin(), prompt.end(), 1 + 17 * owner);
    batch.inputs.push_back(input(owners[owner], 0, std::move(prompt)));
  }
  b::BatchOutput out;
  ASSERT_TRUE(executor_->execute(batch, out));
  // Frozen eager first-token goldens, not outputs from this implementation.
  const std::array<b::Token, 4> first{7, 194, 84, 217};
  for (int owner = 0; owner < 4; ++owner) {
    ASSERT_TRUE(out.outputs[owner]);
    ASSERT_FALSE(out.outputs[owner]->tokens.empty());
    EXPECT_EQ(out.outputs[owner]->tokens.front(), first[owner]);
  }
  for (int round = 0; round < 4; ++round) {
    batch.inputs.clear();
    for (int owner = 0; owner < 4; ++owner) {
      ASSERT_TRUE(out.outputs[owner]);
      ASSERT_FALSE(out.outputs[owner]->tokens.empty());
      const int start = Peer::frontier(*executor_, owners[owner]);
      Peer::check(*executor_, owners[owner], start);
      batch.inputs.push_back(
          input(owners[owner], start, {out.outputs[owner]->tokens.back()}));
    }
    const auto before = executor_->stats();
    ASSERT_TRUE(executor_->execute(batch, out));
    EXPECT_EQ(
        executor_->stats().target_preamble_calls, before.target_preamble_calls);
    EXPECT_EQ(
        executor_->stats().pending_decode_owners - before.pending_decode_owners,
        4);
    for (int owner = 0; owner < 4; ++owner) {
      ASSERT_TRUE(out.outputs[owner]);
      Peer::check(
          *executor_,
          owners[owner],
          batch.inputs[owner].position + out.outputs[owner]->tokens.size());
    }
  }
  const auto before = executor_->stats();
  const int start = Peer::frontier(*executor_, owners[0]);
  ASSERT_TRUE(executor_->execute(
      {{input(owners[0], start, {out.outputs[0]->tokens.back()})}}, out));
  ASSERT_TRUE(out.outputs[0]);
  Peer::check(*executor_, owners[0], start + out.outputs[0]->tokens.size());
  EXPECT_EQ(
      executor_->stats().pending_decode_owners - before.pending_decode_owners,
      1);
  EXPECT_EQ(
      executor_->stats().target_preamble_calls, before.target_preamble_calls);
  EXPECT_EQ(executor_->stats().failed_batches, 0);
}

TEST_F(
    CudaDFlashNative,
    SequenceTargetCompactionPreservesSpeculativeContinuation) {
  const char* sequence_dir = std::getenv("ET_MUSE_DFLASH_SEQUENCE_TINY_DIR");
  if (!sequence_dir || !*sequence_dir) {
    GTEST_SKIP()
        << "Set ET_MUSE_DFLASH_SEQUENCE_TINY_DIR to a tiny export with "
           "--kv-layout sequence";
  }
  dir_ = sequence_dir;
  struct Continuation {
    std::vector<Tokens> emitted;
    std::vector<std::vector<float>> logits;
    std::uint64_t static_draft_forwards = 0;
  };
  auto run = [&](bool compact) {
    Continuation result;
    executor_.reset();
    create(/*deterministic=*/false);
    if (!executor_) {
      return result;
    }
    fixture_->require_finite_logits = true;
    std::array<b::SessionId, 4> owners;
    b::BatchInput batch;
    for (int owner = 0; owner < 4; ++owner) {
      owners[owner] = open();
      Tokens prompt(owner + 3);
      std::iota(prompt.begin(), prompt.end(), 1 + 17 * owner);
      batch.inputs.push_back(input(owners[owner], 0, std::move(prompt)));
    }
    b::BatchOutput out;
    // Exercise four-owner speculation, then prime the survivor's static path
    // before its target KV column moves from column 3 to column 0.
    for (int round = 0; round < 3; ++round) {
      if (!executor_->execute(batch, out)) {
        ADD_FAILURE() << "Native DFlash step failed before compaction";
        return result;
      }
      batch.inputs.clear();
      for (int owner = round < 1 ? 0 : 3; owner < 4; ++owner) {
        const int output_index = round < 2 ? owner : 0;
        if (!out.outputs[output_index] ||
            out.outputs[output_index]->tokens.empty()) {
          ADD_FAILURE() << "No DFlash output before compaction";
          return result;
        }
        Peer::check(
            *executor_,
            owners[owner],
            Peer::frontier(*executor_, owners[owner]));
        batch.inputs.push_back(input(
            owners[owner],
            Peer::frontier(*executor_, owners[owner]),
            {out.outputs[output_index]->tokens.back()}));
      }
      if (round == 1) {
        for (int owner = 0; owner < 3; ++owner) {
          executor_->close_session(owners[owner]);
        }
      }
    }
    const auto before = Peer::target_metrics(*executor_);
    const auto stats_before = executor_->stats();
    fixture_->observed_logits.clear();
    EXPECT_EQ(before.physical_columns, 5);
    if (compact) {
      EXPECT_EQ(Peer::compact_target(*executor_), rt::Error::Ok);
      const auto after = Peer::target_metrics(*executor_);
      EXPECT_EQ(after.physical_columns, 2);
      EXPECT_EQ(after.column_resize_count, before.column_resize_count + 1);
    }
    for (int round = 0; round < 2; ++round) {
      const auto start = batch.inputs[0].position;
      if (!executor_->execute(batch, out) || !out.outputs[0] ||
          out.outputs[0]->tokens.empty()) {
        ADD_FAILURE() << "Native DFlash continuation failed";
        return result;
      }
      result.emitted.push_back(out.outputs[0]->tokens);
      Peer::check(*executor_, owners[3], start + out.outputs[0]->tokens.size());
      batch.inputs = {input(
          owners[3],
          Peer::frontier(*executor_, owners[3]),
          {out.outputs[0]->tokens.back()})};
    }
    result.static_draft_forwards = executor_->stats().static_draft_forwards -
        stats_before.static_draft_forwards;
    EXPECT_GT(result.static_draft_forwards, 0);
    EXPECT_EQ(executor_->stats().failed_batches, 0);
    result.logits = std::move(fixture_->observed_logits);
    if (!compact) {
      executor_->close_session(owners[3]);
      EXPECT_TRUE(executor_->on_idle());
      EXPECT_EQ(Peer::target_metrics(*executor_).physical_columns, 2);
    }
    return result;
  };
  const auto reference = run(false);
  const auto compacted = run(true);
  ASSERT_EQ(reference.emitted.size(), 2);
  EXPECT_EQ(compacted.emitted, reference.emitted);
  EXPECT_EQ(compacted.static_draft_forwards, reference.static_draft_forwards);
  ASSERT_FALSE(reference.logits.empty());
  ASSERT_EQ(compacted.logits.size(), reference.logits.size());
  for (std::size_t i = 0; i < reference.logits.size(); ++i) {
    ASSERT_EQ(compacted.logits[i].size(), reference.logits[i].size());
    EXPECT_EQ(
        std::memcmp(
            compacted.logits[i].data(),
            reference.logits[i].data(),
            reference.logits[i].size() * sizeof(float)),
        0)
        << "Continuation logits differ at forward " << i;
  }
}

// The original DFlash, with captured static drafts: both caches grow while it
// speculates and compact while the survivor keeps decoding, emitting the same
// tokens as target-only greedy decoding that never compacts.
TEST_F(CudaDFlashNative, SequenceDraftColumnsGrowAndCompactDuringSpeculation) {
  const char* sequence_dir = std::getenv("ET_MUSE_DFLASH_SEQUENCE_TINY_DIR");
  if (!sequence_dir || !*sequence_dir) {
    GTEST_SKIP()
        << "Set ET_MUSE_DFLASH_SEQUENCE_TINY_DIR to a tiny export with "
           "--kv-layout sequence";
  }
  const std::string dir = sequence_dir;
  const int sessions = static_cast<int>(kGrowCompactPrompts.size());
  GrowCompactRun expected;
  {
    auto target = cb::CudaExecutor::create(
        std::make_unique<Module>(
            dir + "/model.pte",
            std::vector<std::string>{dir + "/aoti_cuda_blob.ptd"}),
        sessions,
        96,
        static_cast<int>(aten::ScalarType::BFloat16),
        /*initial_capacity=*/512,
        {},
        /*column_compaction_delay=*/std::nullopt);
    ASSERT_EQ(target.error(), rt::Error::Ok);
    ASSERT_TRUE(target.get()->initialize());
    ASSERT_NO_FATAL_FAILURE(
        run_grow_and_compact(*target.get(), nullptr, expected));
  }
  for (const int proposals : {3, 7, 15}) {
    SCOPED_TRACE(::testing::Message() << "proposals=" << proposals);
    GrowCompactRun runs[2];
    // Every target and draft forward's logits, per run.
    std::vector<std::vector<float>> logits[2];
    for (const bool moves : {false, true}) {
      auto module =
          std::make_unique<FixtureModule>(dir, /*deterministic=*/false);
      auto* fixture = module.get();
      fixture->require_finite_logits = true;
      auto executor = Peer::create(
          std::move(module),
          proposals,
          /*draft_graphs=*/true,
          sessions,
          moves ? std::optional{std::chrono::milliseconds{0}} : std::nullopt);
      ASSERT_TRUE(executor);
      ASSERT_TRUE(executor->initialize());
      ASSERT_NO_FATAL_FAILURE(
          run_grow_and_compact(*executor, executor.get(), runs[moves], !moves));
      EXPECT_GT(executor->stats().static_draft_forwards, 0u);
      logits[moves] = std::move(fixture->observed_logits);
    }
    expect_grow_and_compact(runs[1], expected, runs[0]);
    // Captured static drafts keep running after the draft cache moves.
    EXPECT_GT(
        runs[1].final_stats.static_draft_forwards,
        runs[1].at_compaction.static_draft_forwards);
    EXPECT_EQ(
        runs[1].final_stats.static_draft_forwards,
        runs[0].final_stats.static_draft_forwards);
    // ...as graph replays captured against the moved storage. A failed
    // capture would run the draft eagerly from then on, still counted as
    // static and computing the same logits.
    EXPECT_GT(
        runs[1].draft_graph_final.captures,
        runs[1].draft_graph_at_compaction.captures);
    EXPECT_GT(
        runs[1].draft_graph_final.replays,
        runs[1].draft_graph_at_compaction.replays);
    EXPECT_EQ(runs[1].draft_graph_final.capture_failures, 0u);
    // The tiny draft rarely gets a proposal accepted, so compare what it
    // computes: every draft and target forward's logits must match the run
    // whose caches never resize, bit for bit.
    ASSERT_FALSE(logits[1].empty());
    ASSERT_EQ(logits[1].size(), logits[0].size());
    for (std::size_t i = 0; i < logits[0].size(); ++i) {
      ASSERT_EQ(logits[1][i].size(), logits[0][i].size());
      EXPECT_EQ(
          std::memcmp(
              logits[1][i].data(),
              logits[0][i].data(),
              logits[0][i].size() * sizeof(float)),
          0)
          << "Logits differ at forward " << i;
    }
  }
}

// The production adapter captures draft_forward_{N} in CUDA graphs; on real
// outputs those replays must decode exactly as the eager static drafts do.
// With --kv-layout paged the captured drafts read page tables the draft cache
// rewrites in place between replays.
void check_captured_static_drafts_match_eager(
    const std::function<void(bool)>& create,
    std::unique_ptr<DFlash>& executor_,
    const std::function<b::SessionId()>& open) {
  auto run = [&](bool draft_graphs) {
    std::vector<Tokens> emitted;
    // The graph method list is a process-wide backend option set at load.
    executor_.reset();
    create(draft_graphs);
    if (!executor_) {
      return std::pair{emitted, llm::CudaDFlashStats{}};
    }
    // The tiny artifact exports static drafts for up to three owners.
    std::array<b::SessionId, 3> owners;
    b::BatchInput batch;
    for (int owner = 0; owner < 3; ++owner) {
      owners[owner] = open();
      Tokens prompt(owner + 3);
      std::iota(prompt.begin(), prompt.end(), 1 + 17 * owner);
      batch.inputs.push_back(input(owners[owner], 0, std::move(prompt)));
    }
    b::BatchOutput out;
    for (int round = 0; round < 4; ++round) {
      EXPECT_TRUE(executor_->execute(batch, out));
      batch.inputs.clear();
      for (int owner = 0; owner < 3; ++owner) {
        if (!out.outputs[owner] || out.outputs[owner]->tokens.empty()) {
          ADD_FAILURE() << "no output for owner " << owner;
          return std::pair{emitted, executor_->stats()};
        }
        emitted.push_back(out.outputs[owner]->tokens);
        batch.inputs.push_back(input(
            owners[owner],
            Peer::frontier(*executor_, owners[owner]),
            {out.outputs[owner]->tokens.back()}));
      }
    }
    return std::pair{emitted, executor_->stats()};
  };
  const auto [graph_tokens, graph_stats] = run(true);
  const auto [eager_tokens, eager_stats] = run(false);
  EXPECT_EQ(graph_tokens, eager_tokens);
  EXPECT_GT(graph_stats.static_draft_forwards, 0);
  EXPECT_EQ(
      graph_stats.static_draft_forwards, eager_stats.static_draft_forwards);
  EXPECT_EQ(graph_stats.draft_forwards, eager_stats.draft_forwards);
  EXPECT_EQ(graph_stats.accepted, eager_stats.accepted);
  EXPECT_EQ(graph_stats.bonuses, eager_stats.bonuses);
  EXPECT_EQ(graph_stats.failed_batches, 0);
  EXPECT_EQ(eager_stats.failed_batches, 0);
}

TEST_F(CudaDFlashNative, CapturedStaticDraftsMatchEager) {
  check_captured_static_drafts_match_eager(
      [this](bool graphs) { create(/*deterministic=*/false, 15, graphs); },
      executor_,
      [this] { return open(); });
}

TEST_F(CudaDFlashNative, PagedCapturedStaticDraftsMatchEager) {
  const char* paged_dir = std::getenv("ET_MUSE_DFLASH_PAGED_TINY_DIR");
  if (!paged_dir || !*paged_dir) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH_PAGED_TINY_DIR to a tiny export with "
                    "--kv-layout paged";
  }
  dir_ = paged_dir;
  check_captured_static_drafts_match_eager(
      [this](bool graphs) {
        create(/*deterministic=*/false, 15, graphs);
        if (executor_) {
          EXPECT_TRUE(Peer::draft_is_paged(*executor_));
        }
      },
      executor_,
      [this] { return open(); });
}
// Paged-only checks of the DFlash executor, on the original fixture exported
// with --kv-layout paged (and its wide/ variant, whose pools grow in place).
const char* paged_dflash_dir() {
  return fixture_dir("ET_MUSE_DFLASH_PAGED_TINY_DIR");
}

#define SKIP_WITHOUT_PAGED_DFLASH(dir)                                    \
  const char* dir = paged_dflash_dir();                                   \
  if (!dir) {                                                             \
    GTEST_SKIP() << "Set ET_MUSE_DFLASH_PAGED_TINY_DIR to a tiny export " \
                    "with --kv-layout paged";                             \
  }

std::unique_ptr<cb::CudaExecutor>
target_only(const std::string& dir, int sessions, int max_session_tokens = 96) {
  auto target = cb::CudaExecutor::create(
      std::make_unique<Module>(
          dir + "/model.pte",
          std::vector<std::string>{dir + "/aoti_cuda_blob.ptd"}),
      sessions,
      max_session_tokens,
      static_cast<int>(aten::ScalarType::BFloat16),
      /*initial_capacity=*/512,
      {},
      /*column_compaction_delay=*/std::nullopt);
  EXPECT_EQ(target.error(), rt::Error::Ok);
  if (!target.ok()) {
    return nullptr;
  }
  EXPECT_TRUE(target.get()->initialize());
  return std::move(target.get());
}

std::unique_ptr<DFlash> paged_dflash(
    const std::string& dir,
    int sessions,
    FixtureModule** fixture = nullptr,
    std::optional<std::chrono::milliseconds> idle_delay = std::nullopt,
    int max_session_tokens = 96) {
  auto module = std::make_unique<FixtureModule>(dir, /*deterministic=*/false);
  module->require_finite_logits = fixture != nullptr;
  if (fixture) {
    *fixture = module.get();
  }
  auto executor = Peer::create(
      std::move(module),
      /*proposals=*/7,
      /*draft_graphs=*/true,
      sessions,
      idle_delay,
      max_session_tokens);
  EXPECT_TRUE(executor);
  if (executor) {
    EXPECT_TRUE(executor->initialize());
  }
  return executor;
}

// A deterministic prompt per session.
Tokens prompt_tokens(int session, std::size_t length) {
  Tokens tokens(length);
  for (std::size_t j = 0; j < length; ++j) {
    tokens[j] = 1 + (7 * j + 13 * static_cast<std::size_t>(session)) % 200;
  }
  return tokens;
}

// One session's prompt in 32-token chunks; the last chunk produces output.
void prefill(
    b::Executor& executor,
    b::SessionId sid,
    const Tokens& prompt,
    Tokens& emitted) {
  for (std::size_t at = 0; at < prompt.size(); at += 32) {
    const auto n = std::min<std::size_t>(32, prompt.size() - at);
    const bool last = at + n == prompt.size();
    b::BatchOutput out;
    ASSERT_TRUE(executor.execute(
        {{input(
            sid,
            static_cast<int>(at),
            Tokens(prompt.begin() + at, prompt.begin() + at + n),
            last)}},
        out));
    if (last) {
      ASSERT_TRUE(out.outputs[0]);
      const auto& tokens = out.outputs[0]->tokens;
      emitted.insert(emitted.end(), tokens.begin(), tokens.end());
    }
  }
}

// One decode step of every listed session, each fed its newest token.
void decode_step(
    b::Executor& executor,
    const std::vector<b::SessionId>& sids,
    const std::vector<Tokens>& prompts,
    std::vector<Tokens>& emitted,
    const std::vector<std::size_t>& which,
    std::vector<std::size_t>* produced = nullptr) {
  b::BatchInput batch;
  for (const auto i : which) {
    batch.inputs.push_back(input(
        sids[i],
        static_cast<int>(prompts[i].size() + emitted[i].size()) - 1,
        {emitted[i].back()}));
  }
  b::BatchOutput out;
  ASSERT_TRUE(executor.execute(batch, out));
  ASSERT_EQ(out.outputs.size(), which.size());
  for (std::size_t j = 0; j < which.size(); ++j) {
    ASSERT_TRUE(out.outputs[j]);
    const auto& tokens = out.outputs[j]->tokens;
    ASSERT_FALSE(tokens.empty());
    emitted[which[j]].insert(
        emitted[which[j]].end(), tokens.begin(), tokens.end());
    if (produced) {
      produced->push_back(tokens.size());
    }
  }
}

b::SessionId open_greedy(b::Executor& executor) {
  auto sid = executor.open_session();
  EXPECT_TRUE(sid);
  if (!sid) {
    return -1;
  }
  executor.set_sampling(*sid, {}, 0);
  return *sid;
}

// The tiny drafts rarely get a proposal accepted, so greedy parity alone
// cannot see a draft that attends the wrong keys. The sequence and paged
// exports of the original fixture share their weights: run one multi-owner
// scenario on both and compare what every forward computes: every target and
// draft logit must match bit for bit (the paged kernels visit the same keys in
// the same order and tiles), as must the tokens, draft forwards and accepted
// proposals.
TEST(CudaDFlashPaged, DraftComputesAsTheSequenceDraft) {
  SKIP_WITHOUT_PAGED_DFLASH(paged);
  const char* sequence = fixture_dir("ET_MUSE_DFLASH_SEQUENCE_TINY_DIR");
  if (!sequence) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH_SEQUENCE_TINY_DIR to a tiny export "
                    "with --kv-layout sequence";
  }
  rt::runtime_init();
  struct Run {
    std::vector<Tokens> emitted;
    std::vector<std::vector<float>> logits;
    llm::CudaDFlashStats stats;
  };
  auto run = [](const std::string& dir, Run& result) {
    FixtureModule* fixture = nullptr;
    auto executor = paged_dflash(dir, 3, &fixture);
    ASSERT_TRUE(executor);
    std::vector<b::SessionId> sids;
    std::vector<Tokens> prompts;
    b::BatchInput batch;
    for (int i = 0; i < 3; ++i) {
      sids.push_back(open_greedy(*executor));
      prompts.push_back(prompt_tokens(i, 5 + 9 * i));
      batch.inputs.push_back(input(sids[i], 0, prompts[i]));
    }
    result.emitted.assign(3, {});
    b::BatchOutput out;
    ASSERT_TRUE(executor->execute(batch, out));
    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(out.outputs[i]);
      result.emitted[i] = out.outputs[i]->tokens;
    }
    for (int round = 0; round < 8; ++round) {
      ASSERT_NO_FATAL_FAILURE(
          decode_step(*executor, sids, prompts, result.emitted, {0, 1, 2}));
    }
    result.logits = std::move(fixture->observed_logits);
    result.stats = executor->stats();
  };
  Run column, paged_run;
  ASSERT_NO_FATAL_FAILURE(run(sequence, column));
  ASSERT_NO_FATAL_FAILURE(run(paged, paged_run));
  EXPECT_EQ(paged_run.emitted, column.emitted);
  EXPECT_EQ(paged_run.stats.draft_forwards, column.stats.draft_forwards);
  EXPECT_EQ(paged_run.stats.accepted, column.stats.accepted);
  EXPECT_GT(paged_run.stats.draft_forwards, 0u);
  ASSERT_FALSE(column.logits.empty());
  ASSERT_EQ(paged_run.logits.size(), column.logits.size());
  float worst = 0.0f;
  for (std::size_t i = 0; i < column.logits.size(); ++i) {
    ASSERT_EQ(paged_run.logits[i].size(), column.logits[i].size());
    for (std::size_t j = 0; j < column.logits[i].size(); ++j) {
      worst = std::max(
          worst, std::fabs(paged_run.logits[i][j] - column.logits[i][j]));
    }
    EXPECT_EQ(
        std::memcmp(
            paged_run.logits[i].data(),
            column.logits[i].data(),
            column.logits[i].size() * sizeof(float)),
        0)
        << "Logits differ at forward " << i;
  }
  std::cout << "paged vs sequence: " << column.logits.size()
            << " forwards, max |logit diff| " << worst << std::endl;
}

// Session length for the wide fixture (1024 positions, 16-token blocks).
constexpr int kWideSessionTokens = 512;

struct ReleaseRun {
  Tokens survivor;
  executorch::backends::cuda::OffGraphKVMetrics target_before, target_after,
      draft_before, draft_after;
  llm::CudaDFlashStats at_release, final_stats;
};

// The survivor prefills six whole pages and starts decoding alone, so its
// pages are the lowest in both caches and the pools' first mapping covers
// them. Seven more sessions prefill seven pages each above it, so the pools
// map more, decode together with it, and close. Idle release must then unmap
// what they used, in both caches, while the survivor keeps decoding.
void run_release(b::Executor& executor, DFlash* dflash, ReleaseRun& result) {
  constexpr std::size_t kSessions = 8, kSurvivorTokens = 24;
  std::vector<b::SessionId> sids;
  std::vector<Tokens> prompts, emitted(kSessions);
  sids.push_back(open_greedy(executor));
  prompts.push_back(prompt_tokens(0, 6 * 64));
  ASSERT_NO_FATAL_FAILURE(prefill(executor, sids[0], prompts[0], emitted[0]));
  while (emitted[0].size() < 4) {
    ASSERT_NO_FATAL_FAILURE(decode_step(executor, sids, prompts, emitted, {0}));
  }
  for (std::size_t i = 1; i < kSessions; ++i) {
    sids.push_back(open_greedy(executor));
    prompts.push_back(prompt_tokens(static_cast<int>(i), 7 * 64));
    ASSERT_NO_FATAL_FAILURE(prefill(executor, sids[i], prompts[i], emitted[i]));
  }
  for (int step = 0; step < 3; ++step) {
    ASSERT_NO_FATAL_FAILURE(decode_step(
        executor, sids, prompts, emitted, {0, 1, 2, 3, 4, 5, 6, 7}));
  }
  if (dflash) {
    result.target_before = Peer::target_metrics(*dflash);
    result.draft_before = Peer::draft_metrics(*dflash);
  }
  for (std::size_t i = 1; i < kSessions; ++i) {
    executor.close_session(sids[i]);
  }
  EXPECT_TRUE(executor.on_idle());
  if (dflash) {
    result.target_after = Peer::target_metrics(*dflash);
    result.draft_after = Peer::draft_metrics(*dflash);
    result.at_release = dflash->stats();
  }
  while (emitted[0].size() < kSurvivorTokens) {
    ASSERT_NO_FATAL_FAILURE(decode_step(executor, sids, prompts, emitted, {0}));
  }
  result.survivor.assign(
      emitted[0].begin(), emitted[0].begin() + kSurvivorTokens);
  if (dflash) {
    Peer::check(
        *dflash,
        sids[0],
        static_cast<int>(prompts[0].size() + emitted[0].size()) - 1);
    result.final_stats = dflash->stats();
  }
}

TEST(CudaDFlashPaged, IdleReleaseUnmapsBothCaches) {
  SKIP_WITHOUT_PAGED_DFLASH(paged);
  rt::runtime_init();
  const std::string dir = std::string(paged) + "/wide";
  ReleaseRun expected, actual;
  {
    auto target = target_only(dir, 8, kWideSessionTokens);
    ASSERT_TRUE(target);
    ASSERT_NO_FATAL_FAILURE(run_release(*target, nullptr, expected));
  }
  auto executor = paged_dflash(
      dir, 8, nullptr, std::chrono::milliseconds{0}, kWideSessionTokens);
  ASSERT_TRUE(executor);
  ASSERT_TRUE(Peer::draft_is_paged(*executor));
  ASSERT_NO_FATAL_FAILURE(run_release(*executor, executor.get(), actual));
  EXPECT_EQ(actual.survivor, expected.survivor);
  // Both caches gave back the closed sessions' pages and unmapped them.
  EXPECT_LT(actual.target_after.live_pages, actual.target_before.live_pages);
  EXPECT_LT(actual.draft_after.live_pages, actual.draft_before.live_pages);
  EXPECT_LT(
      actual.target_after.mapped_pages, actual.target_before.mapped_pages);
  EXPECT_LT(actual.draft_after.mapped_pages, actual.draft_before.mapped_pages);
  EXPECT_GE(actual.draft_after.mapped_pages, actual.draft_after.live_pages);
  RecordProperty(
      "mapped_pages",
      "target " + std::to_string(actual.target_before.mapped_pages) + "->" +
          std::to_string(actual.target_after.mapped_pages) + ", draft " +
          std::to_string(actual.draft_before.mapped_pages) + "->" +
          std::to_string(actual.draft_after.mapped_pages));
  std::cout << "mapped pages: target " << actual.target_before.mapped_pages
            << " -> " << actual.target_after.mapped_pages << ", draft "
            << actual.draft_before.mapped_pages << " -> "
            << actual.draft_after.mapped_pages << std::endl;
  // The survivor kept speculating after the release.
  EXPECT_GT(actual.final_stats.cycles, actual.at_release.cycles);
  EXPECT_EQ(actual.final_stats.failed_batches, 0u);
}

// Forwards the draft cache's verbs, refusing the next `refuse` declarations
// as a draft cache that cannot map its pages does.
class RefusingDraftControl final : public c::BatchControl {
 public:
  struct Retain {
    int32_t seq;
    bool retain;
    int clones_before;
  };
  c::BatchControl* inner = nullptr;
  int refuse = 0;
  int refused = 0;
  int clones = 0;
  std::vector<Retain> retains;
  int capacity() const override {
    return inner->capacity();
  }
  void clear() override {
    inner->clear();
  }
  bool declare_step(const std::vector<int32_t>& seq_ids) override {
    if (refuse > 0) {
      --refuse;
      ++refused;
      return false;
    }
    return inner->declare_step(seq_ids);
  }
  std::optional<int> max_seqs() const override {
    return inner->max_seqs();
  }
  std::optional<int32_t> seq_new() override {
    return inner->seq_new();
  }
  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override {
    ++clones;
    return inner->seq_clone(src, upto);
  }
  bool seq_rm(int32_t seq_id) override {
    return inner->seq_rm(seq_id);
  }
  void retain_history(int32_t seq_id, bool retain) override {
    retains.push_back({seq_id, retain, clones});
    inner->retain_history(seq_id, retain);
  }
  bool rewind(int32_t seq_id, int position) override {
    return inner->rewind(seq_id, position);
  }
  int pos(int32_t seq_id) const override {
    return inner->pos(seq_id);
  }
  int retained_from(int32_t seq_id) const override {
    return inner->retained_from(seq_id);
  }
};

// A draft step the draft cache refuses is not a failure: its owners decode
// target-only for that step (one token each, as target-only decoding emits),
// nothing is poisoned, and speculation resumes once drafts are admitted again.
TEST(CudaDFlashPaged, RefusedDraftStepsDecodeTargetOnly) {
  SKIP_WITHOUT_PAGED_DFLASH(dir);
  rt::runtime_init();
  constexpr std::size_t kTokens = 20;
  const std::vector<Tokens> prompts{prompt_tokens(0, 9), prompt_tokens(1, 14)};
  auto generate = [&](b::Executor& executor,
                      RefusingDraftControl* control,
                      std::vector<Tokens>& emitted,
                      std::vector<std::size_t>& refused_step) {
    std::vector<b::SessionId> sids{
        open_greedy(executor), open_greedy(executor)};
    emitted.assign(2, {});
    b::BatchOutput out;
    ASSERT_TRUE(executor.execute(
        {{input(sids[0], 0, prompts[0]), input(sids[1], 0, prompts[1])}}, out));
    for (int i = 0; i < 2; ++i) {
      ASSERT_TRUE(out.outputs[i]);
      emitted[i] = out.outputs[i]->tokens;
    }
    for (int round = 0;
         emitted[0].size() < kTokens || emitted[1].size() < kTokens;
         ++round) {
      ASSERT_LT(round, 64);
      if (control && round == 2) {
        control->refuse = 3;
      }
      std::vector<std::size_t> produced;
      ASSERT_NO_FATAL_FAILURE(
          decode_step(executor, sids, prompts, emitted, {0, 1}, &produced));
      if (control && round == 2) {
        refused_step = produced;
        // Both owners stand where target-only decoding leaves them.
        auto& dflash = static_cast<DFlash&>(executor);
        for (std::size_t i = 0; i < sids.size(); ++i) {
          Peer::check(
              dflash,
              sids[i],
              static_cast<int>(prompts[i].size() + emitted[i].size()) - 1);
        }
      }
    }
    for (auto& tokens : emitted) {
      tokens.resize(kTokens);
    }
  };
  std::vector<Tokens> expected, actual;
  std::vector<std::size_t> unused, refused_step;
  {
    auto target = target_only(dir, 2);
    ASSERT_TRUE(target);
    ASSERT_NO_FATAL_FAILURE(generate(*target, nullptr, expected, unused));
  }
  RefusingDraftControl control;
  auto executor = paged_dflash(dir, 2);
  ASSERT_TRUE(executor);
  control.inner = Peer::draft_control(*executor);
  Peer::set_draft_control(*executor, &control);
  ASSERT_NO_FATAL_FAILURE(generate(*executor, &control, actual, refused_step));
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(control.refused, 3);
  EXPECT_EQ(executor->stats().draft_refusals, 3u);
  EXPECT_EQ(executor->stats().failed_batches, 0u);
  // The refused step emitted one token per owner, as target-only decoding.
  EXPECT_EQ(refused_step, (std::vector<std::size_t>{1, 1}));
  const auto cycles = executor->stats().cycles;
  EXPECT_GT(cycles, 0u);
  Peer::set_draft_control(*executor, control.inner);
}

// A client rewind below the paged target's retained history (its ring layers
// keep only the window and rollback margin) is refused cleanly: the batch is
// rejected before either cache is truncated, the session keeps decoding, and a
// rewind within the margin still replays exactly.
TEST(CudaDFlashPaged, RewindBelowRetainedHistoryIsRefusedCleanly) {
  SKIP_WITHOUT_PAGED_DFLASH(paged);
  rt::runtime_init();
  const std::string dir = std::string(paged) + "/wide";
  auto executor =
      paged_dflash(dir, 2, nullptr, std::nullopt, kWideSessionTokens);
  ASSERT_TRUE(executor);
  std::vector<b::SessionId> sids{open_greedy(*executor)};
  std::vector<Tokens> prompts{prompt_tokens(0, 5 * 64)}, emitted(1);
  ASSERT_NO_FATAL_FAILURE(prefill(*executor, sids[0], prompts[0], emitted[0]));
  while (emitted[0].size() < 8) {
    ASSERT_NO_FATAL_FAILURE(
        decode_step(*executor, sids, prompts, emitted, {0}));
  }
  auto all = [&] {
    Tokens tokens = prompts[0];
    tokens.insert(tokens.end(), emitted[0].begin(), emitted[0].end());
    return tokens;
  };
  const int frontier = Peer::frontier(*executor, sids[0]);
  {
    b::BatchOutput out;
    EXPECT_FALSE(executor->execute({{input(sids[0], 5, {all()[5]})}}, out));
  }
  Peer::check(*executor, sids[0], frontier);
  EXPECT_EQ(executor->stats().failed_batches, 0u);
  ASSERT_NO_FATAL_FAILURE(decode_step(*executor, sids, prompts, emitted, {0}));
  // Within the margin: replaying from a few positions back predicts the token
  // that followed there.
  const Tokens history = all();
  const int back = Peer::frontier(*executor, sids[0]) - 4;
  b::BatchOutput out;
  ASSERT_TRUE(
      executor->execute({{input(sids[0], back, {history[back]})}}, out));
  ASSERT_TRUE(out.outputs[0]);
  EXPECT_EQ(out.outputs[0]->tokens.front(), history[back + 1]);
  EXPECT_EQ(executor->stats().failed_batches, 0u);
}

// The draft rewinds a whole block after every step, so a paged draft with a
// ring group needs a rollback margin of at least one block: a smaller one is
// an invalid argument whose startup hint names it.
TEST(CudaDFlash2Native, PagedMarginBelowTheDraftBlockIsAnInvalidArgument) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2PagedFixture);
  rt::runtime_init();
  // The controlled fixture's draft has a 4-token block and a ring group.
  llm::MuseGlimmerBackendConfig config;
  config.backend = "cuda";
  config.model_path = std::string(dir) + "/controlled/model.pte";
  config.data_path = std::string(dir) + "/controlled/aoti_cuda_blob.ptd";
  config.use_dflash = true;
  config.dflash_n_draft = 2;
  config.max_sessions = 2;
  config.max_session_tokens = 48;
  config.kv_rollback_margin = 3;
  auto refused = llm::create_muse_glimmer_backend(config);
  ASSERT_FALSE(refused.ok());
  EXPECT_EQ(refused.error(), rt::Error::InvalidArgument);
  const std::string text = llm::backend_creation_error(config, refused.error());
  EXPECT_NE(text.find("below the draft block size"), std::string::npos) << text;
  config.kv_rollback_margin = 4;
  auto accepted = llm::create_muse_glimmer_backend(config);
  EXPECT_EQ(accepted.error(), rt::Error::Ok);
}
// Prefix capture through the batching Runner and PrefixCache, on the tiny
// 128-position fixtures (window 16, 32-token steps). Prompt A is a 75-token
// head and a 25-token tail; request B shares only the head. With a 16-position
// rollback margin the paged layout releases A's first ring page once A passes
// 79 positions, so B's match (25 back from A's end) is served only because the
// captured prompt kept max_write - 1 = 31 positions; the column layout's ring
// of window + max_write - 1 rows serves it as it always has.
struct PrefixRun {
  Tokens a, b_cached, b_cold, follow, again;
  std::size_t b_matched = 0, follow_matched = 0, again_matched = 0;
  std::int64_t live_source = 0, live_plain = 0, live_end = 0;
};

const Tokens& prefix_prompt() {
  static const Tokens prompt = [] {
    Tokens head = prompt_tokens(0, 75);
    const Tokens tail = prompt_tokens(1, 25);
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
  }();
  return prompt;
}

Tokens prefix_request(int request, std::size_t shared, std::size_t own) {
  Tokens tokens(prefix_prompt().begin(), prefix_prompt().begin() + shared);
  const Tokens tail = prompt_tokens(request, own);
  tokens.insert(tokens.end(), tail.begin(), tail.end());
  return tokens;
}

Tokens generate_on(
    const b::Session& session,
    Tokens delta,
    int count,
    b::PrefixCache::PromptCapture* capture = nullptr) {
  Tokens tokens;
  std::mutex mutex;
  b::GenConfig config;
  config.max_new_tokens = count;
  config.seed = 0;
  b::GenerationCallback on_update = [&](const b::GenerationUpdate& update) {
    std::lock_guard<std::mutex> guard(mutex);
    tokens.insert(tokens.end(), update.tokens.begin(), update.tokens.end());
  };
  if (capture) {
    on_update = capture->wrap(std::move(on_update));
  }
  auto handle = session.generate_async(std::move(delta), config, on_update);
  handle.wait();
  EXPECT_EQ(handle.finish_reason(), b::FinishReason::NewTokenLimit)
      << handle.error_message();
  return tokens;
}

// Every command queued before it has run on the engine thread when it
// returns (session closes included).
void drain(b::Runner& runner, std::vector<b::Session>& barriers) {
  auto session = runner.open_session_async().get();
  ASSERT_TRUE(session);
  barriers.push_back(std::move(*session));
}

void run_prefix(
    b::Executor& executor,
    const std::function<std::int64_t()>& live_pages,
    PrefixRun& run) {
  std::vector<b::Session> barriers;
  b::Runner runner(executor, b::DecodeFirstScheduler::create(32, 4, 16));
  b::PrefixCache prefixes(4);
  const Tokens& prompt = prefix_prompt();
  {
    auto source = runner.open_session_async().get();
    ASSERT_TRUE(source);
    auto capture = prefixes.capture_prompt(*source, prompt);
    run.a = generate_on(*source, prompt, 4, &capture);
    ASSERT_TRUE(capture.collect());
    // B shares the head only: a clone 25 positions behind the snapshot.
    const Tokens b = prefix_request(2, 75, 10);
    {
      auto hit = prefixes.lookup(b);
      ASSERT_TRUE(hit) << "B missed the snapshot";
      run.b_matched = hit->matched_tokens;
      run.b_cached = generate_on(
          hit->session, Tokens(b.begin() + hit->matched_tokens, b.end()), 6);
    }
    // A follow-up turn extends A (an exact snapshot boundary), and
    // regenerating A replays its last token.
    Tokens follow = prompt;
    follow.insert(follow.end(), run.a.begin(), run.a.begin() + 2);
    const Tokens next = prompt_tokens(3, 3);
    follow.insert(follow.end(), next.begin(), next.end());
    {
      auto hit = prefixes.lookup(follow);
      ASSERT_TRUE(hit);
      run.follow_matched = hit->matched_tokens;
      run.follow = generate_on(
          hit->session,
          Tokens(follow.begin() + hit->matched_tokens, follow.end()),
          4);
    }
    {
      auto hit = prefixes.lookup(prompt);
      ASSERT_TRUE(hit);
      run.again_matched = hit->matched_tokens;
      run.again = generate_on(
          hit->session,
          Tokens(prompt.begin() + hit->matched_tokens, prompt.end()),
          4);
    }
    // With the snapshot evicted, the source holds what an uncaptured
    // session of the same length holds: it kept the extra history only
    // until its prompt was cloned.
    prefixes.clear();
    ASSERT_NO_FATAL_FAILURE(drain(runner, barriers));
    run.live_source = live_pages();
  }
  ASSERT_NO_FATAL_FAILURE(drain(runner, barriers));
  {
    auto plain = runner.open_session_async().get();
    ASSERT_TRUE(plain);
    EXPECT_EQ(generate_on(*plain, prompt, 4), run.a);
    run.live_plain = live_pages();
  }
  ASSERT_NO_FATAL_FAILURE(drain(runner, barriers));
  {
    auto cold = runner.open_session_async().get();
    ASSERT_TRUE(cold);
    run.b_cold = generate_on(*cold, prefix_request(2, 75, 10), 6);
  }
  barriers.clear();
  runner.shutdown();
  run.live_end = live_pages();
  EXPECT_EQ(runner.metrics().steps_failed, 0u);
}

void expect_prefix_run(const PrefixRun& run) {
  EXPECT_EQ(run.b_matched, 75u);
  EXPECT_EQ(run.b_cached, run.b_cold);
  EXPECT_EQ(run.follow_matched, prefix_prompt().size());
  EXPECT_EQ(run.again_matched, prefix_prompt().size() - 1);
  EXPECT_EQ(run.again, run.a);
  EXPECT_EQ(run.live_end, 0);
}

std::unique_ptr<cb::CudaExecutor> target_from_files(
    const std::string& dir,
    std::optional<int> rollback_margin) {
  cb::CudaExecutorConfig config;
  config.model_path = dir + "/model.pte";
  config.data_files = {dir + "/aoti_cuda_blob.ptd"};
  config.max_sessions = 6;
  config.max_session_tokens = 112;
  config.initial_capacity = 512;
  config.kv_column_compaction_delay = std::nullopt;
  config.kv_rollback_margin = rollback_margin;
  auto target = cb::CudaExecutor::create(config);
  EXPECT_EQ(target.error(), rt::Error::Ok);
  if (!target.ok()) {
    return nullptr;
  }
  // The Runner initializes it on its engine thread.
  return std::move(target.get());
}

TEST(CudaPagedPrefix, TargetSnapshotServesShorterMatchesAsColumnDoes) {
  SKIP_WITHOUT_PAGED_DFLASH(paged);
  const char* sequence = fixture_dir("ET_MUSE_DFLASH_SEQUENCE_TINY_DIR");
  if (!sequence) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH_SEQUENCE_TINY_DIR to a tiny export "
                    "with --kv-layout sequence";
  }
  rt::runtime_init();
  PrefixRun column, paged_run;
  {
    auto target = target_from_files(sequence, std::nullopt);
    ASSERT_TRUE(target);
    ASSERT_NO_FATAL_FAILURE(run_prefix(
        *target, [&] { return target->kv_metrics().live_pages; }, column));
  }
  auto target = target_from_files(paged, 16);
  ASSERT_TRUE(target);
  ASSERT_NO_FATAL_FAILURE(run_prefix(
      *target, [&] { return target->kv_metrics().live_pages; }, paged_run));
  expect_prefix_run(paged_run);
  EXPECT_EQ(paged_run.live_source, paged_run.live_plain);
  // Same weights: the paged run emits what the column run emits.
  EXPECT_EQ(column.b_matched, 75u);
  EXPECT_EQ(paged_run.a, column.a);
  EXPECT_EQ(paged_run.b_cached, column.b_cached);
  EXPECT_EQ(paged_run.follow, column.follow);
}

TEST(CudaPagedPrefix, DFlashSnapshotServesShorterMatchesAsColumnDoes) {
  SKIP_WITHOUT_PAGED_DFLASH(paged);
  const char* sequence = fixture_dir("ET_MUSE_DFLASH_SEQUENCE_TINY_DIR");
  if (!sequence) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH_SEQUENCE_TINY_DIR to a tiny export "
                    "with --kv-layout sequence";
  }
  rt::runtime_init();
  PrefixRun column, paged_run;
  {
    auto executor = Peer::create_from_files(sequence, 7, 6, 112, std::nullopt);
    ASSERT_TRUE(executor);
    ASSERT_NO_FATAL_FAILURE(run_prefix(
        *executor,
        [&] { return Peer::target_metrics(*executor).live_pages; },
        column));
  }
  auto executor = Peer::create_from_files(paged, 7, 6, 112, 16);
  ASSERT_TRUE(executor);
  ASSERT_TRUE(Peer::draft_is_paged(*executor));
  ASSERT_NO_FATAL_FAILURE(run_prefix(
      *executor,
      [&] {
        return Peer::target_metrics(*executor).live_pages +
            Peer::draft_metrics(*executor).live_pages;
      },
      paged_run));
  expect_prefix_run(paged_run);
  EXPECT_EQ(paged_run.live_source, paged_run.live_plain);
  EXPECT_EQ(paged_run.a, column.a);
  EXPECT_EQ(paged_run.b_cached, column.b_cached);
  EXPECT_EQ(paged_run.follow, column.follow);
  EXPECT_EQ(executor->stats().failed_batches, 0u);
}
// A prefix capture through the DFlash executor reaches the draft cache too:
// the source's draft sequence retains from before its prompt runs until
// right after the snapshot's draft clone.
TEST(CudaPagedPrefix, DFlashCaptureRetainsTheDraftUntilItsClone) {
  SKIP_WITHOUT_PAGED_DFLASH(paged);
  rt::runtime_init();
  RefusingDraftControl control;
  auto executor = Peer::create_from_files(paged, 7, 4, 112, 16);
  ASSERT_TRUE(executor);
  control.inner = Peer::draft_control(*executor);
  Peer::set_draft_control(*executor, &control);
  {
    b::Runner runner(*executor, b::DecodeFirstScheduler::create(32, 4, 16));
    b::PrefixCache prefixes(2);
    auto source = runner.open_session_async().get();
    ASSERT_TRUE(source);
    auto capture = prefixes.capture_prompt(*source, prefix_prompt());
    generate_on(*source, prefix_prompt(), 4, &capture);
    ASSERT_TRUE(capture.collect());
    prefixes.clear();
    runner.shutdown();
  }
  ASSERT_EQ(control.retains.size(), 2u);
  EXPECT_TRUE(control.retains[0].retain);
  EXPECT_EQ(control.retains[0].clones_before, 0);
  EXPECT_FALSE(control.retains[1].retain);
  EXPECT_EQ(control.retains[1].seq, control.retains[0].seq);
  EXPECT_GE(control.retains[1].clones_before, 1);
  Peer::set_draft_control(*executor, control.inner);
}
} // namespace
