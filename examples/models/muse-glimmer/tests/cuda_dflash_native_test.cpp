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
#include <executorch/extension/llm/runner/model_metadata.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <map>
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
  static std::unique_ptr<DFlash>
  create(std::unique_ptr<Module> module, int proposals, bool draft_graphs) {
    // Capture the static drafts in CUDA graphs, as the production create does.
    cb::CudaExecutorOptions options;
    for (int n = 1; draft_graphs && n <= cuda_dflash_detail::kOwnerLimit; ++n) {
      options.additional_cuda_graph_methods.push_back(
          cuda_dflash_detail::kStaticForwardPrefix + std::to_string(n));
    }
    auto target = cb::CudaExecutor::create(
        std::move(module),
        4,
        96,
        static_cast<int>(aten::ScalarType::BFloat16),
        /*initial_capacity=*/-1,
        std::move(options));
    EXPECT_EQ(target.error(), rt::Error::Ok);
    if (!target.ok()) {
      return nullptr;
    }
    EXPECT_EQ(target.get()->vocab_size(), 256);
    EXPECT_EQ(target.get()->preferred_batch_tokens(), 32);
    auto& program = target.get()->module();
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
    auto draft = c::CacheFactory::global().build(
        executorch::backends::cuda::kCudaBackendId,
        c::kind::kBatchedCell,
        geometry,
        config);
    EXPECT_EQ(draft.error(), rt::Error::Ok);
    if (!draft.ok()) {
      return nullptr;
    }
    return std::unique_ptr<DFlash>(new DFlash(
        std::move(target.get()),
        std::move(draft.get()),
        16,
        proposals,
        static_cast<b::Token>(**mask),
        4,
        32,
        4,
        96,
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

// An independent copy of gumbel_noise's hash (dflash_token_sampler.py). The
// noise increases with the hash bits, so on uniform logits the Gumbel-max
// token is the one with the largest bits.
std::uint32_t mix32(std::uint32_t value) {
  value ^= value >> 16;
  value *= 0x85ebca6bU;
  value ^= value >> 13;
  value *= 0xc2b2ae35U;
  return value ^ (value >> 16);
}

b::Token largest_noise_token(std::uint64_t seed, std::int64_t position) {
  const auto pos = static_cast<std::uint32_t>(position);
  const std::uint32_t key = mix32(static_cast<std::uint32_t>(seed));
  const std::uint32_t low = mix32(key ^ pos);
  const std::uint32_t high = mix32(
      mix32(mix32(static_cast<std::uint32_t>(seed >> 32) ^ 0x9e3779b9U) ^ pos) +
      key);
  b::Token best = 0;
  std::uint32_t best_bits = 0;
  for (std::uint32_t token = 0; token < 256; ++token) {
    const std::uint32_t bits = mix32(mix32(low ^ token) + high);
    if (bits > best_bits) {
      best_bits = bits;
      best = token;
    }
  }
  return best;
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
  // Uniform logits for every row, so sampled tokens depend only on the noise.
  bool flat = false;
  std::map<std::string, int> calls;
  // Each verifier call's owner temperatures.
  std::map<std::string, std::vector<std::vector<float>>> temperatures;
  rt::Result<std::vector<rt::EValue>> execute(
      const std::string& name,
      const std::vector<rt::EValue>& inputs) override {
    ++calls[name];
    auto actual = Module::execute(name, inputs);
    if (!actual.ok()) {
      return actual.error();
    }
    const auto stream = executorch::extension::cuda::getCallerStream().value_or(
        cudaStreamPerThread);
    if (name == "dflash_verify" || name == "dflash_verify_gumbel") {
      // Rejection params rows start with the temperature; the Gumbel verifier
      // takes temperatures alone.
      const auto& values = inputs[2].toTensor();
      if (values.scalar_type() != aten::ScalarType::Float) {
        return rt::Error::InvalidArgument;
      }
      std::vector<float> host(values.numel());
      if (cudaMemcpyAsync(
              host.data(),
              values.const_data_ptr(),
              host.size() * sizeof(float),
              cudaMemcpyDeviceToHost,
              stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        return rt::Error::Internal;
      }
      const auto stride = values.dim() == 2 ? values.size(1) : 1;
      auto& call = temperatures[name].emplace_back();
      for (std::size_t i = 0; i < host.size(); i += stride) {
        call.push_back(host[i]);
      }
    }
    // Every target sampler.
    if (name == "sample" || name == "sample_argmax" ||
        name == "dflash_target_sample" || name == "dflash_verify_gumbel" ||
        name == "dflash_verify_argmax" || name == "dflash_verify") {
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
    std::vector<float> logits(
        static_cast<std::size_t>(rows) * 256, flat ? 0.0f : -100.0f);
    const int context = target_output_ ? 0 : inputs[1].toTensor().size(1);
    for (int row = 0; row < rows; ++row) {
      const int position = target_output_
          ? p[selector.const_data_ptr<std::int64_t>()[row]]
          : p[context + row] - 1;
      int token = static_cast<int>(prediction(position));
      if (!target_output_ && row % 16 == rejected[row / 16] + 1) {
        token += 100;
      }
      if (!flat) {
        logits[static_cast<std::size_t>(row) * 256 + token] = 100.0f;
      }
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
    int max_sessions = 2) {
  llm::MuseGlimmerBackendConfig config;
  config.backend = "cuda";
  config.model_path = dir + "/model.pte";
  config.data_path = dir + "/aoti_cuda_blob.ptd";
  config.use_dflash = n_draft.has_value();
  config.dflash_n_draft = n_draft.value_or(0);
  config.max_sessions = max_sessions;
  config.max_session_tokens = 48;
  return llm::create_muse_glimmer_backend(config);
}

// Exercise the production factory (including metadata validation) and the real
// quantized candidate selector. Compare two packed owners with target-only
// greedy decoding across repeated rounds and a sliding-window boundary.
TEST(CudaDFlash2Native, PackedGreedyMatchesTargetOnly) {
  const char* dir = std::getenv("ET_MUSE_DFLASH2_TINY_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  constexpr int kMaxProposals = 16 - 1; // Exclude the anchor.
  auto generate = [&](const std::string& fixture,
                      std::optional<int> n_draft,
                      std::vector<Tokens>& generated) {
    auto backend = create_dflash2_fixture(fixture, n_draft);
    ASSERT_TRUE(backend.ok());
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
  ASSERT_NO_FATAL_FAILURE(generate(dir, std::nullopt, expected));
  for (const int proposals : {3, 7, kMaxProposals, 0}) {
    SCOPED_TRACE(::testing::Message() << "dflash_n_draft=" << proposals);
    std::vector<Tokens> actual;
    ASSERT_NO_FATAL_FAILURE(generate(dir, proposals, actual));
    EXPECT_EQ(actual, expected);
  }
  // An artifact exported before the Gumbel samplers drafts with
  // dflash2_sample_argmax.
  for (const int proposals : {3, kMaxProposals}) {
    SCOPED_TRACE(
        ::testing::Message() << "no_gumbel dflash_n_draft=" << proposals);
    std::vector<Tokens> actual;
    ASSERT_NO_FATAL_FAILURE(
        generate(std::string(dir) + "/no_gumbel", proposals, actual));
    EXPECT_EQ(actual, expected);
  }
}

// A coupled session's tokens derive only from its seed, positions and target
// logits, so draft counts and packing, which change acceptance, must not
// change them. This fixture's logits have no near-ties across verify widths.
TEST(CudaDFlash2Native, CoupledSamplingIgnoresDraftCountAndPacking) {
  const char* dir = std::getenv("ET_MUSE_DFLASH2_TINY_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::vector<Tokens> prompts{{1, 7, 2}, {5, 2, 9, 11, 6, 4}};
  auto generate =
      [&](int n_draft, bool packed, std::vector<Tokens>& generated) {
        auto backend = create_dflash2_fixture(dir, n_draft);
        ASSERT_TRUE(backend.ok());
        auto& executor = static_cast<DFlash&>(*backend.get().executor);
        ASSERT_TRUE(executor.initialize());
        generated.assign(prompts.size(), {});
        std::vector<b::SessionId> owners;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
          auto owner = executor.open_session();
          ASSERT_TRUE(owner);
          owners.push_back(*owner);
          executor.set_sampling(*owner, {1.0f, 1.0f, 0}, 100 + i);
        }
        auto run = [&](std::vector<std::size_t> active) {
          b::BatchInput batch;
          for (const auto i : active) {
            batch.inputs.push_back(input(owners[i], 0, prompts[i]));
          }
          while (!batch.inputs.empty()) {
            b::BatchOutput out;
            ASSERT_TRUE(executor.execute(batch, out));
            b::BatchInput next;
            for (std::size_t row = 0; row < out.outputs.size(); ++row) {
              const auto owner = batch.inputs[row].sid;
              const std::size_t i = owner == owners[0] ? 0 : 1;
              ASSERT_TRUE(out.outputs[row]);
              auto& seq = generated[i];
              const auto& tokens = out.outputs[row]->tokens;
              seq.insert(seq.end(), tokens.begin(), tokens.end());
              if (seq.size() < 24) {
                next.inputs.push_back(input(
                    owner, prompts[i].size() + seq.size() - 1, {seq.back()}));
              } else {
                seq.resize(24);
              }
            }
            batch = std::move(next);
          }
        };
        if (packed) {
          ASSERT_NO_FATAL_FAILURE(run({0, 1}));
        } else {
          ASSERT_NO_FATAL_FAILURE(run({0}));
          ASSERT_NO_FATAL_FAILURE(run({1}));
        }
        EXPECT_GT(executor.stats().cycles, 0u);
      };
  std::vector<Tokens> expected;
  ASSERT_NO_FATAL_FAILURE(generate(15, true, expected));
  for (const auto& [n_draft, packed] :
       std::vector<std::pair<int, bool>>{{3, true}, {7, false}, {15, false}}) {
    SCOPED_TRACE(::testing::Message() << n_draft << (packed ? " packed" : ""));
    std::vector<Tokens> actual;
    ASSERT_NO_FATAL_FAILURE(generate(n_draft, packed, actual));
    EXPECT_EQ(actual, expected);
  }
}

TEST(CudaDFlash2Native, PackedOwnersCommitDifferentAcceptedPrefixes) {
  const char* dir = std::getenv("ET_MUSE_DFLASH2_TINY_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  auto backend = create_dflash2_fixture(std::string(dir) + "/controlled", 3);
  ASSERT_TRUE(backend.ok());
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

TEST(CudaDFlash2Native, NonFiniteScoreFailsOnlyTheScheduledBatch) {
  const char* dir = std::getenv("ET_MUSE_DFLASH2_TINY_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  auto backend = create_dflash2_fixture(std::string(dir) + "/controlled", 3, 4);
  ASSERT_TRUE(backend.ok());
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

TEST_F(CudaDFlashNative, UnfilteredSamplingCouplesVerification) {
  create();
  ASSERT_TRUE(executor_);
  // Fixture logits are one-hot by a margin no Gumbel draw crosses, so sampled
  // tokens equal the greedy ones under either verifier.
  for (const bool coupled : {true, false}) {
    SCOPED_TRACE(coupled);
    const auto sid = open();
    executor_->set_sampling(
        sid,
        coupled ? b::SamplingParams{1.0f, 1.0f, 0}
                : b::SamplingParams{0.6f, 0.9f, 0},
        7);
    seed(sid, 3);
    fixture_->rejected.fill(5);
    fixture_->calls.clear();
    b::BatchOutput preamble;
    ASSERT_TRUE(executor_->execute({{input(sid, 3, {1})}}, preamble));
    ASSERT_TRUE(preamble.outputs[0]);
    EXPECT_EQ(preamble.outputs[0]->tokens, predictions(3, 7));
    // Original DFlash proposes greedily; a coupled preamble token uses
    // dflash_target_sample.
    EXPECT_EQ(fixture_->calls["dflash_target_sample"], coupled ? 1 : 0);
    EXPECT_EQ(fixture_->calls["dflash_verify_gumbel"], coupled ? 1 : 0);
    EXPECT_EQ(fixture_->calls["dflash_verify"], coupled ? 0 : 1);
    executor_->close_session(sid);
  }
}

TEST_F(CudaDFlashNative, PackedOwnersVerifyByTheirOwnPolicy) {
  create();
  ASSERT_TRUE(executor_);
  // Each owner goes to its own policy's verifier; greedy owners use the
  // Gumbel verifier. The fixture's 32-token steps verify at most two owners
  // per slice.
  using Calls = std::vector<std::vector<float>>;
  struct Group {
    std::vector<b::SamplingParams> owners;
    Calls gumbel, rejection;
  };
  const b::SamplingParams filtered{0.8f, 0.9f, 0};
  const std::vector<Group> groups{
      {{{1.0f, 1.0f, 0}, filtered}, {{1.0f}}, {{0.8f}}},
      {{{}, {0.7f, 1.0f, 0}}, {{0.0f, 0.7f}}, {}},
      {{filtered, {}, {0.7f, 1.0f, 0}}, {{0.0f}, {0.7f}}, {{0.8f}}},
  };
  for (std::size_t group = 0; group < groups.size(); ++group) {
    SCOPED_TRACE(group);
    std::vector<b::SessionId> owners;
    b::BatchInput batch;
    for (std::size_t owner = 0; owner < groups[group].owners.size(); ++owner) {
      const int start = 3 + static_cast<int>(owner);
      owners.push_back(open());
      executor_->set_sampling(
          owners.back(), groups[group].owners[owner], start);
      seed(owners.back(), start);
      batch.inputs.push_back(input(owners.back(), start, {1}));
    }
    fixture_->rejected.fill(4);
    fixture_->calls.clear();
    fixture_->temperatures.clear();
    b::BatchOutput out;
    ASSERT_TRUE(executor_->execute(batch, out));
    for (std::size_t owner = 0; owner < owners.size(); ++owner) {
      ASSERT_TRUE(out.outputs[owner]);
      EXPECT_EQ(
          out.outputs[owner]->tokens,
          predictions(3 + static_cast<int>(owner), 6));
    }
    EXPECT_EQ(
        fixture_->temperatures["dflash_verify_gumbel"], groups[group].gumbel);
    EXPECT_EQ(fixture_->temperatures["dflash_verify"], groups[group].rejection);
    for (const auto owner : owners) {
      executor_->close_session(owner);
    }
  }
}

// The main fixture has the new method set and no_gumbel/ the old one: greedy
// verification goes through dflash_verify_gumbel or dflash_verify_argmax, and
// sampled verification through dflash_verify_gumbel or rejection sampling.
TEST_F(CudaDFlashNative, VerifierFollowsTheArtifactMethodSet) {
  for (const bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    const auto root = dir_;
    if (legacy) {
      dir_ += "/no_gumbel";
    }
    create();
    dir_ = root;
    ASSERT_TRUE(executor_);
    for (const bool sampled : {false, true}) {
      SCOPED_TRACE(sampled);
      const auto sid = open();
      executor_->set_sampling(
          sid,
          sampled ? b::SamplingParams{1.0f, 1.0f, 0} : b::SamplingParams{},
          7);
      seed(sid, 3);
      fixture_->rejected.fill(5);
      fixture_->calls.clear();
      b::BatchOutput out;
      ASSERT_TRUE(executor_->execute({{input(sid, 3, {1})}}, out));
      ASSERT_TRUE(out.outputs[0]);
      EXPECT_EQ(out.outputs[0]->tokens, predictions(3, 7));
      EXPECT_EQ(
          fixture_->calls["dflash_target_sample"], !legacy && sampled ? 1 : 0);
      EXPECT_EQ(fixture_->calls["dflash_verify_gumbel"], legacy ? 0 : 1);
      EXPECT_EQ(
          fixture_->calls["dflash_verify_argmax"], legacy && !sampled ? 1 : 0);
      EXPECT_EQ(fixture_->calls["dflash_verify"], legacy && sampled ? 1 : 0);
      executor_->close_session(sid);
    }
  }
}

TEST_F(CudaDFlashNative, CoupledTargetTokensFollowEachPositionNoise) {
  create();
  ASSERT_TRUE(executor_);
  // A second owner at another position, whose seed is negative as int64.
  const std::array<std::uint64_t, 2> seeds{11, 0x9e3779b97f4a7c15ULL};
  const std::array<int, 2> starts{3, 5};
  std::array<b::SessionId, 2> owners;
  for (int owner = 0; owner < 2; ++owner) {
    owners[owner] = open();
    executor_->set_sampling(owners[owner], {1.0f, 1.0f, 0}, seeds[owner]);
    seed(owners[owner], starts[owner]);
  }
  // On identical uniform logits, each emitted token is the one whose noise is
  // largest at its position, whatever the greedy draft proposed.
  fixture_->flat = true;
  b::BatchOutput out;
  ASSERT_TRUE(executor_->execute(
      {{input(owners[0], starts[0], {1}), input(owners[1], starts[1], {1})}},
      out));
  for (int owner = 0; owner < 2; ++owner) {
    ASSERT_TRUE(out.outputs[owner]);
    const auto& tokens = out.outputs[owner]->tokens;
    // The greedy proposal (token 0) is rejected at the first row.
    ASSERT_EQ(tokens.size(), 2);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      EXPECT_EQ(
          tokens[i], largest_noise_token(seeds[owner], starts[owner] + 1 + i));
    }
  }
}

// A filtered owner packed with a coupled one keeps its own sampler for the
// token after the prompt.
TEST_F(CudaDFlashNative, PackedPreambleKeepsEachOwnersSampler) {
  create();
  ASSERT_TRUE(executor_);
  const b::SamplingParams filtered{0.8f, 0.9f, 0};
  fixture_->flat = true;
  auto first_token = [&](bool packed) {
    std::vector<b::SessionId> owners;
    b::BatchInput batch;
    if (packed) {
      owners.push_back(open());
      executor_->set_sampling(owners.back(), {1.0f, 1.0f, 0}, 11);
      seed(owners.back(), 3);
      batch.inputs.push_back(input(owners.back(), 3, {1}));
    }
    owners.push_back(open());
    executor_->set_sampling(owners.back(), filtered, 4);
    seed(owners.back(), 3);
    batch.inputs.push_back(input(owners.back(), 3, {1}));
    b::BatchOutput out;
    EXPECT_TRUE(executor_->execute(batch, out));
    std::vector<b::Token> tokens;
    for (const auto& output : out.outputs) {
      tokens.push_back(output ? output->tokens.front() : -1);
    }
    for (const auto owner : owners) {
      executor_->close_session(owner);
    }
    return tokens;
  };
  const auto alone = first_token(false);
  const auto packed = first_token(true);
  ASSERT_EQ(packed.size(), 2);
  EXPECT_EQ(packed[0], largest_noise_token(11, 4));
  EXPECT_EQ(packed[1], alone[0]);
}

TEST_F(CudaDFlashNative, CoupledTargetSamplerFailureFailsTheBatch) {
  create();
  ASSERT_TRUE(executor_);
  const auto sid = open();
  executor_->set_sampling(sid, {1.0f, 1.0f, 0}, 7);
  seed(sid, 3);
  fixture_->calls.clear();
  fixture_->fail_target_sampler = true;
  b::BatchOutput out;
  EXPECT_FALSE(executor_->execute({{input(sid, 3, {1})}}, out));
  EXPECT_FALSE(out.outputs[0]);
  EXPECT_EQ(fixture_->calls["dflash_target_sample"], 1);
  EXPECT_EQ(executor_->stats().failed_batches, 1);
  EXPECT_TRUE(Peer::poisoned(*executor_, sid));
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

// The production adapter captures draft_forward_{N} in CUDA graphs; on real
// outputs those replays must decode exactly as the eager static drafts do.
TEST_F(CudaDFlashNative, CapturedStaticDraftsMatchEager) {
  auto run = [&](bool draft_graphs) {
    std::vector<Tokens> emitted;
    // The graph method list is a process-wide backend option set at load.
    executor_.reset();
    create(/*deterministic=*/false, /*proposals=*/15, draft_graphs);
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
} // namespace
