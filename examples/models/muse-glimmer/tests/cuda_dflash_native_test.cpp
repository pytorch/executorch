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
#include <executorch/examples/models/muse-glimmer/runtime/model_embeddings.h>
#include <executorch/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.h>
#include <executorch/examples/models/muse-glimmer/vision/preprocess.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/llm/runner/model_metadata.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#include <unistd.h>

namespace llm = executorch::extension::llm;
namespace b = llm::batching;
namespace cb = executorch::backends::cuda::batching;
namespace c = llm::cache;
namespace rt = executorch::runtime;
namespace aten = executorch::aten;
namespace muse_glimmer_vision = executorch::examples::muse_glimmer_vision;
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
          std::chrono::milliseconds{0}) {
    // Capture the static drafts in CUDA graphs, as the production create does.
    cb::CudaExecutorOptions options;
    for (int n = 1; draft_graphs && n <= cuda_dflash_detail::kOwnerLimit; ++n) {
      options.additional_cuda_graph_methods.push_back(
          cuda_dflash_detail::kStaticForwardPrefix + std::to_string(n));
    }
    auto target = cb::CudaExecutor::create(
        std::move(module),
        max_sessions,
        96,
        static_cast<int>(aten::ScalarType::BFloat16),
        /*initial_capacity=*/512,
        std::move(options),
        column_compaction_delay);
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
    auto draft = c::CacheFactory::global().build(
        executorch::backends::cuda::kCudaBackendId,
        *sequence_count ? c::kind::kBatchedSequence : c::kind::kBatchedCell,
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
        max_sessions,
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
  static std::size_t hidden_capacity(DFlash& executor, b::SessionId sid) {
    return executor.sessions_.at(sid).hidden.capacity();
  }
  static std::vector<std::uint8_t> hidden(DFlash& executor, b::SessionId sid) {
    const auto& rows = executor.sessions_.at(sid).hidden;
    std::vector<std::uint8_t> bytes(rows.rows() * rows.row_bytes());
    if (!bytes.empty()) {
      EXPECT_EQ(
          cudaMemcpy(
              bytes.data(), rows.data(), bytes.size(), cudaMemcpyDeviceToHost),
          cudaSuccess);
    }
    return bytes;
  }
  // Programs exported before the draft read its inputs from device memory.
  static bool host_draft_inputs(DFlash& executor) {
    return !executor.draft_device_inputs_[1];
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
    EXPECT_EQ(state.hidden.rows(), expected - draft);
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
  static rt::Error compact_target(DFlash& executor) {
    return executor.target_->compact_kv_columns(0);
  }
  static auto dflash2_draft_outputs(DFlash& executor) {
    return executor.target_->module().get_outputs(cuda_dflash_detail::kForward);
  }
  static c::BatchControl& draft_control(DFlash& executor) {
    return *executor.draft_ctl_;
  }
  static std::array<int, 2> poll_idle_compaction(
      DFlash& executor,
      bool succeeds) {
    std::array<int, 2> attempts{};
    executor.idle_compaction_.poll(
        [&] {
          ++attempts[0];
          return succeeds;
        },
        [&] {
          ++attempts[1];
          return succeeds;
        });
    return attempts;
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
// Hidden row p has finite BF16 values with bits 0x3c00 + 8*(p%128) + column%8.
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
      const std::uint16_t bits =
          0x3c00 + 8 * ((start + row) % 128) + column % 8;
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

// An independent copy of gumbel_noise's hash
// (extension/llm/batching/sampler.py). The noise increases with the hash bits,
// so on uniform logits the Gumbel-max token is the one with the largest bits.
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
  bool require_finite_logits = false;
  std::vector<std::vector<float>> observed_logits;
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
    // Newer programs read the draft inputs from device memory.
    std::vector<std::int64_t> host_positions(positions.numel());
    if (cudaMemcpy(
            host_positions.data(),
            positions.const_data_ptr(),
            positions.nbytes(),
            cudaMemcpyDefault) != cudaSuccess) {
      return rt::Error::Internal;
    }
    const auto* p = host_positions.data();
    const auto& tokens = inputs[0].toTensor();
    const int width = tokens.size(1);
    const auto& selector = inputs[target_output_ ? 2 : 0].toTensor();
    // Draft tokens are [owners, block]; every draft query row returns logits.
    const int rows = target_output_ ? selector.numel() : tokens.numel();
    std::vector<float> logits(
        static_cast<std::size_t>(rows) * 256, flat ? 0.0f : -100.0f);
    const int context = target_output_ ? 0 : inputs[1].toTensor().size(1);
    if (!target_output_) {
      // kv_order lists each owner's context rows, which must be the target's
      // rows at their positions and end where the owner's block starts, then
      // that block. Static padding rows follow the last block and are zero.
      const auto& hidden = inputs[1].toTensor();
      const auto& order = inputs[3].toTensor();
      std::vector<std::uint8_t> read(hidden.nbytes());
      std::vector<std::int64_t> kv(order.numel());
      if (cudaMemcpy(
              read.data(),
              hidden.const_data_ptr(),
              hidden.nbytes(),
              cudaMemcpyDefault) != cudaSuccess ||
          cudaMemcpy(
              kv.data(),
              order.const_data_ptr(),
              order.nbytes(),
              cudaMemcpyDefault) != cudaSuccess) {
        return rt::Error::Internal;
      }
      int next = 0, owned = 0, queries = 0;
      for (const auto index : kv) {
        if (index >= context) {
          if (owned && p[index] != p[next - 1] + 1) {
            ADD_FAILURE() << name << ": context ends at " << p[next - 1]
                          << " but its block starts at " << p[index];
            return rt::Error::Internal;
          }
          owned = 0;
          ++queries;
          continue;
        }
        const bool padding = queries == rows;
        const auto expected =
            padding ? std::vector<std::uint8_t>(256) : hidden_rows(p[index], 1);
        if (index != next++ ||
            (!padding && owned++ && p[index] != p[index - 1] + 1) ||
            !std::equal(
                expected.begin(), expected.end(), read.data() + index * 256)) {
          ADD_FAILURE() << name << " read a wrong hidden row " << index;
          return rt::Error::Internal;
        }
      }
      if (next != context) {
        ADD_FAILURE() << name << " has " << context << " hidden rows, " << next
                      << " in kv_order";
        return rt::Error::Internal;
      }
    }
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

// Fixture directories exported before the Gumbel samplers lack them.
bool has_gumbel(const std::string& dir) {
  const auto names = Module(dir + "/model.pte").method_names();
  return names.ok() && names->count("dflash_verify_gumbel");
}

class CudaDFlashNative : public ::testing::Test {
 protected:
  virtual const char* fixture_env() const {
    return "ET_MUSE_DFLASH_TINY_DIR";
  }
  void SetUp() override {
    const char* dir = std::getenv(fixture_env());
    if (!dir || !*dir) {
      GTEST_SKIP() << "Set " << fixture_env()
                   << " to the output of "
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

// ET_MUSE_DFLASH_NEAR_TIE_GAP may not exceed this many standard deviations of a
// logit row.
constexpr double kMaxNearTieGap = 0.1;
// export_cuda_dflash_tiny.py --nvfp4-target writes this file into its fixture.
constexpr char kNVFP4TargetMarker[] = "nvfp4_target";

// The near-tie allowance of expect_target_only_tokens: the value of
// ET_MUSE_DFLASH_NEAR_TIE_GAP, which must lie in (0, kMaxNearTieGap], for an
// NVFP4-target fixture. Elsewhere nullopt: the tokens must match.
std::optional<double> near_tie_gap(const std::string& dir) {
  const char* value = std::getenv("ET_MUSE_DFLASH_NEAR_TIE_GAP");
  if (!value || !*value) {
    return std::nullopt;
  }
  char* end = nullptr;
  const double gap = std::strtod(value, &end);
  if (end == value || *end != '\0' || !std::isfinite(gap) || gap <= 0 ||
      gap > kMaxNearTieGap) {
    ADD_FAILURE() << "ET_MUSE_DFLASH_NEAR_TIE_GAP=" << value
                  << " is not a number in (0, " << kMaxNearTieGap << "]";
    return std::nullopt;
  }
  if (dir.empty() || !std::ifstream(dir + "/" + kNVFP4TargetMarker)) {
    return std::nullopt;
  }
  return gap;
}

// Where `other` ranks in a logit row whose greedy token is `winner`, and their
// gap in standard deviations of the row.
struct NearTie {
  bool winner_first;
  bool other_second;
  double gap;
};

NearTie
near_tie(const std::vector<float>& row, b::Token winner, b::Token other) {
  const double mean = std::accumulate(row.begin(), row.end(), 0.0) / row.size();
  double variance = 0;
  for (const float value : row) {
    variance += (value - mean) * (value - mean);
  }
  auto above = [&](b::Token token) {
    return std::count_if(row.begin(), row.end(), [&](float value) {
      return value > row[token];
    });
  };
  return {
      above(winner) == 0,
      other != winner && above(other) <= 1,
      (row[winner] - row[other]) / std::sqrt(variance / row.size())};
}

// Session k's logits by generated index: rows[k][g] sampled its g-th token.
using LogitRows = std::vector<std::vector<std::vector<float>>>;

// Target-only greedy decoding that keeps the logits it samples. Each batch
// runs through execute_raw packed as CudaExecutor::execute packs it (inputs in
// order, each selecting its last row) and is sampled by argmax_rows, as execute
// samples greedy sessions, so a run issues the forwards of the session API's
// target-only run. The k-th session opened takes forced[k][g] as its g-th
// generated token while g < forced[k].size(), and the greedy token after.
class RecordingTargetOnly final : public b::Executor {
 public:
  RecordingTargetOnly(
      cb::CudaExecutor& target,
      const std::vector<Tokens>& prompts,
      const std::vector<Tokens>& forced)
      : rows(prompts.size()),
        target_(target),
        prompts_(prompts),
        forced_(forced) {
    forced_.resize(prompts.size());
  }
  std::size_t preferred_batch_tokens() const override {
    return target_.preferred_batch_tokens();
  }
  std::optional<b::SessionId> open_session() override {
    if (opened_ == prompts_.size()) {
      return std::nullopt;
    }
    const auto seq = target_.cache_control().seq_new();
    if (!seq) {
      return std::nullopt;
    }
    sessions_[next_] = {*seq, opened_++};
    return next_++;
  }
  void close_session(b::SessionId sid) override {
    const auto it = sessions_.find(sid);
    if (it != sessions_.end()) {
      target_.cache_control().seq_rm(it->second.seq);
      sessions_.erase(it);
    }
  }
  void set_sampling(
      b::SessionId,
      const b::SamplingParams&,
      std::optional<std::uint64_t>) override {}
  bool execute(const b::BatchInput& batch, b::BatchOutput& out) override {
    out.outputs.clear();
    out.outputs.resize(batch.inputs.size());
    cb::RawTargetStep step;
    for (const auto& input : batch.inputs) {
      const auto it = sessions_.find(input.sid);
      const auto* tokens = std::get_if<b::TokenInputPtr>(&input.payload);
      if (it == sessions_.end() || !tokens || !*tokens) {
        return false;
      }
      for (std::size_t i = 0; i < input.size; ++i) {
        step.tokens.push_back((**tokens)[input.offset + i]);
        step.positions.push_back(input.position + input.offset + i);
        step.seq_ids.push_back(it->second.seq);
      }
      step.logit_indices.push_back(
          input.produce_output
              ? static_cast<std::int64_t>(step.tokens.size()) - 1
              : -1);
    }
    const auto vocab = static_cast<std::size_t>(target_.vocab_size());
    return target_.execute_raw(step, [&](const cb::RawTargetOutput& result) {
      const auto& inputs = result.selected_indices;
      if (inputs.empty()) {
        return true;
      }
      const auto& logits = result.logits;
      if (logits.scalar_type() != aten::ScalarType::Float ||
          logits.device_type() != aten::DeviceType::CUDA) {
        return false;
      }
      // The logits are borrowed until another method runs, and argmax_rows
      // runs sample_argmax: copy the scores that pick the token first.
      std::vector<float> host(inputs.size() * vocab);
      if (cudaDeviceSynchronize() != cudaSuccess ||
          cudaMemcpy(
              host.data(),
              logits.const_data_ptr<float>(),
              host.size() * sizeof(float),
              cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
      }
      const auto greedy = target_.argmax_rows(logits, inputs.size());
      if (!greedy) {
        return false;
      }
      for (std::size_t r = 0; r < inputs.size(); ++r) {
        const auto& input = batch.inputs[inputs[r]];
        const auto& session = sessions_.at(input.sid);
        const auto g = input.position + input.offset + input.size -
            prompts_[session.index].size();
        std::vector<float> row(
            host.begin() + r * vocab, host.begin() + (r + 1) * vocab);
        if (!std::all_of(row.begin(), row.end(), [](float value) {
              return std::isfinite(value);
            })) {
          ADD_FAILURE() << "Non-finite target logits for session "
                        << session.index << " token " << g;
          return false;
        }
        const auto token = (*greedy)[r];
        if (token >= row.size() ||
            row[token] != *std::max_element(row.begin(), row.end())) {
          ADD_FAILURE() << "The greedy token of session " << session.index
                        << " token " << g << " is not the top of its logits";
          return false;
        }
        auto& session_rows = rows[session.index];
        session_rows.resize(std::max(session_rows.size(), g + 1));
        session_rows[g] = std::move(row);
        const auto& forced = forced_[session.index];
        out.outputs[inputs[r]] =
            b::Output{input.sid, {g < forced.size() ? forced[g] : token}};
      }
      return true;
    });
  }

  LogitRows rows;

 private:
  struct Session {
    std::int32_t seq;
    std::size_t index;
  };
  cb::CudaExecutor& target_;
  const std::vector<Tokens>& prompts_;
  std::vector<Tokens> forced_;
  std::map<b::SessionId, Session> sessions_;
  b::SessionId next_ = 1;
  std::size_t opened_ = 0;
};

// The target-only greedy decoding a test compares DFlash runs with: `run`
// creates the target-only executor for fixture `dir`, drives it as the test
// drives its own target-only run, `forced` as above, and returns the tokens.
struct TargetOnlyReference {
  std::string dir;
  std::function<void(
      const std::vector<Tokens>& forced,
      std::vector<Tokens>& tokens,
      LogitRows& rows)>
      run;
  // The unforced run, recorded once.
  std::optional<std::pair<std::vector<Tokens>, LogitRows>> unforced{};
};

// DFlash greedy decoding must commit the target-only greedy tokens. With
// ET_MUSE_DFLASH_NEAR_TIE_GAP=<g> (see near_tie_gap), a sequence may leave them
// once, after matching every earlier token, where the target-only run's own
// logit row there ranks the DFlash token second, less than g standard
// deviations below its greedy token: decode-shaped and multi-row target steps
// run different kernels, which accumulate in different orders on every GPU,
// so such near-ties of a random NVFP4 model can flip. The rest of that sequence
// must then equal target-only greedy decoding teacher-forced on the DFlash
// tokens up to and including the flip, which repeats the target-only run's
// forwards over the DFlash prefix.
void expect_target_only_tokens(
    TargetOnlyReference* reference,
    const std::vector<Tokens>& actual,
    const std::vector<Tokens>& expected) {
  const auto gap_bound =
      reference ? near_tie_gap(reference->dir) : std::nullopt;
  if (!gap_bound) {
    EXPECT_EQ(actual, expected);
    return;
  }
  if (!reference->unforced) {
    std::pair<std::vector<Tokens>, LogitRows> recorded;
    ASSERT_NO_FATAL_FAILURE(
        reference->run({}, recorded.first, recorded.second));
    // The recorded rows are those that chose the expected tokens.
    ASSERT_EQ(recorded.first, expected);
    reference->unforced = std::move(recorded);
  }
  const auto& rows = reference->unforced->second;
  ASSERT_EQ(actual.size(), expected.size());
  std::vector<Tokens> forced(actual.size());
  bool flipped = false;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    SCOPED_TRACE(::testing::Message() << "sequence " << i);
    ASSERT_EQ(actual[i].size(), expected[i].size());
    const auto at = static_cast<std::size_t>(
        std::mismatch(actual[i].begin(), actual[i].end(), expected[i].begin())
            .first -
        actual[i].begin());
    if (at == actual[i].size()) {
      continue;
    }
    ASSERT_LT(at, rows[i].size());
    const auto tie = near_tie(rows[i][at], expected[i][at], actual[i][at]);
    std::cout << "near-tie: sequence " << i << " token " << at << " took "
              << actual[i][at] << " for " << expected[i][at] << ", gap "
              << tie.gap << " standard deviations\n";
    EXPECT_TRUE(tie.winner_first);
    EXPECT_TRUE(tie.other_second)
        << "the target-only row does not rank " << actual[i][at] << " second";
    EXPECT_LT(tie.gap, *gap_bound);
    forced[i].assign(actual[i].begin(), actual[i].begin() + at + 1);
    flipped = true;
  }
  if (!flipped) {
    return;
  }
  std::vector<Tokens> anchored;
  LogitRows anchored_rows;
  ASSERT_NO_FATAL_FAILURE(reference->run(forced, anchored, anchored_rows));
  EXPECT_EQ(actual, anchored)
      << "DFlash left target-only decoding teacher-forced on its own prefix";
}

TEST(CudaDFlashNearTie, RanksTheDFlashTokenInTheTargetOnlyRow) {
  const std::vector<float> row{0.0f, 2.0f, 1.9f, 1.95f, -1.0f, 0.5f};
  const auto tie = near_tie(row, 1, 3);
  EXPECT_TRUE(tie.winner_first);
  EXPECT_TRUE(tie.other_second);
  EXPECT_GT(tie.gap, 0.0);
  EXPECT_LT(tie.gap, 0.1);
  EXPECT_FALSE(near_tie(row, 1, 2).other_second);
  EXPECT_FALSE(near_tie(row, 1, 1).other_second);
  EXPECT_FALSE(near_tie(row, 3, 1).winner_first);
}

TEST(CudaDFlashNearTie, AcceptsOnlyABoundedGapForAnNVFP4Fixture) {
  const char* name = "ET_MUSE_DFLASH_NEAR_TIE_GAP";
  const char* inherited = std::getenv(name);
  const std::optional<std::string> saved =
      inherited ? std::optional<std::string>(inherited) : std::nullopt;
  for (const char* value : {"0", "-0.05", "0.2", "nan", "inf", "0,1", "gap"}) {
    SCOPED_TRACE(value);
    ASSERT_EQ(setenv(name, value, 1), 0);
    EXPECT_NONFATAL_FAILURE(near_tie_gap("unused"), "is not a number in");
  }
  // A valid value applies only to a fixture marked as an NVFP4 target.
  ASSERT_EQ(setenv(name, "0.1", 1), 0);
  EXPECT_EQ(near_tie_gap(""), std::nullopt);
  EXPECT_EQ(near_tie_gap("/nonexistent"), std::nullopt);
  char marked[] = "/tmp/near_tie_XXXXXX";
  ASSERT_NE(mkdtemp(marked), nullptr);
  const auto marker = std::string(marked) + "/" + kNVFP4TargetMarker;
  std::ofstream(marker).put('\n');
  EXPECT_EQ(near_tie_gap(marked), 0.1);
  std::remove(marker.c_str());
  rmdir(marked);
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_EQ(near_tie_gap("/nonexistent"), std::nullopt);
  if (saved) {
    setenv(name, saved->c_str(), 1);
  }
}

struct FixtureImage {
  const char* reference;
  std::vector<std::uint8_t> rgb;
  int32_t width;
  int32_t height;
  int64_t soft_tokens;
};

// 2x4 patches in one attention window, and 2x34 and 34x2 patches across two
// windows of 64 and 4 patches, side by side and stacked.
std::vector<FixtureImage> fixture_images() {
  std::vector<std::uint8_t> pattern(476 * 28 * 3);
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = static_cast<std::uint8_t>(i * 37 % 256);
  }
  return {
      {"vision_reference",
       std::vector<std::uint8_t>(56 * 28 * 3, 127),
       56,
       28,
       2},
      {"vision_reference_wide", pattern, 476, 28, 17},
      {"vision_reference_tall", pattern, 28, 476, 17},
  };
}

std::vector<float> from_bf16(const std::vector<std::uint16_t>& bits) {
  std::vector<float> values(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    values[i] = aten::BFloat16(bits[i], aten::BFloat16::from_bits());
  }
  return values;
}

// The RMS of `actual - expected` relative to that of `expected`; infinite if
// either holds a non-finite value or `expected` is all zeros.
double relative_rms(
    const std::vector<float>& actual,
    const std::vector<float>& expected) {
  if (actual.size() != expected.size()) {
    return INFINITY;
  }
  double error = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
      return INFINITY;
    }
    const double delta = actual[i] - expected[i];
    error += delta * delta;
    norm += static_cast<double>(expected[i]) * expected[i];
  }
  return norm > 0.0 ? std::sqrt(error / norm) : INFINITY;
}

// The vision encoder of the program in `dir` against the eager encoder's
// outputs, which the fixture export wrote to `references`.
void check_8da4w_encoder(
    const std::string& dir,
    const std::string& references,
    int64_t hidden_dim,
    int64_t max_image_tokens) {
  Module module(
      dir + "/model.pte",
      std::vector<std::string>{dir + "/aoti_cuda_blob.ptd"});
  std::mutex mutex;
  llm::MuseGlimmerVisionRuntimeConfig vision_config;
  vision_config.module = &module;
  vision_config.execution_mutex = &mutex;
  vision_config.pos_embed_path = dir + "/pos_embed.bin";
  vision_config.expected_hidden_dim = hidden_dim;
  vision_config.max_image_tokens = max_image_tokens;
  llm::MuseGlimmerVisionRuntime vision(vision_config);
  for (const auto& image : fixture_images()) {
    SCOPED_TRACE(image.reference);
    const auto actual = vision.prepare_decoded_image(
        image.rgb.data(), image.width, image.height);
    ASSERT_TRUE(actual.ok());
    ASSERT_EQ(actual->num_soft_tokens, image.soft_tokens);
    ASSERT_EQ(
        actual->embeddings.size(),
        static_cast<size_t>(image.soft_tokens * hidden_dim));
    std::vector<float> expected(actual->embeddings.size());
    std::ifstream reference(
        references + "/" + image.reference + ".bin", std::ios::binary);
    ASSERT_TRUE(reference.read(
        reinterpret_cast<char*>(expected.data()),
        expected.size() * sizeof(float)));
    // Allow BF16 differences from compiler scheduling and accumulation order.
    EXPECT_LT(relative_rms(from_bf16(actual->embeddings), expected), 0.05);
  }
}

void run_8da4w_image_fixture(
    const std::string& dir,
    bool use_dflash,
    bool device_embeddings) {
  llm::MuseGlimmerBackendConfig config;
  config.backend = "cuda";
  config.model_path = dir + "/model.pte";
  config.data_path = dir + "/aoti_cuda_blob.ptd";
  config.pos_embed_path = dir + "/pos_embed.bin";
  config.max_sessions = 1;
  config.max_session_tokens = 48;
  config.max_vision_patches = 128;
  config.use_dflash = use_dflash;
  config.dflash_n_draft = use_dflash ? 3 : 0;
  auto backend = llm::create_muse_glimmer_backend(config);
  ASSERT_TRUE(backend.ok()) << "error=" << static_cast<int>(backend.error());
  auto& executor = *backend->executor;
  if (!use_dflash) {
    EXPECT_EQ(
        static_cast<cb::CudaExecutor&>(executor).embeds_on_device(),
        device_embeddings);
  }
  ASSERT_TRUE(executor.initialize());
  const auto sid = executor.open_session();
  ASSERT_TRUE(sid);
  executor.set_sampling(*sid, {}, 0);

  const auto& spec = backend->preparation;
  ASSERT_TRUE(spec && spec->has_vision);
  constexpr int kWidth = 56;
  constexpr int kHeight = 28;
  const auto grid =
      llm::muse_glimmer_image_grid(kWidth, kHeight, spec->max_soft_tokens);
  ASSERT_TRUE(grid.ok());
  ASSERT_EQ(grid->soft_tokens, 2);
  llm::MuseGlimmerRGBImage image{
      std::vector<std::uint8_t>(kWidth * kHeight * 3, 127), kWidth, kHeight};
  if (!use_dflash) {
    ASSERT_NO_FATAL_FAILURE(
        check_8da4w_encoder(dir, dir, spec->hidden_dim, spec->max_soft_tokens));
  }
  b::PreparedInputPtr prompt = std::make_shared<llm::MuseGlimmerPreparedInput>(
      spec,
      Tokens{
          spec->bos_id,
          spec->image_start_id,
          spec->patch_id,
          spec->patch_id,
          spec->image_end_id,
          11},
      std::move(image),
      *grid,
      llm::MuseGlimmerImageSpan{2, 2});
  ASSERT_TRUE(executor.accepts(*prompt));
  ASSERT_LT(prompt->size(), executor.preferred_batch_tokens());

  b::BatchOutput prefilled;
  ASSERT_TRUE(executor.execute(
      {{{*sid, true, 0, prompt->size(), prompt, 0}}}, prefilled));
  ASSERT_EQ(prefilled.outputs.size(), 1);
  ASSERT_TRUE(prefilled.outputs[0]);
  const auto& tokens = prefilled.outputs[0]->tokens;
  ASSERT_FALSE(tokens.empty());
  const auto before_decode = use_dflash ? static_cast<DFlash&>(executor).stats()
                                        : llm::CudaDFlashStats{};
  if (use_dflash) {
    EXPECT_EQ(
        before_decode.embedded_rows_device,
        device_embeddings ? prompt->size() : 0);
    EXPECT_EQ(
        before_decode.embedded_rows_host,
        device_embeddings ? 0 : prompt->size());
    // The image step's taps reach the drafter on the device.
    EXPECT_GT(before_decode.hidden_rows_d2d, 0u);
    EXPECT_EQ(before_decode.hidden_rows_h2d, 0u);
  }

  // Feed back the final, uncommitted prediction at the exact cached frontier.
  b::BatchOutput decoded;
  ASSERT_TRUE(executor.execute(
      {{input(*sid, prompt->size() + tokens.size() - 1, {tokens.back()})}},
      decoded));
  ASSERT_EQ(decoded.outputs.size(), 1);
  ASSERT_TRUE(decoded.outputs[0]);
  ASSERT_FALSE(decoded.outputs[0]->tokens.empty());
  for (const auto token : decoded.outputs[0]->tokens) {
    EXPECT_LT(token, static_cast<b::Token>(spec->vocab_size));
  }
  if (use_dflash) {
    const auto stats = static_cast<DFlash&>(executor).stats();
    EXPECT_EQ(
        stats.pending_decode_batches, before_decode.pending_decode_batches + 1);
    EXPECT_GT(stats.draft_forwards, before_decode.draft_forwards);
    EXPECT_GT(stats.cycles, before_decode.cycles);
  } else {
    const auto methods =
        static_cast<cb::CudaExecutor&>(executor).method_calls();
    for (const auto* name : {cb::kEmbeddingsMethod, "forward_1"}) {
      bool ran = false;
      for (const auto& method : methods) {
        ran |= method.name == name && method.calls > 0;
      }
      EXPECT_TRUE(ran) << name;
    }
  }
  executor.close_session(*sid);
}

TEST(Cuda8da4wVision, SoloImagePrefillAndDecode) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  ASSERT_NO_FATAL_FAILURE(
      run_8da4w_image_fixture(std::string(dir) + "/solo", false, true));
}

TEST(Cuda8da4wVision, DenseMaskEncoderStillRuns) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  const std::string solo = std::string(dir) + "/solo";
  Module module(
      solo + "/model.pte",
      std::vector<std::string>{solo + "/aoti_cuda_blob.ptd"});
  const auto hidden = module.get("get_vision_hidden_size");
  ASSERT_TRUE(hidden.ok());
  const std::string masks = solo + "/vision_masks";
  Module masks_module(
      masks + "/model.pte",
      std::vector<std::string>{masks + "/aoti_cuda_blob.ptd"});
  const auto soft_tokens = llm::muse_glimmer_abi::check_vision_abi(
      masks_module,
      static_cast<int32_t>(hidden->toInt()),
      aten::ScalarType::BFloat16,
      /*max_patches=*/128,
      executorch::backends::cuda::kCudaBackendId);
  ASSERT_TRUE(soft_tokens.ok());
  ASSERT_NO_FATAL_FAILURE(
      check_8da4w_encoder(masks, solo, hidden->toInt(), *soft_tokens));
}

TEST(Cuda8da4wVision, InvalidImagesFailBeforeTheEncoder) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  const std::string solo = std::string(dir) + "/solo";
  Module module(
      solo + "/model.pte",
      std::vector<std::string>{solo + "/aoti_cuda_blob.ptd"});
  const auto hidden = module.get("get_vision_hidden_size");
  ASSERT_TRUE(hidden.ok());
  std::mutex mutex;
  llm::MuseGlimmerVisionRuntimeConfig config;
  config.module = &module;
  config.execution_mutex = &mutex;
  config.pos_embed_path = solo + "/pos_embed.bin";
  config.expected_hidden_dim = hidden->toInt();
  config.max_image_dimension = 2;
  config.max_image_pixels = 2;
  llm::MuseGlimmerVisionRuntime vision(config);
  EXPECT_EQ(
      vision.prepare_decoded_image(nullptr, 1, 1).error(),
      rt::Error::InvalidArgument);
  const std::uint8_t rgb[12] = {};
  for (const auto& [width, height] :
       std::vector<std::pair<int32_t, int32_t>>{{0, 1}, {3, 1}, {2, 2}}) {
    EXPECT_EQ(
        vision.prepare_decoded_image(rgb, width, height).error(),
        rt::Error::InvalidArgument)
        << width << "x" << height;
  }
}

TEST(Cuda8da4wVision, PreprocessingMatchesPython) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  const std::string solo = std::string(dir) + "/solo";
  const auto table =
      muse_glimmer_vision::load_pos_embed_table(solo + "/pos_embed.bin");
  auto images = fixture_images();
  // A 34x66 grid, whose windows split in both directions.
  std::vector<std::uint8_t> pattern(924 * 476 * 3);
  for (size_t i = 0; i < pattern.size(); ++i) {
    pattern[i] = static_cast<std::uint8_t>(i * 37 % 256);
  }
  images.push_back({"vision_reference_split", pattern, 924, 476, 561});
  for (const auto& image : images) {
    SCOPED_TRACE(image.reference);
    const auto ranges = muse_glimmer_vision::preprocess_image(
        image.rgb.data(),
        image.width,
        image.height,
        table,
        image.soft_tokens,
        /*dense_masks=*/false);
    const auto masks = muse_glimmer_vision::preprocess_image(
        image.rgb.data(),
        image.width,
        image.height,
        table,
        image.soft_tokens,
        /*dense_masks=*/true);
    ASSERT_EQ(ranges.num_soft_tokens, image.soft_tokens);
    ASSERT_EQ(ranges.global_mask, nullptr);
    ASSERT_EQ(ranges.sparse_mask, nullptr);
    const int64_t p = ranges.num_patches;
    ASSERT_EQ(masks.num_patches, p);
    const auto expect_reference = [&](const std::string& field,
                                      const auto* actual,
                                      size_t count) {
      using T = std::remove_cv_t<std::remove_pointer_t<decltype(actual)>>;
      std::vector<T> expected(count);
      std::ifstream reference(
          solo + "/" + image.reference + "_" + field + ".bin",
          std::ios::binary);
      ASSERT_TRUE(reference.read(
          reinterpret_cast<char*>(expected.data()), count * sizeof(T)))
          << field;
      ASSERT_EQ(reference.peek(), std::ifstream::traits_type::eof()) << field;
      EXPECT_EQ(std::vector<T>(actual, actual + count), expected) << field;
    };
    for (const auto* inputs : {&ranges, &masks}) {
      expect_reference(
          "key_ranges", inputs->key_ranges->const_data_ptr<int32_t>(), 2 * p);
      expect_reference(
          "sparse_perm", inputs->sparse_perm->const_data_ptr<int64_t>(), p);
      expect_reference(
          "inv_perm", inputs->inv_perm->const_data_ptr<int64_t>(), p);
      expect_reference(
          "pixel_perm", inputs->pixel_perm->const_data_ptr<int64_t>(), p);
    }
    const auto* kr = ranges.key_ranges->const_data_ptr<int32_t>();
    const auto* global = masks.global_mask->const_data_ptr<bool>();
    const auto* sparse = masks.sparse_mask->const_data_ptr<bool>();
    ASSERT_EQ(masks.global_mask->numel(), p * p);
    ASSERT_EQ(masks.sparse_mask->numel(), p * p);
    EXPECT_TRUE(std::all_of(global, global + p * p, [](bool v) { return v; }));
    for (int64_t r = 0; r < p; ++r) {
      for (int64_t k = 0; k < p; ++k) {
        ASSERT_EQ(sparse[r * p + k], k >= kr[2 * r] && k < kr[2 * r + 1])
            << "row " << r << " key " << k;
      }
    }
  }
}

TEST(Cuda8da4wVision, DFlashImagePrefillAndDraft) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  // The DFlash export assembles image prompts on the device, also when served
  // without the draft; an export with host embeddings still runs.
  for (const auto& [artifact, device] :
       {std::pair{"/dflash2", true}, std::pair{"/dflash2_host", false}}) {
    SCOPED_TRACE(artifact);
    const auto path = std::string(dir) + artifact;
    ASSERT_NO_FATAL_FAILURE(run_8da4w_image_fixture(path, false, device));
    ASSERT_NO_FATAL_FAILURE(run_8da4w_image_fixture(path, true, device));
  }
}

struct VisionTarget {
  std::unique_ptr<cb::CudaExecutor> executor;
  std::shared_ptr<const llm::MuseGlimmerPreparationSpec> spec;
  std::shared_ptr<const llm::MuseGlimmerPreparedInput> prompt;
};

// A prompt with an image at its start, one in its middle and one at its end
// that crosses the boundary between two 16-token steps.
void three_image_prompt(
    const std::shared_ptr<const llm::MuseGlimmerPreparationSpec>& spec,
    std::shared_ptr<const llm::MuseGlimmerPreparedInput>& prompt) {
  Tokens tokens;
  std::vector<llm::MuseGlimmerPlacedImage> images;
  const auto image = [&](int width, int height, std::uint8_t pixel) {
    const auto grid =
        llm::muse_glimmer_image_grid(width, height, spec->max_soft_tokens);
    ASSERT_TRUE(grid.ok());
    const auto rows = static_cast<std::size_t>(grid->soft_tokens);
    images.push_back(
        {{std::vector<std::uint8_t>(
              static_cast<std::size_t>(width) * height * 3, pixel),
          width,
          height},
         *grid,
         {tokens.size(), rows}});
    tokens.insert(tokens.end(), rows, spec->patch_id);
  };
  image(56, 28, 40);
  tokens.insert(tokens.end(), {11, 12, spec->image_start_id});
  image(56, 56, 200);
  tokens.insert(tokens.end(), {spec->image_end_id, 13, 14, 15, 16, 17});
  image(28, 56, 90);
  ASSERT_EQ(tokens.size(), 17u);
  prompt = std::make_shared<const llm::MuseGlimmerPreparedInput>(
      spec, std::move(tokens), std::move(images));
}

// The production preparation over a vision export's target, and the
// three-image prompt.
void open_vision_target(const std::string& dir, VisionTarget& target) {
  cb::CudaExecutorConfig config;
  config.model_path = dir + "/model.pte";
  config.data_files = {dir + "/aoti_cuda_blob.ptd"};
  config.max_session_tokens = 48;
  auto executor = cb::CudaExecutor::create(config);
  ASSERT_TRUE(executor.ok());
  target.executor = std::move(*executor);
  llm::MuseGlimmerBackendConfig backend;
  backend.backend = "cuda";
  backend.model_path = config.model_path;
  backend.pos_embed_path = dir + "/pos_embed.bin";
  backend.max_vision_patches = 64;
  auto spec = llm::make_cuda_preparation(*target.executor, backend, 48);
  ASSERT_TRUE(spec.ok());
  target.spec = *spec;
  ASSERT_TRUE(target.executor->initialize());
  ASSERT_EQ(target.executor->preferred_batch_tokens(), 16u);
  ASSERT_NO_FATAL_FAILURE(three_image_prompt(target.spec, target.prompt));
  ASSERT_TRUE(target.executor->accepts(*target.prompt));
}

// Every row of both ran, and they agree to 1e-3 of the largest logit: two
// exports compile separately and can pick different kernels.
bool logits_agree(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) {
    return false;
  }
  float error = 0.0f;
  float largest = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return false;
    }
    error = std::max(error, std::abs(a[i] - b[i]));
    largest = std::max(largest, std::abs(b[i]));
  }
  return largest > 0.0f && error <= 1e-3f * largest;
}

// Every prompt row's logits from raw steps of the widest step the embedder
// takes, with the rows embedded the way the program takes them, then those of
// `tail`'s tokens fed after the prompt in one text step; and, with `taps`,
// every prompt row's taps.
std::vector<float> prompt_logits(
    VisionTarget& target,
    const Tokens& tail = {},
    std::vector<std::uint16_t>* taps = nullptr) {
  const auto total = target.prompt->size();
  const auto vocab = static_cast<std::size_t>(target.spec->vocab_size);
  std::vector<float> logits((total + tail.size()) * vocab, NAN);
  const auto seq = target.executor->cache_control().seq_new();
  EXPECT_TRUE(seq);
  const auto width = target.executor->preferred_batch_tokens();
  for (std::size_t offset = 0; offset < total; offset += width) {
    const auto size = std::min(width, total - offset);
    const std::vector<b::Input> inputs{
        {0, true, offset, size, target.prompt, 0}};
    cb::RawTargetStep step;
    step.tokens.assign(size, 0);
    step.seq_ids.assign(size, seq.value_or(0));
    for (std::size_t i = 0; i < size; ++i) {
      step.positions.push_back(static_cast<std::int64_t>(offset + i));
      step.logit_indices.push_back(static_cast<std::int64_t>(i));
    }
    const auto embedded = target.executor->embed_inputs(inputs, step);
    EXPECT_EQ(embedded, rt::Error::Ok);
    if (embedded != rt::Error::Ok) {
      return {};
    }
    EXPECT_EQ(
        static_cast<bool>(step.embedding_spans),
        target.executor->embeds_on_device());
    for (const auto& span :
         step.embedding_spans.value_or(std::vector<cb::EmbeddingSpan>{})) {
      EXPECT_EQ(span.source->device_type(), aten::DeviceType::CUDA);
    }
    EXPECT_TRUE(
        target.executor->execute_raw(step, [&](const cb::RawTargetOutput& out) {
          EXPECT_EQ(out.logits.scalar_type(), aten::ScalarType::Float);
          std::vector<float> rows(out.selected_indices.size() * vocab);
          EXPECT_EQ(
              cudaMemcpy(
                  rows.data(),
                  out.logits.const_data_ptr(),
                  rows.size() * sizeof(float),
                  cudaMemcpyDefault),
              cudaSuccess);
          for (std::size_t r = 0; r < out.selected_indices.size(); ++r) {
            const auto row =
                offset + step.logit_indices[out.selected_indices[r]];
            std::copy_n(
                rows.begin() + r * vocab, vocab, logits.begin() + row * vocab);
          }
          if (taps) {
            if (!out.taps ||
                out.taps->scalar_type() != aten::ScalarType::BFloat16) {
              ADD_FAILURE() << "the step's taps are not bf16";
              return false;
            }
            const auto tap_width = static_cast<std::size_t>(out.taps->size(2));
            taps->resize((offset + out.offset + out.length) * tap_width);
            EXPECT_EQ(
                cudaMemcpy(
                    taps->data() + (offset + out.offset) * tap_width,
                    out.taps->const_data_ptr(),
                    out.length * tap_width * sizeof(std::uint16_t),
                    cudaMemcpyDefault),
                cudaSuccess);
          }
          return true;
        }));
  }
  if (!tail.empty()) {
    cb::RawTargetStep step;
    step.tokens.assign(tail.begin(), tail.end());
    step.seq_ids.assign(tail.size(), seq.value_or(0));
    for (std::size_t i = 0; i < tail.size(); ++i) {
      step.positions.push_back(static_cast<std::int64_t>(total + i));
      step.logit_indices.push_back(static_cast<std::int64_t>(i));
    }
    EXPECT_TRUE(
        target.executor->execute_raw(step, [&](const cb::RawTargetOutput& out) {
          EXPECT_EQ(out.logits.scalar_type(), aten::ScalarType::Float);
          for (std::size_t r = 0; r < out.selected_indices.size(); ++r) {
            const auto row =
                total + step.logit_indices[out.selected_indices[r]];
            EXPECT_EQ(
                cudaMemcpy(
                    logits.data() + row * vocab,
                    out.logits.const_data_ptr<float>() + r * vocab,
                    vocab * sizeof(float),
                    cudaMemcpyDefault),
                cudaSuccess);
          }
          return true;
        }));
  }
  target.executor->cache_control().seq_rm(seq.value_or(0));
  return logits;
}

// Prefill in the runner's step-sized slices, then greedy decode.
Tokens generate(VisionTarget& target, int new_tokens) {
  auto& executor = *target.executor;
  const auto sid = executor.open_session();
  EXPECT_TRUE(sid);
  executor.set_sampling(*sid, {}, 0);
  const auto total = target.prompt->size();
  const auto step = executor.preferred_batch_tokens();
  Tokens tokens;
  for (std::size_t offset = 0; offset < total; offset += step) {
    const auto size = std::min(step, total - offset);
    b::BatchOutput out;
    EXPECT_TRUE(executor.execute(
        {{{*sid, offset + size == total, offset, size, target.prompt, 0}}},
        out));
    if (offset + size == total && out.outputs[0]) {
      tokens.push_back(out.outputs[0]->tokens.at(0));
    }
  }
  while (!tokens.empty() && static_cast<int>(tokens.size()) < new_tokens) {
    b::BatchOutput out;
    EXPECT_TRUE(executor.execute(
        {{input(*sid, total + tokens.size() - 1, {tokens.back()})}}, out));
    if (!out.outputs[0]) {
      break;
    }
    tokens.push_back(out.outputs[0]->tokens.at(0));
  }
  executor.close_session(*sid);
  return tokens;
}

// The same model exported with device embeddings (the default) and with host
// embeddings computes the same logits, to rounding, for every row of an image
// prompt and of the host export's greedy continuation fed back to both.
TEST(Cuda8da4wVision, SoloDeviceEmbeddingsMatchHostEmbeddings) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  VisionTarget device;
  VisionTarget host;
  ASSERT_NO_FATAL_FAILURE(
      open_vision_target(std::string(dir) + "/solo", device));
  ASSERT_NO_FATAL_FAILURE(
      open_vision_target(std::string(dir) + "/solo_host", host));
  ASSERT_TRUE(device.executor->embeds_on_device());
  ASSERT_FALSE(host.executor->embeds_on_device());

  // Both agree on every logit of the prompt and of the host's generation fed
  // back to both.
  const auto generated = generate(host, 8);
  ASSERT_EQ(generated.size(), 8u);
  const Tokens tail(generated.begin(), generated.end() - 1);
  EXPECT_TRUE(
      logits_agree(prompt_logits(device, tail), prompt_logits(host, tail)));

  // Each token the device export generates through execute() scores, under
  // the host export fed the same tokens, within rounding of its row's best.
  const auto device_generated = generate(device, 8);
  ASSERT_EQ(device_generated.size(), 8u);
  const auto scored = prompt_logits(
      host, Tokens(device_generated.begin(), device_generated.end() - 1));
  const auto vocab = static_cast<std::size_t>(host.spec->vocab_size);
  ASSERT_EQ(scored.size(), (host.prompt->size() + 7) * vocab);
  const auto* rows = scored.data() + (host.prompt->size() - 1) * vocab;
  float largest = 0.0f;
  for (std::size_t i = 0; i < device_generated.size() * vocab; ++i) {
    ASSERT_TRUE(std::isfinite(rows[i]));
    largest = std::max(largest, std::abs(rows[i]));
  }
  // Each export's logits are within logits_agree's 1e-3 of the largest, so a
  // near tie can put the device's choice up to twice that below the host's.
  for (std::size_t k = 0; k < device_generated.size(); ++k) {
    const auto* row = rows + k * vocab;
    EXPECT_LE(
        *std::max_element(row, row + vocab) - row[device_generated[k]],
        2e-3f * largest)
        << "generated token " << k;
  }
}

TEST(Cuda8da4wVision, PatchCapDefaultsToTheProgramLimit) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  const auto artifact = std::string(dir) + "/solo";
  const auto soft_tokens = [&](int max_vision_patches) -> rt::Result<int64_t> {
    llm::MuseGlimmerBackendConfig config;
    config.backend = "cuda";
    config.model_path = artifact + "/model.pte";
    config.data_path = artifact + "/aoti_cuda_blob.ptd";
    config.max_sessions = 1;
    config.max_session_tokens = 48;
    config.max_vision_patches = max_vision_patches;
    ET_ASSIGN_OR_RETURN(backend, llm::create_muse_glimmer_backend(config));
    return backend.preparation->max_soft_tokens;
  };
  // The fixture publishes 128 patches: 32 soft tokens.
  const int default_cap = llm::MuseGlimmerBackendConfig{}.max_vision_patches;
  for (const auto& [cap, expected] : std::array<std::pair<int, int64_t>, 4>{
           {{default_cap, 32}, {32, 8}, {7, 1}, {1 << 20, 32}}}) {
    const auto tokens = soft_tokens(cap);
    ASSERT_TRUE(tokens.ok()) << "cap=" << cap;
    EXPECT_EQ(*tokens, expected) << "cap=" << cap;
  }
  for (const int cap : {3, -1}) {
    EXPECT_EQ(soft_tokens(cap).error(), rt::Error::InvalidArgument)
        << "cap=" << cap;
  }
}

// The DFlash export's target computes the same logits and drafter taps, to
// rounding, for every row of an image prompt whether its rows are assembled on
// the device or, as exported with host embeddings, on the host, and the same
// logits for the host export's greedy continuation fed back to both.
TEST(Cuda8da4wVision, DFlashTargetDeviceEmbeddingsMatchHostEmbeddings) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  VisionTarget device;
  VisionTarget host;
  ASSERT_NO_FATAL_FAILURE(
      open_vision_target(std::string(dir) + "/dflash2", device));
  ASSERT_NO_FATAL_FAILURE(
      open_vision_target(std::string(dir) + "/dflash2_host", host));
  ASSERT_TRUE(device.executor->embeds_on_device());
  ASSERT_FALSE(host.executor->embeds_on_device());
  const auto generated = generate(host, 8);
  ASSERT_EQ(generated.size(), 8u);
  const Tokens tail(generated.begin(), generated.end() - 1);
  std::vector<std::uint16_t> device_taps;
  std::vector<std::uint16_t> host_taps;
  const auto device_logits = prompt_logits(device, tail, &device_taps);
  const auto host_logits = prompt_logits(host, tail, &host_taps);
  EXPECT_TRUE(logits_agree(device_logits, host_logits));
  EXPECT_FALSE(device_taps.empty());
  EXPECT_EQ(device_taps.size() % device.prompt->size(), 0u);
  ASSERT_EQ(device_taps.size(), host_taps.size());
  // BF16 taps from two separately compiled exports differ by rounding.
  EXPECT_LT(relative_rms(from_bf16(device_taps), from_bf16(host_taps)), 0.01);
}

// DFlash serving of the three-image prompt from the device-embedding export
// and from the host-embedding export. The prompt prefills in step-sized slices
// and drafts. Replaying it from its start in one step wider than the executor
// takes would rewind both caches; it is refused before either moves, and
// decoding continues as if it had not been sent. Replaying the last slice, the
// one the third image ends in, rewinds both caches, from the same prompt and
// from a fresh copy of it. Each replay generates the same tokens and the same
// next decode.
TEST(Cuda8da4wVision, DFlashDeviceEmbeddingsServeAsHostEmbeddings) {
  const auto* dir = std::getenv("ET_MUSE_8DA4W_VISION_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_8DA4W_VISION_DIR to the exported fixtures";
  }
  rt::runtime_init();
  constexpr std::size_t kNewTokens = 8;
  for (const auto& [artifact, device] :
       {std::pair{"/dflash2", true}, std::pair{"/dflash2_host", false}}) {
    SCOPED_TRACE(artifact);
    const auto path = std::string(dir) + artifact;
    llm::MuseGlimmerBackendConfig config;
    config.backend = "cuda";
    config.model_path = path + "/model.pte";
    config.data_path = path + "/aoti_cuda_blob.ptd";
    config.pos_embed_path = path + "/pos_embed.bin";
    config.max_sessions = 1;
    config.max_session_tokens = 48;
    config.max_vision_patches = 64;
    config.use_dflash = true;
    config.dflash_n_draft = 3;
    auto backend = llm::create_muse_glimmer_backend(config);
    ASSERT_TRUE(backend.ok()) << "error=" << static_cast<int>(backend.error());
    auto& executor = static_cast<DFlash&>(*backend->executor);
    ASSERT_TRUE(executor.initialize());
    std::shared_ptr<const llm::MuseGlimmerPreparedInput> prompt;
    ASSERT_NO_FATAL_FAILURE(three_image_prompt(backend->preparation, prompt));
    ASSERT_TRUE(executor.accepts(*prompt));
    const auto total = prompt->size();
    const auto width = executor.preferred_batch_tokens();
    ASSERT_EQ(width, 16u);
    ASSERT_GT(total, width);
    const auto sid = executor.open_session();
    ASSERT_TRUE(sid);
    executor.set_sampling(*sid, {}, 0);

    const auto serve = [&](const b::PreparedInputPtr& source,
                           std::size_t from) {
      Tokens tokens;
      for (std::size_t offset = from; offset < total; offset += width) {
        const auto size = std::min(width, total - offset);
        b::BatchOutput out;
        EXPECT_TRUE(executor.execute(
            {{{*sid, offset + size == total, offset, size, source, 0}}}, out));
        if (offset + size == total && out.outputs[0]) {
          tokens = out.outputs[0]->tokens;
        }
      }
      while (!tokens.empty() && tokens.size() < kNewTokens) {
        b::BatchOutput out;
        EXPECT_TRUE(executor.execute(
            {{input(*sid, total + tokens.size() - 1, {tokens.back()})}}, out));
        if (!out.outputs[0]) {
          break;
        }
        const auto& next = out.outputs[0]->tokens;
        tokens.insert(tokens.end(), next.begin(), next.end());
      }
      return tokens;
    };
    const auto decode = [&](const Tokens& tokens) {
      b::BatchOutput out;
      EXPECT_TRUE(executor.execute(
          {{input(*sid, total + tokens.size() - 1, {tokens.back()})}}, out));
      return out.outputs[0] ? out.outputs[0]->tokens : Tokens{};
    };

    const auto first = serve(prompt, 0);
    ASSERT_GE(first.size(), kNewTokens);
    EXPECT_GT(executor.stats().draft_forwards, 0u);
    b::BatchOutput refused;
    EXPECT_FALSE(
        executor.execute({{{*sid, true, 0, total, prompt, 0}}}, refused));
    const auto next = decode(first);
    EXPECT_FALSE(next.empty());
    EXPECT_EQ(serve(prompt, width), first);
    EXPECT_EQ(decode(first), next);
    std::shared_ptr<const llm::MuseGlimmerPreparedInput> fresh;
    ASSERT_NO_FATAL_FAILURE(three_image_prompt(backend->preparation, fresh));
    EXPECT_EQ(serve(fresh, width), first);
    EXPECT_EQ(decode(first), next);
    const auto stats = executor.stats();
    const auto rows = total + 2 * (total - width);
    EXPECT_EQ(stats.embedded_rows_device, device ? rows : 0);
    EXPECT_EQ(stats.embedded_rows_host, device ? 0 : rows);
    EXPECT_EQ(stats.failed_batches, 0u);
    executor.close_session(*sid);
  }
}

// Exercise the production factory (including metadata validation) and the real
// quantized candidate selector. Compare two packed owners with target-only
// greedy decoding across repeated rounds and a sliding-window boundary.
void check_packed_greedy_matches_target_only(const std::string& dir) {
  rt::runtime_init();
  constexpr int kMaxProposals = 16 - 1; // Exclude the anchor.
  const std::vector<Tokens> prompts{{1, 7, 2}, {5, 2, 9, 11, 6, 4}};
  auto decode = [&](b::Executor& executor, std::vector<Tokens>& generated) {
    std::vector<b::SessionId> owners;
    b::BatchInput batch;
    for (const auto& prompt : prompts) {
      auto owner = executor.open_session();
      ASSERT_TRUE(owner);
      owners.push_back(*owner);
      executor.set_sampling(*owner, {}, 0);
      batch.inputs.push_back(input(*owner, 0, prompt));
    }
    generated.assign(owners.size(), {});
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
  };
  auto generate = [&](const std::string& fixture,
                      std::optional<int> n_draft,
                      std::vector<Tokens>& generated,
                      llm::CudaDFlashStats* final_stats = nullptr) {
    auto backend = create_dflash2_fixture(fixture, n_draft);
    ASSERT_TRUE(backend.ok());
    auto& executor = *backend.get().executor;
    ASSERT_TRUE(executor.initialize());
    ASSERT_NO_FATAL_FAILURE(decode(executor, generated));
    if (n_draft.has_value()) {
      auto& dflash = static_cast<DFlash&>(executor);
      const auto& stats = dflash.stats();
      const int effective_proposals = *n_draft == 0 ? kMaxProposals : *n_draft;
      EXPECT_GT(stats.cycles, 0u);
      EXPECT_EQ(stats.proposed, stats.cycles * effective_proposals);
      EXPECT_GT(stats.draft_forwards, 0u);
      // Hidden rows stay on the device unless the program reads host input.
      EXPECT_GT(stats.hidden_rows_d2d, 0u);
      EXPECT_EQ(stats.hidden_rows_h2d, 0u);
      EXPECT_EQ(stats.hidden_rows_d2h == 0, !Peer::host_draft_inputs(dflash));
      if (final_stats) {
        *final_stats = stats;
      }
    }
  };
  // These fixtures are absent from older fixture directories.
  for (const auto& variant :
       {std::string(),
        std::string("/sequence"),
        std::string("/8da4w/bf16"),
        std::string("/8da4w/q4_gs32_zpf16"),
        std::string("/8da4w/nvfp4")}) {
    const auto fixture = dir + variant;
    if (!variant.empty() && !std::ifstream(fixture + "/model.pte")) {
      continue;
    }
    SCOPED_TRACE(fixture);
    std::vector<Tokens> expected;
    ASSERT_NO_FATAL_FAILURE(generate(fixture, std::nullopt, expected));
    TargetOnlyReference reference{
        fixture,
        [&](const std::vector<Tokens>& forced,
            std::vector<Tokens>& tokens,
            LogitRows& rows) {
          auto backend = create_dflash2_fixture(fixture, std::nullopt);
          ASSERT_TRUE(backend.ok());
          auto& target = static_cast<cb::CudaExecutor&>(*backend->executor);
          ASSERT_TRUE(target.initialize());
          RecordingTargetOnly recording(target, prompts, forced);
          ASSERT_NO_FATAL_FAILURE(decode(recording, tokens));
          rows = std::move(recording.rows);
        }};
    std::map<int, std::vector<Tokens>> runs;
    std::map<int, llm::CudaDFlashStats> stats;
    for (const int proposals : {3, 7, kMaxProposals, 0}) {
      SCOPED_TRACE(::testing::Message() << "dflash_n_draft=" << proposals);
      auto& actual = runs[proposals];
      ASSERT_NO_FATAL_FAILURE(
          generate(fixture, proposals, actual, &stats[proposals]));
      ASSERT_NO_FATAL_FAILURE(
          expect_target_only_tokens(&reference, actual, expected));
    }
    // dflash_n_draft=0 proposes every block row, the same configuration as
    // kMaxProposals: the two runs issue the same forwards on any GPU.
    EXPECT_EQ(runs[0], runs[kMaxProposals]);
    EXPECT_EQ(stats[0].cycles, stats[kMaxProposals].cycles);
    EXPECT_EQ(stats[0].accepted, stats[kMaxProposals].accepted);
    // An artifact exported before the Gumbel samplers drafts with
    // dflash2_sample_argmax, and one without dflash_verify_argmax verifies
    // with dflash_verify_gumbel; older fixture directories lack them. Both
    // are this export with methods renamed, and every greedy sampler picks the
    // same tokens, so they repeat this fixture's runs exactly.
    for (const std::string variant : {"/no_gumbel", "/no_argmax"}) {
      if (!std::ifstream(fixture + variant + "/model.pte")) {
        continue;
      }
      for (const int proposals : {3, kMaxProposals}) {
        SCOPED_TRACE(
            ::testing::Message() << variant << " dflash_n_draft=" << proposals);
        std::vector<Tokens> actual;
        ASSERT_NO_FATAL_FAILURE(generate(fixture + variant, proposals, actual));
        EXPECT_EQ(actual, runs[proposals]);
        ASSERT_NO_FATAL_FAILURE(
            expect_target_only_tokens(&reference, actual, expected));
      }
    }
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
  if (!has_gumbel(dir)) {
    GTEST_SKIP() << "The fixture predates the Gumbel samplers";
  }
  rt::runtime_init();
  const std::vector<Tokens> prompts{{1, 7, 2}, {5, 2, 9, 11, 6, 4}};
  auto generate = [&](const std::string& fixture,
                      int n_draft,
                      bool packed,
                      std::vector<Tokens>& generated) {
    auto backend = create_dflash2_fixture(fixture, n_draft);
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
            next.inputs.push_back(
                input(owner, prompts[i].size() + seq.size() - 1, {seq.back()}));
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
  for (const auto& variant :
       {std::string(),
        std::string("/sequence"),
        std::string("/8da4w/bf16"),
        std::string("/8da4w/q4_gs32_zpf16"),
        std::string("/8da4w/nvfp4")}) {
    const auto fixture = dir + variant;
    if (!variant.empty() && !std::ifstream(fixture + "/model.pte")) {
      continue;
    }
    SCOPED_TRACE(fixture);
    std::vector<Tokens> expected;
    ASSERT_NO_FATAL_FAILURE(generate(fixture, 15, true, expected));
    for (const auto& [n_draft, packed] : std::vector<std::pair<int, bool>>{
             {3, true}, {7, false}, {15, false}}) {
      SCOPED_TRACE(
          ::testing::Message() << n_draft << (packed ? " packed" : ""));
      std::vector<Tokens> actual;
      ASSERT_NO_FATAL_FAILURE(generate(fixture, n_draft, packed, actual));
      EXPECT_EQ(actual, expected);
    }
  }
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

// Proposal n draws the noise of position frontier + 1 + n, and verification
// draws the target's at the anchor row's position + 1 onward. Tokens ignore
// the draft, so a misaligned key only lowers acceptance: the coupled/ draft
// nearly matches the target, so aligned proposals are all accepted far more
// often than independent ones (about 0.07 here).
TEST(CudaDFlash2Native, CoupledDraftNearTheTargetIsFullyAccepted) {
  const char* dir = std::getenv("ET_MUSE_DFLASH2_TINY_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  const auto fixture = std::string(dir) + "/coupled";
  if (!std::ifstream(fixture + "/model.pte")) {
    GTEST_SKIP() << "The fixture predates coupled/";
  }
  rt::runtime_init();
  auto backend = create_dflash2_fixture(fixture, 3, 4);
  ASSERT_TRUE(backend.ok());
  auto& executor = static_cast<DFlash&>(*backend.get().executor);
  ASSERT_TRUE(executor.initialize());
  constexpr int kTrials = 512;
  int full = 0;
  for (int trial = 0; trial < kTrials; trial += 4) {
    std::vector<b::SessionId> owners;
    b::BatchInput batch;
    for (int owner = 0; owner < 4; ++owner) {
      const auto sid = executor.open_session();
      ASSERT_TRUE(sid);
      executor.set_sampling(*sid, {0.8f, 1.0f, 0}, trial + owner);
      owners.push_back(*sid);
      // Owners start at different positions; outputs ignore the prompt.
      Tokens prompt{1, 2};
      prompt.resize(2 + owner, 1);
      batch.inputs.push_back(input(*sid, 0, prompt));
    }
    b::BatchOutput out;
    ASSERT_TRUE(executor.execute(batch, out));
    ASSERT_EQ(out.outputs.size(), 4u);
    for (int owner = 0; owner < 4; ++owner) {
      ASSERT_TRUE(out.outputs[owner]);
      // The anchor, the accepted prefix, then a correction or bonus.
      const auto& tokens = out.outputs[owner]->tokens;
      ASSERT_GE(tokens.size(), 2u);
      ASSERT_LE(tokens.size(), 5u);
      for (const auto token : tokens) {
        EXPECT_TRUE(token >= 7 && token <= 9) << token;
      }
      full += tokens.size() == 5;
      executor.close_session(owners[owner]);
    }
  }
  const auto stats = executor.stats();
  EXPECT_EQ(stats.proposed, std::uint64_t{kTrials} * 3);
  EXPECT_EQ(stats.bonuses, static_cast<std::uint64_t>(full));
  EXPECT_GT(full, kTrials * 3 / 4);
  // Rejections still exercise corrections.
  EXPECT_GT(kTrials - full, 10);
}

void check_non_finite_score_fails_only_the_scheduled_batch(
    const std::string& dir) {
  rt::runtime_init();
  auto backend = create_dflash2_fixture(dir + "/controlled", 3, 4);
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

constexpr char kDFlash2Fixture[] = "ET_MUSE_DFLASH2_TINY_DIR";
constexpr char kDFlash2SequenceFixture[] = "ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR";

#define SKIP_WITHOUT_DFLASH2_FIXTURE(dir, variable)                  \
  const char* dir = std::getenv(variable);                           \
  if (!dir || !*dir) {                                               \
    GTEST_SKIP() << "Set " << variable << " to the DFlash2 fixture"; \
  }

TEST(CudaDFlash2Native, PackedGreedyMatchesTargetOnly) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2Fixture);
  check_packed_greedy_matches_target_only(dir);
}

TEST(CudaDFlash2Native, SequencePackedGreedyMatchesTargetOnly) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  check_packed_greedy_matches_target_only(dir);
}

TEST(CudaDFlash2Native, PackedOwnersCommitDifferentAcceptedPrefixes) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2Fixture);
  check_owners_commit_different_accepted_prefixes(dir);
}

TEST(CudaDFlash2Native, SequencePackedOwnersCommitDifferentAcceptedPrefixes) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  check_owners_commit_different_accepted_prefixes(dir);
}

TEST(CudaDFlash2Native, NonFiniteScoreFailsOnlyTheScheduledBatch) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2Fixture);
  check_non_finite_score_fails_only_the_scheduled_batch(dir);
}

TEST(CudaDFlash2Native, SequenceNonFiniteScoreFailsOnlyTheScheduledBatch) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  check_non_finite_score_fails_only_the_scheduled_batch(dir);
}

TEST(CudaRuntimeColumnNative, GrowAndCompactPreserveLogits) {
  const char* dir = std::getenv("ET_KV_COLUMNS_TINY_DIR");
  if (!dir || !*dir) {
    GTEST_SKIP() << "Set ET_KV_COLUMNS_TINY_DIR to the exports of "
                    "check_runtime_kv_columns.py";
  }
  rt::runtime_init();
  for (const char* format : {"bf16", "q4_gs32_zpf16"}) {
    SCOPED_TRACE(format);
    const std::string path = std::string(dir) + "/" + format;
    std::vector<std::vector<float>> logits[2];
    for (const bool resize : {false, true}) {
      SCOPED_TRACE(resize ? "runtime resize" : "prewidened");
      cb::CudaExecutorConfig config;
      config.model_path = path + "/model.pte";
      config.data_files = {path + "/aoti_cuda_blob.ptd"};
      config.max_sessions = 8;
      config.max_session_tokens = 64;
      config.initial_capacity = 4;
      config.kv_column_compaction_delay =
          resize ? std::optional{std::chrono::milliseconds{0}} : std::nullopt;
      auto executor = cb::CudaExecutor::create(config);
      ASSERT_TRUE(executor.ok()) << static_cast<int>(executor.error());
      ASSERT_TRUE((*executor)->initialize());
      auto& cache = (*executor)->cache_control();
      const auto assert_width = [&](int width) {
        EXPECT_EQ(
            (*executor)->kv_metrics().physical_columns, resize ? width : 9);
      };
      if (!resize) {
        std::vector<int32_t> reserved;
        for (int i = 0; i < 5; ++i) {
          const auto owner = cache.seq_new();
          ASSERT_TRUE(owner);
          reserved.push_back(*owner);
        }
        for (const auto owner : reserved) {
          ASSERT_TRUE(cache.seq_rm(owner));
        }
      }
      const auto run_step = [&](int32_t owner, std::vector<int64_t> tokens) {
        cb::RawTargetStep step;
        step.tokens = std::move(tokens);
        step.positions.resize(step.tokens.size());
        std::iota(
            step.positions.begin(), step.positions.end(), cache.pos(owner));
        step.seq_ids.assign(step.tokens.size(), owner);
        step.logit_indices = {static_cast<int64_t>(step.tokens.size()) - 1};
        const auto outputs_before = logits[resize].size();
        ASSERT_TRUE(
            (*executor)->execute_raw(step, [&](const cb::RawTargetOutput& out) {
              if (out.selected_indices.empty()) {
                return true;
              }
              const auto& out_logits = out.logits;
              const auto vocab = (*executor)->vocab_size();
              if (out.selected_indices.size() != 1 || out_logits.dim() != 2 ||
                  out_logits.scalar_type() != aten::ScalarType::Float ||
                  out_logits.size(1) != vocab || out_logits.strides()[1] != 1) {
                return false;
              }
              auto& row = logits[resize].emplace_back(vocab);
              const auto* data = out_logits.const_data_ptr<float>();
              if (out_logits.device_type() == aten::DeviceType::CUDA) {
                return cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(
                        row.data(),
                        data,
                        row.size() * sizeof(float),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
              }
              std::copy_n(data, vocab, row.data());
              return true;
            }));
        ASSERT_EQ(logits[resize].size(), outputs_before + 1);
        EXPECT_TRUE(std::all_of(
            logits[resize].back().begin(),
            logits[resize].back().end(),
            [](float value) { return std::isfinite(value); }));
      };
      std::vector<int32_t> owners;
      for (const int width : {2, 3, 5, 5, 9}) {
        const auto owner = cache.seq_new();
        ASSERT_TRUE(owner);
        owners.push_back(*owner);
        assert_width(width);
        ASSERT_NO_FATAL_FAILURE(run_step(*owner, {1, 2, 3, 4, 5, 6}));
        ASSERT_NO_FATAL_FAILURE(run_step(owners.front(), {7}));
      }
      const auto survivor = owners.back();
      ASSERT_NO_FATAL_FAILURE(run_step(survivor, {8}));
      for (size_t i = 0; i + 1 < owners.size(); ++i) {
        ASSERT_TRUE(cache.seq_rm(owners[i]));
      }
      ASSERT_EQ((*executor)->on_idle(), b::IdleMaintenanceResult::Ok);
      assert_width(3);
      ASSERT_NO_FATAL_FAILURE(run_step(survivor, {9}));
      ASSERT_TRUE(cache.seq_new());
      ASSERT_TRUE(cache.seq_new());
      assert_width(5);
      ASSERT_NO_FATAL_FAILURE(run_step(survivor, {10}));
    }
    ASSERT_EQ(logits[0].size(), logits[1].size());
    ASSERT_FALSE(logits[0].empty());
    for (size_t i = 0; i < logits[0].size(); ++i) {
      ASSERT_EQ(logits[0][i].size(), logits[1][i].size());
      EXPECT_EQ(
          std::memcmp(
              logits[0][i].data(),
              logits[1][i].data(),
              logits[0][i].size() * sizeof(float)),
          0)
          << "logits changed at step " << i;
    }
  }
}

struct DFlash2DraftOutputs {
  std::vector<std::int64_t> candidates;
  std::vector<float> scores;
};

void read_dflash2_draft_outputs(
    DFlash& executor,
    DFlash2DraftOutputs& outputs) {
  const auto result = Peer::dflash2_draft_outputs(executor);
  ASSERT_TRUE(result.ok());
  ASSERT_EQ(result->size(), 2u);
  ASSERT_TRUE(result->at(0).isTensor() && result->at(1).isTensor());
  const auto candidates = result->at(0).toTensor();
  const auto scores = result->at(1).toTensor();
  ASSERT_EQ(candidates.scalar_type(), aten::ScalarType::Long);
  ASSERT_EQ(scores.scalar_type(), aten::ScalarType::Float);
  ASSERT_EQ(candidates.dim(), 3);
  ASSERT_EQ(candidates.size(0), 1);
  ASSERT_GT(candidates.numel(), 0);
  ASSERT_GT(scores.numel(), 0);
  outputs.candidates.resize(candidates.numel());
  outputs.scores.resize(scores.numel());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(
          outputs.candidates.data(),
          candidates.const_data_ptr<std::int64_t>(),
          candidates.nbytes(),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(
      cudaMemcpy(
          outputs.scores.data(),
          scores.const_data_ptr<float>(),
          scores.nbytes(),
          cudaMemcpyDeviceToHost),
      cudaSuccess);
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
  std::vector<DFlash2DraftOutputs> continuation_drafts;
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
// forward. Neither cache holds storage then, so both record the six columns
// five sessions need, and no admission resizes them.
void run_grow_and_compact(
    b::Executor& executor,
    DFlash* dflash,
    GrowCompactRun& result,
    bool prewiden = false,
    bool compare_dflash2_outputs = false) {
  ASSERT_TRUE(!compare_dflash2_outputs || dflash);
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
    // Each cache grows in one resize.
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
    const auto draft_forwards = dflash ? dflash->stats().draft_forwards : 0;
    b::BatchOutput out;
    ASSERT_TRUE(executor.execute(batch, out));
    if (compare_dflash2_outputs && compacted) {
      // Observe the real draft before acceptance can hide a corrupt score.
      // Both arms now run only the survivor, and this call must have drafted.
      ASSERT_EQ(dflash->stats().draft_forwards, draft_forwards + 1);
      ASSERT_NO_FATAL_FAILURE(read_dflash2_draft_outputs(
          *dflash, result.continuation_drafts.emplace_back()));
    }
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
    if (dflash && prewiden) {
      // Ensure an accidentally enabled default delay would expire before the
      // idle call, so the fixed-width control really tests the opt-out.
      std::this_thread::sleep_for(
          c::kDefaultColumnCompactionDelay + std::chrono::milliseconds{20});
    }
    EXPECT_EQ(executor.on_idle(), b::IdleMaintenanceResult::Ok);
    compacted = true;
    if (dflash && prewiden) {
      const auto target_after = Peer::target_metrics(*dflash);
      const auto draft_after = Peer::draft_metrics(*dflash);
      EXPECT_EQ(target_after.physical_columns, target.physical_columns);
      EXPECT_EQ(draft_after.physical_columns, draft.physical_columns);
      EXPECT_EQ(target_after.column_resize_count, target.column_resize_count);
      EXPECT_EQ(draft_after.column_resize_count, draft.column_resize_count);
    }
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
// accepted prefixes of a speculative run whose caches never resize. So that a
// tiny draft that rejects every proposal cannot hide corrupt KV, the tests also
// compare actual draft outputs: the original DFlash test every draft logit,
// the DFlash2 test draft candidates and scores after compaction
// (SequenceDraftOutputsPreserveHistoryAcrossGrowth compares them across a
// growth). Both caches grow on the second, third and fifth admissions (to 3, 5
// and 9 columns with eight sequences declared) and compact the survivor to
// itself, one spare and the scratch column while it keeps speculating.
void expect_grow_and_compact(
    const GrowCompactRun& actual,
    const GrowCompactRun& expected,
    const GrowCompactRun& unmoved,
    TargetOnlyReference* reference = nullptr) {
  for (const auto* run : {&actual, &unmoved}) {
    ASSERT_NO_FATAL_FAILURE(expect_target_only_tokens(
        reference, run->generated, expected.generated));
  }
  EXPECT_EQ(actual.generated, unmoved.generated);
  EXPECT_EQ(actual.chunks, unmoved.chunks);
  EXPECT_EQ(actual.final_stats.proposed, unmoved.final_stats.proposed);
  EXPECT_EQ(actual.final_stats.accepted, unmoved.final_stats.accepted);
  EXPECT_EQ(unmoved.target_columns, std::vector<std::int64_t>(5, 6));
  EXPECT_EQ(unmoved.draft_columns, std::vector<std::int64_t>(5, 6));
  const std::vector<std::int64_t> columns{2, 3, 5, 5, 9, 3};
  EXPECT_EQ(actual.target_columns, columns);
  EXPECT_EQ(actual.draft_columns, columns);
  EXPECT_EQ(actual.target_growth, 3);
  EXPECT_EQ(actual.draft_growth, 3);
  EXPECT_GT(actual.final_stats.cycles, actual.at_compaction.cycles);
  EXPECT_GT(actual.final_stats.proposed, actual.at_compaction.proposed);
}

TEST(MuseGlimmerCudaBootstrap, ReadsDefaultAndExplicitCompactionDelay) {
  const char* flag = "kv_column_compaction_delay_ms";
  const gflags::FlagSaver saved_flags;
  using llm::detail::kv_column_compaction_delay_from_flags;
  ASSERT_EQ(
      kv_column_compaction_delay_from_flags(), std::chrono::milliseconds{500});
  ASSERT_FALSE(gflags::SetCommandLineOption(flag, "-1").empty());
  EXPECT_EQ(kv_column_compaction_delay_from_flags(), std::nullopt);
  ASSERT_FALSE(gflags::SetCommandLineOption(flag, "0").empty());
  EXPECT_EQ(
      kv_column_compaction_delay_from_flags(), std::chrono::milliseconds{0});
  ASSERT_FALSE(gflags::SetCommandLineOption(flag, "-2").empty());
  EXPECT_THROW(kv_column_compaction_delay_from_flags(), std::invalid_argument);
}

TEST(CudaDFlash2Native, SequenceMaintenanceRearmsOnRollbackExecuteAndClose) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  rt::runtime_init();
  auto backend = create_dflash2_fixture(dir, 3, 4);
  ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
  auto& executor = static_cast<DFlash&>(*backend.get().executor);
  ASSERT_TRUE(executor.initialize());
  const auto source = executor.open_session();
  ASSERT_TRUE(source);
  b::BatchOutput out;
  ASSERT_TRUE(executor.execute({{input(*source, 0, {1, 2}, false)}}, out));
  Peer::check(executor, *source, 2);

  // Reserve only draft owners so target admission succeeds, then rolls back
  // when the full draft refuses. No forward or public close follows either
  // rollback before checking that its target latch was rearmed.
  auto& draft = Peer::draft_control(executor);
  ASSERT_TRUE(draft.max_seqs());
  std::vector<int32_t> reserved;
  for (int i = 1; i < *draft.max_seqs(); ++i) {
    const auto id = draft.seq_new();
    ASSERT_TRUE(id);
    reserved.push_back(*id);
  }
  const std::array<int, 2> both{1, 1}, neither{0, 0}, target_only{1, 0};
  EXPECT_EQ(Peer::poll_idle_compaction(executor, false), both);
  EXPECT_EQ(Peer::poll_idle_compaction(executor, true), neither);
  EXPECT_FALSE(executor.open_session());
  EXPECT_EQ(Peer::target_metrics(executor).live_sequences, 1);
  EXPECT_EQ(Peer::poll_idle_compaction(executor, false), target_only);
  EXPECT_FALSE(executor.clone(*source, 1));
  EXPECT_EQ(Peer::target_metrics(executor).live_sequences, 1);
  EXPECT_EQ(Peer::poll_idle_compaction(executor, false), target_only);
  for (const auto id : reserved) {
    EXPECT_TRUE(draft.seq_rm(id));
  }

  ASSERT_TRUE(executor.execute({{input(*source, 2, {3}, false)}}, out));
  Peer::check(executor, *source, 3);
  EXPECT_EQ(Peer::poll_idle_compaction(executor, false), both);
  EXPECT_EQ(Peer::poll_idle_compaction(executor, true), neither);
  executor.close_session(*source);
  EXPECT_EQ(Peer::poll_idle_compaction(executor, true), both);
}

TEST(CudaDFlash2Native, SequenceFactoryCapsDraftBackingIncludingBlock) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  rt::runtime_init();
  // Use the existing controlled sequence fixture: two BF16 draft layers,
  // one 16-wide KV head each, and a four-token temporary block. The ring
  // can hold the whole runtime budget (its window plus max_write exceeds it).
  constexpr int kContext = 19;
  constexpr int kBlock = 4;
  constexpr int kCap = kContext + kBlock;
  constexpr int kRowBytes = 2 * 2 * 16 * sizeof(uint16_t); // layers * K/V
  const std::string artifact = std::string(dir) + "/controlled";
  llm::MuseGlimmerBackendConfig config;
  config.backend = "cuda";
  config.model_path = artifact + "/model.pte";
  config.data_path = artifact + "/aoti_cuda_blob.ptd";
  config.use_dflash = true;
  config.dflash_n_draft = kBlock - 1;
  config.max_sessions = 1;
  config.max_session_tokens = kCap;
  auto backend = llm::create_muse_glimmer_backend(config);
  ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
  auto& executor = static_cast<DFlash&>(*backend->executor);
  ASSERT_TRUE(executor.initialize());
  const auto owner = executor.open_session();
  ASSERT_TRUE(owner);
  executor.set_sampling(*owner, {}, 0);
  EXPECT_EQ(Peer::draft_metrics(executor).allocated_bytes, 0);

  // Fill the committed draft prefix up to the point where its next block
  // reaches the cap exactly. A prefill ending in 8 lets the controlled draft
  // propose and accept all three tokens in this round.
  b::BatchOutput out;
  ASSERT_TRUE(executor.execute({{input(*owner, 0, Tokens(kContext, 8))}}, out));
  EXPECT_GT(executor.stats().draft_forwards, 0u);
  EXPECT_EQ(executor.stats().accepted, kBlock - 1);
  EXPECT_EQ(Peer::draft_position(executor, *owner), kContext);
  const auto draft = Peer::draft_metrics(executor);
  EXPECT_EQ(draft.physical_columns, 2); // One owner and scratch.
  EXPECT_EQ(draft.flat_capacity, kCap);
  // Passing zero through the factory would allocate the export's history
  // instead. Allocating only kContext rows would omit the temporary block.
  EXPECT_EQ(draft.allocated_bytes, kCap * draft.physical_columns * kRowBytes);
  executor.close_session(*owner);
}

// The executor admits a session's target owner and then its draft owner.
// Before the caches hold storage both record only the width their owners
// need; afterwards the draft never holds columns the target lacks, through
// open_session, clone and an admission the draft refuses.
TEST(CudaDFlash2Native, SequencePairedAdmissionWidths) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  rt::runtime_init();
  auto backend = create_dflash2_fixture(dir, 3, 8, std::nullopt);
  ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
  auto& executor = static_cast<DFlash&>(*backend.get().executor);
  ASSERT_TRUE(executor.initialize());
  const auto target = [&] { return Peer::target_metrics(executor); };
  const auto draft = [&] { return Peer::draft_metrics(executor); };
  const auto expect_paired = [&] {
    EXPECT_LE(draft().physical_columns, target().physical_columns);
    EXPECT_GE(draft().physical_columns, draft().live_sequences + 1);
    EXPECT_EQ(draft().live_sequences, target().live_sequences);
  };
  std::vector<b::SessionId> sessions;
  for (int i = 0; i < 3; ++i) {
    const auto sid = executor.open_session();
    ASSERT_TRUE(sid);
    executor.set_sampling(*sid, {}, 0);
    sessions.push_back(*sid);
  }
  // Widest-fit growth would have recorded five columns for three owners.
  EXPECT_EQ(target().physical_columns, 4);
  EXPECT_EQ(draft().physical_columns, 4);
  EXPECT_EQ(target().allocated_bytes, 0);
  EXPECT_EQ(draft().allocated_bytes, 0);
  b::BatchOutput out;
  ASSERT_TRUE(executor.execute({{input(sessions[0], 0, {1, 7, 2})}}, out));
  ASSERT_TRUE(out.outputs[0]);
  ASSERT_FALSE(out.outputs[0]->tokens.empty());
  const b::Token pending = out.outputs[0]->tokens.back();
  EXPECT_GT(target().allocated_bytes, 0);
  EXPECT_GT(draft().allocated_bytes, 0);
  EXPECT_EQ(target().physical_columns, 4);
  EXPECT_EQ(draft().physical_columns, 4);

  const auto opened = executor.open_session();
  ASSERT_TRUE(opened);
  EXPECT_GE(target().physical_columns, 5);
  expect_paired();
  const auto cloned =
      executor.clone(sessions[0], Peer::frontier(executor, sessions[0]));
  ASSERT_TRUE(cloned);
  executor.set_sampling(*cloned, {}, 0);
  expect_paired();
  EXPECT_EQ(draft().live_sequences, 5);

  // Fill the draft with owners outside the executor, so the next admission
  // grows the target and then finds no draft owner: the target owner is
  // removed again and neither cache gains an owner.
  auto& draft_control = Peer::draft_control(executor);
  ASSERT_TRUE(draft_control.max_seqs());
  std::vector<int32_t> reserved;
  while (draft().live_sequences < *draft_control.max_seqs()) {
    const auto id = draft_control.seq_new();
    ASSERT_TRUE(id);
    reserved.push_back(*id);
  }
  const auto target_live = target().live_sequences;
  EXPECT_FALSE(executor.open_session());
  EXPECT_FALSE(executor.clone(sessions[0], 1));
  EXPECT_EQ(target().live_sequences, target_live);
  EXPECT_EQ(draft().live_sequences, *draft_control.max_seqs());
  for (const auto id : reserved) {
    EXPECT_TRUE(draft_control.seq_rm(id));
  }
  const auto reopened = executor.open_session();
  ASSERT_TRUE(reopened);
  EXPECT_EQ(draft().live_sequences, target().live_sequences);
  EXPECT_EQ(draft().live_sequences, 6);
  ASSERT_TRUE(executor.execute(
      {{input(*cloned, Peer::frontier(executor, *cloned), {pending})}}, out));
  ASSERT_TRUE(out.outputs[0]);
  EXPECT_EQ(executor.stats().failed_batches, 0u);
}

TEST(CudaDFlash2Native, SequenceDraftOutputsPreserveHistoryAcrossGrowth) {
  SKIP_WITHOUT_DFLASH2_FIXTURE(dir, kDFlash2SequenceFixture);
  rt::runtime_init();
  constexpr int kProposals = 7;
  DFlash2DraftOutputs outputs[2];
  int draft_positions[2]{};
  b::Token anchors[2]{};
  for (const bool grow : {false, true}) {
    SCOPED_TRACE(grow ? "runtime growth" : "prewidened control");
    auto backend = create_dflash2_fixture(dir, kProposals, 2, std::nullopt);
    ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
    auto& executor = static_cast<DFlash&>(*backend.get().executor);
    ASSERT_TRUE(executor.initialize());
    const auto owner = executor.open_session();
    ASSERT_TRUE(owner);
    executor.set_sampling(*owner, {}, 0);
    if (!grow) {
      // Set the control's pitch before any draft can write history.
      const auto reservation = executor.open_session();
      ASSERT_TRUE(reservation);
      executor.close_session(*reservation);
    }
    const Tokens prompt{1, 7, 2, 11, 6, 4};
    b::BatchOutput out;
    ASSERT_TRUE(executor.execute({{input(*owner, 0, prompt)}}, out));
    ASSERT_EQ(out.outputs.size(), 1u);
    ASSERT_TRUE(out.outputs[0]);
    ASSERT_FALSE(out.outputs[0]->tokens.empty());
    anchors[grow] = out.outputs[0]->tokens.back();
    draft_positions[grow] = Peer::draft_position(executor, *owner);
    ASSERT_GE(draft_positions[grow], static_cast<int>(prompt.size()));
    const auto before = Peer::draft_metrics(executor);
    ASSERT_GT(before.allocated_bytes, 0);
    ASSERT_EQ(before.live_sequences, 1);
    ASSERT_EQ(before.physical_columns, grow ? 2 : 3);

    // Grow populated draft storage, then draft only the existing owner.
    ASSERT_TRUE(executor.open_session());
    const auto after = Peer::draft_metrics(executor);
    ASSERT_EQ(after.live_sequences, 2);
    ASSERT_EQ(after.physical_columns, 3);
    ASSERT_EQ(after.column_resize_count, before.column_resize_count + grow);
    ASSERT_EQ(Peer::draft_position(executor, *owner), draft_positions[grow]);
    const auto stats = executor.stats();
    ASSERT_TRUE(executor.execute(
        {{input(*owner, Peer::frontier(executor, *owner), {anchors[grow]})}},
        out));
    ASSERT_EQ(executor.stats().draft_forwards, stats.draft_forwards + 1);
    ASSERT_EQ(executor.stats().proposed, stats.proposed + kProposals);
    ASSERT_GT(Peer::draft_position(executor, *owner), draft_positions[grow]);
    ASSERT_NO_FATAL_FAILURE(
        read_dflash2_draft_outputs(executor, outputs[grow]));
  }
  ASSERT_EQ(draft_positions[1], draft_positions[0]);
  ASSERT_EQ(anchors[1], anchors[0]);
  EXPECT_EQ(outputs[1].candidates, outputs[0].candidates);
  ASSERT_EQ(outputs[1].scores.size(), outputs[0].scores.size());
  EXPECT_EQ(
      std::memcmp(
          outputs[1].scores.data(),
          outputs[0].scores.data(),
          outputs[0].scores.size() * sizeof(float)),
      0)
      << "Existing owner's draft scores changed after column growth";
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
  TargetOnlyReference reference{
      dir,
      [&](const std::vector<Tokens>& forced,
          std::vector<Tokens>& tokens,
          LogitRows& rows) {
        auto backend =
            create_dflash2_fixture(dir, std::nullopt, sessions, std::nullopt);
        ASSERT_TRUE(backend.ok()) << static_cast<int>(backend.error());
        auto& target = static_cast<cb::CudaExecutor&>(*backend->executor);
        ASSERT_TRUE(target.initialize());
        RecordingTargetOnly recording(target, kGrowCompactPrompts, forced);
        GrowCompactRun run;
        ASSERT_NO_FATAL_FAILURE(run_grow_and_compact(recording, nullptr, run));
        tokens = std::move(run.generated);
        rows = std::move(recording.rows);
      }};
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
      ASSERT_NO_FATAL_FAILURE(run_grow_and_compact(
          executor,
          &executor,
          runs[moves],
          !moves,
          /*compare_dflash2_outputs=*/true));
    }
    expect_grow_and_compact(runs[1], expected, runs[0], &reference);
    const auto& unmoved = runs[0].continuation_drafts;
    const auto& moved = runs[1].continuation_drafts;
    ASSERT_FALSE(unmoved.empty());
    ASSERT_EQ(moved.size(), unmoved.size());
    for (std::size_t step = 0; step < unmoved.size(); ++step) {
      SCOPED_TRACE(::testing::Message() << "continuation step=" << step);
      EXPECT_EQ(moved[step].candidates, unmoved[step].candidates);
      ASSERT_EQ(moved[step].scores.size(), unmoved[step].scores.size());
      EXPECT_EQ(
          std::memcmp(
              moved[step].scores.data(),
              unmoved[step].scores.data(),
              unmoved[step].scores.size() * sizeof(float)),
          0);
    }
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

TEST_F(CudaDFlashNative, UnfilteredSamplingCouplesVerification) {
  if (!has_gumbel(dir_)) {
    GTEST_SKIP() << "The fixture predates the Gumbel samplers";
  }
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
  if (!has_gumbel(dir_) || !std::ifstream(dir_ + "/no_argmax/model.pte")) {
    GTEST_SKIP() << "The fixture predates dflash_verify_argmax beside the "
                    "Gumbel samplers";
  }
  create();
  ASSERT_TRUE(executor_);
  // Each owner goes to its own policy's verifier; greedy owners join a
  // neighbour's run at zero temperature, and greedy owners alone use the
  // argmax verifier. The fixture's 32-token steps verify at most two owners
  // per slice.
  using Calls = std::vector<std::vector<float>>;
  struct Group {
    std::vector<b::SamplingParams> owners;
    Calls gumbel, rejection;
    int argmax = 0;
  };
  const b::SamplingParams filtered{0.8f, 0.9f, 0};
  const std::vector<Group> groups{
      {{{1.0f, 1.0f, 0}, filtered}, {{1.0f}}, {{0.8f}}},
      {{{}, {0.7f, 1.0f, 0}}, {{0.0f, 0.7f}}, {}},
      {{filtered, {}, {0.7f, 1.0f, 0}}, {{0.7f}}, {{0.8f, 0.0f}}},
      {{{}, {}}, {}, {}, 1},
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
    EXPECT_EQ(fixture_->calls["dflash_verify_argmax"], groups[group].argmax);
    for (const auto owner : owners) {
      executor_->close_session(owner);
    }
  }
}

// The main fixture has the new method set, no_argmax/ the Gumbel samplers
// alone and no_gumbel/ the old set: greedy verification goes through
// dflash_verify_argmax when present and dflash_verify_gumbel otherwise, and
// sampled verification through dflash_verify_gumbel or rejection sampling.
TEST_F(CudaDFlashNative, VerifierFollowsTheArtifactMethodSet) {
  if (!has_gumbel(dir_) || !std::ifstream(dir_ + "/no_argmax/model.pte")) {
    GTEST_SKIP() << "The fixture predates dflash_verify_argmax beside the "
                    "Gumbel samplers";
  }
  for (const std::string variant : {"", "/no_argmax", "/no_gumbel"}) {
    SCOPED_TRACE(variant);
    const bool legacy = variant == "/no_gumbel";
    const bool argmax = variant != "/no_argmax";
    const auto root = dir_;
    dir_ += variant;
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
      EXPECT_EQ(
          fixture_->calls["dflash_verify_gumbel"],
          !legacy && (sampled || !argmax) ? 1 : 0);
      EXPECT_EQ(
          fixture_->calls["dflash_verify_argmax"], argmax && !sampled ? 1 : 0);
      EXPECT_EQ(fixture_->calls["dflash_verify"], legacy && sampled ? 1 : 0);
      executor_->close_session(sid);
    }
  }
}

TEST_F(CudaDFlashNative, CoupledTargetTokensFollowEachPositionNoise) {
  if (!has_gumbel(dir_)) {
    GTEST_SKIP() << "The fixture predates the Gumbel samplers";
  }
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
  if (!has_gumbel(dir_)) {
    GTEST_SKIP() << "The fixture predates the Gumbel samplers";
  }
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
  if (!has_gumbel(dir_)) {
    GTEST_SKIP() << "The fixture predates the Gumbel samplers";
  }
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
    // Verification snapshots its 16 rows and keeps the accepted prefix on the
    // device. The static draft packs the pending rows with padding, or reads
    // a full block in place; an older program copies them to the host.
    const bool host = Peer::host_draft_inputs(*executor_);
    const int packed = !host && rejected < 15 ? rejected + 1 : 0;
    EXPECT_EQ(
        after.hidden_rows_d2d - before.hidden_rows_d2d,
        16 + rejected + 1 + packed);
    EXPECT_EQ(
        after.hidden_rows_d2h - before.hidden_rows_d2h,
        host ? rejected + 1 : 0);
    EXPECT_EQ(
        after.hidden_bytes_d2h - before.hidden_bytes_d2h,
        host ? (rejected + 1) * 256u : 0u);
    EXPECT_EQ(after.hidden_rows_h2d, before.hidden_rows_h2d);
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
  const int packed = Peer::host_draft_inputs(*executor_) ? 0 : 28;
  EXPECT_EQ(after.hidden_rows_d2d - before.hidden_rows_d2d, 64 + 28 + packed);
  EXPECT_EQ(after.hidden_rows_d2h - before.hidden_rows_d2h, 28 - packed);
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
    const int packed = Peer::host_draft_inputs(*executor_) ? 0 : rejected + 1;
    EXPECT_EQ(
        after.hidden_rows_d2d - before.hidden_rows_d2d,
        6 + rejected + 1 + packed);
    EXPECT_EQ(
        after.hidden_rows_d2h - before.hidden_rows_d2h, rejected + 1 - packed);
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
  // The 32-row target slices of 32, 32 and 14 rows draft only what exceeds
  // the 32-row fresh context, oldest first: nothing, then 32 rows twice. The
  // last 14 rows wait on the device.
  const auto prefilled = executor_->stats();
  EXPECT_EQ(prefilled.draft_forwards - start.draft_forwards, 2);
  EXPECT_EQ(prefilled.static_draft_forwards, start.static_draft_forwards);
  EXPECT_EQ(Peer::draft_position(*executor_, sid), 64);
  EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(64, 14));
  EXPECT_EQ(
      prefilled.hidden_rows_d2h - start.hidden_rows_d2h,
      Peer::host_draft_inputs(*executor_) ? 64 : 0);
  // Staged slices with their waiting rows, then the waiting rows kept.
  EXPECT_EQ(
      prefilled.hidden_rows_d2d - start.hidden_rows_d2d,
      32 + 64 + 46 + 32 + 32 + 14);
  EXPECT_EQ(prefilled.hidden_rows_h2d, start.hidden_rows_h2d);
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
  // The prompt's 32-row storage shrank once; a full block then fits it.
  EXPECT_EQ(Peer::hidden_capacity(*executor_, sid), 17u);
  EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(80, 16));
}

#if !defined(EXECUTORCH_USE_HIP)
// A session's hidden rows come from the CUDA allocator's retaining pool in
// stream order: after the first session, opening, prefilling and closing one
// reuses the pool's memory instead of allocating device memory.
TEST_F(CudaDFlashNative, RepeatedSessionsReuseThePooledHiddenRows) {
  using executorch::extension::cuda::CudaAllocator;
  if (!CudaAllocator::memory_pools_supported(-1)) {
    GTEST_SKIP() << "CUDA memory pools required";
  }
  create();
  ASSERT_TRUE(executor_);
  const auto pool_attribute = [](cudaMemPoolAttr attribute) {
    std::uint64_t value = 0;
    const auto pool = CudaAllocator::pool_for_device(-1);
    EXPECT_NE(pool, nullptr);
    if (pool) {
      EXPECT_EQ(cudaMemPoolGetAttribute(pool, attribute, &value), cudaSuccess);
    }
    return value;
  };
  std::uint64_t reserved = 0;
  for (int session = 0; session < 6; ++session) {
    SCOPED_TRACE(::testing::Message() << "session " << session);
    const auto sid = open();
    b::BatchOutput out;
    ASSERT_TRUE(
        executor_->execute({{input(sid, 0, Tokens(78, 1), false)}}, out));
    Peer::check(*executor_, sid, 78);
    ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
    const auto used = pool_attribute(cudaMemPoolAttrUsedMemCurrent);
    const auto rows = Peer::hidden_capacity(*executor_, sid);
    ASSERT_GT(rows, 0u);
    executor_->close_session(sid);
    ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
    const auto closed = pool_attribute(cudaMemPoolAttrUsedMemCurrent);
    // 256-byte rows: hidden width 128 in BF16.
    ASSERT_GE(used, closed);
    EXPECT_GE(used - closed, rows * 256);
    if (session == 0) {
      reserved = pool_attribute(cudaMemPoolAttrReservedMemCurrent);
      continue;
    }
    // The pool is shared, and trimming it is allowed; growing it is not.
    EXPECT_LE(pool_attribute(cudaMemPoolAttrReservedMemCurrent), reserved);
  }
}
#endif // !EXECUTORCH_USE_HIP

// A call on another stream waits for the previous call's work, which device
// memory freed in stream order relies on.
TEST_F(CudaDFlashNative, CallOnAnotherStreamWaitsForThePreviousCall) {
  create();
  ASSERT_TRUE(executor_);
  const auto first = open();
  const auto second = open();
  cudaStream_t stream;
  ASSERT_EQ(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  std::atomic<bool> open_gate{false};
  // Opens the gate anyway if a call below waits for the gated stream.
  std::thread watchdog([&open_gate] {
    for (int i = 0; i < 1000 && !open_gate; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    open_gate = true;
  });
  {
    executorch::extension::cuda::CallerStreamGuard guard(stream);
    EXPECT_EQ(
        cudaLaunchHostFunc(
            stream,
            [](void* gate) {
              while (!static_cast<std::atomic<bool>*>(gate)->load()) {
                std::this_thread::yield();
              }
            },
            &open_gate),
        cudaSuccess);
    executor_->close_session(first);
  }
  executor_->close_session(second);
  EXPECT_EQ(cudaStreamQuery(cudaStreamPerThread), cudaErrorNotReady);
  open_gate = true;
  watchdog.join();
  EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(CudaDFlashNative, PromptWithinFreshContextWaitsThroughCloneAndRewind) {
  create();
  ASSERT_TRUE(executor_);
  const auto sid = open();
  // 30 prompt rows fit the 32-row fresh context: none is drafted yet, so a
  // clone or rewind inside them keeps the draft cache untouched.
  seed(sid, 30);
  EXPECT_GE(Peer::hidden_capacity(*executor_, sid), 30u);
  EXPECT_EQ(Peer::draft_position(*executor_, sid), 0);
  EXPECT_EQ(executor_->stats().draft_forwards, 0);
  const auto copy = executor_->clone(sid, 20);
  ASSERT_TRUE(copy);
  Peer::check(*executor_, *copy, 20);
  EXPECT_EQ(Peer::draft_position(*executor_, *copy), 0);
  EXPECT_EQ(Peer::hidden(*executor_, *copy), hidden_rows(0, 20));
  ASSERT_TRUE(Peer::rewind(*executor_, sid, 25));
  EXPECT_EQ(Peer::draft_position(*executor_, sid), 0);
  EXPECT_EQ(Peer::hidden(*executor_, sid), hidden_rows(0, 25));
  // Longer than a block, the waiting rows feed one dynamic draft per owner.
  fixture_->rejected.fill(0);
  executor_->set_sampling(*copy, {}, 0);
  b::BatchOutput out;
  ASSERT_TRUE(executor_->execute({{input(sid, 25, {1})}}, out));
  ASSERT_TRUE(out.outputs[0]);
  EXPECT_EQ(out.outputs[0]->tokens, predictions(25, 2));
  Peer::check(*executor_, sid, 27);
  // Consumed rows give their storage back to a block and a row.
  EXPECT_EQ(Peer::hidden_capacity(*executor_, sid), 17u);
  ASSERT_TRUE(executor_->execute({{input(*copy, 20, {1})}}, out));
  ASSERT_TRUE(out.outputs[0]);
  EXPECT_EQ(out.outputs[0]->tokens, predictions(20, 2));
  Peer::check(*executor_, *copy, 22);
  EXPECT_EQ(Peer::hidden_capacity(*executor_, *copy), 17u);
  EXPECT_EQ(executor_->stats().draft_forwards, 2);
  EXPECT_EQ(executor_->stats().static_draft_forwards, 0);
}

TEST_F(CudaDFlashNative, MixedBatchDraftsOnlyInOnePackedForward) {
  create();
  ASSERT_TRUE(executor_);
  const auto decoding = open();
  seed(decoding, 3);
  fixture_->rejected.fill(15);
  b::BatchOutput out;
  ASSERT_TRUE(executor_->execute({{input(decoding, 3, {1})}}, out));
  // A full bonus leaves a whole block of rows waiting.
  Peer::check(*executor_, decoding, 20);
  EXPECT_EQ(Peer::hidden(*executor_, decoding), hidden_rows(4, 16));
  // A prompt in the batch sends the decode owner through the target callback
  // as well. Its 17 rows and the 12 prompt rows fit one fresh context, so the
  // callback drafts neither and speculate packs both into one dynamic draft.
  const auto prompt = open();
  fixture_->rejected.fill(0);
  const auto before = executor_->stats();
  ASSERT_TRUE(executor_->execute(
      {{input(decoding, 20, {prediction(19)}),
        input(prompt, 0, Tokens(12, 1))}},
      out));
  ASSERT_TRUE(out.outputs[0] && out.outputs[1]);
  EXPECT_EQ(out.outputs[0]->tokens, predictions(20, 2));
  EXPECT_EQ(out.outputs[1]->tokens, predictions(11, 2));
  Peer::check(*executor_, decoding, 22);
  Peer::check(*executor_, prompt, 13);
  EXPECT_EQ(Peer::draft_position(*executor_, decoding), 21);
  EXPECT_EQ(Peer::draft_position(*executor_, prompt), 12);
  EXPECT_EQ(Peer::hidden(*executor_, decoding), hidden_rows(21, 1));
  EXPECT_EQ(Peer::hidden_capacity(*executor_, decoding), 17u);
  EXPECT_EQ(Peer::hidden(*executor_, prompt), hidden_rows(12, 1));
  const auto after = executor_->stats();
  EXPECT_EQ(after.target_preamble_calls - before.target_preamble_calls, 1);
  EXPECT_EQ(after.target_verify_calls - before.target_verify_calls, 1);
  EXPECT_EQ(after.draft_forwards - before.draft_forwards, 1);
  EXPECT_EQ(after.static_draft_forwards, before.static_draft_forwards);
  EXPECT_EQ(after.cycles - before.cycles, 2);
  // Staged and kept rows, the packed context, the verification snapshot and
  // the two kept anchors; an older program gathers the context to the host.
  const int packed = Peer::host_draft_inputs(*executor_) ? 0 : 29;
  EXPECT_EQ(
      after.hidden_rows_d2d - before.hidden_rows_d2d,
      29 + 29 + packed + 32 + 2);
  EXPECT_EQ(after.hidden_rows_d2h - before.hidden_rows_d2h, 29 - packed);
  EXPECT_EQ(after.hidden_rows_h2d, before.hidden_rows_h2d);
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

class CudaDFlashSequenceNative : public CudaDFlashNative {
 protected:
  const char* fixture_env() const override {
    return "ET_MUSE_DFLASH_SEQUENCE_TINY_DIR";
  }
};

TEST_F(
    CudaDFlashSequenceNative,
    SequenceTargetCompactionPreservesSpeculativeContinuation) {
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
      EXPECT_EQ(executor_->on_idle(), b::IdleMaintenanceResult::Ok);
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
TEST_F(
    CudaDFlashSequenceNative,
    SequenceDraftColumnsGrowAndCompactDuringSpeculation) {
  const auto& dir = dir_;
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
    // ...and, once the first few have run eagerly to warm the graph up, as
    // replays of a graph captured against the moved storage. A failed capture
    // would run the draft eagerly from then on, still counted as static and
    // computing the same logits. A capture's first launch counts as a replay,
    // so more replays than captures means a captured graph ran again.
    const auto captures = runs[1].draft_graph_final.captures -
        runs[1].draft_graph_at_compaction.captures;
    EXPECT_GT(captures, 0u);
    EXPECT_GT(
        runs[1].draft_graph_final.replays -
            runs[1].draft_graph_at_compaction.replays,
        captures);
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
