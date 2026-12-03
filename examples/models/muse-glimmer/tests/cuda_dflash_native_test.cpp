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
#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/llm/runner/model_metadata.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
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

namespace executorch::extension::llm::cache {
struct CellCacheTestPeer {
  static void set_tree_siblings_visible(CellCache& cache, bool visible) {
    cache.tree_siblings_visible_ = visible;
  }
  // Every cell's position and owners, appended to `bytes`.
  static void append_table(const CellCache& cache, std::string& bytes) {
    bytes.append(
        reinterpret_cast<const char*>(cache.pos_.data()),
        cache.pos_.size() * sizeof(cache.pos_[0]));
    bytes.append(
        reinterpret_cast<const char*>(cache.owners_.data()),
        cache.owners_.size() * sizeof(cache.owners_[0]));
  }
};
} // namespace executorch::extension::llm::cache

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
  // PairTree round limits: verify rows per forward, sessions per round, and
  // rows per sample_argmax call.
  static void set_tree_round(
      DFlash& executor,
      int rows,
      int owners,
      std::size_t argmax_rows) {
    executor.tree_rows_ = rows;
    executor.tree_owners_ = owners;
    executor.argmax_rows_ = argmax_rows;
  }
  static bool verify_tree(
      DFlash& executor,
      const std::vector<b::SessionId>& owners,
      const std::vector<b::Token>& anchors,
      const std::vector<std::vector<pairtree::Node>>& trees,
      b::BatchOutput& out) {
    std::vector<std::size_t> indices(owners.size());
    std::iota(indices.begin(), indices.end(), 0);
    return executor.verify_tree(owners, anchors, indices, trees, out) ==
        DFlash::DraftStatus::Ok;
  }
  static void set_pending(DFlash& executor, b::SessionId sid, b::Token token) {
    executor.sessions_.at(sid).pending = token;
  }
  static int tree_budget(const DFlash& executor) {
    return executor.tree_budget_;
  }
  static bool loaded(DFlash& executor, const char* method) {
    return executor.target_->module().is_method_loaded(method);
  }
  static std::vector<cb::ForwardMethodCalls> method_calls(DFlash& executor) {
    return executor.target_->method_calls();
  }
  // What an execution leaves behind: both caches' cell tables and every
  // session's frontier, pending token, cache positions and committed hidden
  // rows, in session order.
  static std::string state(DFlash& executor) {
    std::string bytes;
    auto append = [&bytes](const auto& value) {
      bytes.append(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    for (auto* control :
         {&executor.target_->cache_control(), executor.draft_ctl_}) {
      const auto* table = dynamic_cast<const cache::CellCache*>(control);
      EXPECT_NE(table, nullptr);
      if (table) {
        cache::CellCacheTestPeer::append_table(*table, bytes);
      }
    }
    std::map<b::SessionId, const DFlash::State*> sessions;
    for (const auto& [sid, state] : executor.sessions_) {
      sessions[sid] = &state;
    }
    for (const auto& [sid, state] : sessions) {
      append(sid);
      append(state->frontier);
      append(state->pending.value_or(-1));
      append(executor.target_->cache_control().pos(state->target_id));
      append(executor.draft_ctl_->pos(state->draft_id));
      bytes.append(
          reinterpret_cast<const char*>(state->hidden.data()),
          state->hidden.size());
    }
    return bytes;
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

// A zero tree budget runs Serial DFlash2 on every export; nullopt picks the
// mode from the export (resolve_dflash_mode).
rt::Result<llm::MuseGlimmerBackend> create_dflash2_fixture(
    const std::string& dir,
    std::optional<int> n_draft,
    int max_sessions = 2,
    std::optional<int> tree_budget = 0,
    bool serial_only = false,
    int max_decode_sequences = 4,
    std::string* note = nullptr) {
  llm::MuseGlimmerBackendConfig config;
  config.backend = "cuda";
  config.model_path = dir + "/model.pte";
  config.data_path = dir + "/aoti_cuda_blob.ptd";
  config.use_dflash = n_draft.has_value();
  config.dflash_n_draft = n_draft.value_or(0);
  config.dflash_tree_budget = tree_budget;
  config.dflash_serial_only = serial_only;
  config.max_decode_sequences = max_decode_sequences;
  config.max_sessions = max_sessions;
  config.max_session_tokens = 48;
  return llm::create_muse_glimmer_backend(config, note);
}

struct Generation {
  std::vector<Tokens> tokens;
  llm::CudaDFlashStats stats;
};

const std::vector<Tokens> kPrompts{{1, 7, 2}, {5, 2, 9, 11, 6, 4}};

struct Run {
  std::optional<int> n_draft; // nullopt = target-only
  std::optional<int> tree_budget = 0;
  // Per prompt; greedy when empty.
  std::vector<b::SamplingParams> sampling;
  std::vector<Tokens> prompts = kPrompts;
  std::size_t length = 20;
  std::function<void(DFlash&)> configure;
};

// Packed sessions decode `run.length` tokens each.
void generate(const std::string& dir, const Run& run, Generation& result) {
  auto backend = create_dflash2_fixture(
      dir, run.n_draft, static_cast<int>(run.prompts.size()), run.tree_budget);
  ASSERT_TRUE(backend.ok());
  auto& executor = *backend.get().executor;
  ASSERT_TRUE(executor.initialize());
  if (run.configure) {
    run.configure(static_cast<DFlash&>(executor));
  }
  std::map<b::SessionId, std::size_t> index;
  b::BatchInput batch;
  for (std::size_t i = 0; i < run.prompts.size(); ++i) {
    auto owner = executor.open_session();
    ASSERT_TRUE(owner);
    index[*owner] = i;
    executor.set_sampling(
        *owner,
        run.sampling.empty() ? b::SamplingParams{} : run.sampling[i],
        42 + i);
    batch.inputs.push_back(input(*owner, 0, run.prompts[i]));
  }
  result.tokens.assign(run.prompts.size(), {});
  while (!batch.inputs.empty()) {
    b::BatchOutput out;
    ASSERT_TRUE(executor.execute(batch, out));
    ASSERT_EQ(out.outputs.size(), batch.inputs.size());
    b::BatchInput next;
    for (std::size_t i = 0; i < out.outputs.size(); ++i) {
      const auto owner = batch.inputs[i].sid;
      const auto prompt = index.at(owner);
      ASSERT_TRUE(out.outputs[i]);
      const auto& tokens = out.outputs[i]->tokens;
      ASSERT_FALSE(tokens.empty());
      auto& sequence = result.tokens[prompt];
      sequence.insert(sequence.end(), tokens.begin(), tokens.end());
      if (sequence.size() < run.length) {
        next.inputs.push_back(input(
            owner,
            run.prompts[prompt].size() + sequence.size() - 1,
            {sequence.back()}));
      } else {
        sequence.resize(run.length);
      }
    }
    batch = std::move(next);
  }
  if (run.n_draft) {
    result.stats = static_cast<DFlash&>(executor).stats();
    EXPECT_EQ(result.stats.failed_batches, 0u);
  }
}

// Tree and linear steps can run different static forwards, whose BF16
// activations round differently.
bool close(float actual, float expected) {
  return std::abs(actual - expected) <= 0.02f + 0.02f * std::abs(expected);
}

int not_close(
    const std::vector<float>& actual,
    const std::vector<float>& expected) {
  int count = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    count += !close(actual[i], expected[i]);
  }
  return count;
}

float max_difference(const std::vector<float>& a, const std::vector<float>& b) {
  float result = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}

std::int64_t argmax(const std::vector<float>& row) {
  return std::max_element(row.begin(), row.end()) - row.begin();
}

// Whether `actual`'s argmax is a maximum of `expected` too, up to rounding: a
// near-tie may resolve either way.
bool same_argmax(
    const std::vector<float>& actual,
    const std::vector<float>& expected) {
  return close(
      expected[argmax(actual)],
      *std::max_element(expected.begin(), expected.end()));
}

// The target's taps for every position of `tokens`, one linear forward.
std::vector<std::vector<float>> linear_taps(
    const std::string& dir,
    const Tokens& tokens) {
  cb::CudaExecutorConfig config;
  config.model_path = dir + "/model.pte";
  config.data_files = {dir + "/aoti_cuda_blob.ptd"};
  config.max_session_tokens = 48;
  auto created = cb::CudaExecutor::create(config);
  std::vector<std::vector<float>> rows(tokens.size());
  if (!created.ok() || !created.get()->initialize()) {
    ADD_FAILURE() << "could not load " << dir;
    return {};
  }
  auto& target = *created.get();
  const auto seq = target.cache_control().seq_new();
  cb::RawTargetStep step;
  step.tokens.assign(tokens.begin(), tokens.end());
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    step.positions.push_back(i);
  }
  step.seq_ids.assign(tokens.size(), *seq);
  step.logit_indices = {static_cast<std::int64_t>(tokens.size()) - 1};
  const bool ok =
      target.execute_raw(step, [&](const cb::RawTargetOutput& output) {
        if (!output.taps ||
            output.taps->scalar_type() != aten::ScalarType::BFloat16) {
          return false;
        }
        const auto width = static_cast<std::size_t>(output.taps->size(2));
        std::vector<std::uint16_t> bits(output.length * width);
        if (cudaMemcpy(
                bits.data(),
                output.taps->const_data_ptr(),
                bits.size() * 2,
                cudaMemcpyDefault) != cudaSuccess) {
          return false;
        }
        for (int row = 0; row < output.length; ++row) {
          auto& values = rows[output.offset + row];
          for (std::size_t column = 0; column < width; ++column) {
            const std::uint32_t word = bits[row * width + column] << 16;
            float value;
            std::memcpy(&value, &word, sizeof(value));
            values.push_back(value);
          }
        }
        return true;
      });
  EXPECT_TRUE(ok);
  return rows;
}

// Logits of the step's selected rows, in logit_indices order.
std::vector<std::vector<float>> step_logits(
    cb::CudaExecutor& target,
    const cb::RawTargetStep& step) {
  std::vector<std::vector<float>> rows(step.logit_indices.size());
  const bool ok =
      target.execute_raw(step, [&](const cb::RawTargetOutput& output) {
        if (output.logits.scalar_type() != aten::ScalarType::Float) {
          return false;
        }
        const auto vocab = static_cast<std::size_t>(target.vocab_size());
        const auto* logits =
            static_cast<const float*>(output.logits.const_data_ptr());
        const auto stream =
            executorch::extension::cuda::getCallerStream().value_or(
                cudaStreamPerThread);
        for (std::size_t row = 0; row < output.selected_indices.size(); ++row) {
          auto& values = rows[output.selected_indices[row]];
          values.resize(vocab);
          if (cudaMemcpyAsync(
                  values.data(),
                  logits + row * vocab,
                  vocab * sizeof(float),
                  cudaMemcpyDefault,
                  stream) != cudaSuccess) {
            return false;
          }
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
      });
  EXPECT_TRUE(ok);
  return rows;
}

// Greedy decoding, checked token by token against target-only forwards over
// the prompt and the session's own earlier tokens (teacher forcing). Each
// token must be the target's argmax, or score within a few BF16 ulps of it:
// the random fixture's target can score two tokens that close, and forwards of
// different widths round them differently. Returns the near-ties taken.
int expect_greedy(
    const std::string& dir,
    const std::vector<Tokens>& prompts,
    const std::vector<Tokens>& actual) {
  cb::CudaExecutorConfig config;
  config.model_path = dir + "/model.pte";
  config.data_files = {dir + "/aoti_cuda_blob.ptd"};
  config.max_session_tokens = 48;
  auto created = cb::CudaExecutor::create(config);
  if (!created.ok() || !created.get()->initialize()) {
    ADD_FAILURE() << "could not load " << dir;
    return 0;
  }
  auto& target = *created.get();
  const auto seq = target.cache_control().seq_new();
  int near_ties = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    Tokens context = prompts[i];
    for (std::size_t j = 0; j < actual[i].size(); ++j) {
      EXPECT_TRUE(target.cache_control().rewind(*seq, 0));
      cb::RawTargetStep step;
      step.tokens.assign(context.begin(), context.end());
      for (std::size_t k = 0; k < context.size(); ++k) {
        step.positions.push_back(k);
      }
      step.seq_ids.assign(context.size(), *seq);
      step.logit_indices = {static_cast<std::int64_t>(context.size()) - 1};
      const auto logits = step_logits(target, step);
      if (logits.size() != 1 || logits[0].empty()) {
        ADD_FAILURE() << "target-only forward failed";
        return near_ties;
      }
      const auto& row = logits[0];
      const auto best = argmax(row);
      const auto token = actual[i][j];
      if (static_cast<b::Token>(best) != token) {
        // Four ulps of a BF16 value at the best logit's scale.
        const float ulp = std::ldexp(
            1.0f, std::ilogb(std::max(std::abs(row[best]), 1e-30f)) - 7);
        std::printf(
            "session %zu token %zu: near-tie, %llu scores %g, argmax %lld %g\n",
            i,
            j,
            static_cast<unsigned long long>(token),
            row[token],
            static_cast<long long>(best),
            row[best]);
        EXPECT_LE(row[best] - row[token], 4 * ulp)
            << "session " << i << " token " << j << " is not the target's";
        ++near_ties;
      }
      context.push_back(token);
    }
  }
  return near_ties;
}

std::vector<float> bf16_row(
    const std::vector<std::uint8_t>& bytes,
    std::size_t row,
    std::size_t width) {
  std::vector<float> values(width);
  for (std::size_t column = 0; column < width; ++column) {
    std::uint16_t bits;
    std::memcpy(&bits, bytes.data() + (row * width + column) * 2, 2);
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16;
    std::memcpy(&values[column], &word, sizeof(float));
  }
  return values;
}

const char* pairtree_fixture() {
  const char* dir = std::getenv("ET_MUSE_DFLASH2_TINY_DIR");
  return dir && *dir ? dir : nullptr;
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
  auto generate = [&](std::optional<int> n_draft,
                      std::vector<Tokens>& generated) {
    auto backend = create_dflash2_fixture(dir, n_draft);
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
  ASSERT_NO_FATAL_FAILURE(generate(std::nullopt, expected));
  for (const int proposals : {3, 7, kMaxProposals, 0}) {
    SCOPED_TRACE(::testing::Message() << "dflash_n_draft=" << proposals);
    std::vector<Tokens> actual;
    ASSERT_NO_FATAL_FAILURE(generate(proposals, actual));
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

// PairTree DFlash2 keeps greedy decoding exact: two packed sessions match
// Serial DFlash2 and target-only decoding.
TEST(CudaDFlash2Native, PairTreeMatchesSerialAndTargetOnly) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir = std::string(pairtree_fixture()) + "/pairtree";
  Generation target, serial;
  ASSERT_NO_FATAL_FAILURE(generate(dir, {std::nullopt}, target));
  ASSERT_NO_FATAL_FAILURE(generate(dir, {0}, serial));
  EXPECT_EQ(serial.tokens, target.tokens);
  EXPECT_EQ(serial.stats.tree_cycles, 0u);
  EXPECT_EQ(serial.stats.tree_fallback_cycles, 0u);
  for (const int budget : {1, 4, 15}) {
    SCOPED_TRACE(::testing::Message() << "dflash_tree_budget=" << budget);
    Generation tree;
    ASSERT_NO_FATAL_FAILURE(generate(dir, {0, budget}, tree));
    EXPECT_LE(expect_greedy(dir, kPrompts, tree.tokens), 2);
    EXPECT_GT(tree.stats.tree_cycles, 0u);
    EXPECT_EQ(tree.stats.tree_cycles, tree.stats.cycles);
    EXPECT_EQ(tree.stats.tree_fallback_cycles, 0u);
    EXPECT_LE(tree.stats.proposed, tree.stats.cycles * budget);
    EXPECT_EQ(tree.stats.bonuses + tree.stats.rejected, tree.stats.cycles);
    EXPECT_EQ(
        tree.stats.target_verify_forwards, tree.stats.target_verify_calls);
  }
}

// One target tree step against the same paths run one by one: every node's
// logits match its own path's, the retained path continues like the linear
// sequence, and with siblings visible (the cell cache's test hook) the
// comparison fails.
TEST(CudaDFlash2Native, TreeStepMatchesEachPathRunAlone) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir = std::string(pairtree_fixture()) + "/pairtree";
  cb::CudaExecutorConfig config;
  config.model_path = dir + "/model.pte";
  config.data_files = {dir + "/aoti_cuda_blob.ptd"};
  config.max_session_tokens = 48;
  auto created = cb::CudaExecutor::create(config);
  ASSERT_TRUE(created.ok());
  auto& target = *created.get();
  ASSERT_TRUE(target.initialize());
  ASSERT_TRUE(target.cache_control().supports_tree_steps());
  auto& control = target.cache_control();
  const auto seq = control.seq_new();
  ASSERT_TRUE(seq);
  const auto run = [&](const std::vector<std::int64_t>& tokens,
                       std::int64_t start,
                       std::vector<std::int32_t> parents,
                       std::vector<std::int64_t> positions) {
    cb::RawTargetStep step;
    step.tokens = tokens;
    step.positions = std::move(positions);
    step.seq_ids.assign(tokens.size(), *seq);
    step.parents = std::move(parents);
    if (step.positions.empty()) {
      for (std::size_t i = 0; i < tokens.size(); ++i) {
        step.positions.push_back(start + i);
      }
    }
    step.logit_indices.resize(tokens.size());
    std::iota(step.logit_indices.begin(), step.logit_indices.end(), 0);
    return step_logits(target, step);
  };
  constexpr int kStart = 5;
  ASSERT_EQ(run({1, 7, 2, 5, 9}, 0, {}, {}).size(), 5u);
  // Root 11 with three children; every depth has siblings.
  const std::vector<std::int32_t> parents{
      -1, 0, 0, 0, 1, 1, 2, 4, 4, 5, 7, 3, 6, 10, 8, 9};
  std::vector<std::int64_t> tokens{11}, positions{kStart};
  std::vector<std::vector<std::int64_t>> paths{{11}};
  for (std::size_t i = 1; i < parents.size(); ++i) {
    tokens.push_back(100 + i);
    positions.push_back(positions[parents[i]] + 1);
    paths.push_back(paths[parents[i]]);
    paths.back().push_back(tokens.back());
  }
  std::vector<std::vector<float>> expected;
  for (const auto& path : paths) {
    ASSERT_TRUE(control.rewind(*seq, kStart));
    expected.push_back(run(path, kStart, {}, {}).back());
  }
  ASSERT_TRUE(control.rewind(*seq, kStart));
  const auto compare = [&](bool leak) {
    c::CellCacheTestPeer::set_tree_siblings_visible(
        static_cast<c::CellCache&>(control), leak);
    const auto actual = run(tokens, kStart, parents, positions);
    c::CellCacheTestPeer::set_tree_siblings_visible(
        static_cast<c::CellCache&>(control), false);
    float difference = 0;
    int differing = 0, mismatched = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      difference = std::max(difference, max_difference(actual[i], expected[i]));
      differing += not_close(actual[i], expected[i]);
      mismatched += !same_argmax(actual[i], expected[i]);
    }
    std::printf(
        "tree step, siblings %s: max |logit difference| %g, %d logits beyond "
        "rounding, %d argmax mismatches\n",
        leak ? "visible" : "hidden",
        difference,
        differing,
        mismatched);
    return std::pair{differing, mismatched};
  };
  const auto [exact, exact_mismatched] = compare(false);
  EXPECT_EQ(exact, 0);
  EXPECT_EQ(exact_mismatched, 0);
  // Keep root -> 101 -> 104 -> 107 -> 110 -> 113, then continue linearly.
  const std::vector<std::int32_t> keep{0, 1, 4, 7, 10, 13};
  ASSERT_TRUE(control.retain_tree(keep));
  ASSERT_EQ(control.pos(*seq), kStart + 6);
  const auto continued = run({99}, kStart + 6, {}, {}).back();
  ASSERT_TRUE(control.rewind(*seq, kStart));
  auto linear = paths[13];
  linear.push_back(99);
  const auto reference = run(linear, kStart, {}, {}).back();
  EXPECT_TRUE(same_argmax(continued, reference));
  EXPECT_EQ(not_close(continued, reference), 0);

  ASSERT_TRUE(control.rewind(*seq, kStart));
  const auto [leaked, leaked_mismatched] = compare(true);
  EXPECT_GT(leaked, 0);
  ASSERT_TRUE(control.retain_tree({0}));
}

// Sampled sessions run Serial DFlash2 in rounds of their own, so a greedy
// session sharing their batch still gets trees.
TEST(CudaDFlash2Native, PairTreeLeavesSampledSessionsToSerialDFlash2) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir = std::string(pairtree_fixture()) + "/pairtree";
  const b::SamplingParams sampled{0.8f, 0.9f, 7};
  Generation serial, tree;
  ASSERT_NO_FATAL_FAILURE(generate(dir, {0, 0, {sampled, sampled}}, serial));
  ASSERT_NO_FATAL_FAILURE(generate(dir, {0, 15, {sampled, sampled}}, tree));
  EXPECT_EQ(tree.tokens, serial.tokens);
  EXPECT_EQ(tree.stats.tree_cycles, 0u);
  EXPECT_GT(tree.stats.cycles, 0u);
  EXPECT_EQ(tree.stats.tree_fallback_cycles, tree.stats.cycles);

  Generation target, mixed;
  ASSERT_NO_FATAL_FAILURE(generate(dir, {std::nullopt}, target));
  ASSERT_NO_FATAL_FAILURE(generate(dir, {0, 15, {{}, sampled}}, mixed));
  EXPECT_LE(expect_greedy(dir, {kPrompts[0]}, {mixed.tokens[0]}), 2);
  EXPECT_GT(mixed.stats.tree_cycles, 0u);
  EXPECT_GT(mixed.stats.tree_fallback_cycles, 0u);
  EXPECT_EQ(
      mixed.stats.tree_cycles + mixed.stats.tree_fallback_cycles,
      mixed.stats.cycles);
}

// Four sessions, greedy and sampled interleaved, verify in one tree round and
// one Serial DFlash2 round per batch, not one round per run of a kind.
TEST(CudaDFlash2Native, PairTreeGroupsGreedySessionsAcrossTheBatch) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir = std::string(pairtree_fixture()) + "/pairtree";
  const b::SamplingParams sampled{0.8f, 0.9f, 7};
  const std::vector<Tokens> prompts{
      {1, 7, 2}, {3, 8}, {5, 2, 9, 11, 6, 4}, {4, 4, 1}};
  Generation target, mixed;
  ASSERT_NO_FATAL_FAILURE(
      generate(dir, {std::nullopt, 0, {}, prompts}, target));
  ASSERT_NO_FATAL_FAILURE(
      generate(dir, {0, 15, {{}, sampled, {}, sampled}, prompts}, mixed));
  EXPECT_LE(
      expect_greedy(
          dir, {prompts[0], prompts[2]}, {mixed.tokens[0], mixed.tokens[2]}),
      2);
  EXPECT_GT(mixed.stats.tree_cycles, 0u);
  EXPECT_GT(mixed.stats.tree_fallback_cycles, 0u);
  EXPECT_LE(mixed.stats.target_verify_calls, 2 * mixed.stats.executions);
}

// The controlled fixture's draft proposes the target's own tokens as low-ranked
// siblings, so trees accept longer paths than Serial DFlash2 does, across the
// target's sliding window.
TEST(CudaDFlash2Native, PairTreeAcceptsSiblingsSerialDFlash2Rejects) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir =
      std::string(pairtree_fixture()) + "/pairtree/controlled";
  const std::vector<Tokens> prompts{{1, 7}, {2, 3, 8}};
  Generation target, serial, tree;
  ASSERT_NO_FATAL_FAILURE(
      generate(dir, {std::nullopt, 0, {}, prompts}, target));
  ASSERT_NO_FATAL_FAILURE(generate(dir, {3, 0, {}, prompts}, serial));
  ASSERT_NO_FATAL_FAILURE(generate(dir, {3, 15, {}, prompts}, tree));
  EXPECT_EQ(serial.tokens, target.tokens);
  EXPECT_EQ(tree.tokens, target.tokens);
  std::printf(
      "controlled: serial %llu/%llu accepted in %llu cycles, tree %llu/%llu in "
      "%llu cycles\n",
      static_cast<unsigned long long>(serial.stats.accepted),
      static_cast<unsigned long long>(serial.stats.proposed),
      static_cast<unsigned long long>(serial.stats.cycles),
      static_cast<unsigned long long>(tree.stats.accepted),
      static_cast<unsigned long long>(tree.stats.proposed),
      static_cast<unsigned long long>(tree.stats.cycles));
  EXPECT_EQ(tree.stats.tree_cycles, tree.stats.cycles);
  EXPECT_GT(tree.stats.accepted, serial.stats.accepted);
  EXPECT_LT(tree.stats.cycles, serial.stats.cycles);
  EXPECT_GT(tree.stats.proposed, tree.stats.accepted);
}

// Trees built by hand from the target's own continuation, with a decoy sibling
// and nephew at every depth: verify_tree must commit each session's whole path,
// its rows of target hidden state and its cells, splitting the argmax over
// several sample_argmax calls, and decoding must then continue exactly.
TEST(CudaDFlash2Native, VerifyTreeCommitsPathTokensRowsAndCells) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir = std::string(pairtree_fixture()) + "/pairtree";
  Generation target;
  ASSERT_NO_FATAL_FAILURE(generate(dir, {std::nullopt}, target));
  std::vector<std::vector<std::vector<float>>> taps;
  for (std::size_t i = 0; i < kPrompts.size(); ++i) {
    Tokens sequence = kPrompts[i];
    sequence.insert(
        sequence.end(), target.tokens[i].begin(), target.tokens[i].end());
    taps.push_back(linear_taps(dir, sequence));
    ASSERT_EQ(taps.back().size(), sequence.size());
  }
  auto backend = create_dflash2_fixture(dir, 0, 2, 15);
  ASSERT_TRUE(backend.ok());
  auto& executor = static_cast<DFlash&>(*backend.get().executor);
  ASSERT_TRUE(executor.initialize());
  std::vector<b::SessionId> owners;
  b::BatchInput batch;
  for (const auto& prompt : kPrompts) {
    owners.push_back(*executor.open_session());
    executor.set_sampling(owners.back(), {}, 0);
    batch.inputs.push_back(input(owners.back(), 0, prompt));
  }
  b::BatchOutput first;
  ASSERT_TRUE(executor.execute(batch, first));
  std::vector<Tokens> emitted;
  for (std::size_t i = 0; i < owners.size(); ++i) {
    ASSERT_TRUE(first.outputs[i]);
    emitted.push_back(first.outputs[i]->tokens);
  }
  const std::array<int, 2> depths{5, 3};
  std::vector<std::vector<llm::pairtree::Node>> trees;
  std::vector<b::Token> anchors;
  std::vector<int> starts;
  for (std::size_t i = 0; i < owners.size(); ++i) {
    const auto& expected = target.tokens[i];
    const std::size_t done = emitted[i].size();
    ASSERT_LE(done + depths[i] + 1, expected.size());
    ASSERT_TRUE(
        std::equal(emitted[i].begin(), emitted[i].end(), expected.begin()));
    anchors.push_back(emitted[i].back());
    starts.push_back(static_cast<int>(kPrompts[i].size() + done - 1));
    std::vector<llm::pairtree::Node> nodes;
    int parent = -1;
    for (int depth = 1; depth <= depths[i]; ++depth) {
      const auto want = static_cast<std::int64_t>(expected[done - 1 + depth]);
      nodes.push_back({(want + 7) % 200000, parent, depth, 0});
      nodes.push_back(
          {(want + 11) % 200000,
           static_cast<int>(nodes.size()) - 1,
           depth + 1,
           0});
      nodes.push_back({want, parent, depth, 0});
      parent = static_cast<int>(nodes.size()) - 1;
    }
    trees.push_back(std::move(nodes));
  }
  Peer::set_tree_round(executor, 32, 2, 3);
  const auto before = executor.stats();
  b::BatchOutput out;
  for (const auto owner : owners) {
    out.outputs.push_back(b::Output{owner, {}});
  }
  ASSERT_TRUE(Peer::verify_tree(executor, owners, anchors, trees, out));
  const auto after = executor.stats();
  EXPECT_EQ(after.tree_cycles - before.tree_cycles, 2u);
  EXPECT_EQ(after.accepted - before.accepted, 8u);
  for (std::size_t i = 0; i < owners.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& expected = target.tokens[i];
    const std::size_t done = emitted[i].size();
    ASSERT_TRUE(out.outputs[i]);
    EXPECT_EQ(
        out.outputs[i]->tokens,
        Tokens(
            expected.begin() + done, expected.begin() + done + depths[i] + 1));
    Peer::check(executor, owners[i], starts[i] + depths[i] + 1);
    const auto& hidden = Peer::hidden(executor, owners[i]);
    const std::size_t width = taps[i][0].size();
    const std::size_t rows = hidden.size() / (2 * width);
    ASSERT_GE(rows, static_cast<std::size_t>(depths[i] + 1));
    for (int row = 0; row <= depths[i]; ++row) {
      const auto actual = bf16_row(hidden, rows - (depths[i] + 1) + row, width);
      EXPECT_EQ(not_close(actual, taps[i][starts[i] + row]), 0)
          << "hidden row for position " << starts[i] + row;
    }
    Peer::set_pending(executor, owners[i], out.outputs[i]->tokens.back());
    emitted[i].insert(
        emitted[i].end(),
        out.outputs[i]->tokens.begin(),
        out.outputs[i]->tokens.end());
  }
  // Decode the rest and compare with target-only decoding.
  Peer::set_tree_round(executor, 32, 2, 64);
  while (true) {
    b::BatchInput next;
    for (std::size_t i = 0; i < owners.size(); ++i) {
      if (emitted[i].size() < target.tokens[i].size()) {
        next.inputs.push_back(input(
            owners[i],
            kPrompts[i].size() + emitted[i].size() - 1,
            {emitted[i].back()}));
      }
    }
    if (next.inputs.empty()) {
      break;
    }
    b::BatchOutput decoded;
    ASSERT_TRUE(executor.execute(next, decoded));
    for (std::size_t i = 0; i < next.inputs.size(); ++i) {
      const auto index = next.inputs[i].sid == owners[0] ? 0 : 1;
      ASSERT_TRUE(decoded.outputs[i]);
      emitted[index].insert(
          emitted[index].end(),
          decoded.outputs[i]->tokens.begin(),
          decoded.outputs[i]->tokens.end());
    }
  }
  for (std::size_t i = 0; i < owners.size(); ++i) {
    emitted[i].resize(target.tokens[i].size());
  }
  EXPECT_LE(expect_greedy(dir, kPrompts, emitted), 2);
}

// One session per round with the largest budget, so its tree is capped by the
// context left near the end; and two sessions sharing an 8-row forward.
TEST(CudaDFlash2Native, PairTreeBudgetsShrinkToTheForwardAndTheContext) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir = std::string(pairtree_fixture()) + "/pairtree";
  Generation target, single, shared;
  ASSERT_NO_FATAL_FAILURE(
      generate(dir, {std::nullopt, 0, {}, kPrompts, 30}, target));
  ASSERT_NO_FATAL_FAILURE(generate(
      dir,
      {0,
       31,
       {},
       kPrompts,
       30,
       [](DFlash& executor) { Peer::set_tree_round(executor, 32, 1, 64); }},
      single));
  EXPECT_LE(expect_greedy(dir, kPrompts, single.tokens), 2);
  EXPECT_GT(single.stats.tree_cycles, 0u);
  EXPECT_EQ(single.stats.target_verify_calls, single.stats.tree_cycles);
  EXPECT_LE(single.stats.proposed, single.stats.cycles * 31);
  ASSERT_NO_FATAL_FAILURE(generate(
      dir,
      {0,
       15,
       {},
       kPrompts,
       30,
       [](DFlash& executor) { Peer::set_tree_round(executor, 8, 2, 64); }},
      shared));
  EXPECT_LE(expect_greedy(dir, kPrompts, shared.tokens), 2);
  EXPECT_GT(shared.stats.tree_cycles, 0u);
  // Every round's roots and nodes fit its 8-row forward.
  EXPECT_LE(
      shared.stats.proposed + shared.stats.tree_cycles,
      8 * shared.stats.target_verify_calls);
  EXPECT_LE(
      single.stats.proposed + single.stats.tree_cycles,
      32 * single.stats.target_verify_calls);
}

TEST(CudaDFlash2Native, PairTreeNeedsItsExportAndAWideEnoughForward) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string dir = pairtree_fixture();
  // The plain DFlash2 export has no candidate logits; it still runs serially.
  EXPECT_EQ(
      create_dflash2_fixture(dir, 0, 2, 4).error(), rt::Error::InvalidProgram);
  EXPECT_EQ(create_dflash2_fixture(dir, 0, 2, 0).error(), rt::Error::Ok);
  // The widest static target forward takes 32 tokens: one root and 31 nodes.
  EXPECT_EQ(
      create_dflash2_fixture(dir + "/pairtree", 0, 2, 32).error(),
      rt::Error::InvalidArgument);
  EXPECT_EQ(
      create_dflash2_fixture(dir + "/pairtree", 0, 2, 31).error(),
      rt::Error::Ok);
  EXPECT_EQ(
      create_dflash2_fixture(dir + "/pairtree", std::nullopt, 2, 4).error(),
      rt::Error::InvalidArgument);
}

// A --dflash2-pairtree export runs PairTree DFlash2 unless asked not to;
// Serial DFlash2 never loads draft_forward_pairtree.
TEST(CudaDFlash2Native, PairTreeIsTheDefaultOnItsExport) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string plain = pairtree_fixture();
  const std::string pairtree = plain + "/pairtree";
  const auto method = llm::kDFlash2PairTreeMethod;
  for (const auto& [dir, serial_only, decodes, budget, says] :
       {std::tuple{pairtree, false, 4, 15, "PairTree DFlash2, tree budget 15"},
        std::tuple{pairtree, false, 1, 31, "PairTree DFlash2, tree budget 31"},
        std::tuple{pairtree, true, 4, 0, "Serial DFlash2 (serial-only"},
        std::tuple{plain, false, 1, 0, "--dflash2-pairtree"}}) {
    std::string note;
    auto backend = create_dflash2_fixture(
        dir, 0, 2, std::nullopt, serial_only, decodes, &note);
    ASSERT_TRUE(backend.ok());
    EXPECT_NE(note.find(says), std::string::npos) << note;
    auto& executor = static_cast<DFlash&>(*backend.get().executor);
    ASSERT_TRUE(executor.initialize());
    EXPECT_EQ(Peer::tree_budget(executor), budget);
    EXPECT_EQ(executor.stats().tree_budget, static_cast<std::uint64_t>(budget));
    EXPECT_EQ(Peer::loaded(executor, method), budget > 0);
  }
  std::string note;
  EXPECT_EQ(
      create_dflash2_fixture(pairtree, 0, 2, 15, true, 4, &note).error(),
      rt::Error::InvalidArgument);
  EXPECT_NE(note.find("dflash_serial_only"), std::string::npos) << note;
  EXPECT_EQ(
      create_dflash2_fixture(plain, 0, 2, 15, false, 4, &note).error(),
      rt::Error::InvalidProgram);
  EXPECT_NE(note.find("--dflash2-pairtree"), std::string::npos) << note;
  EXPECT_EQ(
      create_dflash2_fixture(pairtree, 0, 2, 0, true).error(), rt::Error::Ok);
}

struct Script {
  std::vector<Tokens> tokens; // per session, every turn
  std::vector<std::string> states; // Peer::state after every execution
  llm::CudaDFlashStats stats;
  std::vector<cb::ForwardMethodCalls> calls;
  bool pairtree_loaded = false;
};

// `sessions` sessions, every third one sampled, decode at least 10 tokens.
// Then the first is closed and a new session opened (its cells are reused),
// every other session takes a second turn, and the open sessions decode at
// least 6 more tokens. Last, the first open one is resubmitted from at least
// three tokens back and the open sessions decode at least 4 more.
void run_script(
    const std::string& dir,
    int sessions,
    std::optional<int> tree_budget,
    bool serial_only,
    Script& result) {
  auto backend =
      create_dflash2_fixture(dir, 0, sessions, tree_budget, serial_only);
  ASSERT_TRUE(backend.ok());
  auto& executor = static_cast<DFlash&>(*backend.get().executor);
  ASSERT_TRUE(executor.initialize());
  struct Slot {
    b::SessionId sid;
    Tokens history; // prompts and outputs
    std::size_t fed = 0; // history tokens in the session's context
    std::size_t goal = 0; // history size to stop at
  };
  constexpr std::size_t kRoom = 44; // below max_session_tokens
  auto prompt = [](int seed) {
    Tokens tokens;
    for (int k = 0; k < 2 + seed % 5; ++k) {
      tokens.push_back(1 + (17 * seed + 5 * k) % 1000);
    }
    return tokens;
  };
  std::vector<Slot> slots;
  auto open = [&](int seed) {
    auto owner = executor.open_session();
    ASSERT_TRUE(owner);
    const b::SamplingParams sampled{0.8f, 0.9f, 7};
    executor.set_sampling(
        *owner, seed % 3 == 2 ? sampled : b::SamplingParams{}, 42 + seed);
    slots.push_back({*owner, prompt(seed)});
  };
  auto decode = [&](std::size_t tokens) {
    for (auto& slot : slots) {
      slot.goal = std::min(kRoom, slot.history.size() + tokens);
    }
    for (;;) {
      b::BatchInput batch;
      std::vector<Slot*> fed;
      for (auto& slot : slots) {
        if (slot.history.size() < slot.goal) {
          batch.inputs.push_back(input(
              slot.sid,
              static_cast<int>(slot.fed),
              Tokens(slot.history.begin() + slot.fed, slot.history.end())));
          slot.fed = slot.history.size();
          fed.push_back(&slot);
        }
      }
      if (fed.empty()) {
        return;
      }
      b::BatchOutput out;
      ASSERT_TRUE(executor.execute(batch, out));
      ASSERT_EQ(out.outputs.size(), fed.size());
      for (std::size_t i = 0; i < fed.size(); ++i) {
        ASSERT_TRUE(out.outputs[i]);
        const auto& tokens = out.outputs[i]->tokens;
        ASSERT_FALSE(tokens.empty());
        fed[i]->history.insert(
            fed[i]->history.end(), tokens.begin(), tokens.end());
        // The last output is fed with the next input.
        fed[i]->fed = fed[i]->history.size() - 1;
      }
      result.states.push_back(Peer::state(executor));
    }
  };
  for (int i = 0; i < sessions; ++i) {
    ASSERT_NO_FATAL_FAILURE(open(i));
  }
  ASSERT_NO_FATAL_FAILURE(decode(10));
  result.tokens.push_back(slots.front().history);
  executor.close_session(slots.front().sid);
  slots.erase(slots.begin());
  ASSERT_NO_FATAL_FAILURE(open(sessions));
  for (std::size_t i = 1; i < slots.size(); i += 2) {
    auto& history = slots[i].history;
    if (history.size() + 4 < kRoom) {
      history.insert(history.end(), {3, 5, 8, 13});
    }
  }
  ASSERT_NO_FATAL_FAILURE(decode(6));
  // A rewind: one session continues from an earlier position.
  auto& history = slots.front().history;
  history.resize(std::min(history.size() - 3, kRoom - 8));
  slots.front().fed = history.size() - 1;
  history.insert(history.end(), {21, 34});
  ASSERT_NO_FATAL_FAILURE(decode(4));
  for (const auto& slot : slots) {
    result.tokens.push_back(slot.history);
  }
  result.stats = executor.stats();
  result.calls = Peer::method_calls(executor);
  result.pairtree_loaded = Peer::loaded(executor, llm::kDFlash2PairTreeMethod);
}

// The PairTree export shares every program but draft_forward_pairtree with
// the plain one, and the fixture exports both in one process, so their
// kernels match (the exporter checks it). Serial-only and a zero budget on it
// must then be bit-identical to Serial DFlash2 on the plain export: tokens,
// committed hidden rows, both caches' cells after every execution, the stats
// and the target forwards called. PairTree DFlash2 must not be.
TEST(CudaDFlash2Native, SerialOnlyRunsThePairTreeExportAsThePlainOne) {
  if (!pairtree_fixture()) {
    GTEST_SKIP() << "Set ET_MUSE_DFLASH2_TINY_DIR to the --dflash2 fixture";
  }
  rt::runtime_init();
  const std::string root = pairtree_fixture();
  // The random fixture accepts almost nothing; the controlled one accepts
  // most proposals.
  for (const auto& [plain, pairtree, sessions] :
       {std::tuple{root + "/pairtree/plain", root + "/pairtree", 1},
        std::tuple{root + "/pairtree/plain", root + "/pairtree", 4},
        std::tuple{root + "/pairtree/plain", root + "/pairtree", 16},
        std::tuple{
            root + "/pairtree/controlled_plain",
            root + "/pairtree/controlled",
            1},
        std::tuple{
            root + "/pairtree/controlled_plain",
            root + "/pairtree/controlled",
            4},
        std::tuple{
            root + "/pairtree/controlled_plain",
            root + "/pairtree/controlled",
            16}}) {
    SCOPED_TRACE(pairtree + ", " + std::to_string(sessions) + " sessions");
    Script expected;
    ASSERT_NO_FATAL_FAILURE(
        run_script(plain, sessions, std::nullopt, false, expected));
    EXPECT_EQ(expected.stats.tree_budget, 0u);
    for (const auto& [budget, serial_only] :
         {std::pair{std::optional<int>{}, true},
          std::pair{std::optional<int>{0}, false}}) {
      Script actual;
      ASSERT_NO_FATAL_FAILURE(
          run_script(pairtree, sessions, budget, serial_only, actual));
      EXPECT_EQ(actual.tokens, expected.tokens);
      ASSERT_EQ(actual.states.size(), expected.states.size());
      for (std::size_t i = 0; i < actual.states.size(); ++i) {
        ASSERT_EQ(actual.states[i], expected.states[i]) << "execution " << i;
      }
      static_assert(sizeof(llm::CudaDFlashStats) % sizeof(std::uint64_t) == 0);
      EXPECT_EQ(
          std::memcmp(&actual.stats, &expected.stats, sizeof(actual.stats)), 0);
      ASSERT_EQ(actual.calls.size(), expected.calls.size());
      for (std::size_t i = 0; i < actual.calls.size(); ++i) {
        EXPECT_EQ(actual.calls[i].name, expected.calls[i].name);
        EXPECT_EQ(actual.calls[i].calls, expected.calls[i].calls);
      }
      EXPECT_FALSE(actual.pairtree_loaded);
    }
    EXPECT_EQ(expected.stats.tree_cycles, 0u);
    if (pairtree.find("controlled") != std::string::npos) {
      EXPECT_GT(expected.stats.accepted, 0u);
      // The comparison tells the modes apart.
      Script tree;
      ASSERT_NO_FATAL_FAILURE(
          run_script(pairtree, sessions, std::nullopt, false, tree));
      EXPECT_GT(tree.stats.tree_cycles, 0u);
      EXPECT_TRUE(tree.pairtree_loaded);
      EXPECT_NE(tree.states, expected.states);
    }
    std::printf(
        "serial-only, %s, %d sessions: %zu executions, %llu cycles, %llu "
        "accepted\n",
        pairtree.c_str(),
        sessions,
        expected.states.size(),
        static_cast<unsigned long long>(expected.stats.cycles),
        static_cast<unsigned long long>(expected.stats.accepted));
  }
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
