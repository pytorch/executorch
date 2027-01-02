// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// The batching API is ET_EXPERIMENTAL (deprecated-as-experimental); this
// file implements it.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#pragma once

// A batching Executor for a native-backend .ptn: the native counterpart of
// extension/llm/batching's ModuleExecutor. The package must be exported with
// an off-graph KV cache and selected logits (export_hf_llm.py --offgraph_cache
// --logits_to_keep selected), so its method takes tokens [1, T], positions [T]
// and the token indices [K] whose logits [1, K, vocab] it returns. A session is
// one sequence of the engine's batched KV cache, a batch is one or more
// forwards carrying every input's tokens on a single axis, and a clone shares
// its source's cells.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <executorch/backends/native/runtime/Imports.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/extension/llm/batching/executor.h>
#include <executorch/extension/llm/batching/speculative/speculative.h>
#include <executorch/extension/llm/cache/cache.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/core/span.h>

namespace ptn {

// The rows of a tap output of `sizes` whose rows are `width` values: the
// product of its leading dims, or -1 when its last dim is not `width`, a dim
// is negative or the product overflows.
int64_t tap_output_rows(const std::vector<int64_t>& sizes, int64_t width);

// Where an executable binds a step's tokens or embedding rows, positions and
// selector among its own inputs.
struct NativeInputSlots {
  std::optional<size_t> tokens = 0;
  std::optional<size_t> embeddings;
  size_t positions = 1;
  size_t selector = 2;
};

// The slots of a decoder method's inputs, by name: `input_ids` or
// `inputs_embeds`, `cache_position` and `logits_to_keep`. nullopt, logged,
// when one is missing, an input repeats, or a name is none of these.
std::optional<NativeInputSlots> native_input_slots(
    const PreparedSignature& signature);

// A Native prepared-input provider binds the embedding rows of a physical
// slice to `text_decoder`'s `inputs_embeds`, at the slot the executor gives.
// The executor binds the positions and selector, declares the cache step and
// executes this invocation exactly once.
struct NativePreparedPrefill {
  std::function<bool(
      const executorch::extension::llm::batching::PreparedInput&)>
      accepts;
  std::function<bool(
      EngineExecutable&,
      size_t embeddings_slot,
      const executorch::extension::llm::batching::BatchInput&,
      size_t offset,
      size_t rows)>
      bind_slice;
  // Optional: readies a slice's rows before the step commits anything, for
  // every prepared slice of the step in order. A refusal fails the step with
  // every session unchanged; bind_slice then only binds what it readied. A
  // provider keeping rows between the two belongs to one executor: copies of
  // a config share it.
  std::function<bool(
      const executorch::extension::llm::batching::BatchInput&,
      size_t offset,
      size_t rows)>
      prepare_slice;
  // Optional, in place of prepare_slice and bind_slice: a prepared slice's
  // float rows, `rows` by text_decoder's embedding width, or nullopt to fail
  // the step. The executor fills a step's prepared slices before anything
  // commits, keeps the rows only for that run and binds each slice its own.
  std::function<std::optional<std::vector<float>>(
      const executorch::extension::llm::batching::BatchInput&,
      size_t offset,
      size_t rows)>
      fill_slice;
  // Optional: whether the provider can bind `text_decoder`'s embeddings slot.
  std::function<bool(const EngineExecutable&, size_t embeddings_slot)> validate;
  // Optional: runs once on the engine thread when the executor initializes,
  // after it compiles its methods.
  std::function<void(EngineHost&)> initialize;
};

class NativeTapRows final
    : public executorch::extension::llm::batching::speculative::TapRows {
 public:
  size_t rows() const override {
    return rows_;
  }
  size_t row_elements() const {
    return row_elements_;
  }
  std::shared_ptr<const RowsBuffer> buffer() const {
    return buffer_;
  }
  const std::vector<float>& host_rows() const {
    return host_rows_;
  }

 private:
  friend class NativeExecutor;
  size_t rows_ = 0;
  size_t row_elements_ = 0;
  std::shared_ptr<RowsBuffer> buffer_;
  std::vector<float> host_rows_;
};

struct NativeExecutorConfig {
  std::string model_path;
  // Creates the engine host that runs the method.
  std::function<std::unique_ptr<EngineHost>()> make_host;
  // CacheFactory backend id of that engine's caches, whose kind::kBatched
  // builder must be registered, e.g. kGgmlCacheBackendId.
  std::string cache_backend_id;
  int max_sessions = 1;
  // Zero uses the package's context length.
  int max_session_tokens = 0;
  // nullopt uses the engine host's default; omitted keeps the caller's
  // historical FP32 storage.
  std::optional<ScalarType> kv_dtype = ScalarType::Float;
  std::string method = "forward";
  EngineExecutionPolicy execution_policy = {};
  // Optional llm annotation names in concatenation order, not SSA names.
  std::vector<std::string> tap_names;
  // Test override to exercise host copies; ggml uses RowsBuffer by default.
  bool taps_on_host = false;
  // Empty keeps every layer in kv_dtype; otherwise one format per layer.
  std::vector<executorch::extension::llm::cache::KVStorage> layer_storage;
  executorch::extension::llm::cache::KVQuantImpl kv_quant_impl =
      executorch::extension::llm::cache::KVQuantImpl::Auto;
  // Optional positive initial row count; unset uses the cache default.
  std::optional<int> offgraph_initial_capacity;
  std::optional<NativePreparedPrefill> prepared_prefill;
  // Compile the package's token_embedding for read_decoder_embeddings();
  // needs a prepared prefill.
  bool prepare_decoder_embeddings = false;
};

class NativeExecutor final
    : public executorch::extension::llm::batching::Executor,
      public executorch::extension::llm::batching::speculative::
          SpeculativeTarget {
 public:
  // Loads the package and builds a cache holding every session's context;
  // its storage grows with the cells in use. Returns an error for a package
  // without an off-graph cache or selected logits, unusable limits, or a
  // cache backend without a batched builder.
  static executorch::runtime::Result<std::unique_ptr<NativeExecutor>> create(
      NativeExecutorConfig config);
  ~NativeExecutor() override;

  bool supports_token_constraints() const override {
    return true;
  }
  bool samples_masked_verify_rows() const override {
    return true;
  }
  int32_t vocab_size() const override;
  executorch::extension::llm::batching::Position max_session_tokens()
      const override;

  // Compiles the method once, with serialized access. Later calls return the
  // first result, including failure, without recompiling.
  bool initialize() override;
  // The widest forward the method takes; a wider batch runs as several.
  size_t preferred_batch_tokens() const override;
  std::optional<executorch::extension::llm::batching::SessionId> open_session()
      override;
  void close_session(
      executorch::extension::llm::batching::SessionId session) override;
  std::optional<executorch::extension::llm::batching::SessionId> clone(
      executorch::extension::llm::batching::SessionId source,
      executorch::extension::llm::batching::Position upto) override;
  void set_sampling(
      executorch::extension::llm::batching::SessionId session,
      const executorch::extension::llm::batching::SamplingParams& params,
      std::optional<uint64_t> seed) override;
  // Sampling follows the shared forward. On Output::constraint_error the
  // input's cache rows may already be committed: Runner retires that session.
  // Direct callers must close it rather than continuing or cloning it.
  bool execute(
      const executorch::extension::llm::batching::BatchInput& batch,
      executorch::extension::llm::batching::BatchOutput& out) override;

  bool accepts(const executorch::extension::llm::batching::PreparedInput& input)
      const override;

  // SpeculativeTarget keeps physical cache IDs and engine handles private.
  executorch::extension::llm::batching::Executor& executor() override;
  bool check(
      const executorch::extension::llm::batching::BatchInput& batch,
      executorch::extension::llm::batching::speculative::TargetPlan& plan)
      const override;
  bool apply(
      const executorch::extension::llm::batching::speculative::TargetPlan& plan)
      override;
  bool run(
      const executorch::extension::llm::batching::BatchInput& batch,
      executorch::extension::llm::batching::BatchOutput& out,
      executorch::extension::llm::batching::speculative::TapLease& lease)
      override;
  bool verify(
      const std::vector<
          executorch::extension::llm::batching::speculative::VerifyOwner>&
          owners,
      executorch::extension::llm::batching::speculative::VerifyResult& out)
      override;
  bool commit(
      executorch::extension::llm::batching::SessionId sid,
      const std::vector<int32_t>& path) override;
  executorch::extension::llm::batching::Position frontier(
      executorch::extension::llm::batching::SessionId sid) const override;
  size_t max_step_rows() const override;
  // Draws as a plain decode does, by the session's seed and the position.
  bool samples_by_position() const override;
  std::optional<executorch::extension::llm::batching::Token> sample(
      executorch::extension::llm::batching::SessionId sid,
      float* logits,
      executorch::extension::llm::batching::Position position) override;

  // The rows token_embedding returns for `tokens`, the rows text_decoder
  // reads, without running a decoder or changing session state. Set
  // prepare_decoder_embeddings before create(), then call on the engine
  // thread after initialize(). Pass at most preferred_batch_tokens() IDs and
  // exactly tokens.size() * width destination elements.
  bool read_decoder_embeddings(
      executorch::runtime::Span<
          const executorch::extension::llm::batching::Token> tokens,
      executorch::runtime::Span<float> destination);

  // Native pairing API: create the drafter on the same host, using only
  // those loaded constants the engine proves identical to the draft's.
  EngineHost& engine_host() const;
  // The one context every method of the package compiles in; its byte
  // counters show what the methods load together.
  const EngineContext& engine_context() const;
  // Whether tap rows come back in host memory rather than in a rows buffer
  // on the engine's device. initialize() decides it once, from the config's
  // taps_on_host and whether the engine has rows buffers; before that, the
  // config's taps_on_host.
  bool taps_on_host() const;
  // Where decode steps stage the rows they sample. Steps reuse the storage
  // and only grow it, so a step no wider than an earlier one allocates and
  // clears nothing.
  const float* decode_logits_data() const;
  std::optional<std::string> annotated_weight(const std::string& name) const;
  // The base package and method a draft imports constants from.
  ImportBase import_base() const;
  SharedConstantCandidates export_constants(
      std::vector<ShareCandidate> keys) const;

 private:
  bool verify_impl(
      const std::vector<
          executorch::extension::llm::batching::speculative::VerifyOwner>&
          owners,
      std::vector<float>& logits,
      executorch::extension::llm::batching::speculative::VerifyResult& out,
      bool& refused);
  bool run_impl(
      const executorch::extension::llm::batching::BatchInput& batch,
      executorch::extension::llm::batching::BatchOutput& out,
      executorch::extension::llm::batching::speculative::TapLease* lease);
  struct State;
  explicit NativeExecutor(std::unique_ptr<State> state);

  std::unique_ptr<State> state_;
};

} // namespace ptn
