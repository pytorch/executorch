/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// A batching Executor for a program the CUDA backend compiled into static
// graphs. The CUDA counterpart of ModuleExecutor: a session is one sequence of
// a cell-layout off-graph KV cache, and a batch is one or more forwards
// carrying every input's tokens on a single axis. Unlike ModuleExecutor it
// runs several methods, since a static graph serves one shape: static
// `forward_{N}` methods of exactly N tokens, each captured into a CUDA graph,
// and optionally one dynamic `forward_others` for anything wider. Each forward
// runs the method with the smallest width that holds it; a static method's
// extra rows are padding.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/backends/cuda/batching/step_plan.h>
#include <executorch/backends/cuda/runtime/cuda_kv_cache.h>
#include <executorch/extension/llm/batching/executor.h>
#include <executorch/extension/llm/batching/util/session_table.h>
#include <executorch/extension/llm/cache/cache.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/compiler.h> // ET_EXPERIMENTAL

namespace executorch::backends::cuda::batching {

namespace llm_batching = ::executorch::extension::llm::batching;
namespace llm_cache = ::executorch::extension::llm::cache;

// The methods and metadata the program must export. Static methods are named
// kStaticMethodPrefix + N, for their exact token count N. Every forward method
// returns its logits in the same dtype on the same device and, if any returns
// taps as its second output, each returns them as [1, T, H] with the same H,
// in the same float dtype on the same device; later outputs are not read.
inline constexpr char kStaticMethodPrefix[] = "forward_";
inline constexpr char kDynamicMethod[] = "forward_others";
// Optional: forward_others with its prefill attention on Helion's BF16-KV
// attention plan (export_solo --helion-attention). A program that has
// it runs it in place of kDynamicMethod unless kHelionAttentionEnv turns it
// off, so one export serves both attentions; the methods share their weights.
inline constexpr char kHelionAttentionDynamicMethod[] = "forward_others_helion";
inline constexpr char kHelionAttentionEnv[] = "ET_CUDA_ENABLE_HELION_ATTENTION";
// Written by the export beside kHelionAttentionDynamicMethod: the compute
// capability (major * 10 + minor) its CuTe kernels were compiled for. A program
// without it runs the method on a device of any capability the kernels are
// built for.
inline constexpr char kHelionAttentionCapabilityMethod[] =
    "get_helion_attention_capability";
// Whether a device of compute capability `major`.`minor` runs
// kHelionAttentionDynamicMethod: the capability the export recorded, or
// without a record one the kernels are built for (SM120).
bool helion_attention_capability_matches(
    std::optional<std::int64_t> exported,
    int major,
    int minor);
// Whether CUDA device `device` runs it; initialize() asks for the worker's
// device.
bool helion_attention_device(std::optional<std::int64_t> exported, int device);

// Whether kHelionAttentionEnv's value `setting` (or null: unset) leaves
// Helion's attention on: 0, false, off or no turn it off and 1, true, on or yes
// (or no value) leave it on, in any case; nullopt for any other value.
std::optional<bool> helion_attention_enabled(const char* setting);
// The dynamic method a program runs: kHelionAttentionDynamicMethod when it
// exports one, `helion_device` (the device has a compute capability its
// attention kernels are built for: SM120) and `helion_enabled`
// (helion_attention_enabled); else kDynamicMethod.
std::string_view dynamic_method(
    bool exports_helion_method,
    bool helion_enabled,
    bool helion_device);
// The cell layout's pool size, which fixes the shape of its step buffers.
inline constexpr char kMaxCellsMethod[] = "get_offgraph_kv_max_cells";
// Published instead of the cell count by a program whose KV cache keeps a
// private history per sequence.
inline constexpr char kMaxSeqsMethod[] = "get_offgraph_kv_max_seqs";
// Optional: the fewest selected rows forward_others was exported for. Its
// selector is padded up to it. Defaults to 1.
inline constexpr char kMinSelectedRowsMethod[] = "get_min_prefill_chunk";
// Optional device samplers (extension/llm/batching/sampler.py). With them the
// forward methods may return device-resident logits: kSampleMethod takes
// (logits [R, V], params [R, 4] float32, keys [R, 2] int64), or without keys
// from programs exported before them, and kArgmaxMethod (logits [R, V]), both
// returning Long [R], and only the tokens come back to the host.
inline constexpr char kSampleMethod[] = "sample";
inline constexpr char kArgmaxMethod[] = "sample_argmax";
// Optional dynamic forward over the same cache that takes decoder inputs
// rather than tokens: (embeddings [1, T, hidden], Long[T] positions, Long[R]
// selector). It runs only the steps carrying prepared inputs, e.g. images.
// Exported with its inputs on the device, it takes them there: the executor
// assembles each step's rows in device memory from kTextEmbeddingsMethod and
// the embedder's device rows. Exported with host inputs, it takes the
// embedder's host rows. Its logits and taps follow the token forwards' rule
// above.
inline constexpr char kEmbeddingsMethod[] = "forward_from_embeddings";
// Required by a device-input kEmbeddingsMethod: (host Long[1, T] tokens) ->
// [1, T, hidden] rows in the decoder's dtype, on the device kEmbeddingsMethod
// takes its inputs on, hidden being its width. It embeds a chunk's text tokens
// unpadded, so T ranges from 1 to at least kEmbeddingsMethod's widest step.
inline constexpr char kTextEmbeddingsMethod[] = "embed_text";

// Process-wide CUDA backend options create() sets before the methods load.
struct CudaExecutorOptions {
  // The methods are compiled separately over the same weights; share them
  // rather than loading a copy per method.
  bool weight_sharing_across_methods = true;
  // Capture every static method into a CUDA graph. forward_others stays
  // eager: its width varies.
  bool cuda_graph_for_static_methods = true;
  // Other static methods of the program to capture, e.g. a model adapter's.
  std::vector<std::string> additional_cuda_graph_methods;
};

struct CudaExecutorConfig {
  std::string model_path;
  std::vector<std::string> data_files;
  ::executorch::extension::Module::LoadMode load_mode =
      ::executorch::extension::Module::LoadMode::MmapUseMlockIgnoreErrors;
  int max_sessions = 1;
  // Per-session token limit, at most the exported context. Zero uses that
  // context, or each session's share of the cell pool if smaller. In sequence
  // layout this also caps the allocated KV rows per column.
  int max_session_tokens = 0;
  // The ET ScalarType the floating layers store K/V in.
  int kv_dtype = static_cast<int>(::executorch::aten::ScalarType::BFloat16);
  int initial_capacity = -1;
  // The storage the caller expects on the full-attention layers (window 0),
  // the windowed ones storing floating K/V, as cache::full_attention_storage
  // lays it out over the program's geometry. Unset takes what the program
  // publishes (llm::kOffGraphKVFormats). The program fixes its storage when it
  // is compiled, so create() refuses a choice that differs.
  std::optional<llm_cache::KVStorage> kv_storage;
  // The CUDA cache stores quantized layers packed and refuses Emulated for
  // them; FP32 layers ignore it.
  llm_cache::KVQuantImpl kv_quant_impl = llm_cache::KVQuantImpl::Auto;
  // Idle compaction starts below 25% occupancy of non-scratch columns and keeps
  // spare columns equal to the live-owner count, retaining at least one
  // non-scratch column when none are live. Open sessions never expire.
  // nullopt disables automatic compaction; zero permits the next idle check.
  // A later burst can regrow columns and recapture CUDA graphs.
  std::optional<std::chrono::milliseconds> kv_column_compaction_delay{
      llm_cache::kDefaultColumnCompactionDelay};
  CudaExecutorOptions options;
};

// How often each method ran, for reporting.
struct ForwardMethodCalls {
  std::string name;
  std::uint64_t calls;
};

// Rows of a step that come from device memory rather than from its tokens:
// rows [row, row + count) of the step are rows [source_row, source_row +
// count) of `source`, a dense tensor on the executor's CUDA device whose last
// dimension is the decoder width, in the decoder's dtype. The executor reads
// `source` on its stream (the caller's stream, else cudaStreamPerThread) and is
// done reading it when the step returns. The provider must ensure that
// - whatever writes `source` has completed, or is ordered before the
//   executor's stream, by the time the plan reaches the executor; and
// - `source` does not alias memory a method call can overwrite, such as a
//   method's planned output, since the executor runs methods while it reads
//   the spans.
struct EmbeddingSpan {
  std::size_t row;
  std::size_t count;
  ::executorch::extension::TensorPtr source;
  std::size_t source_row;
};

// A step's decoder inputs as an embedder describes them: one token per row,
// any in-vocabulary placeholder under a span, and spans that ascend and do not
// overlap.
struct EmbeddingPlan {
  std::vector<std::int64_t> tokens;
  std::vector<EmbeddingSpan> spans;
};

// A raw packed target step. The caller owns the cache sequence IDs and performs
// any rewind before calling. Do not mix caller-owned IDs with session APIs.
struct RawTargetStep {
  std::vector<std::int64_t> tokens;
  std::vector<std::int64_t> positions;
  std::vector<std::int32_t> seq_ids;
  // Global token-row indices; -1 discards a result. Repeats and reordering are
  // allowed. Callback selected_indices maps rows back into this vector.
  std::vector<std::int64_t> logit_indices;
  // Host [1, tokens, hidden] decoder inputs. When set, the step runs through
  // kEmbeddingsMethod; `tokens` must still hold in-vocabulary tokens.
  ::executorch::extension::TensorPtr embeddings;
  // The device counterpart of `embeddings`, for a program whose
  // kEmbeddingsMethod takes device inputs: the step runs through it from
  // `tokens` embedded by kTextEmbeddingsMethod, these rows spliced over them.
  // That runs per kEmbeddingsMethod step, so a failure can leave earlier
  // steps' KV written, as a failed forward can.
  std::optional<std::vector<EmbeddingSpan>> embedding_spans;
};

// Turns a batch holding prepared inputs into its decoder inputs, for a model
// whose prompts carry more than tokens. Runs on the engine thread. Its inputs
// hold non-empty slices of their payloads; checking a prepared payload's kind
// is its own job.
struct InputEmbedder {
  // Loads what materialize or plan needs; called from initialize().
  std::function<::executorch::runtime::Error()> initialize;
  std::function<bool(const llm_batching::PreparedInput&)> accepts;
  // Host [1, rows, hidden] embeddings for every row of `inputs`, in order,
  // for a program whose kEmbeddingsMethod takes host inputs.
  std::function<
      ::executorch::runtime::Result<::executorch::extension::TensorPtr>(
          const std::vector<llm_batching::Input>&)>
      materialize;
  // The plan for every row of `inputs`, in order, for a program whose
  // kEmbeddingsMethod takes device inputs. Runs with the executor's device
  // current.
  std::function<::executorch::runtime::Result<EmbeddingPlan>(
      const std::vector<llm_batching::Input>&)>
      plan;
};

struct RawTargetOutput {
  int offset;
  int length;
  const ::executorch::aten::Tensor& logits;
  // All exported token rows, including static padding. Only [0, length) count.
  const ::executorch::aten::Tensor* taps;
  const std::vector<std::size_t>& selected_indices;
};

class ET_EXPERIMENTAL CudaExecutor : public llm_batching::Executor {
 public:
  ~CudaExecutor() override;

  static ::executorch::runtime::Result<std::unique_ptr<CudaExecutor>> create(
      const CudaExecutorConfig& config);

  int max_session_tokens() const {
    return max_session_tokens_;
  }

  std::int32_t vocab_size() const {
    return vocab_size_;
  }

  // Builds the cache from the layout the program publishes and sets the
  // CUDA backend options. The methods load in initialize(); the program must
  // be loaded and its methods must not be, since the delegate resolves the
  // cache while they load. `options` is applied process-wide, as backend
  // options are.
  //
  // `max_sessions` counts every resident session, clones included, and each
  // reserves `max_session_tokens` cells; together they must fit the program's
  // max_cells. `kv_dtype` is the ET ScalarType the floating layers store K/V
  // in; a program whose layers store otherwise publishes each layer's storage
  // (llm::kOffGraphKVFormats). A negative `initial_capacity` starts the pools
  // at the cache's default, clamped to the program's capacity.
  // `column_compaction_delay` controls idle maintenance; nullopt disables it.
  static ::executorch::runtime::Result<std::unique_ptr<CudaExecutor>> create(
      std::unique_ptr<::executorch::extension::Module> module,
      int max_sessions,
      int max_session_tokens,
      int kv_dtype,
      int initial_capacity = -1,
      CudaExecutorOptions options = {},
      std::optional<std::chrono::milliseconds> column_compaction_delay =
          llm_cache::kDefaultColumnCompactionDelay);

  // The widest method's step. A wider batch runs as several forwards.
  std::size_t preferred_batch_tokens() const override {
    return static_cast<std::size_t>(methods_.back().max_tokens);
  }

  // Loads every method here, so the delegate that resolves the cache binds on
  // the thread that runs it.
  bool initialize() override;

  std::optional<llm_batching::SessionId> open_session() override;
  void close_session(llm_batching::SessionId session) override;
  std::optional<llm_batching::SessionId> clone(
      llm_batching::SessionId source,
      llm_batching::Position upto) override;
  void set_sampling(
      llm_batching::SessionId session,
      const llm_batching::SamplingParams& params,
      std::optional<std::uint64_t> seed) override;
  bool execute(
      const llm_batching::BatchInput& batch,
      llm_batching::BatchOutput& out) override;
  // Whether the installed embedder takes `input`; false without one.
  bool accepts(const llm_batching::PreparedInput& input) const override;

  // Installs the embedder for prepared inputs, before initialize(). The program
  // must export kEmbeddingsMethod; the embedder needs `plan` when it takes
  // device inputs and `materialize` otherwise.
  ::executorch::runtime::Error set_input_embedder(InputEmbedder embedder);
  // The decoder input width kEmbeddingsMethod takes, or 0 without it.
  std::int64_t embeddings_hidden_size() const {
    return embeddings_method_ ? embeddings_method_->hidden : 0;
  }
  // Whether kEmbeddingsMethod takes device inputs, assembled from plans.
  bool embeds_on_device() const {
    return embeddings_method_ && embeddings_method_->device_inputs;
  }
  // Engine-thread only, outside execute_raw. Fills `step`'s decoder inputs for
  // `inputs`, the step's rows in order, as execute() does, for a model adapter
  // that runs prepared inputs through execute_raw: the installed embedder's
  // plan (tokens and spans) for a device-input kEmbeddingsMethod, its host
  // rows otherwise. The embedder runs with the device initialize() ran on
  // current. On entry `step.tokens` holds one token per row of `inputs`, each
  // in the vocabulary: host rows keep them, and execute_raw checks them.
  // Returns InvalidState before initialize(), without an embedder or inside
  // execute_raw; InvalidArgument for an input with an empty slice, no payload
  // or a slice past its payload, for no rows, or when the rows of `inputs` and
  // `step.tokens` differ; the error of making that device current; Internal
  // when the embedder's rows or plan do not fit the step; and the embedder's
  // own error when it fails. On failure `step` is unchanged.
  ::executorch::runtime::Error embed_inputs(
      const std::vector<llm_batching::Input>& inputs,
      RawTargetStep& step);

  // Engine-thread-only raw access for model adapters. Output storage is
  // borrowed until the callback returns: copy/consume every needed output
  // before running another method. The callback must not recursively call
  // execute_raw(). A failed step/callback may have written KV; its owners must
  // not continue.
  bool execute_raw(
      const RawTargetStep& step,
      const std::function<bool(const RawTargetOutput&)>& consume);
  // Samples no policy and advances no per-session RNG. Device logits require
  // the exported sample_argmax method; only the selected token IDs return home.
  std::optional<std::vector<llm_batching::Token>> argmax_rows(
      const ::executorch::aten::Tensor& logits,
      std::size_t rows);
  // Samples device logits with the exported sampler. params is row-major
  // [rows, 4] float32: temperature, top_p, top_k and a uniform coin, and keys
  // [rows, 2] int64: each row's seed and the position it samples, as
  // extension/llm/batching/sampler.py consumes them. All-greedy rows take
  // sample_argmax.
  std::optional<std::vector<llm_batching::Token>> sample_rows(
      const ::executorch::aten::Tensor& logits,
      std::size_t rows,
      const std::vector<float>& params,
      const std::vector<std::int64_t>& keys);
  ::executorch::extension::Module& module() {
    return *module_;
  }
  llm_cache::BatchControl& cache_control() {
    return *ctl_;
  }
  // Limits the cache's column growth on admission, for a caller that pairs
  // this executor's sessions with another cache's
  // (CudaKVCache::set_max_growth_columns).
  void set_max_growth_kv_columns(int max_columns) {
    kv_->set_max_growth_columns(max_columns);
  }

  // The cache's pool usage, for memory reporting.
  OffGraphKVMetrics kv_metrics() const;
  // Sequence-layout counters; read between executes, on the engine thread.
  CudaGraphMetrics graph_metrics(std::string_view method) const;
  // Call on the engine thread between executes, never concurrently with the
  // Runner. Explicit compaction preserves inactive but still-open owners.
  ::executorch::runtime::Error compact_kv_columns(int spare_columns = 1);
  llm_batching::IdleMaintenanceResult on_idle() override;
  // The quiet interval idle maintenance waits for; nullopt disables it.
  std::optional<std::chrono::milliseconds> kv_column_compaction_delay() const {
    return column_compaction_delay_;
  }
  // Every method, narrowest first, with how many forwards it ran. Read it
  // between executes, not while one runs.
  std::vector<ForwardMethodCalls> method_calls() const;

  // Whether tokens are sampled on the device rather than on the host.
  bool samples_on_device() const {
    return has_sampler_;
  }

 private:
  static ::executorch::runtime::Result<std::unique_ptr<CudaExecutor>> create(
      std::unique_ptr<::executorch::extension::Module> module,
      const CudaExecutorConfig& config);

  CudaExecutor(
      std::unique_ptr<::executorch::extension::Module> module,
      std::shared_ptr<llm_cache::Cache> cache,
      int max_sessions,
      int max_session_tokens,
      std::string backend_id,
      std::int32_t vocab_size,
      std::vector<ForwardMethod> methods,
      int min_selected_rows,
      bool has_sampler,
      bool has_argmax,
      std::optional<std::chrono::milliseconds> column_compaction_delay);

  // Draws one token per row of `logits`, rows [0, sessions.size()), on the
  // device; returns them in row order.
  std::optional<std::vector<llm_batching::Token>> run_device_sampler(
      const ::executorch::aten::Tensor& logits,
      std::size_t rows,
      const std::vector<float>& params,
      const std::vector<std::int64_t>& keys,
      bool all_greedy);
  // positions[i] is the position of the token row i samples.
  std::optional<std::vector<llm_batching::Token>> sample_on_device(
      const ::executorch::aten::Tensor& logits,
      const std::vector<llm_batching::SessionId>& sessions,
      const std::vector<std::int64_t>& positions);
  bool execute_embeddings(
      const RawTargetStep& step,
      const std::function<bool(const RawTargetOutput&)>& consume);
  // Whether `spans` ascend within `rows` rows over dense rows of
  // kEmbeddingsMethod's width and dtype on the executor's device.
  bool spans_fit(const std::vector<EmbeddingSpan>& spans, std::size_t rows)
      const;
  // Writes rows [offset, offset + count) of `step` to the first rows of the
  // device embeddings buffer and zeroes the rest of `width`, on `stream`.
  ::executorch::runtime::Error assemble_rows(
      const RawTargetStep& step,
      int offset,
      int count,
      int width,
      cudaStream_t stream);

  // Ordered so the module dies first, releasing the delegates that resolved
  // the cache before the registry entry naming it goes.
  llm_cache::InstallGuard install_guard_;
  std::unique_ptr<::executorch::extension::Module> module_;
  llm_cache::BatchControl* const ctl_;
  CudaKVCache* const kv_;
  std::string backend_id_;
  std::int32_t vocab_size_;
  int max_session_tokens_;
  // Sorted by max_tokens, ascending; the dynamic method, if any, is last.
  std::vector<ForwardMethod> methods_;
  std::vector<std::uint64_t> calls_;
  struct EmbeddingsMethod {
    int max_tokens;
    int min_tokens;
    std::int64_t hidden;
    ::executorch::aten::ScalarType dtype;
    bool device_inputs = false;
    std::uint64_t calls = 0;
  };
  std::optional<EmbeddingsMethod> embeddings_method_;
  std::optional<InputEmbedder> embedder_;
  int min_selected_rows_;
  llm_batching::util::SessionTable sessions_;
  bool has_sampler_;
  bool has_argmax_;
  // kSampleMethod takes keys; programs exported before them do not.
  bool sampler_keys_ = false;
  // Device staging for the sampler's params, grown to the widest row count.
  void* device_params_ = nullptr;
  std::size_t device_params_rows_ = 0;
  // The device the methods loaded on in initialize(), which runs the embedder.
  // A device-input kEmbeddingsMethod's inputs are one allocation there:
  // [max_tokens, hidden] rows, then room for max_tokens positions and as many
  // selector rows.
  int embeddings_device_ = -1;
  void* device_rows_ = nullptr;
  std::int64_t* device_indices_ = nullptr;
  // Where the first forward's logits lived. Host and device sampling advance
  // separate generators, so every forward must agree.
  std::optional<bool> device_logits_;
  // forward_others_helion is wanted (exported, and the environment leaves it
  // on), and the capability its export recorded; initialize() runs it in place
  // of forward_others on a device of that capability.
  bool helion_wanted_ = false;
  std::optional<std::int64_t> helion_capability_;
  bool initialized_ = false;
  bool raw_executing_ = false;
  const std::optional<std::chrono::milliseconds> column_compaction_delay_;
};

} // namespace executorch::backends::cuda::batching
