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
// kStaticMethodPrefix + N, for their exact token count N.
inline constexpr char kStaticMethodPrefix[] = "forward_";
inline constexpr char kDynamicMethod[] = "forward_others";
// The cell layout's pool size, which fixes the shape of its step buffers.
inline constexpr char kMaxCellsMethod[] = "get_offgraph_kv_max_cells";
// Published instead of the cell count by a program whose KV cache keeps a
// private history per sequence.
inline constexpr char kMaxSeqsMethod[] = "get_offgraph_kv_max_seqs";
// Published beside kMaxSeqsMethod by a program lowered in the paged layout:
// its tokens per page, which must be llm::cache::kPageTokens. The paged
// layout's other constant methods (pool extents, table widths, ring window,
// rollback margin) are read by llm_batching::configure_paged_cache
// (extension/llm/batching/executor_utils.h), as ModuleExecutor reads them.
inline constexpr char kPageSizeMethod[] = "get_offgraph_kv_page_size";
// Optional: the fewest selected rows forward_others was exported for. Its
// selector is padded up to it. Defaults to 1.
inline constexpr char kMinSelectedRowsMethod[] = "get_min_prefill_chunk";
// Optional device samplers (extension/llm/batching/sampler.py). With them the
// forward methods may return device-resident logits: kSampleMethod takes
// (logits [R, V], params [R, 4] float32) and kArgmaxMethod (logits [R, V]),
// both returning Long [R], and only the tokens come back to the host.
inline constexpr char kSampleMethod[] = "sample";
inline constexpr char kArgmaxMethod[] = "sample_argmax";
// Optional dynamic forward over the same cache that takes decoder inputs
// rather than tokens: (embeddings [1, T, hidden], Long[T] positions, Long[R]
// selector). It runs only the steps carrying prepared inputs, e.g. images.
inline constexpr char kEmbeddingsMethod[] = "forward_from_embeddings";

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
  // Zero divides the available cell pool across sessions, capped by context.
  int max_session_tokens = 0;
  int kv_dtype = static_cast<int>(::executorch::aten::ScalarType::BFloat16);
  int initial_capacity = -1;
  // Idle compaction starts below 25% occupancy of non-scratch columns and keeps
  // spare columns equal to the live-owner count, retaining at least one
  // non-scratch column when none are live. Open sessions never expire.
  // nullopt disables automatic compaction; zero permits the next idle check.
  // A later burst can regrow columns and recapture CUDA graphs.
  std::optional<std::chrono::milliseconds> kv_column_compaction_delay{
      std::chrono::milliseconds{500}};
  // Paged programs: ring positions a sliding-window sequence keeps below its
  // window when a step ends, so a rewind or clone up to that far behind the
  // length the step ended at succeeds unless an earlier step already
  // released them; one below the retained boundary
  // (cache::PagedCache::retained_from) is refused. A rewind does not pull
  // the boundary back (a rewind to 0 resets it), and a clone inherits its
  // source's. nullopt = the margin the program states
  // (get_offgraph_kv_rollback_margin), else one page. The program's ring pool
  // must hold it for every sequence at once; create() refuses a margin it does
  // not.
  std::optional<int> kv_rollback_margin;
  CudaExecutorOptions options;
};

// How often each method ran, for reporting.
struct ForwardMethodCalls {
  std::string name;
  std::uint64_t calls;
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
  // kEmbeddingsMethod and `tokens` is not read.
  ::executorch::extension::TensorPtr embeddings;
};

// Turns a batch holding prepared inputs into its decoder inputs, for a model
// whose prompts carry more than tokens. Runs on the engine thread.
struct InputEmbedder {
  // Loads what materialize needs; called from initialize().
  std::function<::executorch::runtime::Error()> initialize;
  std::function<bool(const llm_batching::PreparedInput&)> accepts;
  // Host [1, rows, hidden] embeddings for every row of `inputs`, in order.
  std::function<
      ::executorch::runtime::Result<::executorch::extension::TensorPtr>(
          const std::vector<llm_batching::Input>&)>
      materialize;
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

  // Builds the cell cache from the layout the program publishes and sets the
  // CUDA backend options. The methods load in initialize(); the program must
  // be loaded and its methods must not be, since the delegate resolves the
  // cache while they load. `options` is applied process-wide, as backend
  // options are.
  //
  // `max_sessions` counts every resident session, clones included, and each
  // reserves `max_session_tokens` cells; together they must fit the program's
  // max_cells. `kv_dtype` is the ET ScalarType K/V is stored in; a negative
  // `initial_capacity` starts the pools at the cache's default, clamped to the
  // program's capacity.
  // `column_compaction_delay` controls idle maintenance; nullopt disables it.
  static ::executorch::runtime::Result<std::unique_ptr<CudaExecutor>> create(
      std::unique_ptr<::executorch::extension::Module> module,
      int max_sessions,
      int max_session_tokens,
      int kv_dtype,
      int initial_capacity = -1,
      CudaExecutorOptions options = {},
      std::optional<std::chrono::milliseconds> column_compaction_delay =
          std::chrono::milliseconds{500});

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
  void retain_history(llm_batching::SessionId session, bool retain) override;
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
  // must export kEmbeddingsMethod.
  ::executorch::runtime::Error set_input_embedder(InputEmbedder embedder);
  // The decoder input width kEmbeddingsMethod takes, or 0 without it.
  std::int64_t embeddings_hidden_size() const {
    return embeddings_method_ ? embeddings_method_->hidden : 0;
  }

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
  // [rows, 4] float32: temperature, top_p, top_k and a uniform coin, as
  // extension/llm/batching/sampler.py consumes them. All-greedy rows take
  // sample_argmax.
  std::optional<std::vector<llm_batching::Token>> sample_rows(
      const ::executorch::aten::Tensor& logits,
      std::size_t rows,
      const std::vector<float>& params);
  ::executorch::extension::Module& module() {
    return *module_;
  }
  llm_cache::BatchControl& cache_control() {
    return *ctl_;
  }

  // The cache's pool usage, for memory reporting.
  OffGraphKVMetrics kv_metrics() const;
  // Sequence-layout counters; read between executes, on the engine thread.
  CudaGraphMetrics graph_metrics(std::string_view method) const;
  // Call on the engine thread between executes, never concurrently with the
  // Runner. Explicit compaction preserves inactive but still-open owners.
  ::executorch::runtime::Error compact_kv_columns(int spare_columns = 1);
  // Idle maintenance, after the compaction delay: a paged cache unmaps the
  // pages past its last one in use; a batched-sequence cache compacts its
  // columns below 25% occupancy.
  bool on_idle() override;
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
      bool all_greedy);
  std::optional<std::vector<llm_batching::Token>> sample_on_device(
      const ::executorch::aten::Tensor& logits,
      const std::vector<llm_batching::SessionId>& sessions);
  bool execute_embeddings(
      const RawTargetStep& step,
      const std::function<bool(const RawTargetOutput&)>& consume);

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
    std::uint64_t calls = 0;
  };
  std::optional<EmbeddingsMethod> embeddings_method_;
  std::optional<InputEmbedder> embedder_;
  int min_selected_rows_;
  llm_batching::util::SessionTable sessions_;
  bool has_sampler_;
  bool has_argmax_;
  // Device staging for the sampler's params, grown to the widest row count.
  void* device_params_ = nullptr;
  std::size_t device_params_rows_ = 0;
  // Where the first forward's logits lived. Host and device sampling advance
  // separate generators, so every forward must agree.
  std::optional<bool> device_logits_;
  bool initialized_ = false;
  bool raw_executing_ = false;
  const std::optional<std::chrono::milliseconds> column_compaction_delay_;
};

} // namespace executorch::backends::cuda::batching
