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
// extra rows are padding. The forwards share their planned device memory (the
// logits): they run one at a time, and each one's outputs are consumed before
// the next runs.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <executorch/backends/cuda/batching/step_plan.h>
#include <executorch/backends/cuda/runtime/cuda_kv_cache.h>
#include <executorch/extension/llm/batching/executor.h>
#include <executorch/extension/llm/batching/util/session_table.h>
#include <executorch/extension/llm/cache/cache.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/core/device_memory_buffer.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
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
// Optional: the fewest selected rows forward_others was exported for. Its
// selector is padded up to it. Defaults to 1.
inline constexpr char kMinSelectedRowsMethod[] = "get_min_prefill_chunk";
// Optional: the fewest tokens forward_others was exported for; narrower slices
// pad up to it. max_static_method_tokens may leave out static methods only
// when the program publishes it.
inline constexpr char kDynamicMinTokensMethod[] =
    "get_forward_others_min_tokens";
// Optional device samplers (extension/llm/batching/sampler.py). With them the
// forward methods may return device-resident logits: kSampleMethod takes
// (logits [R, V], params [R, 4] float32) and kArgmaxMethod (logits [R, V]),
// both returning Long [R], and only the tokens come back to the host. Rows
// past a sampler's widest R are sampled in several calls.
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
  // False keeps the off-graph KV storage growing by copying.
  bool kv_in_place_growth = true;
  // Run every forward in initialize(), so the first request pays no warmup or
  // capture; false leaves that to serving.
  bool prewarm = true;
  // Other static methods of the program to capture, e.g. a model adapter's.
  std::vector<std::string> additional_cuda_graph_methods;
  // Static methods wider than this many tokens are left out, neither loaded
  // nor captured, and the steps they would serve run through forward_others,
  // so a padded static method and the dynamic one can be compared at one
  // batch size. create() refuses a value that leaves out static methods
  // unless the program publishes kDynamicMinTokensMethod; narrower steps pad
  // up to it. Negative keeps every static method.
  int max_static_method_tokens = -1;
};

struct CudaExecutorConfig {
  std::string model_path;
  std::vector<std::string> data_files;
  ::executorch::extension::Module::LoadMode load_mode =
      ::executorch::extension::Module::LoadMode::MmapUseMlockIgnoreErrors;
  int max_sessions = 1;
  // Zero divides the available cell pool across sessions, capped by context.
  int max_session_tokens = 0;
  // Overridden by a program that publishes llm::kOffGraphKVDtype.
  int kv_dtype = static_cast<int>(::executorch::aten::ScalarType::BFloat16);
  int initial_capacity = -1;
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
  // max_cells. `kv_dtype` is the ET ScalarType K/V is stored in, unless the
  // program publishes llm::kOffGraphKVDtype. The pools start at
  // `initial_capacity`: tokens per sequence in the sequence layout, cells
  // beside the padding scratch row in the cell layout; a negative one takes
  // the cache's default. They grow on demand; a capacity holding every
  // session's budget never grows.
  static ::executorch::runtime::Result<std::unique_ptr<CudaExecutor>> create(
      std::unique_ptr<::executorch::extension::Module> module,
      int max_sessions,
      int max_session_tokens,
      int kv_dtype,
      int initial_capacity = -1,
      CudaExecutorOptions options = {});

  // The widest method's step. A wider batch runs as several forwards.
  std::size_t preferred_batch_tokens() const override {
    return static_cast<std::size_t>(methods_.back().max_tokens);
  }

  // Loads every method here, so the delegate that resolves the cache binds on
  // the thread that runs it, then runs each forward on a scratch sequence so
  // the static methods are captured before the first request.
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
      int max_dynamic_rows,
      int sample_rows,
      int argmax_rows);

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
  bool prewarm();
  ::executorch::runtime::Error share_planned_memory();

  // One method's planned buffers: its own host buffers, and views of the
  // shared device buffers.
  struct PlannedMemory {
    std::vector<std::vector<std::uint8_t>> host;
    std::vector<::executorch::runtime::Span<std::uint8_t>> buffers;
    std::vector<::executorch::runtime::etensor::Device> devices;
    std::unique_ptr<::executorch::runtime::HierarchicalAllocator> allocator;
  };

  // Ordered so the module dies first, releasing the delegates that resolved
  // the cache before the registry entry naming it goes, and the methods before
  // the planned memory they hold.
  llm_cache::InstallGuard install_guard_;
  std::vector<::executorch::runtime::DeviceMemoryBuffer>
      shared_planned_buffers_;
  std::map<std::string, PlannedMemory> planned_memory_;
  std::unique_ptr<::executorch::extension::Module> module_;
  llm_cache::BatchControl* const ctl_;
  const CudaKVCache* const kv_;
  std::string backend_id_;
  std::int32_t vocab_size_;
  int max_session_tokens_;
  // Sorted by max_tokens, ascending; the dynamic method, if any, is last.
  std::vector<ForwardMethod> methods_;
  std::vector<std::uint64_t> calls_;
  struct EmbeddingsMethod {
    int max_tokens;
    int min_tokens;
    int max_rows;
    std::int64_t hidden;
    ::executorch::aten::ScalarType dtype;
    std::uint64_t calls = 0;
  };
  std::optional<EmbeddingsMethod> embeddings_method_;
  std::optional<InputEmbedder> embedder_;
  int min_selected_rows_;
  // The widest selector forward_others takes.
  int max_dynamic_rows_;
  llm_batching::util::SessionTable sessions_;
  // Each device sampler's widest call, or 0 without it.
  int sample_rows_;
  int argmax_rows_;
  bool has_sampler_;
  bool has_argmax_;
  // Device staging for the sampler's params, grown to the widest row count.
  void* device_params_ = nullptr;
  std::size_t device_params_rows_ = 0;
  // Where the first forward's logits lived. Host and device sampling advance
  // separate generators, so every forward must agree.
  std::optional<bool> device_logits_;
  bool capture_static_methods_ = true;
  // Tokens of one prewarm scratch sequence, and of the widest prewarm step.
  int prewarm_seq_tokens_ = 1;
  int prewarm_tokens_ = 0;
  bool prewarm_pending_ = true;
  bool initialized_ = false;
  bool raw_executing_ = false;
};

} // namespace executorch::backends::cuda::batching
