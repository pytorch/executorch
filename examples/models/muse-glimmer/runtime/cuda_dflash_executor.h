/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/backends/cuda/batching/cuda_executor.h>
#include <executorch/examples/models/muse-glimmer/runtime/backend_factory.h>
#include <executorch/runtime/platform/compiler.h>

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <system_error>
#include <thread>
#include <unordered_map>

namespace executorch::extension::llm {

class MuseGlimmerModelEmbeddings;

// The preparation spec for prompts to `target`. When the program has
// vision_encoder, also installs an image embedder on it; `embeddings` then
// receives it, for adapters that build their own target steps.
runtime::Result<std::shared_ptr<const MuseGlimmerPreparationSpec>>
make_cuda_preparation(
    ::executorch::backends::cuda::batching::CudaExecutor& target,
    const MuseGlimmerBackendConfig& config,
    std::int32_t max_context,
    std::shared_ptr<MuseGlimmerModelEmbeddings>* embeddings = nullptr);

// Exact packed-export metadata contract. Geometry tensors use the ordinary
// get_n_caches/get_kv_heads/get_head_dims/get_windows names with get_draft_.
namespace cuda_dflash_detail {
class MaskLane;

// Empty: not tried. Engaged with nullptr: use the existing serial path for
// this executor's lifetime. Only construction is optional; a job that has
// begun consuming a cursor must never be retried on that cursor.
template <typename Lane, typename Launch>
Lane* try_start_mask_lane(
    std::optional<std::unique_ptr<Lane>>& slot,
    Launch&& launch) {
  if (!slot) {
    slot.emplace();
#if ET_HAS_EXCEPTIONS
    try {
      *slot = launch();
    } catch (const std::system_error&) {
      return nullptr;
    } catch (const std::bad_alloc&) {
      return nullptr;
    }
#else
    // std::thread reports construction failure by throwing. Without a
    // recoverable launch, keep this optional optimization off.
    (void)launch;
#endif
  }
  return slot->get();
}
inline constexpr char kForward[] = "draft_forward";
inline constexpr char kBlock[] = "get_block_size";
inline constexpr char kMask[] = "get_mask_token_id";
inline constexpr char kTargetLayers[] = "get_n_target_layers";
inline constexpr char kSelectorTopK[] = "get_dflash_selector_top_k";
inline constexpr char kMaxOwners[] = "get_draft_max_owners";
inline constexpr char kMaxWrite[] = "get_draft_max_step_tokens";
inline constexpr char kMaxCells[] = "get_draft_offgraph_kv_max_cells";
// Published instead of kMaxCells when the draft keeps a history per sequence.
inline constexpr char kMaxSeqs[] = "get_draft_offgraph_kv_max_seqs";
inline constexpr char kSeqCapacity[] = "get_draft_offgraph_kv_seq_capacity";
// Static draft_forward_{N}: N owners, each with at most one block of context.
inline constexpr char kStaticForwardPrefix[] = "draft_forward_";
// Verify target logits against each owner's proposed tokens.
inline constexpr char kVerify[] = "dflash_verify";
// Greedy verification without the Gumbel noise. Some artifacts with
// kVerifyGumbel lack it and verify greedy owners there at zero temperature.
inline constexpr char kVerifyArgmax[] = "dflash_verify_argmax";
// Coupled sampling: the verifier and the DFlash2 draft sampler add the same
// per-position Gumbel noise. Each serves every temperature, and zero selects
// the argmax.
inline constexpr char kVerifyGumbel[] = "dflash_verify_gumbel";
// Gumbel-max rows: coupled target samples outside verification. A zero
// temperature selects each row's argmax.
inline constexpr char kTargetSample[] = "dflash_target_sample";
// Walk the DFlash2 draft's conditional scores to select those proposals; a
// zero temperature selects each step's argmax.
inline constexpr char kDFlash2Sample[] = "dflash2_sample";
// The greedy-only DFlash2 sampler of earlier artifacts.
inline constexpr char kDFlash2SampleArgmax[] = "dflash2_sample_argmax";
inline constexpr int kOwnerLimit = 4;

struct Burst {
  std::vector<batching::Token> tokens;
  std::size_t accepted = 0;
  bool bonus = false;
  bool constraint_failed = false;
};
// The new tokens of one verified block: the accepted proposals, then the
// correction or bonus. Never the consumed anchor.
std::optional<Burst> make_burst(
    const std::vector<batching::Token>& proposals,
    std::int64_t accepted,
    std::int64_t token,
    std::int32_t vocab_size);
// A uniform in [0, 1) that depends only on the seed, position and purpose, so
// a seed reproduces a generation however its requests are batched.
float positional_uniform(
    std::uint64_t seed,
    batching::Position position,
    int purpose);
// The rows of [draft_frontier, frontier) that a rewind to position keeps.
std::optional<std::size_t>
kept_hidden_rows(std::size_t rows, int draft_frontier, int position);

// The stream of a call and the thread that named it (cudaStreamPerThread is a
// different stream on each thread), and whether an event marks the end of the
// call's work.
struct StreamUse {
  void* stream;
  std::thread::id thread;
  bool recorded = false;
};

// Growable device rows from the CUDA allocator's pool. Copies and frees are
// ordered on the caller's stream; work on the rows on another stream must be
// ordered before them.
class DeviceRows {
 public:
  explicit DeviceRows(std::size_t row_bytes) : row_bytes_(row_bytes) {}
  ~DeviceRows();
  DeviceRows(DeviceRows&& other) noexcept;
  DeviceRows(const DeviceRows&) = delete;
  DeviceRows& operator=(const DeviceRows&) = delete;
  DeviceRows& operator=(DeviceRows&&) = delete;
  // Growing keeps the first rows().
  bool reserve(std::size_t rows, void* stream);
  // Reallocates an empty buffer with more than rows of capacity to exactly
  // rows.
  bool shrink(std::size_t rows, void* stream);
  // From host or device memory.
  bool append(const void* source, std::size_t rows, void* stream);
  void truncate(std::size_t rows) {
    rows_ = std::min(rows_, rows);
  }
  std::uint8_t* data() const {
    return static_cast<std::uint8_t*>(device_);
  }
  std::size_t rows() const {
    return rows_;
  }
  std::size_t capacity() const {
    return capacity_;
  }
  std::size_t row_bytes() const {
    return row_bytes_;
  }

 private:
  void* device_ = nullptr;
  std::size_t row_bytes_, capacity_ = 0, rows_ = 0;
};

// Reusable owned storage for borrowed target taps. Capture precedes every
// sampler/next slice; reuse waits for fence().
class HiddenSnapshot {
 public:
  ~HiddenSnapshot();
  HiddenSnapshot() = default;
  HiddenSnapshot(const HiddenSnapshot&) = delete;
  HiddenSnapshot& operator=(const HiddenSnapshot&) = delete;
  HiddenSnapshot(HiddenSnapshot&&) = delete;
  HiddenSnapshot& operator=(HiddenSnapshot&&) = delete;
  bool begin(std::size_t rows, std::size_t row_bytes);
  bool capture(const aten::Tensor& taps, std::size_t offset, std::size_t rows);
  bool copy_rows(DeviceRows& destination, std::size_t offset, std::size_t rows);
  bool fence();
  bool on_device() const {
    return device_source_.value_or(false);
  }

 private:
  void* device_ = nullptr;
  void* stream_ = nullptr;
  std::size_t capacity_ = 0, rows_ = 0, row_bytes_ = 0, captured_ = 0;
  std::vector<std::uint8_t> host_;
  std::optional<bool> device_source_;
  bool stream_set_ = false;
};

cache::CacheConfig draft_cache_config(
    int declared_capacity,
    int max_write,
    std::optional<int> max_seqs,
    int max_session_tokens);

// hidden points at the owner's `rows` contiguous BF16 rows from the draft
// frontier, which must stay valid through the draft forward.
struct DraftContext {
  std::int32_t id;
  int position;
  batching::Token anchor;
  const std::uint8_t* hidden;
  int rows;
  int count;
};
struct DraftPlan {
  std::vector<std::int64_t> tokens, positions, kv_order;
  std::vector<std::int32_t> ids;
  std::vector<std::pair<const std::uint8_t*, int>> hidden;
  int context = 0, padding = 0;
  std::vector<int> counts, ends;
};
std::optional<DraftPlan> pack_draft(
    const std::vector<DraftContext>& owners,
    int block,
    batching::Token mask,
    int context_limit,
    int max_context);
// Widens a plan whose context fits one block per owner to the static
// draft_forward_{N} shape: unused context rows go last, after every block, so
// the cache writes them to its scratch cell and no query attends them.
bool pad_to_static(DraftPlan& plan, int owners, int block);
// Writes the plan's context and padding rows to host or device memory.
bool gather_hidden(
    const DraftPlan& plan,
    std::size_t row_bytes,
    std::uint8_t* destination,
    bool device,
    void* stream);

// Reusable device memory for small host-built inputs.
class DeviceStaging {
 public:
  ~DeviceStaging();
  DeviceStaging() = default;
  DeviceStaging(const DeviceStaging&) = delete;
  DeviceStaging& operator=(const DeviceStaging&) = delete;
  DeviceStaging(DeviceStaging&&) = delete;
  DeviceStaging& operator=(DeviceStaging&&) = delete;
  // Device copies of each (data, bytes) part, ordered on stream. Earlier
  // uploads must be consumed first: they share one allocation.
  std::optional<std::vector<void*>> upload(
      const std::vector<std::pair<const void*, std::size_t>>& parts,
      void* stream);

 private:
  void* device_ = nullptr;
  std::size_t capacity_ = 0;
};

// A failed cache must not block another cache whose quiet interval has not
// elapsed yet. Report a failure once and pause only the cache that failed.
class IdleCompaction {
 public:
  template <typename Target, typename Draft>
  batching::IdleMaintenanceResult poll(Target&& target, Draft&& draft) {
    using batching::IdleMaintenanceResult;
    const bool target_failed = attempt(target_suspended_, target);
    const bool draft_failed = attempt(draft_suspended_, draft);
    if (!target_failed && !draft_failed) {
      return IdleMaintenanceResult::Ok;
    }
    // Even when both are paused, an admission rollback inside this executor
    // can release an owner without Runner seeing it. Keep the cheap tick, not
    // the failed attempts; a paused side does no cache work until resumed.
    return IdleMaintenanceResult::FailedKeepPolling;
  }

  void resume_target() {
    target_suspended_ = false;
  }

  void resume() {
    resume_target();
    draft_suspended_ = false;
  }

 private:
  template <typename Attempt>
  static bool attempt(bool& suspended, Attempt& compact) {
    if (suspended) {
      return false;
    }
#if ET_HAS_EXCEPTIONS
    try {
#endif
      if (compact()) {
        return false;
      }
#if ET_HAS_EXCEPTIONS
    } catch (...) {
    }
#endif
    suspended = true;
    return true;
  }

  bool target_suspended_ = false;
  bool draft_suspended_ = false;
};

} // namespace cuda_dflash_detail

struct CudaDFlashStats {
  std::uint64_t executions = 0;
  std::uint64_t draft_forwards = 0;
  std::uint64_t static_draft_forwards = 0;
  std::uint64_t warmed_context_tokens = 0;
  // Calls are packed execute_raw attempts; forwards count slice callbacks.
  std::uint64_t pending_decode_batches = 0;
  std::uint64_t pending_decode_owners = 0;
  std::uint64_t target_preamble_calls = 0;
  std::uint64_t target_verify_calls = 0;
  std::uint64_t target_preamble_forwards = 0;
  std::uint64_t target_verify_forwards = 0;
  // Target hidden rows this adapter copies, excluding static padding and
  // copies between host buffers. An older program's own H2D copy of its host
  // draft input, which follows each D2H gather, is not counted.
  std::uint64_t hidden_rows_d2h = 0, hidden_bytes_d2h = 0;
  std::uint64_t hidden_rows_d2d = 0, hidden_bytes_d2d = 0;
  std::uint64_t hidden_rows_h2d = 0, hidden_bytes_h2d = 0;
  std::uint64_t cycles = 0; // per-owner verification cycles
  std::uint64_t proposed = 0;
  std::uint64_t accepted = 0;
  std::uint64_t rejected = 0; // cycles ended by a rejection, not tokens
  std::uint64_t bonuses = 0;
  std::uint64_t failed_batches = 0;
};

// Image and text prompts feed target hidden states into the same draft cache.
// Original DFlash can capture fixed-size decode drafts in CUDA graphs.
// DFlash2 uses one dynamic draft method for every proposal count, including
// the full block minus its anchor. The worker samples that prefix on device.
// When the artifact has the Gumbel methods, a sampled session without
// top-k/top-p filtering draws every target token from noise keyed by its seed
// and position, and verification accepts proposals equal to the target's
// samples. Its tokens then depend on batching or speculation only through
// numerical differences in the target logits. DFlash2 proposals use the same
// noise; original DFlash, which predicts each row without the previous
// proposal, proposes greedily. Other sampled sessions verify greedy proposals
// by rejection sampling.
// Within one target callback, run_target() and verify() can run several
// sampler methods over the forward's borrowed logits. That relies on the
// target module keeping each method's memory separate, as CudaExecutor's
// share_memory_arenas=false loading does.
class MuseGlimmerCudaDFlashExecutor final : public batching::Executor {
 public:
  static runtime::Result<MuseGlimmerBackend> create(
      const MuseGlimmerBackendConfig& config);
  MuseGlimmerCudaDFlashExecutor(const MuseGlimmerCudaDFlashExecutor&) = delete;
  MuseGlimmerCudaDFlashExecutor& operator=(
      const MuseGlimmerCudaDFlashExecutor&) = delete;
  MuseGlimmerCudaDFlashExecutor(MuseGlimmerCudaDFlashExecutor&&) = delete;
  MuseGlimmerCudaDFlashExecutor& operator=(MuseGlimmerCudaDFlashExecutor&&) =
      delete;
  ~MuseGlimmerCudaDFlashExecutor() override;
  std::size_t preferred_batch_tokens() const override;
  bool supports_token_constraints() const override {
    return target_->supports_token_constraints();
  }
  bool initialize() override;
  batching::IdleMaintenanceResult on_idle() override;
  std::optional<batching::SessionId> open_session() override;
  void close_session(batching::SessionId session) override;
  std::optional<batching::SessionId> clone(
      batching::SessionId source,
      batching::Position upto) override;
  void set_sampling(
      batching::SessionId session,
      const batching::SamplingParams& params,
      std::optional<std::uint64_t> seed) override;
  bool accepts(const batching::PreparedInput& input) const override;
  bool execute(const batching::BatchInput& batch, batching::BatchOutput& out)
      override;
  // Engine-thread-only, between executes. Counters measure actual adapter work.
  CudaDFlashStats stats() const {
    return stats_;
  }

 private:
  friend struct CudaDFlashTestPeer;
  using Target = ::executorch::backends::cuda::batching::CudaExecutor;
  using RawStep = ::executorch::backends::cuda::batching::RawTargetStep;
  struct State {
    State(std::int32_t target, std::int32_t draft, std::size_t row_bytes)
        : target_id(target), draft_id(draft), hidden(row_bytes) {}
    std::int32_t target_id;
    std::int32_t draft_id;
    int frontier = 0;
    // Last emitted correction/bonus, not yet consumed by the target cache.
    std::optional<batching::Token> pending;
    // Committed BF16 rows [draft frontier, target frontier), at most one
    // fresh context except near the context limit: rows beyond it are drafted
    // as they arrive. Speculate shrinks the consumed storage back to a block
    // and a row. Verification appends only the consumed anchor and accepted
    // proposals.
    cuda_dflash_detail::DeviceRows hidden;
    std::optional<batching::SamplingParams> sampling;
    std::optional<std::uint64_t> seed;
    bool poisoned = false;
  };
  MuseGlimmerCudaDFlashExecutor(
      std::unique_ptr<Target> target,
      std::shared_ptr<cache::Cache> draft_cache,
      int block,
      int proposals,
      batching::Token mask,
      int max_owners,
      int fresh_context,
      int max_sessions,
      int max_context,
      int hidden_width,
      int selector_top_k);
  batching::Output reject_constraint(batching::SessionId owner);
  bool rewind(State& state, int position);
  // Admits a session's target owner through `admit` so that the draft can
  // match the target's width (admit_first_of_pair).
  std::optional<int32_t> admit_target(
      const std::function<std::optional<int32_t>()>& admit);
  // Before the draft admission: caps the draft at the target's width.
  void limit_draft_growth();
  bool run_target(
      const RawStep& step,
      const std::vector<batching::SessionId>& token_owners,
      std::vector<std::optional<batching::Token>>& predictions);
  // Cursors are private forks at the prefix including the anchor.
  using Cursors = std::vector<std::unique_ptr<batching::TokenConstraint>>;
  bool verify(
      const RawStep& step,
      const std::vector<batching::SessionId>& owners,
      const std::vector<std::vector<batching::Token>>& proposals,
      const Cursors& cursors,
      std::vector<cuda_dflash_detail::Burst>& bursts);
  std::vector<float> verify_params(const State& state, batching::Position first)
      const;
  // Drafts the owner's committed rows, staged contiguously at rows, beyond one
  // fresh context, and keeps the rest as its pending hidden rows.
  bool drain(batching::SessionId owner, const std::uint8_t* rows, int count);
  // The temperature of a session's coupled Gumbel sampling; 0 when it is
  // greedy, filters the target distribution, or the artifact cannot couple.
  float coupled_temperature(const State& state) const;
  // Runs kTargetSample over the leading rows of device logits; keys holds each
  // row's (seed, sampled position).
  std::optional<std::vector<batching::Token>> sample_gumbel(
      const aten::Tensor& logits,
      const std::vector<float>& temperatures,
      const std::vector<std::int64_t>& keys);
  bool drain(batching::SessionId owner);
  void count_rows(bool from_device, bool to_device, std::size_t rows);
  enum class DraftStatus { Ok, NonFiniteScore, Failed };
  // hidden[i] holds the context rows of owners[i] in device memory.
  DraftStatus draft(
      const std::vector<batching::SessionId>& owners,
      const std::vector<batching::Token>& anchors,
      int context_limit,
      std::vector<std::vector<batching::Token>>* proposals,
      const std::vector<std::pair<const std::uint8_t*, int>>& hidden);
  DraftStatus speculate(
      const batching::BatchInput& batch,
      batching::BatchOutput& out,
      bool pending_decode);
  bool fail_batch(
      const batching::BatchInput& batch,
      batching::BatchOutput& out,
      DraftStatus cause = DraftStatus::Failed);

  // Both guards exist before either cache delegate loads. Destruction releases
  // the target-owned Module/delegates before removing the draft registry entry.
  std::shared_ptr<cache::Cache> draft_cache_;
  cache::InstallGuard draft_install_;
  std::unique_ptr<Target> target_;
  cache::BatchControl* const draft_ctl_;
  ::executorch::backends::cuda::CudaKVCache* const draft_kv_;
  int block_, proposals_, max_owners_, fresh_context_, max_sessions_,
      max_context_, hidden_width_, selector_top_k_;
  batching::Token mask_;
  std::size_t row_bytes_;
  batching::SessionId next_session_ = 1;
  std::unordered_map<batching::SessionId, State> sessions_;
  // Null for a text-only program.
  std::shared_ptr<MuseGlimmerModelEmbeddings> embeddings_;
  CudaDFlashStats stats_;
  // Each public call runs after the previous one's device work (CallOrder), so
  // the buffers below may free memory in the order of the current stream.
  void* call_event_ = nullptr;
  std::optional<cuda_dflash_detail::StreamUse> last_call_;
  cuda_dflash_detail::HiddenSnapshot verification_hidden_;
  std::optional<std::unique_ptr<cuda_dflash_detail::MaskLane>> mask_lane_;
  cuda_dflash_detail::DeviceStaging verify_inputs_;
  // Each prefill slice's staged rows, with its owners' pending rows, which a
  // draft may read in place.
  cuda_dflash_detail::DeviceRows draft_hidden_;
  // Several owners' context and static padding packed for one draft, apart
  // from draft_hidden_ so that a gather never overwrites rows it reads.
  cuda_dflash_detail::DeviceRows draft_context_;
  cuda_dflash_detail::DeviceStaging draft_inputs_;
  // Which draft inputs the program reads from device memory. Older programs
  // copy every draft input from the host.
  std::array<bool, 5> draft_device_inputs_{};
  // Keys and temperatures of kTargetSample and kDFlash2Sample.
  cuda_dflash_detail::DeviceStaging sampler_inputs_;
  // static_drafts_[n]: the program has draft_forward_{n}.
  std::array<bool, cuda_dflash_detail::kOwnerLimit + 1> static_drafts_{};
  // The program has kVerifyGumbel, kTargetSample and, for DFlash2,
  // kDFlash2Sample.
  bool gumbel_ = false;
  // The program has kVerifyArgmax, as every artifact without kVerifyGumbel.
  bool verify_argmax_ = false;
  bool initialized_ = false;
  cuda_dflash_detail::IdleCompaction idle_compaction_;
  // An execution or shared-cache error invalidates the executor.
  bool failed_ = false;
};

} // namespace executorch::extension::llm
