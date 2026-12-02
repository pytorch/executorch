/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The CUDA byte layer of the paged off-graph KV layout. See paged_kv.md for
// the contract with the lowering.

#include <executorch/backends/cuda/runtime/cuda_kv_cache.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <executorch/backends/aoti/slim/c10/core/ScalarType.h>
#include <executorch/backends/cuda/runtime/cuda_kv_pool.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/extension/llm/cache/paged_cache.h>
#include <executorch/runtime/platform/log.h>

namespace executorch::backends::cuda {
namespace {

namespace slimc10 = ::executorch::backends::aoti::slim::c10;
using cache::PageGroup;
using ::executorch::extension::cuda::CUDAGuard;
using ::executorch::runtime::Error;

constexpr int kSequenceInfoFields = 5;
constexpr PageGroup kGroups[] = {PageGroup::Global, PageGroup::Ring};

int group_index(PageGroup group) {
  return static_cast<int>(group);
}

// Side buffers in the order the block lays them out: what every step writes
// first, so a step that changes no page-table entry copies only a prefix.
enum SideBuffer : size_t {
  kSeqInfo = 0,
  kSeqCols = 1,
  // Then one page table per present group, ring before global.
};

// Many sequences over two page pools (flat layers, sliding-window layers) on
// one CUDA device.
//
// The neutral base owns pages, refcounts and page tables; each group's pool
// owns the bytes of its layers, viewed as [max_pages * 64, H, D] and backed
// only as far as the pages handed out (VMM-mapped where supported, so growth
// moves nothing). Before each forward, prepare_step places the declared step,
// performs its copy-on-write copies on the step stream, and refreshes seq_info,
// seq_cols and the page tables up to their last changed entry (one prefix of
// the side block, see upload()) with one host-to-device copy into buffers the
// program reads at fixed addresses.
//
// A static method of width W runs T <= W declared tokens; rows T..W-1 are
// padding. Their seq_cols name the padding row, whose page-table entries are
// all the scratch page 0, which no sequence holds and no query reads.
//
// A DFlash draft (PagedShape::dflash_block) declares, per owner, its new
// context then its block of draft queries. Only the blocks are queried,
// packed owner by owner, and commit_step drops each block again with a
// rewind, which gives back any page only the block used; the margin holds a
// block, so the rewind never falls below the boundary the step raised.
class CudaPagedCache final : public cache::PagedCache, public CudaKVCache {
 public:
  CudaPagedCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      slimc10::ScalarType storage_dtype,
      bool allow_in_place_growth)
      : cache::PagedCache(geometry, cfg), storage_dtype_(storage_dtype) {
    const cache::PagedShape& s = shape();
    std::vector<CudaKVPool::SideBuffer> side{
        {std::string(kOffGraphKVFqnPrefix) + "seq_info",
         slimc10::ScalarType::Int,
         {batched_sequence_max_segments(s.max_seqs), kSequenceInfoFields}},
        {std::string(kOffGraphKVFqnPrefix) + "seq_cols",
         slimc10::ScalarType::Long,
         {s.max_write}},
    };
    for (const PageGroup group : {PageGroup::Ring, PageGroup::Global}) {
      if (s.has(group)) {
        table_buffer_[group_index(group)] = side.size();
        side.push_back(
            {paged_kv_table_fqn(group),
             slimc10::ScalarType::Int,
             {s.table_rows(), s.table_width(group)}});
      }
    }
    side_group_ = s.has_global ? PageGroup::Global : PageGroup::Ring;
    for (size_t index = 0; index < geometry.layers.size(); ++index) {
      const cache::LayerGeometry& layer = geometry.layers[index];
      const PageGroup group =
          layer.policy.kind == cache::LayerPolicy::Kind::Ring
          ? PageGroup::Ring
          : PageGroup::Global;
      layers_[group_index(group)].push_back(
          {static_cast<int64_t>(layer.n_kv_heads) * layer.head_dim *
               static_cast<int64_t>(slimc10::elementSize(storage_dtype)),
           index});
    }
    // A program can be bound before its first forward, and every page-table
    // read must then land on the scratch page: the block starts zeroed.
    for (const PageGroup group : kGroups) {
      int64_t widest = 1;
      for (const LayerInfo& info : layers_[group_index(group)]) {
        widest = std::max(widest, info.row_bytes);
      }
      const int64_t pages = std::max<int64_t>(
          1,
          (kMinAheadBytes / widest + cache::kPageTokens - 1) /
              cache::kPageTokens);
      min_ahead_rows_[group_index(group)] = pages * cache::kPageTokens;
    }
    const int64_t initial_pages = std::max<int64_t>(
        2,
        (int64_t{cfg.initial_capacity} + cache::kPageTokens - 1) /
                cache::kPageTokens +
            1);
    for (const PageGroup group : kGroups) {
      if (!s.has(group)) {
        continue;
      }
      // A group whose widest buffer is no larger than the map-ahead floor is
      // allocated whole up front: mapping ahead would take it whole within a
      // step or two anyway. Within one granule its pool holds it whole and
      // never grows. Past one granule (2-4 MiB with a 2 MiB granule) it is
      // mapped in place, so an idle trim may unmap its tail and a later step
      // maps that back, in place: it never moves or rebinds either way.
      int64_t widest_bytes = 0;
      for (const LayerInfo& info : layers_[group_index(group)]) {
        widest_bytes = std::max(
            widest_bytes,
            info.row_bytes * int64_t{s.max_pages(group)} * cache::kPageTokens);
      }
      const int64_t first_pages = widest_bytes <= kMinAheadBytes
          ? int64_t{s.max_pages(group)}
          : std::min<int64_t>(initial_pages, s.max_pages(group));
      std::vector<CudaKVPool::Layer> pool_layers;
      for (const LayerInfo& info : layers_[group_index(group)]) {
        const cache::LayerGeometry& layer = geometry.layers[info.model_layer];
        pool_layers.push_back(CudaKVPool::Layer{
            layer.n_kv_heads,
            layer.head_dim,
            int64_t{s.max_pages(group)} * cache::kPageTokens,
            /*growable=*/true,
            static_cast<int64_t>(info.model_layer)});
      }
      pools_[group_index(group)] = std::make_unique<CudaKVPool>(
          std::move(pool_layers),
          group == side_group_ ? std::move(side)
                               : std::vector<CudaKVPool::SideBuffer>{},
          storage_dtype,
          first_pages * cache::kPageTokens);
      pools_[group_index(group)]->set_in_place_growth(allow_in_place_growth);
    }
  }

  CudaPagedCache(const CudaPagedCache&) = delete;
  CudaPagedCache& operator=(const CudaPagedCache&) = delete;

  ~CudaPagedCache() override {
    if (staged_ != nullptr) {
      (void)cudaEventSynchronize(staged_);
      (void)cudaEventDestroy(staged_);
    }
    if (staging_ != nullptr) {
      (void)cudaFreeHost(staging_);
    }
  }

  // -- CacheControl / BatchControl -----------------------------------------

  // Drops every sequence and page, keeping what is mapped, so a reset neither
  // regrows nor invalidates captured graphs.
  void clear() override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (side_pool().allocated() &&
        side_pool().synchronize(/*all_streams=*/true) != Error::Ok) {
      // Pages a forward may still write cannot be handed out again; a later
      // clear() retries the fence.
      poisoned_ = true;
      return;
    }
    cache::PagedCache::clear();
    poisoned_ = false;
    inflight_ = false;
    draft_owners_.clear();
    touch();
  }

  // Also the admission gate for device memory: where the pools grow in place,
  // the pages the step needs are mapped here, so a step that cannot get its
  // memory is refused rather than failing its forward.
  bool declare_step(const std::vector<int32_t>& seq_ids) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (poisoned_ || inflight_) {
      return false;
    }
    auto need = cache::PagedCache::need(seq_ids);
    if (!need || !draft_runs_valid(seq_ids)) {
      return false;
    }
    // Pools that grow in place map the step's pages now; a static pool needs
    // nothing, and a copying pool still grows in prepare_step. Retained
    // history gives way before a step is refused for memory.
    if (side_pool().allocated() && any_in_place()) {
      Error mapped =
          map_for(*need, side_pool().stream(), /*in_place_only=*/true);
      if (mapped != Error::Ok && drop_retention()) {
        need = cache::PagedCache::need(seq_ids);
        mapped = need
            ? map_for(*need, side_pool().stream(), /*in_place_only=*/true)
            : Error::InvalidState;
      }
      if (mapped != Error::Ok) {
        return false;
      }
    }
    if (!cache::PagedCache::declare_step(seq_ids)) {
      return false;
    }
    declared_length_ = static_cast<int64_t>(seq_ids.size());
    return true;
  }

  std::optional<int32_t> seq_new() override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (poisoned_) {
      return std::nullopt;
    }
    touch();
    return cache::PagedCache::seq_new();
  }

  // Shares pages; no device work, so no stream ordering either.
  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (poisoned_) {
      return std::nullopt;
    }
    touch();
    return cache::PagedCache::seq_clone(src, upto);
  }

  // Releasing pages needs no device work: a page only the retained history
  // held is unread by any forward until it is handed out again.
  void retain_history(int32_t seq_id, bool retain) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (poisoned_) {
      return;
    }
    touch();
    cache::PagedCache::retain_history(seq_id, retain);
  }

  // Pages the sequence held go back to the pool at once: anything that reads
  // or writes them later is ordered on the step stream behind every forward
  // that used them.
  bool seq_rm(int32_t seq_id) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    touch();
    return cache::PagedCache::seq_rm(seq_id);
  }

  bool rewind(int32_t seq_id, int position) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    touch();
    return cache::PagedCache::rewind(seq_id, position);
  }

  int pos(int32_t seq_id) const override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    return cache::PagedCache::pos(seq_id);
  }

  // -- CudaKVCache ---------------------------------------------------------

  runtime::Result<bool> note_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    std::optional<bool> serves;
    for (const PageGroup group : kGroups) {
      if (!pools_[group_index(group)]) {
        continue;
      }
      auto noted = pools_[group_index(group)]->note_handle(handle);
      if (!noted.ok()) {
        error_ = noted.error();
        return noted.error();
      }
      if (serves && *serves != noted.get()) {
        ET_LOG(
            Error,
            "offgraph_kv: program carries one page group's storage but not "
            "the other's");
        error_ = Error::InvalidProgram;
        return Error::InvalidProgram;
      }
      serves = noted.get();
    }
    return serves.value_or(false);
  }

  void forget_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    for (auto& pool : pools_) {
      if (pool) {
        pool->forget_handle(handle);
      }
    }
  }

  Error rebind_for_execute(CudaDelegateHandle* handle) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (!side_pool().serves(handle)) {
      return Error::Ok;
    }
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    for (auto& pool : pools_) {
      if (!pool) {
        continue;
      }
      ET_CHECK_OR_RETURN_ERROR(
          pool->allocated(),
          InvalidState,
          "offgraph_kv: prepare_step must run before execute");
      ET_CHECK_OK_OR_RETURN_ERROR(pool->bind(handle));
    }
    return Error::Ok;
  }

  Error prepare_step(int64_t write_length, cudaStream_t stream) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    ET_CHECK_OR_RETURN_ERROR(
        !poisoned_,
        InvalidState,
        "offgraph_kv: a failed cache operation needs clear()");
    ET_CHECK_OR_RETURN_ERROR(
        !inflight_, InvalidState, "offgraph_kv: a forward is still prepared");
    if (!validated_) {
      for (auto& pool : pools_) {
        if (pool) {
          const Error valid = pool->validate();
          if (valid != Error::Ok) {
            error_ = valid;
            return valid;
          }
        }
      }
      validated_ = true;
    }
    auto need = declared_need();
    ET_CHECK_OR_RETURN_ERROR(
        need.has_value(),
        InvalidState,
        "offgraph_kv: no step declared, or its sequences are gone");
    ET_CHECK_OR_RETURN_ERROR(
        write_length > 0 && write_length <= shape().max_write,
        InvalidArgument,
        "offgraph_kv: a %lld-token program exceeds max_write %d",
        static_cast<long long>(write_length),
        shape().max_write);
    // Checked before placing, so a refused step leaves the declaration and
    // every page as they were, and a later declaration replaces it.
    ET_CHECK_OR_RETURN_ERROR(
        declared_length_ <= write_length,
        InvalidArgument,
        "offgraph_kv: a %lld-token program cannot run %lld declared tokens",
        static_cast<long long>(write_length),
        static_cast<long long>(declared_length_));
    // Grows (or, without VMM, reallocates) before placing: a failure here
    // leaves the declaration and every page as they were. Retained history
    // gives way first.
    Error mapped = map_for(*need, stream);
    if (mapped != Error::Ok && drop_retention()) {
      need = declared_need();
      mapped = need ? map_for(*need, stream) : Error::InvalidState;
    }
    ET_CHECK_OK_OR_RETURN_ERROR(mapped);
    const cache::PagedStep* step = place_step();
    ET_CHECK_OR_RETURN_ERROR(
        step != nullptr, InvalidState, "offgraph_kv: the step lost its pages");
    const Error drafted = take_draft_owners(*step);
    if (drafted != Error::Ok) {
      abandon_step(); // nothing issued yet
      return drafted;
    }
    if (step->length > write_length) {
      // Unreachable after the check above; never leave a step placed.
      abandon_step();
      ET_LOG(
          Error,
          "offgraph_kv: a %lld-token program cannot run %d declared tokens",
          static_cast<long long>(write_length),
          step->length);
      return Error::InvalidArgument;
    }
    const Error copied = copy_pages(*step, stream);
    if (copied != Error::Ok) {
      // A copy may have been issued for some layers and not others: the
      // replacement pages hold no consistent history.
      (void)cudaStreamSynchronize(stream);
      abandon_step();
      poisoned_ = true;
      return copied;
    }
    const Error uploaded = upload(*step, write_length, stream);
    if (uploaded != Error::Ok) {
      // The device may lack table entries the host already cleared as sent.
      abandon_step();
      poisoned_ = true;
      return uploaded;
    }
    inflight_ = true;
    touch();
    return Error::Ok;
  }

  Error commit_step(int64_t write_length) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    ET_CHECK_OR_RETURN_ERROR(
        write_length > 0, InvalidArgument, "write length must be positive");
    ET_CHECK_OR_RETURN_ERROR(
        inflight_, InvalidState, "offgraph_kv: no prepared forward to commit");
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    for (auto& pool : pools_) {
      if (pool) {
        ET_CHECK_OK_OR_RETURN_ERROR(pool->mark_step_done(pool->stream()));
      }
    }
    end_step();
    inflight_ = false;
    touch();
    // A draft's blocks are scratch: the next draft rewrites them.
    for (const int32_t owner : draft_owners_) {
      if (!rewind(owner, pos(owner) - shape().dflash_block)) {
        draft_owners_.clear();
        poisoned_ = true;
        ET_LOG(Error, "offgraph_kv: cannot drop a draft block");
        return Error::InvalidState;
      }
    }
    draft_owners_.clear();
    return Error::Ok;
  }

  // The forward failed after prepare_step: fence it, then give back the pages
  // the step took. Its sequences stand where they did before the step.
  Error abort_step() override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (!inflight_) {
      return Error::Ok;
    }
    const Error error = side_pool().synchronize(/*all_streams=*/true);
    if (error != Error::Ok) {
      poisoned_ = true;
      return error;
    }
    abandon_step();
    inflight_ = false;
    draft_owners_.clear();
    return Error::Ok;
  }

  OffGraphKVMetrics metrics() const override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    OffGraphKVMetrics metrics;
    int64_t filled_bytes = 0;
    for (const PageGroup group : kGroups) {
      const auto& pool = pools_[group_index(group)];
      if (!pool) {
        continue;
      }
      metrics.growth_count += pool->growth_count();
      metrics.allocated_bytes += pool->allocated_bytes();
      metrics.reserved_bytes += pool->reserved_bytes();
      metrics.peak_reserved_bytes += pool->peak_reserved_bytes();
      metrics.live_pages += live_pages(group);
      metrics.mapped_pages += pool->rows() / cache::kPageTokens;
      filled_bytes += filled_rows(group) * bytes_per_row(group);
    }
    for (int32_t id = 0; id < shape().max_seqs; ++id) {
      metrics.logical_length =
          std::max<int64_t>(metrics.logical_length, cache::PagedCache::pos(id));
    }
    metrics.flat_capacity = pools_[group_index(PageGroup::Global)]
        ? pools_[group_index(PageGroup::Global)]->rows()
        : 0;
    metrics.live_sequences = live_sequences();
    metrics.live_tokens = live_tokens();
    metrics.kv_slack_bytes = metrics.allocated_bytes - filled_bytes;
    metrics.cow_copies = cow_copies();
    metrics.upload_bytes_total = upload_bytes_;
    metrics.declared_columns = shape().table_rows();
    return metrics;
  }

  CudaGraphMetrics graph_metrics(std::string_view method) const override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    return side_pool().graph_metrics(method);
  }

  // Unmaps the pages past the highest one in use, in whole chunks, once the
  // cache has been quiet for `quiet_for`. Pages refill lowest first, so the
  // tail is what frees up as sequences finish.
  Error release_idle_memory(std::chrono::milliseconds quiet_for) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    ET_CHECK_OR_RETURN_ERROR(
        quiet_for.count() >= 0,
        InvalidArgument,
        "offgraph_kv: negative quiet interval");
    // The runner calls this every few milliseconds while idle; one trim per
    // quiet spell is enough, and spares a device fence on every call.
    if (idle_trimmed_ || poisoned_ || inflight_ || !side_pool().allocated() ||
        !any_in_place() ||
        std::chrono::steady_clock::now() - last_activity_ < quiet_for) {
      return Error::Ok;
    }
    ET_CHECK_OK_OR_RETURN_ERROR(trim_tail());
    idle_trimmed_ = true;
    return Error::Ok;
  }

 protected:
  void* face(cache::FaceId id) override {
    if (void* p = cache::PagedCache::face(id)) {
      return p;
    }
    return cache::expose<CudaKVCache>(this, id);
  }

 private:
  struct LayerInfo {
    int64_t row_bytes;
    size_t model_layer;
  };

  CudaKVPool& side_pool() const {
    return *pools_[group_index(side_group_)];
  }

  // Decided per pool: one group's pool may grow in place while the other is
  // static (held whole) or copies.
  bool any_in_place() const {
    for (const auto& pool : pools_) {
      if (pool && pool->allocated() && pool->grows_in_place()) {
        return true;
      }
    }
    return false;
  }

  int64_t bytes_per_row(PageGroup group) const {
    int64_t bytes = 0;
    for (const LayerInfo& info : layers_[group_index(group)]) {
      bytes += 2 * info.row_bytes;
    }
    return bytes;
  }

  void touch() {
    last_activity_ = std::chrono::steady_clock::now();
    idle_trimmed_ = false;
  }

  // Makes every group's pool (only those that grow in place, with
  // `in_place_only`) hold the pages `need` takes, with lowest-first
  // allocation, plus room ahead so mapping runs before a step needs it: an
  // eighth of what is held, and at least kMinAheadBytes of its widest layer's
  // K. A copying pool takes half again instead, since each of its growths
  // rebinds and recaptures. Out of memory, gives back the idle tail of every
  // pool that grows in place and tries once more.
  Error map_for(
      const cache::PagedNeed& need,
      cudaStream_t stream,
      bool in_place_only = false) {
    Error error = map_once(need, stream, in_place_only);
    if (error == Error::MemoryAllocationFailed && side_pool().allocated() &&
        any_in_place() && trim_tail() == Error::Ok) {
      error = map_once(need, stream, in_place_only);
    }
    return error;
  }

  Error map_once(
      const cache::PagedNeed& need,
      cudaStream_t stream,
      bool in_place_only) {
    for (const PageGroup group : kGroups) {
      auto& pool = pools_[group_index(group)];
      if (!pool ||
          (in_place_only && !(pool->allocated() && pool->grows_in_place()))) {
        continue;
      }
      const int64_t needed =
          int64_t{extent_after(group, need.pages[group_index(group)])} *
          cache::kPageTokens;
      const int64_t held = pool->allocated() ? pool->rows() : 0;
      const int64_t ahead = pool->allocated() && !pool->grows_in_place()
          ? std::max(held / 2, min_ahead_rows_[group_index(group)])
          : std::max(held / 8, min_ahead_rows_[group_index(group)]);
      // Map ahead only once within half the margin of the edge, so growth
      // comes in steps rather than every time the extent ticks up.
      const int64_t wanted =
          needed + ahead / 2 > held ? needed + ahead : needed;
      ET_CHECK_OK_OR_RETURN_ERROR(pool->ensure_rows(needed, wanted, stream));
    }
    return Error::Ok;
  }

  // Unmaps each pool past its last page in use. Unmapping is not ordered on
  // any stream, so every forward that could touch those pages is drained
  // first.
  Error trim_tail() {
    ET_CHECK_OK_OR_RETURN_ERROR(side_pool().synchronize(/*all_streams=*/true));
    for (const PageGroup group : kGroups) {
      auto& pool = pools_[group_index(group)];
      if (pool && pool->allocated() && pool->grows_in_place()) {
        ET_CHECK_OK_OR_RETURN_ERROR(
            pool->trim_in_place(int64_t{trim(group)} * cache::kPageTokens));
      }
    }
    return Error::Ok;
  }

  // A draft step declares one run of context and block per owner, each at
  // least a block long; checked at admission, before any page is mapped.
  bool draft_runs_valid(const std::vector<int32_t>& seq_ids) const {
    const int block = shape().dflash_block;
    std::vector<int32_t> owners;
    for (std::size_t i = 0; block && i < seq_ids.size();) {
      std::size_t end = i;
      while (end < seq_ids.size() && seq_ids[end] == seq_ids[i]) {
        ++end;
      }
      if (static_cast<int>(end - i) < block ||
          std::find(owners.begin(), owners.end(), seq_ids[i]) != owners.end()) {
        return false;
      }
      owners.push_back(seq_ids[i]);
      i = end;
    }
    return true;
  }

  // A draft step's owners, whose blocks commit_step drops: one run per owner,
  // each at least a block long. Refused before anything is issued.
  Error take_draft_owners(const cache::PagedStep& step) {
    draft_owners_.clear();
    const int block = shape().dflash_block;
    if (!block) {
      return Error::Ok;
    }
    for (const cache::PagedSegment& segment : step.segments) {
      ET_CHECK_OR_RETURN_ERROR(
          segment.q_len >= block &&
              std::find(
                  draft_owners_.begin(), draft_owners_.end(), segment.row) ==
                  draft_owners_.end(),
          InvalidArgument,
          "offgraph_kv: a draft step needs one run of context and block per "
          "owner");
      draft_owners_.push_back(segment.row);
    }
    return Error::Ok;
  }

  // Rows [0, rows) of page src to page dst, in every layer of the group, K
  // and V, ordered on the step stream after the previous forward and before
  // this one.
  Error copy_pages(const cache::PagedStep& step, cudaStream_t stream) {
    for (const cache::PagedCopy& copy : step.copies) {
      const auto& pool = pools_[group_index(copy.group)];
      const auto& layers = layers_[group_index(copy.group)];
      for (size_t index = 0; index < layers.size(); ++index) {
        const size_t page_bytes =
            static_cast<size_t>(layers[index].row_bytes) * cache::kPageTokens;
        for (const bool value : {false, true}) {
          auto* base = static_cast<uint8_t*>(pool->layer_data(index, value));
          const cudaError_t error = cudaMemcpyAsync(
              base + page_bytes * copy.dst,
              base + page_bytes * copy.src,
              static_cast<size_t>(layers[index].row_bytes) * copy.rows,
              cudaMemcpyDeviceToDevice,
              stream);
          ET_CHECK_OR_RETURN_ERROR(
              error == cudaSuccess,
              Internal,
              "offgraph_kv: cannot copy a shared page: %s",
              cudaGetErrorString(error));
        }
      }
    }
    return Error::Ok;
  }

  // Fills the pinned mirror of the side block and copies one prefix of it:
  // seq_info, the step's seq_cols, and the tables up to the last entry changed
  // since the last step. A step that changes no entry sends only seq_info and
  // seq_cols; one that changes a late entry re-sends the unchanged entries
  // before it (one H2D rather than one per changed range). The mirror keeps
  // the whole tables, so entries after the last changed one are not sent.
  Error
  upload(const cache::PagedStep& step, int64_t width, cudaStream_t stream) {
    CudaKVPool& pool = side_pool();
    const size_t block_bytes = pool.side_block_bytes();
    if (staged_ != nullptr) {
      const cudaError_t error = cudaEventSynchronize(staged_);
      ET_CHECK_OR_RETURN_ERROR(
          error == cudaSuccess,
          Internal,
          "offgraph_kv: cannot wait for the previous step's upload: %s",
          cudaGetErrorString(error));
    }
    if (staging_ == nullptr) {
      void* data = nullptr;
      const cudaError_t error = cudaMallocHost(&data, block_bytes);
      ET_CHECK_OR_RETURN_ERROR(
          error == cudaSuccess,
          MemoryAllocationFailed,
          "offgraph_kv: cannot allocate %zu bytes of pinned staging: %s",
          block_bytes,
          cudaGetErrorString(error));
      staging_ = static_cast<uint8_t*>(data);
      // The device block starts zeroed; so does its mirror.
      std::memset(staging_, 0, block_bytes);
    }
    const cache::PagedShape& s = shape();
    const int segments = batched_sequence_max_segments(s.max_seqs);
    auto* info =
        reinterpret_cast<int32_t*>(staging_ + pool.side_offset(kSeqInfo));
    std::fill(info, info + segments * kSequenceInfoFields, 0);
    for (int index = 0; index < segments; ++index) {
      info[index * kSequenceInfoFields + 4] = s.table_rows();
    }
    const int block = s.dflash_block;
    for (size_t index = 0; index < step.segments.size(); ++index) {
      const cache::PagedSegment& segment = step.segments[index];
      int32_t* row = info + index * kSequenceInfoFields;
      // A draft queries only each owner's block, packed owner by owner.
      row[0] = block ? static_cast<int32_t>(index) * block : segment.q_start;
      row[1] = block ? block : segment.q_len;
      row[2] = segment.row;
      row[3] = segment.end;
    }
    auto* cols =
        reinterpret_cast<int64_t*>(staging_ + pool.side_offset(kSeqCols));
    std::fill(cols, cols + width, static_cast<int64_t>(s.max_seqs));
    std::copy(step.rows.begin(), step.rows.end(), cols);
    size_t end = std::max(
        pool.side_offset(kSeqInfo) +
            static_cast<size_t>(segments) * kSequenceInfoFields *
                sizeof(int32_t),
        pool.side_offset(kSeqCols) +
            static_cast<size_t>(width) * sizeof(int64_t));
    for (const PageGroup group : kGroups) {
      if (!s.has(group)) {
        continue;
      }
      const size_t offset = pool.side_offset(table_buffer_[group_index(group)]);
      auto* table = reinterpret_cast<int32_t*>(staging_ + offset);
      const int32_t* source = cache::PagedCache::table(group);
      for (const int32_t flat : dirty(group)) {
        table[flat] = source[flat];
        end = std::max(end, offset + (static_cast<size_t>(flat) + 1) * 4);
      }
      clear_dirty(group);
    }
    cudaError_t error = cudaMemcpyAsync(
        pool.side_block(), staging_, end, cudaMemcpyHostToDevice, stream);
    if (error == cudaSuccess) {
      upload_bytes_ += static_cast<int64_t>(end);
      if (staged_ == nullptr) {
        error = cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming);
      }
      if (error == cudaSuccess) {
        error = cudaEventRecord(staged_, stream);
      }
      if (error != cudaSuccess) {
        // Without the event the next step cannot tell when the mirror is
        // free again; wait here instead.
        (void)cudaStreamSynchronize(stream);
      }
    }
    ET_CHECK_OR_RETURN_ERROR(
        error == cudaSuccess,
        Internal,
        "offgraph_kv: cannot upload the step's sequences and pages: %s",
        cudaGetErrorString(error));
    return Error::Ok;
  }

  // Guards everything below and the base's state. Recursive because the
  // base's verbs call each other virtually: seq_clone takes its id through
  // seq_new.
  mutable std::recursive_mutex mutex_;

  const slimc10::ScalarType storage_dtype_;
  std::array<std::vector<LayerInfo>, cache::kPageGroups> layers_;
  std::array<std::unique_ptr<CudaKVPool>, cache::kPageGroups> pools_;
  std::array<size_t, cache::kPageGroups> table_buffer_{};
  // Two 2 MiB granules of one buffer: enough that a stream of decode steps
  // maps rarely, small enough not to matter next to a page of a wide layer.
  static constexpr int64_t kMinAheadBytes = int64_t{4} << 20;
  std::array<int64_t, cache::kPageGroups> min_ahead_rows_{};
  PageGroup side_group_{PageGroup::Global};
  uint8_t* staging_{nullptr};
  cudaEvent_t staged_{nullptr};
  int64_t upload_bytes_{0};
  // Tokens of the current declaration, checked against the program's width
  // before the step is placed.
  int64_t declared_length_{0};
  bool inflight_{false};
  // Owners of the placed draft step (see take_draft_owners).
  std::vector<int32_t> draft_owners_;
  bool validated_{false};
  bool idle_trimmed_{false};
  // A failed device fence or a half-issued step requires a successful clear().
  bool poisoned_{false};
  std::chrono::steady_clock::time_point last_activity_ =
      std::chrono::steady_clock::now();
  Error error_{Error::Ok};
};

bool paged_storage_dtype(int kv_dtype, slimc10::ScalarType& out) {
  switch (static_cast<slimc10::ScalarType>(kv_dtype)) {
    case slimc10::ScalarType::Byte:
    case slimc10::ScalarType::Half:
    case slimc10::ScalarType::Float:
    case slimc10::ScalarType::BFloat16:
      out = static_cast<slimc10::ScalarType>(kv_dtype);
      return true;
    default:
      return false;
  }
}

} // namespace

std::string paged_kv_table_fqn(cache::PageGroup group) {
  return std::string(kOffGraphKVFqnPrefix) +
      (group == cache::PageGroup::Global ? "page_table_global"
                                         : "page_table_ring");
}

std::shared_ptr<cache::Cache> make_cuda_paged_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  return make_cuda_paged_kv_cache(
      geometry, cfg, /*allow_in_place_growth=*/true);
}

std::shared_ptr<cache::Cache> make_cuda_paged_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg,
    bool allow_in_place_growth) {
  slimc10::ScalarType storage_dtype = slimc10::ScalarType::BFloat16;
  if (!cache::paged_shape(geometry, cfg) || cfg.initial_capacity < 0 ||
      !paged_storage_dtype(cfg.kv_dtype, storage_dtype)) {
    ET_LOG(
        Error,
        "offgraph_kv: the paged layout needs max_seqs, max_write <= capacity, "
        "one ring window, a nonnegative rollback margin its ring pool holds "
        "(and that holds a DFlash block) and a supported dtype");
    return nullptr;
  }
  return std::make_shared<CudaPagedCache>(
      geometry, cfg, storage_dtype, allow_in_place_growth);
}

} // namespace executorch::backends::cuda
