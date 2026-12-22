/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <xnnpack.h>

#include <executorch/backends/xnnpack/runtime/XNNPACKBackend.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/executor/pte_data_map.h>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace executorch {
namespace backends {
namespace xnnpack {
namespace delegate {

using executorch::ET_RUNTIME_NAMESPACE::NamedDataMap;
using executorch::runtime::Error;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::Result;

struct PackedDataMeta {
  size_t offset{};
  size_t data_size{0};
  // Count number of xnn_runtime_t this packed data is used in
  size_t ref_count{};
  // true if this packed data was inserted or looked up for the
  // current runtime being created
  bool in_current_runtime{};
  // True if this entry's bytes are persisted in the on-disk cache file
  // (either originally loaded via load_packed_cache, or freshly packed
  // and then save_packed_index-ed). delete_packed_data preserves these
  // entries so the next init reuses the saved file instead of re-packing.
  bool from_load{false};
  // True once a second kernel packed under this name with different bytes:
  // the name does not tell the two apart, so look_up treats it as a miss for
  // as long as the entry lives, and save_packed_index leaves it out of the
  // file. Nodes under a conflicted name pack unnamed. An entry
  // packed in this process goes with its last runtime, and the next compile
  // re-detects the conflict the same way. An entry loaded from the cache file
  // outlives its runtimes, so its name stays retired until the process ends:
  // the loaded packing is known not to fit every node under that name.
  bool conflicted{false};
  // True for a packing XNNPACK stored without a usable name (an inline
  // constant, a kernel whose consumers disagree on the qualifier, or a
  // kernel under a conflicted name). It is keyed by a synthetic name that
  // look_up never produces, so no later node can hit it, and
  // save_packed_index leaves it out of the file. The synthetic name is
  // handed to the runtime like any other, so the packing is freed with the
  // runtime's last reference instead of outliving it.
  bool unnamed{false};
  // Per-ukernel seed from xnn_weights_cache_look_up_key.seed. XNNPACK
  // guarantees this is consistent across runs of the same ukernel; when
  // XNNPACK upgrades and a ukernel implementation changes, the seed
  // changes. look_up rejects entries whose stored seed doesn't match
  // the caller's seed so that stale cache entries don't deliver wrongly
  // packed weights to a newer ukernel.
  uint32_t seed{0};
};

// Telemetry types live in XNNPACKBackend.h — hosts read them without pulling
// in xnnpack.h through this header.
using xnnpack::PackedCacheFailure;
using xnnpack::PackedCacheHeapReason;
using xnnpack::PackedCacheState;
using xnnpack::PackedCacheStats;

class XNNWeightsCache {
 public:
  XNNWeightsCache();
  ~XNNWeightsCache();

  // Owns OS resources (file descriptor, mmap regions). Non-copyable,
  // non-movable. cppcoreguidelines-special-member-functions.
  XNNWeightsCache(const XNNWeightsCache&) = delete;
  XNNWeightsCache& operator=(const XNNWeightsCache&) = delete;
  XNNWeightsCache(XNNWeightsCache&&) = delete;
  XNNWeightsCache& operator=(XNNWeightsCache&&) = delete;

  /**
   * Initializes the XNNWeightsCache for the next xnn_create_runtime
   */
  Error initialize_for_runtime(
      MemoryAllocator* runtime_allocator,
      const NamedDataMap* named_data_map);

  /**
   * Finalizes the weights cache after the weights have been packed
   * in xnn_create_runtime.
   *
   * This should only be called after creating the runtime. Returns
   * the name of all the packed weights used by this runtime
   */
  Result<std::vector<std::string>> finalize_for_runtime();

  /**
   * Transfers ownership of the unpacked buffers loaded since `first_index`
   * out of this cache. finalize_for_runtime() will not free them.
   *
   * For values XNNPACK does not pack (PReLU slopes, for example) the subgraph
   * keeps a pointer into the unpacked memory for the life of the runtime, so
   * something has to keep those buffers alive past finalize_for_runtime().
   * Callers pair this with get_num_unpacked_data() taken before the value was
   * defined, which is how the non-weights-cache path in XNNCompiler decides
   * what to retain.
   *
   * @param[in] first_index Index into the unpacked buffer list, from
   *     get_num_unpacked_data() before the value was defined.
   * @param[out] out Receives the buffers. The caller owns them and must keep
   *     them alive for at least as long as the runtime.
   */
  void take_unpacked_data_from(
      size_t first_index,
      std::vector<FreeableBuffer>& out);

  // Taken from XNN_ALLOCATION_ALIGNMENT in xnnpack/common.h
  static const size_t kPackedAllocationAlignment = 64;

  /**
   * Returns XNNPACK's underlying weights_cache pointer
   */
  inline xnn_weights_cache_t get() {
    return (xnn_weights_cache_t)&weights_cache_;
  }

  /**
   * Returns the number of unpacked data
   */
  inline size_t get_num_unpacked_data() {
    return unpacked_data_.size();
  }

  /**
   * Returns the names of all unpacked data
   */
  inline std::vector<std::string> get_unpacked_data_names() {
    std::vector<std::string> names;
    names.reserve(unpacked_data_to_name_.size());
    for (const auto& pair : unpacked_data_to_name_) {
      names.push_back(pair.second);
    }
    return names;
  }

  /**
   * Returns the packed data names
   */
  inline std::vector<std::string> get_packed_data_names() {
    std::vector<std::string> names;
    names.reserve(name_to_packed_data_metadata_.size());
    for (const auto& pair : name_to_packed_data_metadata_) {
      names.push_back(pair.first);
    }
    return names;
  }

  /**
   * Loads unpacked named data from the NamedDataMap into this XNNWeightsCache
   * and returns a pointer to the unpacked data. This unpacked data is given
   * to XNNPACK's define_tensor APIs, and used as the cache key for
   * look_up_or_insert.
   * @param[in] name The name of the data to load
   * @param[out] out the pointer to the unpacked data that was loaded
   */
  Result<const uint8_t*> load_unpacked_data(const std::string& name);

  /**
   * Appends `suffix` to the cache name of a buffer returned by
   * load_unpacked_data. XNNPACK folds quantization parameters (scales, zero
   * points) into the packed weights, but the cache identifies packed data by
   * the unpacked kernel's name alone, so two weights with identical bytes and
   * different scales would share one entry and the second would run with the
   * first's scales. No-op for pointers the cache did not load (inline
   * constants), which never hit the cache.
   *
   * Call it once per node that packs the buffer, with that node's full
   * suffix. The same suffix again is a no-op: those nodes share one packing.
   * A different suffix means the nodes need different packings of one
   * pointer, which the cache cannot key apart, so it forgets the buffer's
   * name and every node that packs it gets its own unnamed packing.
   */
  void qualify_unpacked_name(const void* data_ptr, const std::string& suffix);

  /**
   * Deletes the packed data associated with the names given.
   * Decrements the ref_count if the packed data is used by other
   * models
   *
   */
  Error delete_packed_data(const std::vector<std::string>& packed_names);

  /**
   * Set the file-backed storage path. When set, reserve_space()
   * allocates from a MAP_SHARED file instead of heap, and
   * finalize_for_runtime() msyncs pages.
   *
   * Call once, before any other method, and never again. Two
   * instances sharing the same path will corrupt each other on
   * O_TRUNC (SIGBUS); the manager prevents this by per-path dedup.
   */
  void set_packed_cache_path(const std::string& path);

  /** Save packed weight index so subsequent loads skip packing. */
  Error save_packed_index();

  /**
   * Per-instance mutex. The cache has no internal synchronization;
   * callers must hold this around every method call and every
   * XNNPACK callback that touches the cache during xnn_create_runtime.
   */
  std::mutex& mutex() noexcept {
    return instance_mutex_;
  }

  /**
   * Outcome of the file-backed path for this instance. HeapFallback is
   * sticky: once an init has been served from heap the instance keeps
   * reporting it, because that is the memory the process is actually
   * carrying for the rest of its life.
   */
  PackedCacheStats stats() const noexcept;

 private:
  /** Record a fallback. Overwrites any previous failure for this instance. */
  void record_cache_failure(PackedCacheFailure failure, int err) noexcept;
  /** Note a working file-backed path; never downgrades a recorded fallback. */
  void mark_cache_file_backed() noexcept;
  /** Attribute `n` packed bytes to heap under `reason`. */
  void record_heap_alloc(size_t n, PackedCacheHeapReason reason) noexcept;
  /** Attribute `n` packed bytes to the mmap'd file. */
  void record_mapped_alloc(size_t n) noexcept;

  // Telemetry counters. Written from the XNNPACK callbacks (which run under
  // the caller-held instance mutex) and read by hosts through
  // XNNWeightsCacheManager::aggregate_stats() with no lock at all — atomics,
  // not the mutex, are what make that read safe. The mutex is held across the
  // whole of xnn_create_runtime, so a telemetry read that waited on it could
  // stall an inference thread for the length of a model compile.
  //
  // relaxed ordering throughout: these are independent accumulators, and a
  // reader that observes one field slightly ahead of another still gets a
  // usable picture. There is no invariant spanning them.
  //
  // Cumulative for the instance's lifetime — delete_packed_data and
  // full_unload do not decrement. Decrementing would need a ptr -> reason map
  // kept alive purely for telemetry, and hosts sample right after a load or a
  // generate, before anything is released, so the two agree in practice.
  // Read them as "bytes this cache ever packed", not current residency.
  std::atomic<int32_t> state_{static_cast<int32_t>(PackedCacheState::Disabled)};
  std::atomic<int32_t> failure_{static_cast<int32_t>(PackedCacheFailure::None)};
  std::atomic<int32_t> last_errno_{0};
  std::atomic<int64_t> file_bytes_{0};
  std::atomic<int64_t> mapped_bytes_{0};
  std::array<
      std::atomic<int64_t>,
      static_cast<std::size_t>(PackedCacheHeapReason::Count)>
      heap_bytes_by_reason_{};

  static constexpr uint32_t kCacheMagic = 0x58505743; // "XPWC"
  // Bump when the on-disk layout (footer or per-entry record) changes.
  // v2: per-entry seed added — old v1 files don't carry seeds and would
  // load with seed=0, mismatching every fresh look_up with a non-zero
  // seed, causing a stampede of re-packs. Reject v1 outright.
  // v3: entry names of quantized kernels carry the kernel's datatype, shape
  // and quantization and its consumer's activation quantization
  // (quantizedKernelQualifier in XNNCompiler.cpp). A v2 file names them
  // without, so every quantized kernel would miss and, the file having
  // loaded, be re-packed to heap as RepackAfterLoad on each launch without
  // ever reaching the file. Reject v2 outright.
  static constexpr uint32_t kCacheVersion = 3;
  bool load_packed_cache();
  void reset_for_fresh_write();
  void release_entry(void* packed_data_ptr);
  void full_unload();
  size_t insert_unnamed(size_t offset, size_t size, uint32_t seed);
  // Name the packing of this kernel and bias is cached under; nullopt when
  // the kernel, or a non-null bias, has no name.
  std::optional<std::string> packed_name(
      const xnn_weights_cache_look_up_key* cache_key) const;
  // Runtime Allocator used to reserve memory for packed weights
  MemoryAllocator* runtime_allocator_{nullptr};

  // Named Data Map used to load named data
  const NamedDataMap* named_data_map_{nullptr};

  // Map of unpacked pointers to the data name
  std::unordered_map<const void*, std::string> unpacked_data_to_name_;
  // Map of unpacked pointers to the suffix qualify_unpacked_name applied in
  // the current compile; a second node reporting a different suffix for a
  // pointer is a conflict
  std::unordered_map<const void*, std::string> unpacked_data_to_qualifier_;
  // Map of data names to offset into the packed data
  std::unordered_map<std::string, PackedDataMeta> name_to_packed_data_metadata_;
  // Vector holding list of pointers to the packed data
  std::vector<void*> packed_data_ptrs_;
  // Size of the packing in each slot of packed_data_ptrs_, so a hit can
  // reject a packing of another length without reading past the buffer
  std::vector<size_t> packed_data_sizes_;
  // Owns heap allocations backing packed_data_ptrs_. XNNPACK initializes the
  // allocation before packing, so these buffers do not need value
  // initialization.
  std::unordered_map<void*, std::unique_ptr<char[]>>
      packed_pointer_to_container_;
  // Vector hodling list of unpacked freeable buffers
  std::vector<FreeableBuffer> unpacked_data_;
  // xnnpack's weight cache provider. Value-initialized so that a callback
  // added to it in a newer XNNPACK stays null until this class sets it.
  xnn_weights_cache_provider weights_cache_{};
  // whether or not the weight cache is finalized
  bool is_finalized_{false};

  // File-backed mmap for packed weights. When packed_cache_path_ is set,
  // reserve_space() allocates from this mmap'd file instead of heap.
  // After msync, pages become clean file-backed → 0 phys_footprint.
  //
  std::string packed_cache_path_;
  int packed_file_fd_{-1};
  size_t packed_file_used_{0};
  // Tracks file offset of each file-backed allocation. Used by
  // save_packed_index() to serialize (name → offset, size) index.
  std::unordered_map<void*, size_t> ptr_to_file_offset_;
  struct MmapRegion {
    void* addr;
    size_t size;
  };
  std::vector<MmapRegion> mmap_regions_;
  size_t mmap_regions_synced_{0};
  // Number of regions present at the time of the most recent successful
  // save_packed_index. Used to skip no-op saves: identical bytes would
  // still bump mtime via pwrite/fsync, making the cache file appear
  // modified on every load when nothing has actually changed. A successful
  // save closes packed_file_fd_ before returning, so the no-op check is
  // unreachable except after a load_packed_cache (or fresh-write path)
  // re-opens the fd — both paths populate at least one mmap region, so
  // the "zero regions saved" edge case never lives long enough to matter.
  size_t mmap_regions_at_last_save_{0};
  // For file-backed packed allocations, maps the returned ptr to its index
  // in mmap_regions_, so delete_packed_data() can munmap when ref_count==0.
  std::unordered_map<void*, size_t> file_ptr_to_region_index_;

  // Set by look_up when the kernel pointer, or a non-null bias pointer, is
  // not in unpacked_data_to_name_ (i.e., the constant is unnamed / embedded
  // in the delegate blob, or lost its name to a qualifier conflict). Checked
  // by reserve_space to route unnamed constants to heap instead of the
  // file-backed mmap — unnamed entries can never be found by name on reload,
  // so persisting them to disk wastes space and triggers spurious saves.
  bool last_lookup_unnamed_{false};
  // True when the last look_up missed on a conflicted name, so that the
  // re-pack is booked as ConflictedName rather than UnnamedConstant.
  bool last_lookup_conflicted_{false};

  // True after load_packed_cache succeeds. When set, reserve_space routes
  // to heap — all named entries are already in the file, so any new
  // reserve_space is a re-pack (e.g., XNNPACK internal re-pack for a
  // different runtime context) that doesn't need to persist.
  bool loaded_from_disk_{false};

  // Set by look_up when a named entry is present but its cached seed does not
  // match the current ukernel's seed (i.e. an XNNPACK upgrade invalidated the
  // loaded packing). Unlike an incidental re-pack of an already-valid loaded
  // cache, this stale entry MUST be re-packed to the file and persisted;
  // otherwise every launch re-packs it into heap (anonymous dirty memory that
  // can OOM/jetsam the app in the background) and the cache never converges.
  // Consumed (and cleared) by reserve_space so the file-backed path is taken
  // only by the re-pack that directly follows the seed-mismatch look_up.
  bool last_lookup_seed_mismatch_{false};

  // See mutex() for the locking contract — caller-owned, no internal
  // use within this class.
  std::mutex instance_mutex_;

  // Function pointers to override XNNPACK's default xnn_weights_cache_provider
  // functions.
  static size_t look_up(
      XNNWeightsCache* context,
      const xnn_weights_cache_look_up_key* cache_key);

  static void* reserve_space(XNNWeightsCache* context, size_t n);

  // Heap-backed allocation path. Used when the mmap path is not configured
  // or has failed for this allocation.
  void* reserve_space_heap(size_t n);

  static size_t look_up_or_insert(
      XNNWeightsCache* context,
      const xnn_weights_cache_look_up_key* cache_key,
      void* ptr,
      size_t size);

  static bool is_finalized(XNNWeightsCache* context);

  static void* offset_to_addr(XNNWeightsCache* context, size_t offset);

  static enum xnn_status delete_cache(XNNWeightsCache* context);

  static enum xnn_status
  alias_data(XNNWeightsCache* context, void* alias, void* original);
};

} // namespace delegate
} // namespace xnnpack
} // namespace backends
} // namespace executorch
