/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <executorch/backends/aoti/slim/c10/core/ScalarType.h>
#include <executorch/backends/aoti/slim/core/slim_tensor.h>
#include <executorch/backends/cuda/runtime/cuda_delegate_handle.h>
#include <executorch/backends/cuda/runtime/cuda_virtual_buffer.h>
#include <executorch/extension/cuda/runtime_api.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/result.h>

namespace executorch::backends::cuda {

// The bytes behind an off-graph KV cache on one CUDA device: per-layer K/V row
// storage, plus fixed-size side buffers a layout may declare alongside it, and
// the AOTI bindings that point every compiled program at them. Which rows mean
// what is the owning cache's business, never this class's.
//
// Growable layers share one row count that grows (geometrically when it
// copies, by an eighth when it maps), each layer holding that many rows up to
// its declared rows. Where the device supports
// virtual memory management and the pool has a single column, each growable
// layer reserves address space for its declared rows and maps more of it as it
// grows, so its storage never moves and neither bindings nor captured CUDA
// graphs are touched; otherwise growth reallocates the layers and copies
// their live rows. A growable layer that fits in one mapping granule gains
// nothing from mapping: a pool that grows in place allocates it whole, and a
// pool made only of such layers grows by copying. Multi-column pools, whose
// column resizes reallocate anyway, keep the copying growth, and so does a
// pool whose first allocation hits a virtual-memory failure other than
// running out of memory (no address space, mapping not supported): it logs
// the failure and allocates as if the device had no VMM.
//
// Fixed layers and side buffers are allocated once and never move, so a
// program may capture their addresses. The side buffers share one device
// block, in declaration order, so a layout can refresh all of them with one
// host-to-device copy.
//
// Not thread-safe: the owning cache serializes every call.
class CudaKVPool final {
 public:
  struct Layer {
    int64_t n_kv_heads{0};
    int64_t head_dim{0};
    // Rows the compiled program declares for this layer's storage.
    int64_t declared_rows{0};
    bool growable{false};
    // The model layer whose storage FQNs this is; -1 = its index here.
    int64_t fqn_id{-1};
  };

  // A constant the program declares by FQN with a fixed, contiguous shape.
  struct SideBuffer {
    std::string fqn;
    ::executorch::backends::aoti::slim::c10::ScalarType dtype{
        ::executorch::backends::aoti::slim::c10::ScalarType::Byte};
    std::vector<int64_t> sizes;
  };

  CudaKVPool(
      std::vector<Layer> layers,
      std::vector<SideBuffer> side_buffers,
      ::executorch::backends::aoti::slim::c10::ScalarType storage_dtype,
      int64_t initial_rows,
      int declared_columns = 1,
      int initial_columns = 1);

  CudaKVPool(const CudaKVPool&) = delete;
  CudaKVPool& operator=(const CudaKVPool&) = delete;
  CudaKVPool(CudaKVPool&&) = delete;
  CudaKVPool& operator=(CudaKVPool&&) = delete;

  ~CudaKVPool();

  // Load time. Discovers this program's storage constants; false = it carries
  // none. A program carrying some layers but not all, or layers without every
  // side buffer, is rejected as disagreeing with the pool's geometry.
  runtime::Result<bool> note_handle(CudaDelegateHandle* handle);
  void forget_handle(CudaDelegateHandle* handle);
  bool serves(CudaDelegateHandle* handle) const;

  // Whole-model check: every layer and side buffer was found in some program.
  runtime::Error validate() const;

  // Orders `stream` after the previous step, then makes the growable layers
  // hold at least `required_rows`, carrying their first `live_rows` rows
  // across a growth. The first call also allocates the fixed storage. If
  // 0 < min_columns < columns() and that allocation runs out of memory, it
  // uses the widest physical width down to min_columns that fits; row counts
  // are flattened at the width before the call.
  runtime::Error prepare(
      int64_t required_rows,
      int64_t live_rows,
      cudaStream_t stream,
      int min_columns = 0);

  // For a layout whose live rows can lie anywhere in what the pool holds (a
  // page pool): makes the growable layers hold at least `needed` rows, aiming
  // for `wanted`. Growth to `wanted` that runs out of memory retries at
  // `needed`. When `needed` is already held, a pool that grows in place still
  // maps ahead toward `wanted`, ignoring a failure, so mapping overlaps the
  // device instead of stalling a later step; a copying pool does not, since
  // its growth moves the storage. A copying growth carries every held row.
  //
  // Mapping ahead is quiet: it neither reclaims other allocators' memory nor
  // logs, and after it fails it is not tried again until the device's free
  // memory grows or the pool trims (so a pool near the device's limit does
  // not pay for a failing attempt every step).
  runtime::Error
  ensure_rows(int64_t needed, int64_t wanted, cudaStream_t stream);

  // Flattened row counts remain multiples of the current physical width.
  // Each pair is a retained old column and its new column. Dummy data is not
  // retained. live_rows is the retained logical prefix, capped by each ring.
  // Growth or contraction commits only after all retained copies pass.
  // Equal widths are a no-op; relocation is only needed during contraction.
  // If growth to `columns` runs out of memory, it uses the widest width down
  // to min_columns (0 = columns) that fits; columns() reports the result, and
  // retained columns must fit min_columns. Before allocation only the width
  // is recorded, at `columns`.
  runtime::Error resize_columns(
      int columns,
      const std::vector<std::pair<int, int>>& retained_columns,
      int64_t live_rows,
      cudaStream_t stream,
      int min_columns = 0);

  // Growth in place (VMM) when the device supports it; false keeps the
  // copying growth. Decided at the first prepare(), so set it before.
  void set_in_place_growth(bool allow) {
    allow_in_place_growth_ = allow;
  }
  // Whether growth maps more of a reservation instead of moving the storage.
  // Decided by the first prepare().
  bool grows_in_place() const {
    return in_place_;
  }
  // Gives back the mapped tail of every growable layer past `rows`, in whole
  // chunks, without moving anything. The caller must have fenced every use of
  // those rows: unmapping is not stream-ordered. NotSupported unless
  // grows_in_place().
  runtime::Error trim_in_place(int64_t rows);

  // Records where the step's work ends on its stream, for the next step to
  // follow if it runs on another.
  runtime::Error mark_step_done(cudaStream_t stream);

  // Orders `stream` behind the previous step's stream, so work issued on
  // another host thread (where cudaStreamPerThread names another stream) still
  // sees that step's writes. A step on the same stream is already ordered.
  runtime::Error follow_previous_step(cudaStream_t stream);

  // Host fence on the pool's device before cells can be reclaimed or reset.
  runtime::Error synchronize(bool all_streams = false);

  CudaGraphMetrics graph_metrics(std::string_view method) const;

  // Points `handle`'s constants at the current storage. Cached until storage
  // moves. Precondition: allocated().
  runtime::Error bind(CudaDelegateHandle* handle);

  bool allocated() const {
    return allocated_;
  }
  // Device pointer of side buffer `index`, fixed for the pool's life once
  // allocated().
  void* side_buffer(size_t index) const;
  size_t side_buffer_bytes(size_t index) const;
  // The block holding every side buffer, and where each starts in it.
  void* side_block() const {
    return side_block_;
  }
  size_t side_block_bytes() const;
  size_t side_offset(size_t index) const {
    return side_offsets_.at(index);
  }
  // Device pointer of layer `index`'s K or V storage, which moves when a
  // growable layer grows unless grows_in_place(). Precondition: allocated().
  void* layer_data(size_t index, bool value) const;
  // The stream of the latest step, on which side-buffer writes must be issued.
  cudaStream_t stream() const {
    return stream_;
  }

  // The device owning the storage. Precondition: allocated().
  int device() const {
    return device_;
  }

  int64_t rows() const {
    return rows_;
  }
  int64_t allocated_bytes() const {
    return allocated_bytes_;
  }
  int64_t growth_count() const {
    return growth_count_;
  }
  int columns() const {
    return columns_;
  }
  int64_t column_resize_count() const {
    return column_resize_count_;
  }

  // K/V storage comes from a memory pool this object owns, so trimming it
  // returns only this cache's memory. Storage that growth, failed attempts and
  // contraction free goes back to the driver at the next synchronization, or
  // at trim_storage(), whichever is first. Some drivers hand another pool's
  // idle memory to an allocation that runs out; regardless, a K/V allocation
  // that runs out of memory trims the shared allocator pool to zero, dropping
  // every user's unused cached memory there but nothing in use, and retries
  // once. Without its own memory pool (ROCm, a device lacking memory pools, or
  // when creating the pool fails) storage comes from the shared allocator,
  // these report 0 and trim_storage() does nothing.
  //
  // Device memory the pool holds for its layers, live storage included: what
  // the storage memory pool reserves plus what is mapped for layers that grow
  // in place. And the most it has held since the latest column resize began.
  int64_t reserved_bytes() const;
  int64_t peak_reserved_bytes() const;
  // Spare physical memory the device's VMM arena keeps for reuse (shared by
  // every pool on the device; not part of reserved_bytes()).
  int64_t arena_bytes() const;
  // Returns the storage pool's unused memory to the driver. Only frees a
  // fence has observed can be returned, so call after one.
  void trim_storage();

 private:
  struct Allocation {
    void* k{nullptr};
    void* v{nullptr};
    int64_t rows{0};
    // Set for a growable layer of a pool that grows in place.
    std::unique_ptr<CudaVirtualBuffer> mapped_k;
    std::unique_ptr<CudaVirtualBuffer> mapped_v;
  };

  enum class Slot { Key, Value, Side };

  struct Descriptor {
    std::string internal_name;
    Slot slot{Slot::Key};
    size_t index{0};
    // The shape the program compiled the constant with.
    std::vector<int64_t> sizes;
  };

  // The tensors a handle's AOTI constants currently point at.
  struct Bound {
    std::vector<std::unique_ptr<::executorch::backends::aoti::slim::SlimTensor>>
        tensors;
  };

  size_t row_bytes(const Layer& layer) const;
  int64_t physical_limit(const Layer& layer) const;
  void invalidate_bindings();
  static std::vector<int64_t> layer_sizes(const Layer& layer);
  runtime::Error allocate_layer(
      const Layer& layer,
      int64_t rows,
      cudaStream_t stream,
      Allocation& out);
  bool mappable(const Layer& layer) const;
  runtime::Error reserve_layer(const Layer& layer, Allocation& out);
  runtime::Error map_layer(
      const Layer& layer,
      int64_t rows,
      Allocation& out,
      bool quiet = false);
  runtime::Error grow_in_place(int64_t new_rows, bool quiet = false);
  // Bytes mapped for layers that grow in place.
  int64_t mapped_bytes() const;
  // Whether mapping ahead may be tried, and recording how a try went.
  bool ahead_allowed();
  void note_ahead_result(runtime::Error result);
  bool quiet_fits(size_t bytes) const;
  size_t map_extension(
      const Layer& layer,
      int64_t rows,
      const CudaVirtualBuffer* buffer) const;
  int64_t held_rows() const;
  int64_t layer_fqn_id(size_t index) const;
  void release(void* ptr, cudaStream_t stream);
  runtime::Result<void*> allocate_storage(size_t bytes, cudaStream_t stream);
  void release_storage(void* ptr, cudaStream_t stream);
#if !defined(EXECUTORCH_USE_HIP)
  cudaMemPool_t storage_pool();
  bool release_shared_cache(cudaStream_t stream);
#endif
  void discard(const Layer& layer, Allocation& allocation, cudaStream_t stream);
  runtime::Error allocate_initial(
      int64_t required_rows,
      int min_columns,
      cudaStream_t stream,
      bool quiet = false);
  runtime::Error allocate_side_buffers(cudaStream_t stream);
  runtime::Error grow(
      int64_t new_rows,
      int64_t live_rows,
      cudaStream_t stream,
      bool quiet = false);
  runtime::Error build_descriptors(CudaDelegateHandle* handle);
  runtime::Error check_compiled(
      CudaDelegateHandle* handle,
      size_t constant_index,
      const std::string& name,
      ::executorch::backends::aoti::slim::c10::ScalarType dtype,
      const std::vector<int64_t>& sizes) const;

  std::vector<Layer> layers_;
  std::vector<SideBuffer> side_specs_;
  ::executorch::backends::aoti::slim::c10::ScalarType storage_dtype_;
  int64_t initial_rows_;
  int64_t max_rows_{0};
  bool allow_in_place_growth_{true};
  bool in_place_{false};
  size_t granule_{0};
  const int declared_columns_;
  int columns_;
  int64_t column_resize_count_{0};

  int device_{0};
  bool device_known_{false};
  bool allocated_{false};
  // The stream of the latest step, and so of the latest use of the storage.
  cudaStream_t stream_{cudaStreamPerThread};
  // Recorded on stream_ when a step commits; a later step on another stream
  // waits on it before touching the storage.
  cudaEvent_t last_step_done_{nullptr};

  int64_t rows_{0};
  int64_t allocated_bytes_{0};
  int64_t peak_mapped_bytes_{0};
  int64_t growth_count_{0};
  // Set when mapping ahead failed, with the device's free memory and this
  // pool's bytes then, the chances to map ahead left to pass up, and the
  // failures in a row.
  static constexpr int kAheadBackoff = 8;
  bool ahead_blocked_{false};
  size_t ahead_blocked_free_{0};
  int64_t ahead_blocked_allocated_{0};
  int ahead_skips_left_{0};
  int ahead_failures_{0};
  std::vector<Allocation> allocations_;
  std::vector<void*> side_buffers_;
  std::vector<size_t> side_offsets_;
  void* side_block_{nullptr};

  std::unordered_map<CudaDelegateHandle*, std::vector<Descriptor>> descriptors_;
  std::unordered_map<CudaDelegateHandle*, Bound> bound_;
  std::unordered_set<std::string> discovered_fqns_;

#if !defined(EXECUTORCH_USE_HIP)
  cudaMemPool_t storage_pool_{nullptr};
  bool storage_pool_checked_{false};
#endif
};

// The FQN the lowering pass gives a layer's K or V storage constant.
std::string offgraph_kv_layer_fqn(int64_t layer_id, const char* suffix);

namespace detail {
// Calls allocate(widest) and, while that runs out of memory, finds the widest
// width in [narrowest, widest) whose allocation fits. After the widest width
// fails, the narrowest is tried, so an allocation that cannot fit at all costs
// two attempts; otherwise a binary search narrows the rest. allocate(width)
// is all or nothing, and release() frees what a successful allocate() holds;
// both must have the memory they freed back before returning, so the next
// probe can use it. A fit found below a failed width is released before a
// wider probe, so the two never compete, and allocated again when nothing
// wider fits.
template <typename Allocate, typename Release>
::executorch::runtime::Result<int>
allocate_widest(int widest, int narrowest, Allocate allocate, Release release) {
  using ::executorch::runtime::Error;
  // The widest width known to fit, and the narrowest known not to.
  int fits = narrowest - 1;
  int fails = widest + 1;
  int probe = widest;
  while (true) {
    const Error error = allocate(probe);
    if (error == Error::Ok) {
      if (probe + 1 == fails) {
        return probe;
      }
      release();
      fits = probe;
    } else if (error != Error::MemoryAllocationFailed) {
      return error;
    } else {
      fails = probe;
      if (fits >= fails) {
        // A width that fitted a moment ago no longer does.
        fits = narrowest - 1;
      }
    }
    if (fits + 1 < fails) {
      // With nothing known to fit, the narrowest width decides whether
      // anything does.
      probe = fits < narrowest ? narrowest : fits + 1 + (fails - fits - 1) / 2;
    } else if (fits >= narrowest) {
      probe = fits;
    } else {
      return Error::MemoryAllocationFailed;
    }
  }
}
} // namespace detail

} // namespace executorch::backends::cuda
