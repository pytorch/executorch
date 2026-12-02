/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cuda/runtime/cuda_kv_pool.h>

#include <algorithm>
#include <limits>
#include <utility>

#include <executorch/backends/aoti/slim/c10/core/Device.h>
#include <executorch/backends/aoti/slim/factory/from_blob.h>
#include <executorch/backends/aoti/slim/util/array_ref_util.h>
#include <executorch/backends/aoti/slim/util/size_util.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/runtime/core/exec_aten/util/tensor_shape_to_c_string.h>
#include <executorch/runtime/platform/log.h>

namespace executorch::backends::cuda {

namespace aoti = ::executorch::backends::aoti;
namespace slim = ::executorch::backends::aoti::slim;
namespace slimc10 = ::executorch::backends::aoti::slim::c10;
using ::executorch::backends::aoti::slim::from_blob;
using ::executorch::backends::aoti::slim::SlimTensor;
using ::executorch::extension::cuda::CUDAGuard;
using ::executorch::runtime::Error;

std::string offgraph_kv_layer_fqn(int64_t layer_id, const char* suffix) {
  return std::string(kOffGraphKVFqnPrefix) + "layer_" +
      std::to_string(layer_id) + "_" + suffix;
}

namespace {

constexpr size_t kSideAlignment = 256;

size_t contiguous_nbytes(
    const std::vector<int64_t>& sizes,
    slimc10::ScalarType dtype) {
  return slim::compute_storage_nbytes_contiguous(
      slim::makeArrayRef(sizes), slimc10::elementSize(dtype), 0);
}

auto shape_string(const std::vector<int64_t>& sizes) {
  return ::executorch::runtime::tensor_shape_to_c_string(
      ::executorch::runtime::Span<const int64_t>(sizes.data(), sizes.size()));
}

} // namespace

CudaKVPool::CudaKVPool(
    std::vector<Layer> layers,
    std::vector<SideBuffer> side_buffers,
    slimc10::ScalarType storage_dtype,
    int64_t initial_rows,
    int declared_columns,
    int initial_columns)
    : layers_(std::move(layers)),
      side_specs_(std::move(side_buffers)),
      storage_dtype_(storage_dtype),
      initial_rows_(initial_rows / declared_columns * initial_columns),
      declared_columns_(declared_columns),
      columns_(initial_columns) {
  for (const Layer& layer : layers_) {
    if (layer.growable) {
      max_rows_ = std::max(max_rows_, physical_limit(layer));
    }
  }
  // One block for every side buffer, each aligned for any element type.
  size_t offset = 0;
  for (size_t index = 0; index < side_specs_.size(); ++index) {
    side_offsets_.push_back(offset);
    offset += (side_buffer_bytes(index) + kSideAlignment - 1) / kSideAlignment *
        kSideAlignment;
  }
}

size_t CudaKVPool::side_block_bytes() const {
  return side_specs_.empty()
      ? 0
      : side_offsets_.back() + side_buffer_bytes(side_specs_.size() - 1);
}

// Nothing else can reach the pool once it is being destroyed. It never
// touches stream_: that is the caller's stream, which may already be gone.
// The device is drained instead, which covers any step still in flight on
// whatever stream ran it.
CudaKVPool::~CudaKVPool() {
  if (!device_known_) {
    return;
  }
  // A destructor cannot report, and the guard logs a failed restore itself.
  const auto device = CUDAGuard::create(device_);
  (void)device;
  (void)cudaDeviceSynchronize();
  for (size_t index = 0; index < allocations_.size(); ++index) {
    discard(layers_[index], allocations_[index], cudaStreamPerThread);
  }
  release(side_block_, cudaStreamPerThread);
  (void)cudaStreamSynchronize(cudaStreamPerThread);
  if (last_step_done_ != nullptr) {
    (void)cudaEventDestroy(last_step_done_);
  }
#if !defined(EXECUTORCH_USE_HIP)
  // Every K/V buffer has been freed, and the frees observed, above.
  if (storage_pool_ != nullptr) {
    (void)cudaMemPoolDestroy(storage_pool_);
  }
#endif
}

runtime::Result<bool> CudaKVPool::note_handle(CudaDelegateHandle* handle) {
  if (!device_known_) {
    ET_CHECK_OR_RETURN_ERROR(
        cudaGetDevice(&device_) == cudaSuccess,
        Internal,
        "offgraph_kv: cannot query the current CUDA device");
    device_known_ = true;
  }
  ET_CHECK_OK_OR_RETURN_ERROR(build_descriptors(handle));
  if (descriptors_[handle].empty()) {
    descriptors_.erase(handle);
    return false;
  }
  return true;
}

void CudaKVPool::forget_handle(CudaDelegateHandle* handle) {
  descriptors_.erase(handle);
  bound_.erase(handle);
}

bool CudaKVPool::serves(CudaDelegateHandle* handle) const {
  return descriptors_.find(handle) != descriptors_.end();
}

Error CudaKVPool::validate() const {
  for (size_t index = 0; index < layers_.size(); ++index) {
    for (const char* suffix : {"k", "v"}) {
      if (discovered_fqns_.count(
              offgraph_kv_layer_fqn(layer_fqn_id(index), suffix)) == 0) {
        ET_LOG(
            Error,
            "offgraph_kv: missing AOTI storage for layer %zu (%s)",
            index,
            suffix);
        return Error::InvalidProgram;
      }
    }
  }
  for (const SideBuffer& spec : side_specs_) {
    if (discovered_fqns_.count(spec.fqn) == 0) {
      ET_LOG(
          Error, "offgraph_kv: missing AOTI side buffer %s", spec.fqn.c_str());
      return Error::InvalidProgram;
    }
  }
  return Error::Ok;
}

Error CudaKVPool::prepare(
    int64_t required_rows,
    int64_t live_rows,
    cudaStream_t stream,
    int min_columns) {
  const auto device = CUDAGuard::create(device_);
  ET_CHECK_OK_OR_RETURN_ERROR(device.error());
  ET_CHECK_OK_OR_RETURN_ERROR(follow_previous_step(stream));
  stream_ = stream;
  if (!allocated_) {
    const int committed = columns_;
    ET_CHECK_OK_OR_RETURN_ERROR(
        allocate_initial(required_rows, min_columns, stream));
    if (columns_ != committed) {
      // Row counts are flattened over the physical columns.
      required_rows = required_rows / committed * columns_;
      live_rows = live_rows / committed * columns_;
    }
  }
  if (required_rows > rows_ && rows_ < max_rows_) {
    // A copying growth doubles, since each one moves the storage; a mapping
    // one adds an eighth, rounded up to whole granules by the mapping, since
    // it moves nothing and memory held ahead is memory others cannot use.
    const int64_t next = std::min<int64_t>(
        max_rows_,
        in_place_ ? required_rows + rows_ / 8
                  : std::max<int64_t>(required_rows, rows_ * 2));
    const bool ahead = in_place_ && next > required_rows;
    const bool try_ahead = ahead && ahead_allowed();
    const Error grown = !ahead || try_ahead
        ? grow(next, live_rows, stream, /*quiet=*/ahead)
        : Error::MemoryAllocationFailed;
    if (try_ahead) {
      note_ahead_result(grown);
    }
    if (grown == Error::MemoryAllocationFailed && ahead) {
      // Mapping costs nothing to retry: take only what the step needs.
      ET_CHECK_OK_OR_RETURN_ERROR(
          grow(std::min(required_rows, max_rows_), live_rows, stream));
    } else {
      ET_CHECK_OK_OR_RETURN_ERROR(grown);
    }
  }
  return Error::Ok;
}

Error CudaKVPool::ensure_rows(
    int64_t needed,
    int64_t wanted,
    cudaStream_t stream) {
  const auto device = CUDAGuard::create(device_);
  ET_CHECK_OK_OR_RETURN_ERROR(device.error());
  ET_CHECK_OK_OR_RETURN_ERROR(follow_previous_step(stream));
  stream_ = stream;
  // Clamped before the first allocation too, so a pool allocated whole (or
  // capped by its declared rows) never counts rows it does not hold.
  wanted = std::min(std::max(wanted, needed), max_rows_);
  needed = std::min(needed, max_rows_);
  if (!allocated_) {
    const Error first =
        allocate_initial(wanted, 0, stream, /*quiet=*/wanted > needed);
    if (first == Error::MemoryAllocationFailed && wanted > needed) {
      ET_CHECK_OK_OR_RETURN_ERROR(allocate_initial(needed, 0, stream));
    } else {
      ET_CHECK_OK_OR_RETURN_ERROR(first);
    }
  }
  if (needed > rows_) {
    // Only a pool that maps reaches past `needed` quietly; a copying pool
    // keeps asking for `wanted` first, since each of its growths rebinds.
    const bool ahead = in_place_ && wanted > needed;
    const bool try_ahead = ahead && ahead_allowed();
    const Error grown = !ahead || try_ahead
        ? grow(wanted, rows_, stream, /*quiet=*/ahead)
        : Error::MemoryAllocationFailed;
    if (try_ahead) {
      note_ahead_result(grown);
    }
    if (grown == Error::MemoryAllocationFailed && wanted > needed) {
      ET_CHECK_OK_OR_RETURN_ERROR(grow(needed, rows_, stream));
    } else {
      ET_CHECK_OK_OR_RETURN_ERROR(grown);
    }
  } else if (wanted > rows_ && in_place_ && ahead_allowed()) {
    note_ahead_result(grow_in_place(wanted, /*quiet=*/true));
  }
  return Error::Ok;
}

// After mapping ahead failed, a step maps only what it needs until one of:
// the device has more free memory than then, beyond what this pool mapped
// since (another allocator gave some back); a trim filled the arena; or the
// pool has passed up mapping ahead kAheadBackoff times, doubling with each
// failure in a row, so a pool whose own growth keeps free memory down still
// tries again now and then rather than growing by what each step needs
// forever.
bool CudaKVPool::ahead_allowed() {
  if (!ahead_blocked_) {
    return true;
  }
  if (--ahead_skips_left_ <= 0) {
    ahead_blocked_ = false;
    return true;
  }
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int64_t mapped_since =
      std::max<int64_t>(0, allocated_bytes_ - ahead_blocked_allocated_);
  if (free_bytes + static_cast<size_t>(mapped_since) > ahead_blocked_free_) {
    ahead_blocked_ = false;
  }
  return !ahead_blocked_;
}

void CudaKVPool::note_ahead_result(Error result) {
  if (result != Error::MemoryAllocationFailed) {
    ahead_failures_ = 0;
    return;
  }
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    free_bytes = 0;
  }
  ahead_blocked_ = true;
  ahead_blocked_free_ = free_bytes;
  ahead_blocked_allocated_ = allocated_bytes_;
  ahead_skips_left_ = kAheadBackoff << std::min(ahead_failures_, 7);
  ++ahead_failures_;
}

// Whether `bytes` more look available to a quiet growth: the device's free
// memory plus the arena. A growth across several buffers checks its total
// here, so it does not map some buffers only to undo them when a later one is
// refused.
bool CudaKVPool::quiet_fits(size_t bytes) const {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return bytes <= free_bytes + CudaVirtualBuffer::arena_bytes(device_);
}

// What mapping `rows` rows of the layer adds to `buffer`.
size_t CudaKVPool::map_extension(
    const Layer& layer,
    int64_t rows,
    const CudaVirtualBuffer* buffer) const {
  const size_t target = std::min(
      buffer->reserved_bytes(),
      (row_bytes(layer) * static_cast<size_t>(rows) + granule_ - 1) / granule_ *
          granule_);
  return target > buffer->mapped_bytes() ? target - buffer->mapped_bytes() : 0;
}

int64_t CudaKVPool::layer_fqn_id(size_t index) const {
  const int64_t id = layers_[index].fqn_id;
  return id >= 0 ? id : static_cast<int64_t>(index);
}

Error CudaKVPool::mark_step_done(cudaStream_t stream) {
  const auto device = CUDAGuard::create(device_);
  ET_CHECK_OK_OR_RETURN_ERROR(device.error());
  if (last_step_done_ == nullptr) {
    const cudaError_t error =
        cudaEventCreateWithFlags(&last_step_done_, cudaEventDisableTiming);
    ET_CHECK_OR_RETURN_ERROR(
        error == cudaSuccess,
        Internal,
        "offgraph_kv: cannot create the step event: %s",
        cudaGetErrorString(error));
  }
  const cudaError_t error = cudaEventRecord(last_step_done_, stream);
  ET_CHECK_OR_RETURN_ERROR(
      error == cudaSuccess,
      Internal,
      "offgraph_kv: cannot record the step event: %s",
      cudaGetErrorString(error));
  stream_ = stream;
  return Error::Ok;
}

Error CudaKVPool::synchronize(bool all_streams) {
  if (!device_known_) {
    return Error::Ok;
  }
  const auto device = CUDAGuard::create(device_);
  ET_CHECK_OK_OR_RETURN_ERROR(device.error());
  const cudaError_t error =
      all_streams ? cudaDeviceSynchronize() : cudaStreamSynchronize(stream_);
  ET_CHECK_OR_RETURN_ERROR(
      error == cudaSuccess,
      Internal,
      "offgraph_kv: cannot synchronize the step: %s",
      cudaGetErrorString(error));
  return Error::Ok;
}

void* CudaKVPool::layer_data(size_t index, bool value) const {
  if (index >= allocations_.size()) {
    return nullptr;
  }
  return value ? allocations_[index].v : allocations_[index].k;
}

void* CudaKVPool::side_buffer(size_t index) const {
  return index < side_buffers_.size() ? side_buffers_[index] : nullptr;
}

bool CudaKVPool::mappable(const Layer& layer) const {
  return granule_ > 0 && layer.growable &&
      row_bytes(layer) * static_cast<size_t>(layer.declared_rows) > granule_;
}

Error CudaKVPool::reserve_layer(const Layer& layer, Allocation& out) {
  const size_t bytes =
      row_bytes(layer) * static_cast<size_t>(layer.declared_rows);
  for (auto* buffer : {&out.mapped_k, &out.mapped_v}) {
    auto reserved = CudaVirtualBuffer::reserve(device_, bytes);
    ET_CHECK_OK_OR_RETURN_ERROR(reserved.error());
    *buffer = std::move(reserved.get());
  }
  out.k = out.mapped_k->data();
  out.v = out.mapped_v->data();
  return Error::Ok;
}

// Maps at least `rows` rows of both reservations. The granule rounding may map
// more, and every whole row mapped counts as held. On failure the layer keeps
// what was mapped, and counted, before.
Error CudaKVPool::map_layer(
    const Layer& layer,
    int64_t rows,
    Allocation& out,
    bool quiet) {
  const size_t bytes = row_bytes(layer);
  CudaVirtualBuffer::MapOptions options;
  options.quiet = quiet;
#if !defined(EXECUTORCH_USE_HIP)
  // Out of memory, give back what the shared allocator caches, as a copying
  // growth would (release_shared_cache), and only that.
  options.reclaim = [this]() { (void)release_shared_cache(stream_); };
#endif
  for (CudaVirtualBuffer* buffer : {out.mapped_k.get(), out.mapped_v.get()}) {
    const size_t before = buffer->mapped_bytes();
    const Error error = buffer->map(bytes * static_cast<size_t>(rows), options);
    allocated_bytes_ += static_cast<int64_t>(buffer->mapped_bytes()) -
        static_cast<int64_t>(before);
    ET_CHECK_OK_OR_RETURN_ERROR(error);
  }
  out.rows = std::min<int64_t>(
      layer.declared_rows,
      static_cast<int64_t>(
          std::min(out.mapped_k->mapped_bytes(), out.mapped_v->mapped_bytes()) /
          bytes));
  peak_mapped_bytes_ = std::max(peak_mapped_bytes_, mapped_bytes());
  return Error::Ok;
}

int64_t CudaKVPool::mapped_bytes() const {
  int64_t bytes = 0;
  for (const Allocation& allocation : allocations_) {
    for (const auto* buffer :
         {allocation.mapped_k.get(), allocation.mapped_v.get()}) {
      bytes += buffer ? static_cast<int64_t>(buffer->mapped_bytes()) : 0;
    }
  }
  return bytes;
}

size_t CudaKVPool::side_buffer_bytes(size_t index) const {
  const SideBuffer& spec = side_specs_.at(index);
  return contiguous_nbytes(spec.sizes, spec.dtype);
}

size_t CudaKVPool::row_bytes(const Layer& layer) const {
  return static_cast<size_t>(layer.n_kv_heads) *
      static_cast<size_t>(layer.head_dim) *
      slimc10::elementSize(storage_dtype_);
}

int64_t CudaKVPool::physical_limit(const Layer& layer) const {
  return layer.declared_rows / declared_columns_ * columns_;
}

// BSHD at the declared rows: no stride depends on the rows, so the storage
// behind it may hold fewer.
std::vector<int64_t> CudaKVPool::layer_sizes(const Layer& layer) {
  return {1, layer.declared_rows, layer.n_kv_heads, layer.head_dim};
}

Error CudaKVPool::allocate_layer(
    const Layer& layer,
    int64_t rows,
    cudaStream_t stream,
    Allocation& out) {
  const size_t bytes = row_bytes(layer) * static_cast<size_t>(rows);
  auto k = allocate_storage(bytes, stream);
  ET_CHECK_OK_OR_RETURN_ERROR(k.error());
  auto v = allocate_storage(bytes, stream);
  if (!v.ok()) {
    release_storage(k.get(), stream);
    return v.error();
  }
  out = Allocation{k.get(), v.get(), rows};
  allocated_bytes_ += static_cast<int64_t>(2 * bytes);
  return Error::Ok;
}

void CudaKVPool::release(void* ptr, cudaStream_t stream) {
  if (device_known_ && ptr != nullptr) {
    CudaAllocator::deallocate_async(ptr, device_, stream);
  }
}

#if !defined(EXECUTORCH_USE_HIP)
// Created on the first K/V allocation and kept for the pool's life, so every
// K/V buffer comes from the same place and is freed the same way. nullptr =
// the device has no memory pools or the pool could not be created; storage
// then comes from the shared allocator as before.
cudaMemPool_t CudaKVPool::storage_pool() {
  if (storage_pool_checked_) {
    return storage_pool_;
  }
  storage_pool_checked_ = true;
  int supported = 0;
  if (cudaDeviceGetAttribute(
          &supported, cudaDevAttrMemoryPoolsSupported, device_) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    supported = 0;
  }
  if (!supported) {
    return nullptr;
  }
  cudaMemPoolProps props{};
  props.allocType = cudaMemAllocationTypePinned;
  props.handleTypes = cudaMemHandleTypeNone;
  props.location.type = cudaMemLocationTypeDevice;
  props.location.id = device_;
  if (cudaMemPoolCreate(&storage_pool_, &props) != cudaSuccess) {
    ET_LOG(
        Error,
        "offgraph_kv: cannot create the KV memory pool on device %d; using "
        "the shared allocator",
        device_);
    (void)cudaGetLastError();
    storage_pool_ = nullptr;
    return nullptr;
  }
  // The default release threshold of 0 hands freed storage back to the driver
  // at the next synchronization, so what growth retires is not kept away from
  // other allocations; trim_storage() returns it without waiting for one.
  return storage_pool_;
}
#endif

#if !defined(EXECUTORCH_USE_HIP)
// The shared allocator pool keeps what AOTI intermediates and other users
// free. The CUDA 13.2 driver hands another pool's unused memory to an
// allocation that runs out, but does not document that, so when a K/V
// allocation fails for lack of memory, give that cache back to the driver --
// never memory in use -- and retry once. Only that pool is trimmed, not CUDA
// graph memory. False = the shared pool held nothing unused.
bool CudaKVPool::release_shared_cache(cudaStream_t stream) {
  // Spare VMM chunks are cached memory too.
  const bool arena = CudaVirtualBuffer::arena_bytes(device_) > 0;
  CudaVirtualBuffer::release_arena(device_);
  cudaMemPool_t shared = CudaAllocator::pool_for_device(device_);
  if (shared == nullptr) {
    return arena;
  }
  // Every caller has ordered `stream` behind the previous step, so this
  // observes the frees its intermediates made; only observed frees go back.
  uint64_t reserved = 0;
  uint64_t used = 0;
  if (cudaStreamSynchronize(stream) != cudaSuccess ||
      cudaMemPoolGetAttribute(
          shared, cudaMemPoolAttrReservedMemCurrent, &reserved) !=
          cudaSuccess ||
      cudaMemPoolGetAttribute(shared, cudaMemPoolAttrUsedMemCurrent, &used) !=
          cudaSuccess) {
    (void)cudaGetLastError();
    return arena;
  }
  if (reserved <= used) {
    return arena;
  }
  if (cudaMemPoolTrimTo(shared, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    return arena;
  }
  return true;
}
#endif

runtime::Result<void*> CudaKVPool::allocate_storage(
    size_t bytes,
    cudaStream_t stream) {
#if !defined(EXECUTORCH_USE_HIP)
  if (cudaMemPool_t pool = storage_pool()) {
    void* ptr = nullptr;
    cudaError_t error = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
    if (error == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      if (release_shared_cache(stream)) {
        error = cudaMallocFromPoolAsync(&ptr, bytes, pool, stream);
      }
    }
    if (error != cudaSuccess) {
      ET_LOG(
          Error,
          "offgraph_kv: cannot allocate %zu bytes of KV storage: %s",
          bytes,
          cudaGetErrorString(error));
      (void)cudaGetLastError();
      return Error::MemoryAllocationFailed;
    }
    return ptr;
  }
#endif
  return CudaAllocator::allocate_async(bytes, device_, stream);
}

void CudaKVPool::release_storage(void* ptr, cudaStream_t stream) {
#if !defined(EXECUTORCH_USE_HIP)
  if (storage_pool_ != nullptr && ptr != nullptr) {
    const cudaError_t error = cudaFreeAsync(ptr, stream);
    if (error != cudaSuccess) {
      ET_LOG(
          Error,
          "offgraph_kv: cannot free KV storage: %s",
          cudaGetErrorString(error));
      (void)cudaGetLastError();
    }
    return;
  }
#endif
  release(ptr, stream);
}

void CudaKVPool::trim_storage() {
#if !defined(EXECUTORCH_USE_HIP)
  if (storage_pool_ != nullptr &&
      cudaMemPoolTrimTo(storage_pool_, 0) != cudaSuccess) {
    (void)cudaGetLastError();
  }
#endif
}

int64_t CudaKVPool::arena_bytes() const {
  return static_cast<int64_t>(CudaVirtualBuffer::arena_bytes(device_));
}

int64_t CudaKVPool::reserved_bytes() const {
  const int64_t mapped = mapped_bytes();
  uint64_t bytes = 0;
#if !defined(EXECUTORCH_USE_HIP)
  if (storage_pool_ != nullptr &&
      cudaMemPoolGetAttribute(
          storage_pool_, cudaMemPoolAttrReservedMemCurrent, &bytes) !=
          cudaSuccess) {
    (void)cudaGetLastError();
    bytes = 0;
  }
#endif
  return static_cast<int64_t>(bytes) + mapped;
}

// The storage pool's high-water mark plus the most ever mapped: an upper
// bound when both peaked at different times. Mapping pools have one column,
// so no column resize restarts it.
int64_t CudaKVPool::peak_reserved_bytes() const {
  uint64_t bytes = 0;
#if !defined(EXECUTORCH_USE_HIP)
  if (storage_pool_ != nullptr &&
      cudaMemPoolGetAttribute(
          storage_pool_, cudaMemPoolAttrReservedMemHigh, &bytes) !=
          cudaSuccess) {
    (void)cudaGetLastError();
    bytes = 0;
  }
#endif
  return static_cast<int64_t>(bytes) + peak_mapped_bytes_;
}

// A mapped layer is unmapped at once, not in stream order: callers discard
// one only after fencing its last use, or before anything used it.
void CudaKVPool::discard(
    const Layer& layer,
    Allocation& allocation,
    cudaStream_t stream) {
  if (allocation.mapped_k || allocation.mapped_v) {
    for (const auto* buffer :
         {allocation.mapped_k.get(), allocation.mapped_v.get()}) {
      allocated_bytes_ -=
          buffer ? static_cast<int64_t>(buffer->mapped_bytes()) : int64_t{0};
    }
  } else {
    allocated_bytes_ -=
        static_cast<int64_t>(2 * row_bytes(layer) * allocation.rows);
    release_storage(allocation.k, stream);
    release_storage(allocation.v, stream);
  }
  allocation = Allocation{};
}

// The previous step may have run on another stream (a caller-selected one),
// and its kernels may still be writing the storage this step reads, or that a
// growth below copies and frees. Order this stream behind it.
Error CudaKVPool::follow_previous_step(cudaStream_t stream) {
  // cudaStreamPerThread names a different stream on each host thread. Its
  // handle equality therefore cannot establish that the previous work is
  // ordered on this caller's stream.
  if (last_step_done_ == nullptr ||
      (stream == stream_ && stream != cudaStreamPerThread)) {
    return Error::Ok;
  }
  const cudaError_t error = cudaStreamWaitEvent(stream, last_step_done_, 0);
  ET_CHECK_OR_RETURN_ERROR(
      error == cudaSuccess,
      Internal,
      "offgraph_kv: cannot order the step stream behind the previous one: %s",
      cudaGetErrorString(error));
  return Error::Ok;
}

// A first step wider than the initial rows is allocated at its own width
// rather than allocated and immediately grown. All or nothing: a failure frees
// what was allocated so far, and the next step may try again. When the
// recorded physical width does not fit, the widest width down to min_columns
// that does is allocated instead.
Error CudaKVPool::allocate_initial(
    int64_t required_rows,
    int min_columns,
    cudaStream_t stream,
    bool quiet) {
  // Clamped to the declared rows: rows_ (and the metrics read from it) never
  // count rows no layer holds.
  const int64_t growable_rows =
      std::min(std::max<int64_t>(initial_rows_, required_rows), max_rows_);
  // Only a single-column pool maps: a column resize reallocates every layer.
  granule_ = allow_in_place_growth_ && declared_columns_ == 1
      ? CudaVirtualBuffer::granularity(device_)
      : 0;
  in_place_ = std::any_of(layers_.begin(), layers_.end(), [&](const Layer& l) {
    return mappable(l);
  });
  if (!in_place_) {
    granule_ = 0;
  }
  int narrowest = columns_;
  if (min_columns > 0 && min_columns < columns_) {
    ET_CHECK_OR_RETURN_ERROR(
        min_columns >= 2 && declared_columns_ > 1 &&
            std::all_of(
                layers_.begin(),
                layers_.end(),
                [&](const Layer& layer) {
                  return layer.growable &&
                      layer.declared_rows % declared_columns_ == 0;
                }),
        InvalidArgument,
        "offgraph_kv: invalid fallback physical columns %d/%d",
        min_columns,
        columns_);
    narrowest = min_columns;
  }
  // Growable rows at `width` physical columns; both counts are flattened.
  auto rows_at = [&](int width) {
    return width == columns_ ? growable_rows : growable_rows / columns_ * width;
  };
  std::vector<Allocation> allocated;
  allocated.reserve(layers_.size());
  // Waits for the frees, so the storage pool hands that memory back before the
  // next probe.
  auto roll_back = [&]() {
    for (size_t index = 0; index < allocated.size(); ++index) {
      discard(layers_[index], allocated[index], stream);
    }
    allocated.clear();
    (void)cudaStreamSynchronize(stream);
  };
  // A pool that grows in place maps the growable layers spanning more than
  // one granule and allocates the others whole, as their first granule would
  // hold them anyway. A virtual-memory failure that is not the device running
  // out of memory (no address space to reserve, a mapping the driver refuses)
  // is noted, so the pool can fall back to copying growth.
  Error vmm_error = Error::Ok;
  auto rows_of = [&](const Layer& layer, int width) {
    const bool mapped = in_place_ && mappable(layer);
    return layer.growable && (!in_place_ || mapped)
        ? std::min(
              rows_at(width), layer.declared_rows / declared_columns_ * width)
        : layer.declared_rows;
  };
  auto allocate = [&](int width) -> Error {
    if (quiet && in_place_) {
      // What every mapped layer's K and V would take, checked at once.
      size_t total = 0;
      for (const Layer& layer : layers_) {
        if (mappable(layer)) {
          total += 2 *
              ((row_bytes(layer) * static_cast<size_t>(rows_of(layer, width)) +
                granule_ - 1) /
               granule_ * granule_);
        }
      }
      if (!quiet_fits(total)) {
        return Error::MemoryAllocationFailed;
      }
    }
    for (const Layer& layer : layers_) {
      const bool mapped = in_place_ && mappable(layer);
      const int64_t rows = rows_of(layer, width);
      Allocation allocation;
      Error error = Error::Ok;
      if (mapped) {
        error = reserve_layer(layer, allocation);
        if (error != Error::Ok) {
          vmm_error = error;
        } else {
          error = map_layer(layer, rows, allocation, quiet);
          if (error != Error::Ok && error != Error::MemoryAllocationFailed) {
            vmm_error = error;
          }
        }
      } else {
        error = allocate_layer(layer, rows, stream, allocation);
      }
      if (error != Error::Ok) {
        discard(layer, allocation, stream);
        roll_back();
        return error;
      }
      allocated.push_back(std::move(allocation));
    }
    return Error::Ok;
  };
  // The side buffers do not depend on the width, so the probes leave them be.
  ET_CHECK_OK_OR_RETURN_ERROR(allocate_side_buffers(stream));
  auto attempt = [&]() {
    auto first =
        detail::allocate_widest(columns_, narrowest, allocate, roll_back);
    if (first.ok() || vmm_error == Error::Ok) {
      return first;
    }
    ET_LOG(
        Error,
        "offgraph_kv: CUDA virtual memory failed on device %d (error %d); "
        "this pool grows by copying instead",
        device_,
        static_cast<int>(vmm_error));
    allow_in_place_growth_ = false;
    in_place_ = false;
    granule_ = 0;
    return detail::allocate_widest(columns_, narrowest, allocate, roll_back);
  };
  const auto width = attempt();
  if (!width.ok()) {
    release(side_block_, stream);
    side_block_ = nullptr;
    side_buffers_.clear();
    return width.error();
  }
  allocations_ = std::move(allocated);
  // Kept: a later undo of a growth gives these chunks to the arena.
  for (Allocation& allocation : allocations_) {
    if (allocation.mapped_k) {
      allocation.mapped_k->commit();
      allocation.mapped_v->commit();
    }
  }
  rows_ = in_place_ ? held_rows() : rows_at(width.get());
  if (width.get() != columns_) {
    ET_LOG(
        Info,
        "offgraph_kv: %d of %d requested columns fit; the failed probes' "
        "out-of-memory errors were handled",
        width.get(),
        columns_);
    initial_rows_ = initial_rows_ / columns_ * width.get();
    max_rows_ = max_rows_ / columns_ * width.get();
    columns_ = width.get();
  }
  allocated_ = true;
  ET_LOG(
      Info,
      "offgraph_kv: initialized flat_capacity=%lld columns=%d "
      "allocated_bytes=%lld in_place=%d",
      static_cast<long long>(rows_),
      columns_,
      static_cast<long long>(allocated_bytes_),
      static_cast<int>(in_place_));
  return Error::Ok;
}

// Side buffers start zeroed, so a program bound before its first write reads
// a well-defined value rather than whatever the allocator handed back. They
// share one block, so one copy can refresh several.
Error CudaKVPool::allocate_side_buffers(cudaStream_t stream) {
  if (side_specs_.empty()) {
    return Error::Ok;
  }
  const size_t bytes = side_block_bytes();
  auto block = CudaAllocator::allocate_async(bytes, device_, stream);
  ET_CHECK_OK_OR_RETURN_ERROR(block.error());
  const cudaError_t error = cudaMemsetAsync(block.get(), 0, bytes, stream);
  if (error != cudaSuccess) {
    release(block.get(), stream);
    ET_LOG(
        Error,
        "offgraph_kv: cannot clear the side buffers: %s",
        cudaGetErrorString(error));
    return Error::Internal;
  }
  side_block_ = block.get();
  side_buffers_.clear();
  for (const size_t offset : side_offsets_) {
    side_buffers_.push_back(static_cast<uint8_t*>(side_block_) + offset);
  }
  return Error::Ok;
}

// Reallocates every growable layer at new_rows and carries the rows already
// written across. BSHD storage makes that one contiguous prefix per buffer.
// Everything is ordered on `stream`, so the copy runs after the last step
// that wrote the old storage, the old storage is freed only after the copy,
// and the next step's kernels see the copied rows.
//
// Transactional: every replacement is allocated and filled before any old
// storage is released. A failure on any layer frees the replacements and
// leaves the pool exactly as it was -- storage, bindings, rows -- so the step
// fails but the pool stays usable.
Error CudaKVPool::grow(
    int64_t new_rows,
    int64_t live_rows,
    cudaStream_t stream,
    bool quiet) {
  if (in_place_) {
    return grow_in_place(new_rows, quiet);
  }
  const int64_t old_rows = rows_;
  std::vector<std::pair<size_t, Allocation>> replacements;
  auto roll_back = [&]() {
    for (auto& [index, replacement] : replacements) {
      discard(layers_[index], replacement, stream);
    }
  };
  for (size_t index = 0; index < layers_.size(); ++index) {
    const Layer& layer = layers_[index];
    const int64_t rows = std::min(new_rows, physical_limit(layer));
    if (!layer.growable || rows <= allocations_.at(index).rows) {
      continue;
    }
    Allocation replacement;
    const Error error = allocate_layer(layer, rows, stream, replacement);
    if (error != Error::Ok) {
      roll_back();
      return error;
    }
    replacements.emplace_back(index, std::move(replacement));
  }
  for (const auto& [index, replacement] : replacements) {
    const Allocation& current = allocations_.at(index);
    const size_t live_bytes = row_bytes(layers_[index]) *
        static_cast<size_t>(std::min(live_rows, current.rows));
    if (live_bytes == 0) {
      continue;
    }
    for (const auto& [dst, src] :
         {std::pair{replacement.k, current.k},
          std::pair{replacement.v, current.v}}) {
      const cudaError_t copy_error = cudaMemcpyAsync(
          dst, src, live_bytes, cudaMemcpyDeviceToDevice, stream);
      if (copy_error != cudaSuccess) {
        ET_LOG(
            Error,
            "offgraph_kv: growth copy failed: %s",
            cudaGetErrorString(copy_error));
        roll_back();
        return Error::Internal;
      }
    }
  }
  for (auto& [index, replacement] : replacements) {
    Allocation& current = allocations_.at(index);
    discard(layers_[index], current, stream);
    current = std::move(replacement);
  }
  rows_ = new_rows;
  growth_count_++;
  invalidate_bindings();
  ET_LOG(
      Info,
      "offgraph_kv: grew flat_capacity=%lld->%lld allocated_bytes=%lld "
      "growth_count=%lld",
      static_cast<long long>(old_rows),
      static_cast<long long>(new_rows),
      static_cast<long long>(allocated_bytes_),
      static_cast<long long>(growth_count_));
  return Error::Ok;
}

// Maps more of every growable layer's reservation. Nothing moves, so the rows
// already written stay where they are, every binding stays valid and every
// captured graph keeps replaying. The new rows lie past any row queued work
// may touch, so mapping them needs no ordering on the stream. All or nothing:
// a failure unmaps what this growth mapped, and nothing reads those rows yet;
// chunks it created go back to the driver and chunks it took from the arena
// return there, so the arena ends as the growth found it.
Error CudaKVPool::grow_in_place(int64_t new_rows, bool quiet) {
  const int64_t old_rows = rows_;
  if (quiet) {
    size_t total = 0;
    for (size_t index = 0; index < layers_.size(); ++index) {
      const Allocation& allocation = allocations_.at(index);
      const int64_t rows = std::min(new_rows, layers_[index].declared_rows);
      if (allocation.mapped_k && rows > allocation.rows) {
        total +=
            map_extension(layers_[index], rows, allocation.mapped_k.get()) +
            map_extension(layers_[index], rows, allocation.mapped_v.get());
      }
    }
    if (!quiet_fits(total)) {
      return Error::MemoryAllocationFailed;
    }
  }
  struct Mapped {
    size_t index;
    size_t k_bytes;
    size_t v_bytes;
    int64_t rows;
  };
  std::vector<Mapped> grown;
  for (size_t index = 0; index < layers_.size(); ++index) {
    const Layer& layer = layers_[index];
    Allocation& allocation = allocations_.at(index);
    const int64_t rows = std::min(new_rows, layer.declared_rows);
    if (!allocation.mapped_k || rows <= allocation.rows) {
      continue;
    }
    grown.push_back(
        {index,
         allocation.mapped_k->mapped_bytes(),
         allocation.mapped_v->mapped_bytes(),
         allocation.rows});
    const Error error = map_layer(layer, rows, allocation, quiet);
    if (error != Error::Ok) {
      for (const Mapped& before : grown) {
        Allocation& undone = allocations_[before.index];
        allocated_bytes_ -= static_cast<int64_t>(
            undone.mapped_k->mapped_bytes() + undone.mapped_v->mapped_bytes() -
            before.k_bytes - before.v_bytes);
        undone.mapped_k->rollback_to(before.k_bytes);
        undone.mapped_v->rollback_to(before.v_bytes);
        undone.rows = before.rows;
      }
      return error;
    }
  }
  for (const Mapped& done : grown) {
    allocations_[done.index].mapped_k->commit();
    allocations_[done.index].mapped_v->commit();
  }
  rows_ = held_rows();
  growth_count_++;
  ET_LOG(
      Info,
      "offgraph_kv: grew in place flat_capacity=%lld->%lld "
      "allocated_bytes=%lld growth_count=%lld",
      static_cast<long long>(old_rows),
      static_cast<long long>(rows_),
      static_cast<long long>(allocated_bytes_),
      static_cast<long long>(growth_count_));
  return Error::Ok;
}

Error CudaKVPool::trim_in_place(int64_t rows) {
  ET_CHECK_OR_RETURN_ERROR(
      in_place_ && allocated_,
      NotSupported,
      "offgraph_kv: only a pool that grows in place trims in place");
  rows = std::max<int64_t>(rows, 0);
  for (size_t index = 0; index < layers_.size(); ++index) {
    Allocation& allocation = allocations_[index];
    if (!allocation.mapped_k || allocation.rows <= rows) {
      continue;
    }
    const size_t keep = row_bytes(layers_[index]) * static_cast<size_t>(rows);
    CudaVirtualBuffer* k = allocation.mapped_k.get();
    CudaVirtualBuffer* v = allocation.mapped_v.get();
    const size_t before = k->mapped_bytes() + v->mapped_bytes();
    k->truncate(keep);
    v->truncate(keep);
    // K and V may have reused arena chunks of different sizes, so a chunk
    // straddling `keep` can leave one longer: cut it back to the other, which
    // still covers `keep`, so both hold the same rows.
    if (k->mapped_bytes() > v->mapped_bytes()) {
      k->truncate(v->mapped_bytes());
    } else if (v->mapped_bytes() > k->mapped_bytes()) {
      v->truncate(k->mapped_bytes());
    }
    allocated_bytes_ -=
        static_cast<int64_t>(before - k->mapped_bytes() - v->mapped_bytes());
    allocation.rows = std::min<int64_t>(
        layers_[index].declared_rows,
        static_cast<int64_t>(
            std::min(
                allocation.mapped_k->mapped_bytes(),
                allocation.mapped_v->mapped_bytes()) /
            row_bytes(layers_[index])));
  }
  const int64_t before = rows_;
  rows_ = held_rows();
  if (rows_ != before) {
    // The unmapped chunks went to the arena, which mapping ahead may use.
    ahead_blocked_ = false;
    ET_LOG(
        Info,
        "offgraph_kv: trimmed in place flat_capacity=%lld->%lld "
        "allocated_bytes=%lld",
        static_cast<long long>(before),
        static_cast<long long>(rows_),
        static_cast<long long>(allocated_bytes_));
  }
  return Error::Ok;
}

// The shared row count every growable layer holds, up to its declared rows.
int64_t CudaKVPool::held_rows() const {
  int64_t rows = max_rows_;
  for (size_t index = 0; index < layers_.size(); ++index) {
    const Layer& layer = layers_[index];
    if (layer.growable && allocations_[index].rows < layer.declared_rows) {
      rows = std::min(rows, allocations_[index].rows);
    }
  }
  return rows;
}

CudaGraphMetrics CudaKVPool::graph_metrics(std::string_view method) const {
  CudaGraphMetrics result;
  for (const auto& [handle, descriptors] : descriptors_) {
    if (handle->method_name == method) {
      const auto& metrics = handle->cuda_graph_state.metrics;
      result.captures += metrics.captures;
      result.replays += metrics.replays;
      result.capture_failures += metrics.capture_failures;
    }
  }
  return result;
}

void CudaKVPool::invalidate_bindings() {
  // Every program sharing this pool now points at freed storage: drop the
  // bindings so each rebinds before its next run, and any captured CUDA graph
  // so it is captured again against the new storage. Prefill usually grows
  // the cache while decode's graph sits idle, so this reaches every handle,
  // not only the one stepping now.
  //
  // Rebinding also resets AOTI's constant-fold state, which must be run
  // eagerly, so every graph-enabled handle gets at least one eager step
  // before it captures -- including one that was about to capture for the
  // first time, and without shortening a longer warmup still outstanding.
  bound_.clear();
  for (auto& entry : descriptors_) {
    CudaGraphState& graph = entry.first->cuda_graph_state;
    if (graph.phase == CudaGraphPhase::Replay) {
      graph.recapture();
    } else if (graph.phase == CudaGraphPhase::Warmup) {
      graph.warmup_remaining = std::max(graph.warmup_remaining, 1);
    }
  }
}

Error CudaKVPool::resize_columns(
    int columns,
    const std::vector<std::pair<int, int>>& retained_columns,
    int64_t live_rows,
    cudaStream_t stream,
    int min_columns) {
  min_columns = min_columns > 0 ? min_columns : columns;
  ET_CHECK_OR_RETURN_ERROR(
      declared_columns_ > 1 && columns >= 2 && columns <= declared_columns_ &&
          min_columns >= 2 && min_columns <= columns && live_rows >= 0,
      InvalidArgument,
      "offgraph_kv: invalid physical columns %d (min %d) of %d, live rows %lld",
      columns,
      min_columns,
      declared_columns_,
      static_cast<long long>(live_rows));
  std::unordered_set<int> sources;
  std::unordered_set<int> destinations;
  for (const auto& [from, to] : retained_columns) {
    ET_CHECK_OR_RETURN_ERROR(
        from >= 0 && from < columns_ - 1 && to >= 0 && to < min_columns - 1 &&
            sources.insert(from).second && destinations.insert(to).second,
        InvalidArgument,
        "offgraph_kv: invalid retained column %d->%d",
        from,
        to);
  }
  for (const Layer& layer : layers_) {
    ET_CHECK_OR_RETURN_ERROR(
        layer.growable && layer.declared_rows % declared_columns_ == 0,
        InvalidArgument,
        "offgraph_kv: physical-column resizing needs growable whole-row layers");
  }
  if (!allocated_) {
    initial_rows_ = initial_rows_ / columns_ * columns;
    max_rows_ = max_rows_ / columns_ * columns;
    columns_ = columns;
    return Error::Ok;
  }
  if (columns == columns_) {
    return Error::Ok;
  }
  // Group adjacent source/destination owners so growth pays one 2D copy
  // per layer instead of one per owner. Sorting also handles sparse IDs.
  auto ordered = retained_columns;
  std::sort(ordered.begin(), ordered.end());
  struct Run {
    int from;
    int to;
    int count;
  };
  std::vector<Run> runs;
  for (const auto& [from, to] : ordered) {
    if (!runs.empty() && runs.back().from + runs.back().count == from &&
        runs.back().to + runs.back().count == to) {
      ++runs.back().count;
    } else {
      runs.push_back({from, to, 1});
    }
  }
  const auto device = CUDAGuard::create(device_);
  ET_CHECK_OK_OR_RETURN_ERROR(device.error());
  // Fence the pool's previous work, including another thread's PTDS, without
  // waiting for unrelated work on the device.
  ET_CHECK_OK_OR_RETURN_ERROR(follow_previous_step(stream));
  ET_CHECK_OR_RETURN_ERROR(
      cudaStreamSynchronize(stream) == cudaSuccess,
      Internal,
      "offgraph_kv: cannot finish the previous column step");
  stream_ = stream;
#if !defined(EXECUTORCH_USE_HIP)
  if (storage_pool_ != nullptr) {
    // peak_reserved_bytes() starts over with this resize.
    uint64_t zero = 0;
    if (cudaMemPoolSetAttribute(
            storage_pool_, cudaMemPoolAttrReservedMemHigh, &zero) !=
        cudaSuccess) {
      (void)cudaGetLastError();
    }
  }
#endif
  const int old_columns = columns_;
  std::vector<Allocation> replacements;
  replacements.reserve(layers_.size());
  // Waits for the frees, so the storage pool hands that memory back before the
  // next probe.
  auto release_replacements = [&]() {
    for (size_t index = 0; index < replacements.size(); ++index) {
      discard(layers_[index], replacements[index], stream);
    }
    replacements.clear();
    (void)cudaStreamSynchronize(stream);
  };
  auto allocate = [&](int width) -> Error {
    for (size_t index = 0; index < layers_.size(); ++index) {
      const int64_t logical_rows = allocations_[index].rows / old_columns;
      Allocation replacement;
      const Error error = allocate_layer(
          layers_[index], logical_rows * width, stream, replacement);
      if (error != Error::Ok) {
        release_replacements();
        return error;
      }
      replacements.push_back(std::move(replacement));
    }
    return Error::Ok;
  };
  // Only the replacement storage is probed: the copy and the commit below run
  // once, at the widest width that fits. Only growth falls back, and never to
  // the current width.
  const auto width = detail::allocate_widest(
      columns,
      columns > old_columns ? std::max(min_columns, old_columns + 1) : columns,
      allocate,
      release_replacements);
  // A failed probe has already released its replacements, and a fit found
  // below it was released before the wider probe.
  ET_CHECK_OK_OR_RETURN_ERROR(width.error());
  if (width.get() != columns) {
    ET_LOG(
        Info,
        "offgraph_kv: %d of %d requested columns fit; the failed probes' "
        "out-of-memory errors were handled",
        width.get(),
        columns);
  }
  columns = width.get();
  for (size_t index = 0; index < layers_.size(); ++index) {
    const Allocation& current = allocations_[index];
    const Allocation& replacement = replacements[index];
    const size_t slot = row_bytes(layers_[index]);
    const size_t logical_rows =
        static_cast<size_t>(std::min(live_rows, current.rows / old_columns));
    if (logical_rows == 0) {
      continue;
    }
    for (const auto& run : runs) {
      for (const auto& [dst, src] :
           {std::pair{replacement.k, current.k},
            std::pair{replacement.v, current.v}}) {
        const cudaError_t error = cudaMemcpy2DAsync(
            static_cast<uint8_t*>(dst) + slot * run.to,
            slot * columns,
            static_cast<const uint8_t*>(src) + slot * run.from,
            slot * old_columns,
            slot * run.count,
            logical_rows,
            cudaMemcpyDeviceToDevice,
            stream);
        if (error != cudaSuccess) {
          ET_LOG(
              Error,
              "offgraph_kv: column copy failed: %s",
              cudaGetErrorString(error));
          release_replacements();
          return Error::Internal;
        }
      }
    }
  }
  const cudaError_t synchronize_error = cudaStreamSynchronize(stream);
  if (synchronize_error != cudaSuccess) {
    ET_LOG(
        Error,
        "offgraph_kv: column copy fence failed: %s",
        cudaGetErrorString(synchronize_error));
    release_replacements();
    return Error::Internal;
  }
  invalidate_bindings();
  for (size_t index = 0; index < layers_.size(); ++index) {
    discard(layers_[index], allocations_[index], stream);
  }
  allocations_ = std::move(replacements);
  rows_ = rows_ / old_columns * columns;
  initial_rows_ = initial_rows_ / old_columns * columns;
  max_rows_ = max_rows_ / old_columns * columns;
  columns_ = columns;
  column_resize_count_++;
  ET_LOG(
      Info,
      "offgraph_kv: resized columns=%d->%d live_columns=%zu "
      "allocated_bytes=%lld column_resize_count=%lld",
      old_columns,
      columns_,
      retained_columns.size(),
      static_cast<long long>(allocated_bytes_),
      static_cast<long long>(column_resize_count_));
  return Error::Ok;
}

Error CudaKVPool::build_descriptors(CudaDelegateHandle* handle) {
  ET_CHECK_OR_RETURN_ERROR(
      handle->get_num_constants && handle->get_constant_name &&
          handle->get_constant_original_fqn &&
          handle->update_user_managed_constant_buffer_pairs,
      NotSupported,
      "offgraph_kv: AOTI external-buffer APIs are unavailable");
  size_t count = 0;
  ET_CHECK_OK_OR_RETURN_ERROR(
      handle->get_num_constants(handle->container_handle, &count));
  struct Compiled {
    std::string internal_name;
    size_t index;
  };
  std::unordered_map<std::string, Compiled> compiled;
  for (size_t index = 0; index < count; ++index) {
    const char* internal = nullptr;
    const char* original = nullptr;
    ET_CHECK_OK_OR_RETURN_ERROR(
        handle->get_constant_name(handle->container_handle, index, &internal));
    ET_CHECK_OK_OR_RETURN_ERROR(handle->get_constant_original_fqn(
        handle->container_handle, index, &original));
    if (internal && original && internal[0] && original[0]) {
      compiled.emplace(original, Compiled{internal, index});
    }
  }

  std::vector<Descriptor> descriptors;
  std::vector<std::string> found_fqns;
  size_t found_layers = 0;
  for (size_t index = 0; index < layers_.size(); ++index) {
    size_t found = 0;
    for (const auto& [suffix, slot] :
         {std::pair{"k", Slot::Key}, std::pair{"v", Slot::Value}}) {
      const std::string name =
          offgraph_kv_layer_fqn(layer_fqn_id(index), suffix);
      const auto it = compiled.find(name);
      if (it == compiled.end()) {
        continue;
      }
      // BSHD with a batch of one, or the same rows without the batch dim.
      std::vector<int64_t> sizes = layer_sizes(layers_[index]);
      const auto declared = handle->offgraph_kv_sizes.find(name);
      if (declared != handle->offgraph_kv_sizes.end() &&
          declared->second.size() == 3 &&
          std::equal(
              declared->second.begin(),
              declared->second.end(),
              sizes.begin() + 1)) {
        sizes.erase(sizes.begin());
      }
      ET_CHECK_OK_OR_RETURN_ERROR(check_compiled(
          handle, it->second.index, name, storage_dtype_, sizes));
      ++found;
      descriptors.push_back(
          Descriptor{it->second.internal_name, slot, index, std::move(sizes)});
      found_fqns.push_back(name);
    }
    if (found == 2) {
      ++found_layers;
    }
  }
  size_t found_side = 0;
  for (size_t index = 0; index < side_specs_.size(); ++index) {
    const SideBuffer& spec = side_specs_[index];
    const auto it = compiled.find(spec.fqn);
    if (it != compiled.end()) {
      ET_CHECK_OK_OR_RETURN_ERROR(check_compiled(
          handle, it->second.index, spec.fqn, spec.dtype, spec.sizes));
      ++found_side;
      descriptors.push_back(
          Descriptor{it->second.internal_name, Slot::Side, index, spec.sizes});
      found_fqns.push_back(spec.fqn);
    }
  }
  // A method either has no off-graph storage (embeddings, vision) or has all
  // of it. Anything between means the lowering pass and this runtime disagree
  // about the geometry, which is worth failing on here -- while the offending
  // method is still named -- rather than at the first step.
  ET_CHECK_OR_RETURN_ERROR(
      found_layers == 0 || found_layers == layers_.size(),
      InvalidProgram,
      "offgraph_kv: program carries %zu of %zu layers' storage",
      found_layers,
      layers_.size());
  ET_CHECK_OR_RETURN_ERROR(
      found_side == (found_layers == 0 ? 0 : side_specs_.size()),
      InvalidProgram,
      "offgraph_kv: program carries %zu of %zu side buffers",
      found_side,
      side_specs_.size());
  discovered_fqns_.insert(found_fqns.begin(), found_fqns.end());
  // A reload of the same handle replaces what it had rather than adding to
  // it, so its constants are never bound twice.
  descriptors_[handle] = std::move(descriptors);
  bound_.erase(handle);
  return Error::Ok;
}

// The program's kernels address its storage with the shape and dtype it was
// compiled with, and AOTI binds external buffers without checking either. So
// the pool's idea of each constant -- dtype, and shape (BSHD at the declared
// rows for a layer, the declared shape for a side buffer) -- must match what
// the program declared exactly, or a step could index past the allocation, or
// wrap a ring at another window than the cache does.
//
// AOTI exposes no constant shapes, so the shape comes from the FQN-weight
// metadata serialized alongside the program. The bytes AOTI reports only
// cross-check that metadata against the library: they are rounded up to a
// multiple of 64 when the program also holds CPU constants
// (cpp_wrapper_cpu.py), so they cannot tell nearby shapes apart on their own.
Error CudaKVPool::check_compiled(
    CudaDelegateHandle* handle,
    size_t constant_index,
    const std::string& name,
    slimc10::ScalarType dtype,
    const std::vector<int64_t>& sizes) const {
  ET_CHECK_OR_RETURN_ERROR(
      handle->get_constant_dtype && handle->get_constant_data_size,
      NotSupported,
      "offgraph_kv: AOTI constant metadata APIs are unavailable");
  const auto compiled_sizes = handle->offgraph_kv_sizes.find(name);
  ET_CHECK_OR_RETURN_ERROR(
      compiled_sizes != handle->offgraph_kv_sizes.end(),
      InvalidProgram,
      "offgraph_kv: %s has no compiled shape in the program's FQN-weight "
      "metadata",
      name.c_str());
  ET_CHECK_OR_RETURN_ERROR(
      compiled_sizes->second == sizes,
      InvalidProgram,
      "offgraph_kv: %s is compiled with shape %s but the cache declares %s; "
      "the cache's capacity, max_write, window or head geometry does not "
      "match the program, or the program needs re-export for this runtime",
      name.c_str(),
      shape_string(compiled_sizes->second).data(),
      shape_string(sizes).data());
  int32_t compiled_dtype = 0;
  size_t compiled_bytes = 0;
  ET_CHECK_OK_OR_RETURN_ERROR(handle->get_constant_dtype(
      handle->container_handle, constant_index, &compiled_dtype));
  ET_CHECK_OK_OR_RETURN_ERROR(handle->get_constant_data_size(
      handle->container_handle, constant_index, &compiled_bytes));
  ET_CHECK_OR_RETURN_ERROR(
      compiled_dtype == static_cast<int32_t>(dtype),
      InvalidProgram,
      "offgraph_kv: %s is compiled as dtype %d but the cache stores %d",
      name.c_str(),
      static_cast<int>(compiled_dtype),
      static_cast<int>(dtype));
  constexpr size_t kAotiConstantAlignment = 64;
  const size_t bytes = contiguous_nbytes(sizes, dtype);
  const size_t aligned = (bytes + kAotiConstantAlignment - 1) /
      kAotiConstantAlignment * kAotiConstantAlignment;
  ET_CHECK_OR_RETURN_ERROR(
      compiled_bytes == bytes || compiled_bytes == aligned,
      InvalidProgram,
      "offgraph_kv: %s is compiled with %zu bytes but its serialized shape "
      "spans %zu; the program's metadata does not match its library",
      name.c_str(),
      compiled_bytes,
      bytes);
  return Error::Ok;
}

// Binds each constant with the shape the program declared over the current
// allocation. A growable layer is declared BSHD at its maximum rows but may be
// backed by fewer: every access the program makes is bounded by kv_len along
// the sequence, and prepare() has grown the allocation past it.
Error CudaKVPool::bind(CudaDelegateHandle* handle) {
  if (bound_.find(handle) != bound_.end()) {
    return Error::Ok;
  }
  const auto descriptors = descriptors_.find(handle);
  if (descriptors == descriptors_.end()) {
    return Error::Ok;
  }
  ET_CHECK_OR_RETURN_ERROR(
      allocated_, InvalidState, "offgraph_kv: prepare must run before bind");
  Bound bound;
  bound.tensors.reserve(descriptors->second.size());
  std::vector<aoti::AOTInductorConstantMapEntry> pairs;
  pairs.reserve(descriptors->second.size());
  const slimc10::Device device(slimc10::DeviceType::CUDA, device_);
  for (const Descriptor& descriptor : descriptors->second) {
    void* data = nullptr;
    std::vector<int64_t> sizes;
    slimc10::ScalarType dtype = storage_dtype_;
    if (descriptor.slot == Slot::Side) {
      const SideBuffer& spec = side_specs_[descriptor.index];
      data = side_buffers_[descriptor.index];
      sizes = spec.sizes;
      dtype = spec.dtype;
    } else {
      const Layer& layer = layers_[descriptor.index];
      const Allocation& allocation = allocations_[descriptor.index];
      ET_CHECK_OR_RETURN_ERROR(
          allocation.rows <= layer.declared_rows,
          Internal,
          "offgraph_kv: layer %zu holds %lld rows, more than the %lld declared",
          descriptor.index,
          static_cast<long long>(allocation.rows),
          static_cast<long long>(layer.declared_rows));
      data = descriptor.slot == Slot::Value ? allocation.v : allocation.k;
      sizes = descriptor.sizes;
    }
    auto tensor = std::make_unique<SlimTensor>(
        from_blob(data, slim::makeArrayRef(sizes), dtype, device));
    pairs.push_back(
        {descriptor.internal_name.c_str(),
         reinterpret_cast<aoti::AtenTensorHandle>(tensor.get())});
    bound.tensors.push_back(std::move(tensor));
  }
  if (!pairs.empty()) {
    ET_CHECK_OK_OR_RETURN_ERROR(
        handle->update_user_managed_constant_buffer_pairs(
            handle->container_handle,
            pairs.data(),
            pairs.size(),
            /*use_inactive=*/false,
            /*validate_full_update=*/false));
  }
  bound_.emplace(handle, std::move(bound));
  return Error::Ok;
}

} // namespace executorch::backends::cuda
