#include <cstdlib>

#include <executorch/extension/memory_allocator/cpu_caching_malloc_allocator.h>
#include <executorch/extension/memory_allocator/memory_allocator_utils.h>

namespace executorch::extension {

CPUCachingAllocator::CPUCachingAllocator(uint32_t max_size)
    : MemoryAllocator(0, nullptr) {
  max_size_ = max_size;
  current_size_ = 0;
}

void* CPUCachingAllocator::allocate(size_t size, size_t alignment) {
  EXECUTORCH_TRACK_ALLOCATION(prof_id(), size);

  if (!isPowerOf2(alignment)) {
    ET_LOG(Error, "Alignment %zu is not a power of 2", alignment);
    return nullptr;
  }
  alignment = std::max(alignment, kCachingAllocatorDefaultAlignment);
  auto adjusted_size_value =
      executorch::extension::utils::get_aligned_size(size, alignment);
  if (!adjusted_size_value.ok()) {
    return nullptr;
  }
  size = adjusted_size_value.get();

  std::lock_guard<std::mutex> guard(mutex_);
  auto it = blocks_by_size_.find(size);
  if (it != blocks_by_size_.end()) {
    Blocks& blocks = it->second;
    if (blocks.round != round_) {
      blocks.next = 0;
      blocks.round = round_;
    }
    if (blocks.next < blocks.ptrs.size()) {
      return alignPointer(blocks.ptrs[blocks.next++], alignment);
    }
  }
  // malloc first, so a failed malloc returns nullptr before any bookkeeping.
  void* ptr = std::malloc(size);
  if (ptr == nullptr) {
    ET_LOG(Error, "Failed to allocate memory");
    return nullptr;
  }
  Blocks& blocks = blocks_by_size_[size];
  blocks.ptrs.push_back(ptr);
  blocks.next = blocks.ptrs.size();
  blocks.round = round_;
  current_size_ += size;
  return alignPointer(ptr, alignment);
}

void CPUCachingAllocator::free_everything() {
  // We dont lock mutex_ here because it will cause deadlock otherwise
  // we could use recursive_mutex but we just design this differently since
  // free_cache is not a public API anyways
  for (const auto& it : blocks_by_size_) {
    for (const auto ptr : it.second.ptrs) {
      std::free(ptr);
    }
  }
  blocks_by_size_.clear();
  current_size_ = 0;
}

void CPUCachingAllocator::reset() {
  std::lock_guard<std::mutex> guard(mutex_);
  if (current_size_ > max_size_) {
    free_everything();
  } else {
    ++round_;
  }
}

CPUCachingAllocator::~CPUCachingAllocator() {
  // destructor must be called in thread safe manner
  reset();
  free_everything();
}

} // namespace executorch::extension
