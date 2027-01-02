/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/backends/cuda/batching/token_mask_rows.h>

#include <executorch/runtime/platform/assert.h>

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef ET_CUDA_TOKEN_MASK_KERNEL
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include "token_mask_kernel.h"
#endif

namespace executorch::backends::cuda::batching {
using extension::make_tensor_ptr;
using extension::TensorPtr;
using extension::llm::batching::Token;
using extension::llm::batching::TokenConstraint;

void TokenMaskRows::set_slot(size_t row, std::ptrdiff_t value) {
  ET_CHECK(row < rows_);
  if (slots_.empty()) {
    if (value == kFree) {
      return;
    }
    slots_.assign(rows_, kFree);
  }
  if (slots_[row] == kFree && value != kFree) {
    ++active_rows_;
  } else if (slots_[row] != kFree && value == kFree) {
    --active_rows_;
  }
  slots_[row] = value;
}

bool TokenMaskRows::fill(size_t row, const TokenConstraint* cursor) {
  if (row >= rows_ || vocab_ <= 0) {
    return false;
  }
  if (cursor && cursor->terminated()) {
    invalidate(row);
    return false;
  }
  if (!cursor || cursor->unrestricted_next()) {
    set_slot(row, kFree);
    return true;
  }
  auto index = slot(row);
  if (index < 0) {
    index = static_cast<std::ptrdiff_t>(words_.size() / stride_);
    words_.resize(words_.size() + stride_);
    set_slot(row, index);
  }
  auto* words = words_.data() + size_t(index) * stride_;
  if (!cursor->fill_mask(words, stride_)) {
    invalidate(row);
    return false;
  }
  if (const int tail = vocab_ % 32) {
    words[stride_ - 1] &= (uint32_t{1} << tail) - 1;
  }
  if (std::none_of(words, words + stride_, [](int32_t w) { return w != 0; })) {
    invalidate(row);
    return false;
  }
  return true;
}

bool TokenMaskRows::allows(size_t row, Token token) const {
  if (row >= rows_ || vocab_ <= 0 || token >= static_cast<Token>(vocab_)) {
    return false;
  }
  const auto index = slot(row);
  if (index < 0) {
    return index == kFree;
  }
  return (uint32_t(words_[size_t(index) * stride_ + token / 32]) >>
          (token % 32)) &
      1;
}

bool TokenMaskRows::valid_prefix(size_t first, size_t count) const {
  if (first > rows_ || count > rows_ - first) {
    return false;
  }
  if (!empty()) {
    for (size_t r = first; r < first + count; ++r) {
      if (slot(r) == kDiscard || slot(r) == kInvalid ||
          (!invalid_.empty() && invalid_[r])) {
        return false;
      }
    }
  }
  return true;
}

bool has_cuda_token_mask_kernel() {
#ifdef ET_CUDA_TOKEN_MASK_KERNEL
  return true;
#else
  return false;
#endif
}

namespace {
template <typename T>
TensorPtr mask_host_rows(
    const TokenMaskRows& masks,
    const aten::Tensor& logits,
    size_t rows,
    int vocab,
    std::vector<bool>* invalid_rows) {
  const T* src = logits.const_data_ptr<T>();
  std::vector<T> data(src, src + rows * vocab);
  for (size_t r = 0; r < rows; ++r) {
    if (!masks.constrained(r)) {
      if (masks.discarded(r)) {
        std::fill_n(data.begin() + r * vocab, vocab, T(0.0f));
      }
      continue;
    }
    bool finite = false, invalid = false;
    for (int v = 0; v < vocab; ++v) {
      auto& value = data[r * vocab + v];
      if (!masks.allows(r, v)) {
        value = T(-std::numeric_limits<float>::infinity());
      } else if (std::isfinite(float(value))) {
        finite = true;
      } else if (float(value) != -std::numeric_limits<float>::infinity()) {
        invalid = true;
      }
    }
    if (!finite || invalid) {
      if (!invalid_rows)
        return nullptr;
      if (invalid_rows->empty())
        invalid_rows->assign(rows, false);
      (*invalid_rows)[r] = true;
      std::fill_n(data.begin() + r * vocab, vocab, T(0.0f));
    }
  }
  return make_tensor_ptr(
      {static_cast<aten::SizesType>(rows), vocab}, std::move(data));
}
} // namespace

bool TokenMaskRows::apply(
    const aten::Tensor& logits,
    TensorPtr& masked,
    bool tentative) {
  invalid_.clear();
  if (empty()) {
    masked.reset();
    return true;
  }
  if (vocab_ <= 0 ||
      rows_ > size_t(std::numeric_limits<aten::SizesType>::max()) ||
      logits.dim() < 2 || logits.size(logits.dim() - 1) != vocab_ ||
      rows_ > static_cast<size_t>(logits.numel() / vocab_)) {
    return false;
  }
  const auto type = logits.scalar_type();
  if (logits.device_type() == aten::DeviceType::CPU) {
    switch (type) {
      case aten::ScalarType::Float:
        masked = mask_host_rows<float>(
            *this, logits, rows_, vocab_, tentative ? &invalid_ : nullptr);
        break;
      case aten::ScalarType::Half:
        masked = mask_host_rows<aten::Half>(
            *this, logits, rows_, vocab_, tentative ? &invalid_ : nullptr);
        break;
      case aten::ScalarType::BFloat16:
        masked = mask_host_rows<aten::BFloat16>(
            *this, logits, rows_, vocab_, tentative ? &invalid_ : nullptr);
        break;
      default:
        return false;
    }
    return masked != nullptr;
  }
#ifdef ET_CUDA_TOKEN_MASK_KERNEL
  if (logits.device_type() != aten::DeviceType::CUDA ||
      (type != aten::ScalarType::Float && type != aten::ScalarType::Half &&
       type != aten::ScalarType::BFloat16)) {
    return false;
  }
  using extension::cuda::CudaAllocator;
  const auto stream =
      extension::cuda::getCallerStream().value_or(cudaStreamPerThread);
  const auto index = logits.device_index();
  const size_t word_bytes = words_.size() * sizeof(int32_t);
  const size_t element_bytes = type == aten::ScalarType::Float ? 4 : 2;
  // Both the mask and the destination can be released after the sampler on
  // this stream. Align the destination as a tensor (not just a mask word).
  const size_t row_bytes = size_t(vocab_) * element_bytes;
  std::vector<uint32_t> status(words_.size() / stride_);
  const size_t status_bytes = status.size() * sizeof(uint32_t);
  const size_t offset = (word_bytes + status_bytes + 255) & ~size_t{255};
  auto allocation = CudaAllocator::allocate_async(
      offset + rows_ * vocab_ * element_bytes, index, stream);
  if (!allocation.ok()) {
    return false;
  }
  void* base = *allocation;
  void* dest = static_cast<uint8_t*>(base) + offset;
  masked = make_tensor_ptr(
      {static_cast<aten::SizesType>(rows_), vocab_},
      dest,
      type,
      logits.device(),
      aten::TensorShapeDynamism::STATIC,
      [base, stream, index](void*) {
        CudaAllocator::deallocate_async(base, index, stream);
      });
  auto* flags =
      reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(base) + word_bytes);
  const uint32_t neg_inf = type == aten::ScalarType::Float ? 0xff800000u
      : type == aten::ScalarType::Half                     ? 0xfc00u
                                                           : 0xff80u;
  bool queued = status.empty() ||
      cudaMemsetAsync(flags, 0, status_bytes, stream) == cudaSuccess;
  for (size_t first = 0; first < rows_ && queued;) {
    const auto index = slot(first);
    // Batch adjacent free/dummy rows, or adjacent restricted rows whose masks
    // also occupy consecutive slots. Free rows never enter the mask kernel.
    size_t last = first + 1;
    while (last < rows_ &&
           slot(last) ==
               (index < 0
                    ? index
                    : index + static_cast<std::ptrdiff_t>(last - first))) {
      ++last;
    }
    const size_t count = last - first;
    auto* output = static_cast<uint8_t*>(dest) + first * row_bytes;
    const auto* input = static_cast<const uint8_t*>(logits.const_data_ptr()) +
        first * row_bytes;
    if (index == kFree) {
      queued = cudaMemcpyAsync(
                   output,
                   input,
                   count * row_bytes,
                   cudaMemcpyDeviceToDevice,
                   stream) == cudaSuccess;
    } else if (index < 0) {
      queued = (index == kDiscard || tentative) &&
          cudaMemsetAsync(output, 0, count * row_bytes, stream) == cudaSuccess;
    } else {
      const size_t start_word = size_t(index) * stride_;
      auto* device_words = static_cast<int32_t*>(base) + start_word;
      queued = cudaMemcpyAsync(
                   device_words,
                   words_.data() + start_word,
                   count * stride_ * sizeof(int32_t),
                   cudaMemcpyHostToDevice,
                   stream) == cudaSuccess &&
          launch_token_mask(
                   input,
                   output,
                   device_words,
                   flags + index,
                   static_cast<int>(count),
                   vocab_,
                   element_bytes,
                   neg_inf,
                   stream);
    }
    first = last;
  }
  if (!status.empty()) {
    queued = queued &&
        cudaMemcpyAsync(
            status.data(),
            flags,
            status_bytes,
            cudaMemcpyDeviceToHost,
            stream) == cudaSuccess;
    // Fence even after a partial failure: the queued copies borrow host
    // storage.
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      return false;
    }
  }
  if (!queued) {
    return false;
  }
  for (size_t r = 0; r < rows_; ++r) {
    if (slot(r) >= 0 && status[size_t(slot(r))] != 1) {
      // An earlier proposal can still be rejected on a valid target row.
      // Don't feed an undefined softmax to a vectorized verifier, and don't
      // let the dummy row justify accepting a token or returning a correction.
      if (!tentative ||
          cudaMemsetAsync(
              static_cast<uint8_t*>(dest) + r * vocab_ * element_bytes,
              0,
              size_t(vocab_) * element_bytes,
              stream) != cudaSuccess) {
        return false;
      }
      if (invalid_.empty())
        invalid_.assign(rows_, false);
      invalid_[r] = true;
    }
  }
  return true;
#else
  return false;
#endif
}
} // namespace executorch::backends::cuda::batching
