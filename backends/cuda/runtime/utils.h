/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/aoti/slim/c10/cuda/Exception.h>
#include <executorch/extension/cuda/runtime_api.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>

#include <executorch/backends/aoti/slim/c10/core/Device.h>
#include <executorch/backends/aoti/slim/core/slim_tensor.h>
#include <executorch/backends/aoti/slim/core/storage.h>
#include <executorch/backends/aoti/slim/factory/from_blob.h>
#include <executorch/backends/aoti/slim/util/array_ref_util.h>

namespace executorch::backends::cuda {

namespace {
// Bytes from a view's first element to one past its last, which equals
// nbytes() for a contiguous view. False if that does not fit in size_t.
inline bool _extent_nbytes(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    size_t* extent_nbytes) {
  size_t last = 0;
  for (size_t i = 0; i < slim_tensor->dim(); ++i) {
    size_t term = 0;
    if (::c10::mul_overflows(
            static_cast<size_t>(slim_tensor->sizes()[i] - 1),
            static_cast<size_t>(slim_tensor->strides()[i]),
            &term) ||
        ::c10::add_overflows(last, term, &last)) {
      return false;
    }
  }
  return !::c10::add_overflows(last, size_t{1}, &last) &&
      !::c10::mul_overflows(last, slim_tensor->itemsize(), extent_nbytes);
}

inline executorch::runtime::Error _check_tensor_metadata(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    executorch::runtime::etensor::Tensor* etensor) {
  ET_CHECK_OR_RETURN_ERROR(
      slim_tensor != nullptr,
      InvalidArgument,
      "slim_tensor pointer cannot be nullptr");

  ET_CHECK_OR_RETURN_ERROR(
      etensor != nullptr, InvalidArgument, "etensor pointer cannot be nullptr");

  // The copy reads every element the view reaches, starting at data_ptr(),
  // which adds the offset, so that span has to stay inside the storage.
  const int64_t storage_offset = slim_tensor->storage_offset();
  ET_CHECK_OR_RETURN_ERROR(
      storage_offset >= 0,
      InvalidArgument,
      "SlimTensor storage_offset must not be negative, got %ld",
      static_cast<long>(storage_offset));
  if (slim_tensor->numel() > 0) {
    size_t span_nbytes = 0;
    ET_CHECK_OR_RETURN_ERROR(
        _extent_nbytes(slim_tensor, &span_nbytes),
        InvalidArgument,
        "SlimTensor view extent does not fit in size_t");
    const size_t storage_nbytes = slim_tensor->storage()->nbytes();
    ET_CHECK_OR_RETURN_ERROR(
        span_nbytes <= storage_nbytes &&
            static_cast<size_t>(storage_offset) <=
                (storage_nbytes - span_nbytes) / slim_tensor->itemsize(),
        InvalidArgument,
        "SlimTensor view spanning %zu bytes at storage_offset %ld runs past its %zu byte storage",
        span_nbytes,
        static_cast<long>(storage_offset),
        storage_nbytes);
  }

  // Check dtype matches
  executorch::backends::aoti::slim::c10::ScalarType slim_dtype =
      slim_tensor->dtype();
  executorch::runtime::etensor::ScalarType etensor_dtype =
      etensor->scalar_type();
  ET_CHECK_OR_RETURN_ERROR(
      static_cast<int>(slim_dtype) == static_cast<int>(etensor_dtype),
      InvalidArgument,
      "dtype mismatch, SlimTensor dtype %d != ETensor dtype %d",
      static_cast<int>(slim_dtype),
      static_cast<int>(etensor_dtype));

  // Check dimensions match
  ET_CHECK_OR_RETURN_ERROR(
      static_cast<ssize_t>(slim_tensor->dim()) == etensor->dim(),
      InvalidArgument,
      "dimension mismatch, SlimTensor dim %zu != ETensor dim %zd",
      slim_tensor->dim(),
      etensor->dim());

  // Convert sizes from int64_t to SizesType (int32_t) for resize
  const size_t ndim = slim_tensor->dim();
  std::vector<executorch::runtime::etensor::TensorImpl::SizesType> new_sizes(
      ndim);
  auto slim_sizes = slim_tensor->sizes();
  for (size_t i = 0; i < ndim; ++i) {
    new_sizes[i] =
        static_cast<executorch::runtime::etensor::TensorImpl::SizesType>(
            slim_sizes[i]);
  }

  // Resize ETensor to match SlimTensor sizes
  executorch::runtime::Error resize_err =
      executorch::ET_RUNTIME_NAMESPACE::resize_tensor(
          *etensor,
          executorch::runtime::ArrayRef<
              executorch::runtime::etensor::TensorImpl::SizesType>(
              new_sizes.data(), new_sizes.size()));
  ET_CHECK_OK_OR_RETURN_ERROR(resize_err, "failed to resize ETensor");

  return executorch::runtime::Error::Ok;
}
// Check if src and dst strides match (same layout, no rearrangement needed).
inline bool _strides_match(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    const executorch::runtime::etensor::Tensor* etensor) {
  const size_t ndim = slim_tensor->dim();
  auto slim_strides = slim_tensor->strides();
  auto et_strides = etensor->strides();
  for (size_t i = 0; i < ndim; ++i) {
    if (slim_strides[i] != static_cast<int64_t>(et_strides[i])) {
      return false;
    }
  }
  return true;
}

// Element-by-element copy from a CPU buffer (src_strides layout)
// to an ETensor (dst_strides layout), rearranging data to match.
inline void _strided_copy(
    void* dst,
    const void* src,
    size_t elem_size,
    const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& src_strides,
    const std::vector<int32_t>& dst_strides) {
  const size_t ndim = sizes.size();
  const size_t numel = [&]() {
    size_t n = 1;
    for (auto s : sizes)
      n *= static_cast<size_t>(s);
    return n;
  }();

  // Iterate over all elements using N-dimensional index
  std::vector<int64_t> idx(ndim, 0);
  auto* dst_bytes = static_cast<char*>(dst);
  auto* src_bytes = static_cast<const char*>(src);

  for (size_t i = 0; i < numel; ++i) {
    // Compute source and destination byte offsets
    size_t src_offset = 0, dst_offset = 0;
    for (size_t d = 0; d < ndim; ++d) {
      src_offset += static_cast<size_t>(idx[d]) *
          static_cast<size_t>(src_strides[d]) * elem_size;
      dst_offset += static_cast<size_t>(idx[d]) *
          static_cast<size_t>(dst_strides[d]) * elem_size;
    }
    std::memcpy(dst_bytes + dst_offset, src_bytes + src_offset, elem_size);

    // Increment N-dimensional index (last dimension fastest)
    for (int d = static_cast<int>(ndim) - 1; d >= 0; --d) {
      if (++idx[d] < sizes[d])
        break;
      idx[d] = 0;
    }
  }
}

// Copy data from SlimTensor to ETensor, rearranging if strides differ.
// dst_device selects the destination memory space (CPU for D2H, a CUDA device
// for D2D). When stream is non-null, GPU copies use that stream (async fast
// path). When stream is null, GPU copies are synchronous.
inline executorch::runtime::Error _copy_slimtensor_to_etensor_impl(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    executorch::runtime::etensor::Tensor* etensor,
    const executorch::backends::aoti::slim::c10::Device& dst_device,
    cudaStream_t stream) {
  ET_CHECK_OK_OR_RETURN_ERROR(_check_tensor_metadata(slim_tensor, etensor));

  size_t nbytes = slim_tensor->nbytes();
  if (nbytes == 0) {
    return executorch::runtime::Error::Ok;
  }

  void* dst_data = etensor->mutable_data_ptr();
  const void* src_data = slim_tensor->data_ptr();

  if (_strides_match(slim_tensor, etensor)) {
    // Fast path: strides match, raw byte copy
    if (slim_tensor->is_cpu() && dst_device.is_cpu()) {
      std::memcpy(dst_data, src_data, nbytes);
    } else if (stream) {
      executorch::backends::aoti::slim::DeviceTraits<
          executorch::backends::aoti::slim::c10::DeviceType::CUDA>::
          memcpy_async(
              dst_data,
              src_data,
              nbytes,
              dst_device,
              slim_tensor->device(),
              stream);
    } else {
      executorch::backends::aoti::slim::DeviceTraits<
          executorch::backends::aoti::slim::c10::DeviceType::CUDA>::
          memcpy(dst_data, src_data, nbytes, dst_device, slim_tensor->device());
    }
  } else {
    // Slow path: strides differ (e.g., AOTI delegate output layout differs
    // from .pte's dim_order, or AOTI returned a strided view such as a slice).
    // Copy the span the view reaches to a temp CPU buffer, rearrange
    // element-by-element to match the ETensor's expected layout, then move the
    // result to the destination (CPU stays in place; GPU gets an H2D copy).
    // _check_tensor_metadata above already checked that this fits.
    // The stream syncs below would end a CUDA graph capture on that stream.
    if (stream && !(slim_tensor->is_cpu() && dst_device.is_cpu())) {
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      const cudaError_t err = cudaStreamIsCapturing(stream, &capture);
      if (err != cudaSuccess) {
        // Cleared, or the next launch check would report it.
        (void)cudaGetLastError();
        ET_LOG(
            Error,
            "CUDA graph capture query failed: %s",
            cudaGetErrorString(err));
        return executorch::runtime::Error::Internal;
      }
      ET_CHECK_OR_RETURN_ERROR(
          capture == cudaStreamCaptureStatusNone,
          NotSupported,
          "An output that is not laid out like its ETensor cannot be copied "
          "inside a CUDA graph capture");
    }
    size_t span_nbytes = 0;
    _extent_nbytes(slim_tensor, &span_nbytes);
    std::vector<char> tmp(span_nbytes);
    if (slim_tensor->is_cpu()) {
      std::memcpy(tmp.data(), src_data, span_nbytes);
    } else {
      if (stream) {
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            tmp.data(), src_data, span_nbytes, cudaMemcpyDeviceToHost, stream));
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaStreamSynchronize(stream));
      } else {
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpy(
            tmp.data(), src_data, span_nbytes, cudaMemcpyDeviceToHost));
      }
    }

    const size_t ndim = slim_tensor->dim();
    auto slim_sizes = slim_tensor->sizes();
    auto slim_strides = slim_tensor->strides();
    auto et_strides = etensor->strides();

    std::vector<int64_t> sizes_vec(ndim);
    std::vector<int64_t> src_strides_vec(ndim);
    std::vector<int32_t> dst_strides_vec(ndim);
    for (size_t i = 0; i < ndim; ++i) {
      sizes_vec[i] = slim_sizes[i];
      src_strides_vec[i] = slim_strides[i];
      dst_strides_vec[i] = et_strides[i];
    }

    size_t elem_size = executorch::backends::aoti::slim::c10::elementSize(
        slim_tensor->dtype());

    if (dst_device.is_cpu()) {
      _strided_copy(
          dst_data,
          tmp.data(),
          elem_size,
          sizes_vec,
          src_strides_vec,
          dst_strides_vec);
    } else {
      static const bool logged = [] {
        ET_LOG(
            Info,
            "CUDA backend: an output is not laid out like its ETensor, so it "
            "is copied through host memory with a stream sync on every call");
        return true;
      }();
      (void)logged;
      // Rearrange into a CPU staging buffer, then copy to the GPU destination.
      std::vector<char> rearranged(nbytes);
      _strided_copy(
          rearranged.data(),
          tmp.data(),
          elem_size,
          sizes_vec,
          src_strides_vec,
          dst_strides_vec);
      if (stream) {
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpyAsync(
            dst_data,
            rearranged.data(),
            nbytes,
            cudaMemcpyHostToDevice,
            stream));
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaStreamSynchronize(stream));
      } else {
        ET_CUDA_CHECK_OR_RETURN_ERROR(cudaMemcpy(
            dst_data, rearranged.data(), nbytes, cudaMemcpyHostToDevice));
      }
    }
  }

  return executorch::runtime::Error::Ok;
}
} // namespace

/**
 * Whether copying an output's raw bytes into its ETensor puts every element
 * where the ETensor expects it, which is how a CUDA graph replay lands it.
 *
 * The ETensor may still have its previous shape, so its strides can be stale
 * for dynamic shapes. Its expected strides come from its dim order and the
 * output's sizes instead, the way resizing it computes them. Size-1 dims never
 * move an element, so their strides may differ.
 *
 * @param output Pointer to the output SlimTensor (must not be null).
 * @param etensor Pointer to the destination ETensor (must not be null).
 * @return True if the raw copy is correct, including when there is nothing
 *     to copy.
 */
inline bool output_is_raw_copyable(
    const executorch::backends::aoti::slim::SlimTensor* output,
    const executorch::runtime::etensor::Tensor* etensor) {
  const size_t ndim = output->dim();
  if (ndim != static_cast<size_t>(etensor->dim())) {
    return false;
  }
  if (output->numel() == 0) {
    return true;
  }
  const auto dim_order = etensor->dim_order();
  int64_t expected_stride = 1;
  for (size_t i = ndim; i > 0; --i) {
    const int64_t d = dim_order[i - 1];
    const int64_t size = output->size(d);
    if (size != 1 && output->stride(d) != expected_stride) {
      return false;
    }
    expected_stride *= size;
  }
  return true;
}

/**
 * Copies data from a SlimTensor to an ETensor asynchronously.
 *
 * When strides match (common case), performs a fast async GPU-to-CPU copy on
 * the provided stream. When strides differ (e.g., AOTI delegate output layout
 * differs from the .pte's dim_order), falls back to a synchronous copy with
 * element-by-element rearrangement.
 *
 * NOTE: In the fast path the copy is asynchronous. The caller must synchronize
 * the stream before reading the ETensor data on the CPU side.
 *
 * @param slim_tensor Pointer to the source SlimTensor (must not be null).
 * @param etensor Pointer to the destination ETensor (must not be null).
 * @param stream The CUDA stream to use for async copy.
 * @return Error::Ok on success, or an appropriate error code on failure.
 */
inline executorch::runtime::Error copy_slimtensor_to_etensor_async(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    executorch::runtime::etensor::Tensor* etensor,
    cudaStream_t stream) {
  return _copy_slimtensor_to_etensor_impl(
      slim_tensor,
      etensor,
      executorch::backends::aoti::slim::CPU_DEVICE,
      stream);
}

/**
 * Copies data from a SlimTensor to a GPU-resident ETensor asynchronously
 * (device-to-device).
 *
 * Used when the destination ETensor's storage lives in a planned GPU arena.
 * The destination device is taken from the source SlimTensor, so this only
 * supports same-device D2D copies (source and destination on the same GPU).
 *
 * When strides match (common case), performs a fast async D2D copy on the
 * provided stream. When strides differ, falls back to a staged copy with
 * element-by-element rearrangement on the host.
 *
 * NOTE: In the fast path the copy is asynchronous. The caller must synchronize
 * the stream before consuming the ETensor data.
 *
 * @param slim_tensor Pointer to the source SlimTensor (must not be null).
 * @param etensor Pointer to the destination GPU ETensor (must not be null).
 * @param stream The CUDA stream to use for async copy.
 * @return Error::Ok on success, or an appropriate error code on failure.
 */
inline executorch::runtime::Error copy_slimtensor_to_device_etensor_async(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    executorch::runtime::etensor::Tensor* etensor,
    cudaStream_t stream) {
  return _copy_slimtensor_to_etensor_impl(
      slim_tensor, etensor, slim_tensor->device(), stream);
}

/**
 * Copies data from a SlimTensor to an ETensor synchronously.
 *
 * Handles stride mismatches between the delegate output and the .pte's
 * expected layout by rearranging data element-by-element when needed.
 *
 * @param slim_tensor Pointer to the source SlimTensor (must not be null).
 * @param etensor Pointer to the destination ETensor (must not be null).
 * @return Error::Ok on success, or an appropriate error code on failure.
 */
inline executorch::runtime::Error copy_slimtensor_to_etensor(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    executorch::runtime::etensor::Tensor* etensor) {
  return _copy_slimtensor_to_etensor_impl(
      slim_tensor,
      etensor,
      executorch::backends::aoti::slim::CPU_DEVICE,
      nullptr);
}

/**
 * Wraps a SlimTensor's data into an existing ETensor (zero-copy).
 *
 * This function resizes the ETensor to match the SlimTensor's shape and
 * sets its data pointer to point directly to the SlimTensor's data buffer.
 * No data is copied - the ETensor becomes a view of the SlimTensor's data.
 *
 * IMPORTANT: The caller must ensure the SlimTensor remains alive as long
 * as the ETensor is in use, since the ETensor will reference the SlimTensor's
 * data directly.
 *
 * @param slim_tensor Pointer to the source SlimTensor (must not be null).
 * @param etensor Pointer to the destination ETensor (must not be null).
 * @return Error::Ok on success, or an appropriate error code on failure.
 */
inline executorch::runtime::Error wrap_slimtensor_to_etensor(
    const executorch::backends::aoti::slim::SlimTensor* slim_tensor,
    executorch::runtime::etensor::Tensor* etensor) {
  ET_CHECK_OK_OR_RETURN_ERROR(_check_tensor_metadata(slim_tensor, etensor));
  ET_CHECK_OR_RETURN_ERROR(
      slim_tensor->is_contiguous(),
      InvalidArgument,
      "SlimTensor must be contiguous");

  // Set data pointer to point directly to SlimTensor's data (zero-copy)
  etensor->unsafeGetTensorImpl()->set_data(
      const_cast<void*>(slim_tensor->data_ptr()));

  return executorch::runtime::Error::Ok;
}

/**
 * Deletes all SlimTensor pointers in a vector and clears the vector.
 *
 * This utility function safely deletes each non-null SlimTensor pointer in the
 * vector and then clears the vector. This pattern is used in multiple places
 * in the CUDA backend to clean up GPU tensors.
 *
 * @param tensors Reference to a vector of SlimTensor pointers to delete.
 */
inline void delete_slimtensor_vector(
    std::vector<executorch::backends::aoti::slim::SlimTensor*>& tensors) {
  for (auto* tensor : tensors) {
    if (tensor != nullptr) {
      delete tensor;
    }
  }
  tensors.clear();
}

/**
 * Creates a non-owning SlimTensor that wraps an external data pointer, using
 * the shape, strides and dtype of the given ETensor as metadata.
 *
 * Common helper for the CUDA backend, where we frequently need to create a
 * SlimTensor view of memory (e.g., a GPU buffer) that mirrors the layout of a
 * CPU/GPU ETensor. The returned tensor does NOT own the data; the caller must
 * keep it alive for the SlimTensor's lifetime.
 *
 * @param data_ptr Pointer to memory the SlimTensor should reference.
 * @param etensor  ETensor whose sizes/strides/dtype define the SlimTensor's
 *                 metadata.
 * @param device   Device where data_ptr resides (defaults to the default
 *                 CUDA device).
 * @return A heap-allocated SlimTensor; the caller takes ownership.
 */
inline executorch::backends::aoti::slim::SlimTensor*
make_slimtensor_from_blob_with_etensor_metadata(
    void* data_ptr,
    const executorch::runtime::etensor::Tensor* etensor,
    const executorch::backends::aoti::slim::c10::Device& device =
        executorch::backends::aoti::slim::DEFAULT_CUDA_DEVICE) {
  auto sizes = etensor->sizes();
  auto strides = etensor->strides();
  std::vector<int64_t> sizes_vec(sizes.begin(), sizes.end());
  std::vector<int64_t> strides_vec(strides.begin(), strides.end());

  return new executorch::backends::aoti::slim::SlimTensor(
      executorch::backends::aoti::slim::from_blob(
          data_ptr,
          executorch::backends::aoti::slim::makeArrayRef(sizes_vec),
          executorch::backends::aoti::slim::makeArrayRef(strides_vec),
          static_cast<executorch::backends::aoti::slim::c10::ScalarType>(
              etensor->scalar_type()),
          device,
          /*storage_offset=*/0));
}

} // namespace executorch::backends::cuda
