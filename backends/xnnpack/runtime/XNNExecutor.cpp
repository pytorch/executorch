/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/xnnpack/runtime/XNNExecutor.h>

#include <c10/util/safe_numerics.h>

namespace executorch {
namespace backends {
namespace xnnpack {
namespace delegate {

using executorch::aten::ScalarType;
using executorch::aten::SizesType;
using executorch::aten::Tensor;
using executorch::ET_RUNTIME_NAMESPACE::BackendExecutionContext;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::kTensorDimensionLimit;
using executorch::runtime::Span;

namespace {
class InUseGuard {
 public:
  explicit InUseGuard(std::atomic<bool>& flag) : flag_(flag) {}
  ~InUseGuard() {
    if (!dismissed_) {
      flag_.store(false, std::memory_order_release);
    }
  }
  void dismiss() {
    dismissed_ = true;
  }

  InUseGuard(const InUseGuard&) = delete;
  InUseGuard& operator=(const InUseGuard&) = delete;

 private:
  std::atomic<bool>& flag_;
  bool dismissed_ = false;
};

// Bytes XNNPACK reads or writes for one element of the given datatype,
// as counted in the runtime's own datatype table (internal to XNNPACK
// and not available from its public headers). Returns 0 for datatypes
// with no whole-byte element size or no meaning as an external value.
size_t xnn_datatype_element_size(xnn_datatype datatype) {
  switch (datatype) {
    case xnn_datatype_fp32:
    case xnn_datatype_qint32:
    case xnn_datatype_qcint32:
    case xnn_datatype_int32:
      return 4;
    case xnn_datatype_fp16:
    case xnn_datatype_bf16:
      return 2;
    case xnn_datatype_qint8:
    case xnn_datatype_quint8:
    case xnn_datatype_qcint8:
      return 1;
    default:
      return 0;
  }
}

// The ExecuTorch scalar type that stores one element of the given XNNPACK
// datatype, or false when no such type exists (sub-byte, dynamically
// quantized, and packed datatypes have no core tensor representation
// and cannot be supplied as external values).
bool xnn_datatype_to_scalar_type(
    xnn_datatype datatype,
    ScalarType* scalar_type) {
  switch (datatype) {
    case xnn_datatype_fp32:
      *scalar_type = ScalarType::Float;
      return true;
    case xnn_datatype_fp16:
      *scalar_type = ScalarType::Half;
      return true;
    case xnn_datatype_bf16:
      *scalar_type = ScalarType::BFloat16;
      return true;
    case xnn_datatype_qint8:
    case xnn_datatype_qcint8:
      *scalar_type = ScalarType::QInt8;
      return true;
    case xnn_datatype_quint8:
      *scalar_type = ScalarType::QUInt8;
      return true;
    case xnn_datatype_qint32:
    case xnn_datatype_qcint32:
      *scalar_type = ScalarType::QInt32;
      return true;
    case xnn_datatype_int32:
      *scalar_type = ScalarType::Int;
      return true;
    default:
      return false;
  }
}

// Checks that a live tensor agrees with the datatype the compiled graph
// expects for an external value, and -- when check_bytes is true -- that
// XNNPACK's byte count for the tensor's elements fits the tensor's
// storage. The byte check is skipped for outputs before resize_outputs()
// grows them to the shape XNNPACK computed, and run after the resize
// instead. Returns Error::Ok when no datatype record exists (executors
// built directly, without compileModel, have none to check against).
Error check_external_tensor(
    const std::vector<std::pair<uint32_t, xnn_datatype>>& datatypes,
    bool datatypes_known,
    const Tensor& tensor,
    uint32_t ext_id,
    bool is_output,
    bool check_bytes) {
  if (!datatypes_known) {
    return Error::Ok;
  }
  const xnn_datatype* expected_datatype = nullptr;
  for (const auto& entry : datatypes) {
    if (entry.first == ext_id) {
      expected_datatype = &entry.second;
      break;
    }
  }
  ET_CHECK_OR_RETURN_ERROR(
      expected_datatype != nullptr,
      InvalidArgument,
      "No recorded datatype for XNNPACK external value %u",
      ext_id);

  ScalarType expected_scalar_type;
  ET_CHECK_OR_RETURN_ERROR(
      xnn_datatype_to_scalar_type(*expected_datatype, &expected_scalar_type),
      InvalidArgument,
      "XNNPACK external value %u has datatype %d with no core tensor type",
      ext_id,
      static_cast<int>(*expected_datatype));

  // The one permitted mismatch: argmax-style outputs are produced by
  // XNNPACK as int32 and widened to int64 by convert_outputs().
  const bool int32_to_long_output = is_output &&
      *expected_datatype == xnn_datatype_int32 &&
      tensor.scalar_type() == ScalarType::Long;
  ET_CHECK_OR_RETURN_ERROR(
      int32_to_long_output || tensor.scalar_type() == expected_scalar_type,
      InvalidArgument,
      "XNNPACK external value %u expects %d but the tensor is %d",
      ext_id,
      static_cast<int>(expected_scalar_type),
      static_cast<int>(tensor.scalar_type()));

  if (check_bytes) {
    const size_t element_size = xnn_datatype_element_size(*expected_datatype);
    uint64_t expected_bytes = 0;
    ET_CHECK_OR_RETURN_ERROR(
        element_size > 0 &&
            !c10::mul_overflows(
                static_cast<uint64_t>(tensor.numel()),
                static_cast<uint64_t>(element_size),
                &expected_bytes) &&
            expected_bytes <= tensor.nbytes(),
        InvalidArgument,
        "XNNPACK external value %u needs %llu bytes but the tensor holds %zu",
        ext_id,
        static_cast<unsigned long long>(expected_bytes),
        tensor.nbytes());
  }
  return Error::Ok;
}
} // namespace

/**
 * Initializes the XNNExecutor with the runtime and given number of
 * inputs/outputs externals_ is resized to the total number of inputs and
 * outputs
 */
ET_NODISCARD Error XNNExecutor::initialize(
    xnn_runtime_t runtime,
    std::vector<uint32_t>&& input_ids,
    std::vector<uint32_t>&& output_ids,
    std::vector<std::string>&& packed_data_names,
    std::vector<std::pair<uint32_t, xnn_datatype>>&& external_datatypes) {
  runtime_ = std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)>(
      runtime, xnn_delete_runtime);

  auto error = profiler_.initialize(runtime);
  if (error != Error::Ok) {
    ET_LOG(
        Error,
        "Failed to start profiling: %u.",
        static_cast<unsigned int>(error));
  }

  // Initialize the external values for inputs and outputs
  // mapping the executorch arg idx to external IDs
  input_ids_ = std::move(input_ids);
  std::sort(input_ids_.begin(), input_ids_.end());

  output_ids_ = std::move(output_ids);
  std::sort(output_ids_.begin(), output_ids_.end());

  externals_.resize(input_ids_.size() + output_ids_.size());
  packed_data_names_ = std::move(packed_data_names);
  external_datatypes_known_ = !external_datatypes.empty();
  external_datatypes_ = std::move(external_datatypes);

  return Error::Ok;
}

/**
 * Prepares the args for XNNPACK Runtime.
 *
 * Creates an array of xnn_externals_values from the EValues passed in.
 * If any input shape differs from the last reshape (or the runtime was never
 * reshaped), reshapes all the external input tensors and then the entire
 * runtime, propagating shape information through it. XNNPACK re-binds data
 * pointers in setup, so unchanged shapes need no reshape.
 *
 * Note: the external ids given to the external tensors in the XNNPACK
 * runtime correspond to their index in the list of arg passed into
 * delegate->execute()
 */
ET_NODISCARD Error XNNExecutor::prepare_args(Span<EValue*> args) {
  ET_DCHECK_MSG(
      !destroyed_.load(std::memory_order_acquire),
      "XNNExecutor::prepare_args called after destroy");

  bool was_in_use = in_use_.exchange(true, std::memory_order_acquire);
  if (was_in_use) {
    ET_LOG(Error, "XNNExecutor::prepare_args called concurrently");
  }
  ET_DCHECK_MSG(!was_in_use, "XNNExecutor::prepare_args called concurrently");

  InUseGuard in_use_guard(in_use_);
  if (was_in_use) {
    in_use_guard.dismiss();
  }

  ET_CHECK_OR_RETURN_ERROR(
      runtime_ != nullptr,
      Internal,
      "XNNPACK Delegate did not compile correctly");

  // Create xnn_externals_value from evalue args
  xnn_status status;
  input_dims_.clear();
  for (uint32_t i = 0; i < externals_.size(); ++i) {
    if (i < input_ids_.size()) {
      externals_[i].id = input_ids_[i];
    } else {
      externals_[i].id = output_ids_[i - input_ids_.size()];
    }
    uint32_t ext_id = externals_[i].id;

    ET_CHECK_OR_RETURN_ERROR(
        args[ext_id]->isTensor(),
        InvalidArgument,
        "Expected argument to delegate at index %u to be a Tensor, but got %" PRIu32,
        i,
        static_cast<uint32_t>(args[ext_id]->tag));

    Tensor* tensor = &args[ext_id]->toTensor();
    // The graph was compiled for one datatype per external value, but
    // the live tensor's type is chosen by the program. Handing XNNPACK
    // a pointer whose elements are smaller than the graph's type
    // would let it read or write past the tensor's storage, so check
    // before the pointer is published. Outputs are resized below to
    // the shape XNNPACK computes, so their byte size is checked after
    // the resize instead of here.
    const bool is_output = i >= input_ids_.size();
    ET_CHECK_OR_RETURN_ERROR(
        check_external_tensor(
            external_datatypes_,
            external_datatypes_known_,
            *tensor,
            ext_id,
            is_output,
            /*check_bytes=*/!is_output) == Error::Ok,
        InvalidArgument,
        "Tensor for XNNPACK external value %u does not match the compiled graph",
        ext_id);
    externals_[i].data = tensor->mutable_data_ptr();

    executorch::aten::DimOrderType dim_order[kTensorDimensionLimit];

    // Collect runtime input shapes
    if (i < input_ids_.size()) {
      size_t num_dims = tensor->dim();
      Error err =
          ET_RUNTIME_NAMESPACE::get_dim_order(*tensor, dim_order, num_dims);
      ET_CHECK_OR_RETURN_ERROR(
          err == Error::Ok,
          Internal,
          "Failed to retrieve dim order from tensor!");
      ET_CHECK_OR_RETURN_ERROR(
          num_dims <= XNN_MAX_TENSOR_DIMS,
          InvalidArgument,
          "XNNPACK backend accepts tensors with at most %d dims, but got %zu",
          XNN_MAX_TENSOR_DIMS,
          num_dims);

      input_dims_.push_back(num_dims);
      for (int j = 0; j < num_dims; ++j) {
        input_dims_.push_back(tensor->size(static_cast<int>(dim_order[j])));
      }
    }
  }

  if (!runtime_reshaped_ || input_dims_ != reshaped_input_dims_) {
    runtime_reshaped_ = false;
    size_t offset = 0;
    for (uint32_t i = 0; i < input_ids_.size(); ++i) {
      const size_t num_dims = input_dims_[offset];
      status = xnn_reshape_external_value(
          runtime_.get(),
          externals_[i].id,
          num_dims,
          input_dims_.data() + offset + 1);
      ET_CHECK_OR_RETURN_ERROR(
          status == xnn_status_success,
          Internal,
          "Internal Error: Reshape Input Tensor Failed with code: %s",
          xnn_status_to_string(status));
      offset += num_dims + 1;
    }

    // Propagate Input Shape and Memory Plan for increased allocation
    status = xnn_reshape_runtime(runtime_.get());

    ET_CHECK_OR_RETURN_ERROR(
        status == xnn_status_success,
        Internal,
        "Internal Error: Propagating input shapes failed with code: %s",
        xnn_status_to_string(status));

    reshaped_input_dims_ = input_dims_;
    runtime_reshaped_ = true;
  }

  // Resize output tensors.
  Error err = resize_outputs(args);
  if (err != Error::Ok) {
    return err;
  }

  in_use_guard.dismiss();
  return Error::Ok;
}

/**
 * Runs the XNNPACK Runtime.
 *
 * We first setup the runtime by feeding the externals_ to runtime setup.
 * After which we then execute the runtime through invoke_runtime.
 */
ET_NODISCARD Error XNNExecutor::forward(BackendExecutionContext& context) {
  InUseGuard in_use_guard(in_use_);

  ET_CHECK_OR_RETURN_ERROR(
      runtime_ != nullptr,
      Internal,
      "XNNPACK Delegate did not compile correctly");

  xnn_status status = xnn_setup_runtime_v2(
      runtime_.get(), externals_.size(), externals_.data());

  if (status != xnn_status_success) {
    ET_LOG(
        Error,
        "Internal Error: Setting up the runtime failed with code: %s",
        xnn_status_to_string(status));
    return Error::Internal;
  }

  auto error = profiler_.start(context.event_tracer());
  if (error != Error::Ok) {
    ET_LOG(
        Error,
        "Failed to start profiling: %u.",
        static_cast<unsigned int>(error));
  }

  status = xnn_invoke_runtime(runtime_.get());

  error = profiler_.end();
  if (error != Error::Ok) {
    ET_LOG(
        Error,
        "Failed to end profiling: %u.",
        static_cast<unsigned int>(error));
  }

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "XNN Runtime invoke failed with code: %s",
      xnn_status_to_string(status));

  return Error::Ok;
}

/**
 * Resizes output tensors to match XNNPACK's computed shapes.
 */
ET_NODISCARD Error XNNExecutor::resize_outputs(Span<EValue*> args) const {
  size_t output_idx_start = input_ids_.size();
  for (size_t i = output_idx_start; i < externals_.size(); ++i) {
    uint32_t ext_id = externals_[i].id;
    Tensor* out_tensor = &args[ext_id]->toTensor();

    size_t num_dim;
    size_t dims[XNN_MAX_TENSOR_DIMS];

    // Fetch the updated output shapes from xnnpack runtime
    xnn_status status =
        xnn_get_external_value_shape(runtime_.get(), ext_id, &num_dim, dims);

    ET_CHECK_OR_RETURN_ERROR(
        status == xnn_status_success,
        Internal,
        "Internal Error: Failed to retrieve graph output shapes");

    // Convert new output shape into SizesType
    SizesType expected_output_size[kTensorDimensionLimit];
    executorch::aten::DimOrderType dim_order[kTensorDimensionLimit];
    Error errr =
        ET_RUNTIME_NAMESPACE::get_dim_order(*out_tensor, dim_order, num_dim);
    ET_CHECK_OR_RETURN_ERROR(
        errr == Error::Ok,
        Internal,
        "Failed to retrieve dim order from tensor!");

    for (int j = 0; j < num_dim; ++j) {
      expected_output_size[static_cast<int>(dim_order[j])] =
          static_cast<SizesType>(dims[j]);
    }

    executorch::aten::ArrayRef<SizesType> output_size{
        expected_output_size, static_cast<size_t>(num_dim)};

    ET_LOG(Debug, "Resizing output tensor to a new shape");
    Error err = ET_RUNTIME_NAMESPACE::resize_tensor(*out_tensor, output_size);
    if (err != Error::Ok) {
      ET_LOG(Error, "Failed to resize output tensor for XNNExecutor");
      return err;
    }

    // The resize is counted in the tensor's own elements, so it cannot
    // tell whether XNNPACK's elements for this value are larger. Check
    // the resized tensor's byte size against the compiled datatype
    // before forward() hands its storage to XNNPACK.
    ET_CHECK_OR_RETURN_ERROR(
        check_external_tensor(
            external_datatypes_,
            external_datatypes_known_,
            *out_tensor,
            ext_id,
            /*is_output=*/true,
            /*check_bytes=*/true) == Error::Ok,
        InvalidArgument,
        "Resized tensor for XNNPACK external value %u does not match the compiled graph",
        ext_id);
  }

  return Error::Ok;
}

/**
 * Converts output data types after XNNPACK execution.
 *
 * For arg_max pooling, XNNPACK outputs int32 index tensors that need
 * to be converted to int64 for ExecuTorch.
 */
ET_NODISCARD Error XNNExecutor::convert_outputs(Span<EValue*> args) const {
  size_t output_idx_start = input_ids_.size();
  for (size_t i = output_idx_start; i < externals_.size(); ++i) {
    uint32_t ext_id = externals_[i].id;
    Tensor* out_tensor = &args[ext_id]->toTensor();

    // Output datatype is int64. However, XNNPACK doesn't support
    // int64. This means that the data was put into this tensor
    // by XNNPACK as int32 and needs to be copied to int64 form
    if (out_tensor->scalar_type() == ScalarType::Long) {
      int64_t* data_64 = out_tensor->mutable_data_ptr<int64_t>();
      const int32_t* data_32 = out_tensor->const_data_ptr<int32_t>();
      for (ssize_t j = out_tensor->numel() - 1; j >= 0; --j) {
        data_64[j] = data_32[j];
      }
    }
  }

  return Error::Ok;
}

} // namespace delegate
} // namespace xnnpack
} // namespace backends
} // namespace executorch
