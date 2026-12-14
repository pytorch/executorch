/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2025-2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/devtools/bundled_program/bundled_program.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>

#ifdef USE_ATEN_LIB
#include <ATen/ATen.h>
#endif // USE_ATEN_LIB

#include <executorch/devtools/bundled_program/schema/bundled_program_schema_generated.h>
#include <executorch/runtime/core/event_tracer_hooks.h>
#include <executorch/runtime/core/exec_aten/util/dim_order_util.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/platform/log.h>

using executorch::aten::ArrayRef;
using executorch::aten::Half;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using ::executorch::ET_RUNTIME_NAMESPACE::Method;
using ::executorch::runtime::Error;
using ::executorch::runtime::EValue;
using ::executorch::runtime::Result;

namespace executorch {
namespace BUNDLED_PROGRAM_NAMESPACE {

namespace {

constexpr size_t kMaxDim = 16;

bool have_compatible_dense_layouts(const Tensor& a, const Tensor& b) {
#ifdef USE_ATEN_LIB
  return a.is_non_overlapping_and_dense() && b.is_non_overlapping_and_dense() &&
      a.strides() == b.strides();
#else
  if (a.dim() > kMaxDim || a.dim_order() != b.dim_order()) {
    return false;
  }
  executorch::aten::StridesType strides[kMaxDim] = {0};
  if (executorch::runtime::dim_order_to_stride(
          a.sizes().data(), a.dim_order().data(), a.dim(), strides) !=
      Error::Ok) {
    return false;
  }
  // Bundled tensors omit strides; their dim_order defines a dense layout.
  const auto dense_strides =
      ArrayRef<executorch::aten::StridesType>(strides, a.dim());
  return (a.strides().data() == nullptr || a.strides() == dense_strides) &&
      (b.strides().data() == nullptr || b.strides() == dense_strides);
#endif
}

template <typename T>
ErrorStats compute_error_stats(
    const Tensor& method_output,
    const Tensor& expected_output) {
  static_assert(
      !std::numeric_limits<T>::is_integer ||
          std::numeric_limits<T>::digits <= std::numeric_limits<double>::digits,
      "Integer error statistics require exact conversion to double");
  const auto* expected = expected_output.const_data_ptr<T>();
  const auto* actual = method_output.const_data_ptr<T>();
  const int64_t numel = method_output.numel();
  const double eps = 1e-8;
  double sum_abs = 0.0, max_abs = 0.0;
  double sum_rel = 0.0, max_rel = 0.0;

  for (int64_t index = 0; index < numel; ++index) {
    // Convert before subtraction to avoid integer overflow.
    const double expected_value = static_cast<double>(expected[index]);
    const double actual_value = static_cast<double>(actual[index]);
    double abs_err;
    double relative_err;
    if (!std::isfinite(actual_value) || !std::isfinite(expected_value)) {
      const bool non_finite_values_match =
          (std::isnan(actual_value) && std::isnan(expected_value)) ||
          actual_value == expected_value;
      abs_err = relative_err = non_finite_values_match
          ? 0.0
          : std::numeric_limits<double>::infinity();
    } else {
      abs_err = std::abs(actual_value - expected_value);
      const double relative_divider =
          std::max({std::abs(actual_value), std::abs(expected_value), eps});
      relative_err = abs_err / relative_divider;
    }

    sum_abs += abs_err;
    max_abs = std::max(max_abs, abs_err);
    sum_rel += relative_err;
    max_rel = std::max(max_rel, relative_err);
  }

  if (numel == 0) {
    return {Error::Ok, 0, 0, 0, 0};
  }
  return {Error::Ok, sum_abs / numel, max_abs, sum_rel / numel, max_rel};
}

#ifdef USE_ATEN_LIB

// Create an aten tensor with same content using bundled tensor
at::Tensor tensor_like(bundled_program_flatbuffer::Tensor* bundled_tensor) {
  ET_CHECK(bundled_tensor->sizes()->size() <= kMaxDim);
  int64_t ret_t_sizes[kMaxDim];
  int64_t ret_t_strides[kMaxDim];
  const size_t dim = bundled_tensor->sizes()->size();

  ET_CHECK(bundled_tensor->dim_order() != nullptr);
  ET_CHECK(bundled_tensor->dim_order()->size() == dim);

  for (size_t i = 0; i < dim; i++) {
    ret_t_sizes[i] = static_cast<int64_t>(bundled_tensor->sizes()->data()[i]);
  }
  ET_CHECK(
      executorch::runtime::dim_order_to_stride(
          ret_t_sizes,
          bundled_tensor->dim_order()->data(),
          dim,
          ret_t_strides) == Error::Ok);

  at::Tensor ret_tensor = at::empty_strided(
      {ret_t_sizes, dim},
      {ret_t_strides, dim},
      at::dtype(static_cast<ScalarType>(bundled_tensor->scalar_type())));

  // Validate data buffer exists and has sufficient size
  ET_CHECK(bundled_tensor->data() != nullptr);
  ET_CHECK_MSG(
      bundled_tensor->data()->size() >= ret_tensor.nbytes(),
      "Tensor data buffer too small: got %zu bytes, need %zu bytes",
      static_cast<size_t>(bundled_tensor->data()->size()),
      static_cast<size_t>(ret_tensor.nbytes()));

  memcpy(
      ret_tensor.mutable_data_ptr(),
      static_cast<const void*>(bundled_tensor->data()->Data()),
      ret_tensor.nbytes());
  return ret_tensor;
}

#else // !USE_ATEN_LIB
using torch::executor::TensorImpl;
// Create a tensorimpl with same content using bundled tensor
TensorImpl impl_like(bundled_program_flatbuffer::Tensor* bundled_tensor) {
  ScalarType scalar_type =
      static_cast<ScalarType>(bundled_tensor->scalar_type());
  ssize_t dim = bundled_tensor->sizes()->size();
  executorch::aten::SizesType* sizes = bundled_tensor->mutable_sizes()->data();
  void* data = bundled_tensor->mutable_data()->data();
  executorch::aten::DimOrderType* dim_order =
      bundled_tensor->mutable_dim_order()->data();

  // The strides of created tensorimpl will only be actually used when
  // comparsion (`tensor_are_close` below). To eliminate the usage of memory
  // allocator, here we set the initial strides as null and reconstruct the
  // stride array as temporary varible when comparsion.
  executorch::aten::StridesType* strides = nullptr;
  return TensorImpl(scalar_type, dim, sizes, data, dim_order, strides);
}
#endif

/**
 * Returns true if the two elements are close according to the description on
 * `tensors_are_close()`.
 *
 * T must be a floating point type. Non-floating point data should be compared
 * directly.
 */
template <
    typename T,
    typename = std::enable_if_t<std::is_floating_point<T>::value>>
bool elem_is_close(const T& ai, const T& bi, double rtol, double atol) {
  if (std::isnan(ai) && std::isnan(bi)) {
    // NaN == NaN
  } else if (
      !std::isfinite(ai) && !std::isfinite(bi) && ((ai > 0) == (bi > 0))) {
    // -Inf == -Inf
    // +Inf == +Inf
  } else if (rtol == 0 && atol == 0) {
    // Exact comparison; avoid unnecessary math.
    if (ai != bi) {
      return false;
    }
  } else {
    auto allowed_error = atol + std::abs(rtol * bi);
    auto actual_error = std::abs(ai - bi);
    if (!std::isfinite(actual_error) || actual_error > allowed_error) {
      return false;
    }
  }
  return true;
}

template <
    typename T,
    typename = std::enable_if_t<std::is_floating_point<T>::value>>
bool data_is_close(
    const T* a,
    const T* b,
    size_t numel,
    double rtol,
    double atol) {
  for (size_t i = 0; i < numel; i++) {
    if (!elem_is_close(a[i], b[i], rtol, atol)) {
      return false;
    }
  }
  return true;
}

bool data_is_close_half(
    const Half* a,
    const Half* b,
    size_t numel,
    double rtol,
    double atol) {
  for (size_t i = 0; i < numel; i++) {
    if (!elem_is_close(
            static_cast<double>(a[i]), static_cast<double>(b[i]), rtol, atol)) {
      return false;
    }
  }
  return true;
}

bool tensors_are_close(
    const Tensor& bundled_tensor,
    const Tensor& method_output_tensor,
    double rtol,
    double atol) {
  if (bundled_tensor.scalar_type() != method_output_tensor.scalar_type() ||
      bundled_tensor.sizes() != method_output_tensor.sizes()) {
    return false;
  }

#ifdef USE_ATEN_LIB

  ET_CHECK_MSG(
      bundled_tensor.strides() == method_output_tensor.strides(),
      "The two inputs of `tensors_are_close` function shall have same strides");

#else // !USE_ATEN_LIB

  // Contruct stride array for bundled tensor based on its dim order since
  // strides of bundled_tensor in lean mode is null.
  executorch::aten::StridesType strides[kMaxDim] = {0};
  auto status = torch::executor::dim_order_to_stride(
      bundled_tensor.sizes().data(),
      bundled_tensor.dim_order().data(),
      bundled_tensor.dim(),
      strides);
  ET_CHECK_MSG(
      status == Error::Ok, "dim_order_to_stride returned invalid status");

  // TODO(T132992348): support comparison between tensors of different strides
  ET_CHECK_MSG(
      ArrayRef<executorch::aten::StridesType>(strides, bundled_tensor.dim()) ==
          method_output_tensor.strides(),
      "The two inputs of `tensors_are_close` function shall have same strides");
#endif

  // Since the two tensors have same shape and strides, any two elements that
  // share same index from underlying data perspective will also share same
  // index from tensor perspective, whatever the size and strides really are.
  // e.g. if a[i_1, i_2, ... i_n] = a.const_data_ptr()[m], we can assert
  // b[i_1, i_2, ... i_n] = b.const_data_ptr()[m])
  // So we can just compare the two underlying data sequentially to figure out
  // if the two tensors are same.

  if (bundled_tensor.nbytes() == 0) {
    // Note that this case is important. It's valid for a zero-size tensor to
    // have a null data pointer, but in some environments it's invalid to pass a
    // null pointer to memcmp() even when the size is zero.
    return true;
  } else if (bundled_tensor.scalar_type() == ScalarType::Float) {
    return data_is_close<float>(
        bundled_tensor.const_data_ptr<float>(),
        method_output_tensor.const_data_ptr<float>(),
        bundled_tensor.numel(),
        rtol,
        atol);
  } else if (bundled_tensor.scalar_type() == ScalarType::Double) {
    return data_is_close<double>(
        bundled_tensor.const_data_ptr<double>(),
        method_output_tensor.const_data_ptr<double>(),
        bundled_tensor.numel(),
        rtol,
        atol);
  } else if (bundled_tensor.scalar_type() == ScalarType::Half) {
    return data_is_close_half(
        bundled_tensor.const_data_ptr<Half>(),
        method_output_tensor.const_data_ptr<Half>(),
        bundled_tensor.numel(),
        rtol,
        atol);
  } else {
    // Non-floating-point types can be compared bitwise.
    return memcmp(
               bundled_tensor.const_data_ptr(),
               method_output_tensor.const_data_ptr(),
               bundled_tensor.nbytes()) == 0;
  }
}

Result<bundled_program_flatbuffer::BundledMethodTestSuite*>
get_method_test_suite(
    const bundled_program_flatbuffer::BundledProgram* bundled_program,
    Method& method) {
  const char* method_name = method.method_meta().name();
  auto method_test_suites = bundled_program->method_test_suites();
  for (size_t i = 0; i < method_test_suites->size(); i++) {
    auto m_test = method_test_suites->GetMutableObject(i);
    if (std::strcmp(m_test->method_name()->c_str(), method_name) == 0) {
      return m_test;
    }
  }
  ET_LOG(Error, "No method named '%s' in given bundled program", method_name);
  return Error::InvalidArgument;
}

} // namespace

// Load testset_idx-th bundled data into the Method
ET_NODISCARD Error load_bundled_input(
    Method& method,
    SerializedBundledProgram* bundled_program_ptr,
    size_t testset_idx) {
  ET_CHECK_OR_RETURN_ERROR(
      bundled_program_flatbuffer::BundledProgramBufferHasIdentifier(
          bundled_program_ptr),
      NotSupported,
      "The input buffer should be a bundled program.");

  auto method_test = get_method_test_suite(
      bundled_program_flatbuffer::GetBundledProgram(bundled_program_ptr),
      method);

  if (!method_test.ok()) {
    return method_test.error();
  }
  auto test_cases = method_test.get()->test_cases();
  ET_CHECK_OR_RETURN_ERROR(
      testset_idx < test_cases->size(),
      InvalidArgument,
      "testset_idx %zu is out of range [0, %u]",
      testset_idx,
      test_cases->size());
  auto bundled_inputs =
      test_cases->Get(static_cast<flatbuffers::uoffset_t>(testset_idx))
          ->inputs();

  for (size_t input_idx = 0; input_idx < method.inputs_size(); input_idx++) {
    auto bundled_input = bundled_inputs->GetMutableObject(input_idx);

    // The EValue variable will contain the info set to input_idx Method input.
    EValue e_input;

    // Status for set_input function in this scope.
    Error status;

    // Set e_input with bundled_input based on different types.
    switch (bundled_input->val_type()) {
      case bundled_program_flatbuffer::ValueUnion::NONE:
        status = method.set_input(EValue(), input_idx);
        break;
      case bundled_program_flatbuffer::ValueUnion::Tensor: {
        auto bundled_input_tensor =
            static_cast<bundled_program_flatbuffer::Tensor*>(
                bundled_input->mutable_val());

#ifdef USE_ATEN_LIB
        Tensor t = tensor_like(bundled_input_tensor);
#else // !USE_ATEN_LIB
        TensorImpl impl = impl_like(bundled_input_tensor);
        Tensor t = Tensor(&impl);
#endif
        // Use t to create EValue as Method's input.
        e_input = EValue(t);
        // Setting input like this is safe because the `set_input` function only
        // copies the underlying data blob of TensorImpl impl into the method,
        // not the pointer of impl, Tensor t or even the Evalue e_input. So
        // their lifetime will not impact the safety. Also there's a specific
        // memory space with enough lifetime holding the underlying data blob,
        // so the lifetime of the data blob is not an issue.
        status = method.set_input(e_input, input_idx);
        break;
      }
      case bundled_program_flatbuffer::ValueUnion::Int: {
        auto bundled_input_int = bundled_input->val_as_Int();
        e_input = EValue(bundled_input_int->int_val());
        status = method.set_input(e_input, input_idx);
        break;
      }
      case bundled_program_flatbuffer::ValueUnion::Double: {
        auto bundled_input_int = bundled_input->val_as_Double();
        e_input = EValue(bundled_input_int->double_val());
        status = method.set_input(e_input, input_idx);
        break;
      }
      case bundled_program_flatbuffer::ValueUnion::Bool: {
        auto bundled_input_int = bundled_input->val_as_Bool();
        e_input = EValue(bundled_input_int->bool_val());
        status = method.set_input(e_input, input_idx);
        break;
      }
      default: {
        ET_CHECK_OR_RETURN_ERROR(
            false,
            NotSupported,
            "Data type %hhu not supported",
            static_cast<uint8_t>(bundled_input->val_type()));
      }
    }

    ET_CHECK_OR_RETURN_ERROR(
        status == Error::Ok,
        NotSupported,
        "set_input failed during load bundled inputs with status 0%" PRIx32,
        static_cast<uint32_t>(status));
  }

  ::executorch::ET_RUNTIME_NAMESPACE::internal::
      event_tracer_set_bundled_input_index(
          method.get_event_tracer(), testset_idx);

  return Error::Ok;
}

ET_NODISCARD ErrorStats compute_method_output_error_stats(
    Method& method,
    SerializedBundledProgram* bundled_program_ptr,
    size_t testset_idx) {
  if (!bundled_program_flatbuffer::BundledProgramBufferHasIdentifier(
          bundled_program_ptr)) {
    // The input buffer should be a bundled program.
    return {Error::InvalidArgument, 0, 0, 0, 0};
  }

  auto method_test = get_method_test_suite(
      bundled_program_flatbuffer::GetBundledProgram(bundled_program_ptr),
      method);

  if (!method_test.ok()) {
    return {method_test.error(), 0, 0, 0, 0};
  }

  auto test_cases = method_test.get()->test_cases();

  if (testset_idx >= test_cases->size()) {
    return {Error::InvalidArgument, 0, 0, 0, 0};
  }
  auto bundled_expected_outputs =
      test_cases->Get(static_cast<flatbuffers::uoffset_t>(testset_idx))
          ->expected_outputs();

  if (bundled_expected_outputs->size() == 0) {
    ET_LOG(
        Error,
        "No bundled expected outputs, so we can't verify the method outputs.");
    return {Error::InvalidArgument, 0, 0, 0, 0};
  }

  double sum_abs = 0.0, max_abs = 0.0;
  double sum_rel = 0.0, max_rel = 0.0;

  int64_t total_elems = 0;

  for (size_t output_idx = 0; output_idx < method.outputs_size();
       output_idx++) {
    auto bundled_expected_output =
        bundled_expected_outputs->GetMutableObject(output_idx);
    auto method_output = method.get_output(output_idx);
    switch (bundled_expected_output->val_type()) {
      case bundled_program_flatbuffer::ValueUnion::Tensor: {
        auto bundled_expected_output_tensor =
            static_cast<bundled_program_flatbuffer::Tensor*>(
                bundled_expected_output->mutable_val());
        const auto method_output_tensor = method_output.toTensor();

#ifdef USE_ATEN_LIB
        Tensor expected = tensor_like(bundled_expected_output_tensor);
#else // !USE_ATEN_LIB
        TensorImpl impl = impl_like(bundled_expected_output_tensor);
        Tensor expected = Tensor(&impl);
#endif
        int64_t nelem = expected.numel();
        ErrorStats output_stats =
            compute_tensor_error_stats(method_output_tensor, expected);
        if (output_stats.status != Error::Ok) {
          return output_stats;
        }
        sum_abs += output_stats.mean_abs_error * nelem;
        max_abs = std::max(max_abs, output_stats.max_abs_error);
        sum_rel += output_stats.mean_relative_error * nelem;
        max_rel = std::max(max_rel, output_stats.max_relative_error);
        total_elems += nelem;
        break;
      }
      default: {
        ET_LOG(
            Error,
            "Data type %hhd not supported",
            static_cast<uint8_t>(bundled_expected_output->val_type()));
        return {Error::NotSupported, 0, 0, 0, 0};
      }
    }
  }

  if (total_elems == 0) {
    return {Error::Ok, 0, 0, 0, 0};
  }
  return {
      Error::Ok,
      sum_abs / total_elems,
      max_abs,
      sum_rel / total_elems,
      max_rel};
}

ET_NODISCARD ErrorStats compute_tensor_error_stats(
    const Tensor& method_output,
    const Tensor& expected_output) {
  if (method_output.sizes() != expected_output.sizes()) {
    ET_LOG(Error, "Tensor size mismatch");
    return {Error::InvalidArgument, 0, 0, 0, 0};
  }
  if (method_output.scalar_type() != expected_output.scalar_type()) {
    ET_LOG(Error, "Tensor dtype mismatch");
    return {Error::InvalidArgument, 0, 0, 0, 0};
  }
  if (!have_compatible_dense_layouts(method_output, expected_output)) {
    ET_LOG(Error, "Tensor layouts must be dense and compatible");
    return {Error::InvalidArgument, 0, 0, 0, 0};
  }

  switch (method_output.scalar_type()) {
    case ScalarType::Float:
      return compute_error_stats<float>(method_output, expected_output);
    case ScalarType::Half:
      return compute_error_stats<Half>(method_output, expected_output);
    case ScalarType::Char:
      return compute_error_stats<int8_t>(method_output, expected_output);
    case ScalarType::Short:
      return compute_error_stats<int16_t>(method_output, expected_output);
    case ScalarType::Int:
      return compute_error_stats<int32_t>(method_output, expected_output);
    default:
      ET_LOG(
          Error,
          "Tensor dtype %hhd not supported for error statistics",
          static_cast<uint8_t>(method_output.scalar_type()));
      return {Error::NotSupported, 0, 0, 0, 0};
  }
}

ET_NODISCARD Error verify_method_outputs(
    Method& method,
    SerializedBundledProgram* bundled_program_ptr,
    size_t testset_idx,
    double rtol,
    double atol) {
  ET_CHECK_OR_RETURN_ERROR(
      bundled_program_flatbuffer::BundledProgramBufferHasIdentifier(
          bundled_program_ptr),
      NotSupported,
      "The input buffer should be a bundled program.");

  auto method_test = get_method_test_suite(
      bundled_program_flatbuffer::GetBundledProgram(bundled_program_ptr),
      method);

  if (!method_test.ok()) {
    return method_test.error();
  }

  auto test_cases = method_test.get()->test_cases();
  ET_CHECK_OR_RETURN_ERROR(
      testset_idx < test_cases->size(),
      InvalidArgument,
      "testset_idx %zu is out of range [0, %u]",
      testset_idx,
      test_cases->size());
  auto bundled_expected_outputs =
      test_cases->Get(static_cast<flatbuffers::uoffset_t>(testset_idx))
          ->expected_outputs();

  if (bundled_expected_outputs->size() == 0) {
    // No bundled expected outputs, so we can't verify the method outputs.
    return Error::NotSupported;
  }

  for (size_t output_idx = 0; output_idx < method.outputs_size();
       output_idx++) {
    auto bundled_expected_output =
        bundled_expected_outputs->GetMutableObject(output_idx);
    auto method_output = method.get_output(output_idx);
    switch (bundled_expected_output->val_type()) {
      case bundled_program_flatbuffer::ValueUnion::Tensor: {
        auto bundled_expected_output_tensor =
            static_cast<bundled_program_flatbuffer::Tensor*>(
                bundled_expected_output->mutable_val());
        const auto method_output_tensor = method_output.toTensor();

#ifdef USE_ATEN_LIB
        Tensor t = tensor_like(bundled_expected_output_tensor);
#else // !USE_ATEN_LIB
        TensorImpl impl = impl_like(bundled_expected_output_tensor);
        Tensor t = Tensor(&impl);
#endif
        ET_CHECK_OR_RETURN_ERROR(
            tensors_are_close(t, method_output_tensor, rtol, atol),
            NotFound, // maybe some new error tag?
            "Method's output data mismatched the expected one.");
        break;
      }
      default: {
        ET_CHECK_OR_RETURN_ERROR(
            false,
            NotSupported,
            "Data type %hhd not supported",
            static_cast<uint8_t>(bundled_expected_output->val_type()));
      }
    }
  }

  return Error::Ok;
}

ET_NODISCARD Error get_program_data(
    void* file_data,
    size_t file_data_len,
    const void** out_program_data,
    size_t* out_program_data_len) {
  if (is_bundled_program(file_data, file_data_len)) {
    auto program_bundled =
        bundled_program_flatbuffer::GetBundledProgram(file_data);
    *out_program_data = program_bundled->program()->data();
    *out_program_data_len = program_bundled->program()->size();
  } else {
    ET_LOG(
        Error,
        "Unrecognized bundled program flatbuffer identifier '%.4s'",
        flatbuffers::GetBufferIdentifier(file_data));
    return Error::NotSupported;
  }
  return Error::Ok;
}

bool is_bundled_program(void* file_data, ET_UNUSED size_t file_data_len) {
  // Even though the flatbuffer API doesn't accept a length, it's important to
  // require one so that we could change the internal representation, or use a
  // future API that does require a length.
  return bundled_program_flatbuffer::BundledProgramBufferHasIdentifier(
      file_data);
}

} // namespace BUNDLED_PROGRAM_NAMESPACE
} // namespace executorch
