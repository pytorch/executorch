/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/xnnpack/runtime/profiling/XNNProfiler.h>

#ifdef ET_EVENT_TRACER_ENABLED
#include "src/xnnpack/datatype.h" // @manual
#include "src/xnnpack/subgraph.h" // @manual

#include <cctype>
#include <utility>
#endif

namespace executorch::backends::xnnpack::delegate::profiling {

using executorch::runtime::Error;

#ifdef ET_EVENT_TRACER_ENABLED
namespace {

Error append_tensors(
    xnn_runtime_t runtime,
    const uint32_t* ids,
    uint32_t count,
    std::string& text) {
  text += '[';
  for (uint32_t index = 0; index < count; ++index) {
    if (index) {
      text += ',';
    }
    const auto id = ids[index];
    if (id == XNN_INVALID_VALUE_ID) {
      text += "null";
      continue;
    }
    ET_CHECK_OR_RETURN_ERROR(
        id < runtime->num_values, Internal, "Invalid XNNPACK value ID %u", id);
    const auto& value = runtime->values[id];
    ET_CHECK_OR_RETURN_ERROR(
        value.type != xnn_value_type_invalid &&
            value.shape.num_dims <= XNN_MAX_TENSOR_DIMS,
        Internal,
        "Invalid XNNPACK runtime tensor %u",
        id);
    std::string datatype = xnn_datatype_to_string(value.datatype);
    for (auto& character : datatype) {
      character = static_cast<char>(
          std::tolower(static_cast<unsigned char>(character)));
    }
    text += "{\"value_id\":" + std::to_string(id) + ",\"shape\":[";
    for (size_t dim = 0; dim < value.shape.num_dims; ++dim) {
      text += (dim ? "," : "") + std::to_string(value.shape.dim[dim]);
    }
    text +=
        "],\"datatype\":" + std::to_string(static_cast<int>(value.datatype)) +
        ",\"datatype_name\":\"" + datatype + "\"}";
  }
  text += ']';
  return Error::Ok;
}

} // namespace
#endif

Error XNNProfiler::refresh_operator_metadata(bool enabled) {
#if defined(ET_EVENT_TRACER_ENABLED) || defined(ENABLE_XNNPACK_PROFILING)
  op_metadata_.clear();
#endif
  if (!enabled) {
    return Error::Ok;
  }
#ifdef ET_EVENT_TRACER_ENABLED
  ET_CHECK_OR_RETURN_ERROR(
      state_ != XNNProfilerState::Uninitialized,
      InvalidState,
      "XNNProfiler must be initialized before collecting tensor metadata");
  std::vector<std::string> metadata;
  metadata.reserve(op_count_);
  for (size_t index = 0; index < runtime_->num_ops; ++index) {
    const auto& op = runtime_->opdata[index];
    // Match xnn_get_runtime_profiling_info's filtering and ordering. Each
    // profiling entry may aggregate several operator_objects of one opdata.
    if (op.operator_objects[0] == nullptr) {
      continue;
    }
    ET_CHECK_OR_RETURN_ERROR(
        op.num_inputs <= XNN_MAX_INPUTS && op.num_outputs <= XNN_MAX_OUTPUTS,
        Internal,
        "Invalid XNNPACK operator input/output count");
    std::string text =
        "{\"schema\":\"executorch.xnnpack.operator\",\"schema_version\":1,"
        "\"operator_id\":" +
        std::to_string(op.id) + ",\"runtime_index\":" + std::to_string(index) +
        ",\"inputs\":";
    ET_CHECK_OK_OR_RETURN_ERROR(
        append_tensors(runtime_, op.inputs, op.num_inputs, text));
    text += ",\"outputs\":";
    ET_CHECK_OK_OR_RETURN_ERROR(
        append_tensors(runtime_, op.outputs, op.num_outputs, text));
    text += '}';
    metadata.push_back(std::move(text));
  }
  return set_operator_metadata(std::move(metadata));
#else
  return Error::NotSupported;
#endif
}

} // namespace executorch::backends::xnnpack::delegate::profiling
