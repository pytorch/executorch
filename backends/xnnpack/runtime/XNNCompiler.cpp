/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/xnnpack/runtime/XNNCompiler.h>
#include <executorch/backends/xnnpack/runtime/XNNHeader.h>
#include <executorch/backends/xnnpack/serialization/schema_generated.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/executor/pte_data_map.h>
#include <xnnpack.h>
#include <cinttypes>
#include <cstdio>
#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#pragma clang diagnostic ignored "-Wmissing-prototypes"
#pragma clang diagnostic ignored "-Wglobal-constructors"

namespace executorch {
namespace backends {
namespace xnnpack {
namespace delegate {

using executorch::ET_RUNTIME_NAMESPACE::NamedDataMap;
using executorch::runtime::Error;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Result;

/*
 * Provide compile-time allocation.
 */
class CompileAllocator {
 public:
  /*
   * Allocate memory which will be automatically freed at the end
   * of the compilation process.
   */
  void* allocateTemporary(size_t size) {
    auto mem = new uint8_t[size];
    temporaries_.emplace_back(mem);
    return mem;
  }

 private:
  std::vector<std::unique_ptr<uint8_t[]>> temporaries_;
};

// Flatbuffer types
using ValuePtr = const fb_xnnpack::XValue*;
using NodePtr = const fb_xnnpack::XNode*;
using GraphPtr = const fb_xnnpack::XNNGraph*;
using ConstantDataOffsetPtr = const fb_xnnpack::ConstantDataOffset*;
using DataType = fb_xnnpack::XNNDatatype;

// Type for define node function. This is the function signature
// for any function that takes in a flatbuffer node and defines it
// into our xnn_subgraph
using DefineNodeFunc = Error (*)(
    xnn_subgraph_t,
    const std::unordered_map<uint32_t, uint32_t>&,
    NodePtr,
    const fb_xnnpack::XNNGraph*) noexcept;

/*
Convert a tensor from fp32 to bf16.
*/
void convertF32TensorToBF16(
    const float* f32_data,
    uint16_t* bf16_data_out,
    size_t numel) {
  for (auto i = 0u; i < numel; i++) {
    // Adjust the f32 value such that it rounds properly after truncation.
    // Constant factor scales 1+2^-8 to 1+2e-7.
    float f32_adjusted = f32_data[i] * 1.00389105f;
    uint32_t f32_bits;
    memcpy(&f32_bits, &f32_adjusted, sizeof(float));
    bf16_data_out[i] = static_cast<uint16_t>(f32_bits >> 16);
  }
}

/*
Gets the output min and output max for a given node operator
*/
std::pair<float, float> getOutputMinMax(const NodePtr node) noexcept {
  float output_min = -std::numeric_limits<float>::infinity();
  float output_max = std::numeric_limits<float>::infinity();
  auto output_min_max = node->output_min_max();
  if (output_min_max != nullptr) {
    output_min = output_min_max->output_min();
    output_max = output_min_max->output_max();
  }

  return {output_min, output_max};
}

/*
Converts flatbuffer xnn data type to xnnpack data type
*/
xnn_datatype getDataType(const DataType& data_type) {
  switch (data_type) {
    case DataType::xnn_datatype_fp32:
      return xnn_datatype::xnn_datatype_fp32;
    case DataType::xnn_datatype_fp16:
      return xnn_datatype::xnn_datatype_fp16;
    case DataType::xnn_datatype_qint8:
      return xnn_datatype::xnn_datatype_qint8;
    case DataType::xnn_datatype_quint8:
      return xnn_datatype::xnn_datatype_quint8;
    case DataType::xnn_datatype_qint32:
      return xnn_datatype::xnn_datatype_qint32;
    case DataType::xnn_datatype_qcint8:
      return xnn_datatype::xnn_datatype_qcint8;
    case DataType::xnn_datatype_qcint32:
      return xnn_datatype::xnn_datatype_qcint32;
    case DataType::xnn_datatype_qcint4:
      return xnn_datatype::xnn_datatype_qcint4;
    case DataType::xnn_datatype_qdint8:
      return xnn_datatype::xnn_datatype_qdint8;
    case DataType::xnn_datatype_qbint4:
      return xnn_datatype::xnn_datatype_qbint4;
    case DataType::xnn_datatype_qpint8:
      return xnn_datatype::xnn_datatype_qpint8;
    case DataType::xnn_datatype_int32:
      return xnn_datatype::xnn_datatype_int32;
    case DataType::xnn_datatype_pfp32:
      return xnn_datatype::xnn_datatype_pfp32;
    case DataType::xnn_datatype_bf16:
      return xnn_datatype::xnn_datatype_bf16;
    default:
      return xnn_datatype::xnn_datatype_invalid;
  }
}

bool isQuantizedDataType(const xnn_datatype data_type) {
  switch (data_type) {
    case xnn_datatype::xnn_datatype_qint8:
    case xnn_datatype::xnn_datatype_quint8:
    case xnn_datatype::xnn_datatype_qint32:
    case xnn_datatype::xnn_datatype_qcint8:
    case xnn_datatype::xnn_datatype_qcint32:
    case xnn_datatype::xnn_datatype_qcint4:
    case xnn_datatype::xnn_datatype_qdint8:
      return true;
    default:
      return false;
  }
}

/**
Converts dims from uint32 to size_t. Takes in a flatbuffer vector
of uint32_t and returns a std::vector of size_t. XNNPACK takes in
dims of size_t* but tensor shape is serialized in flatbuffer as
int32_t. As a result, we need to static cast the shapes to size_t
*/
template <typename T = size_t>
std::vector<T> flatbufferDimsToVector(
    const flatbuffers::Vector<uint32_t>* fb_dims) {
  std::vector<T> dims_data;
  dims_data.reserve(fb_dims->size());
  for (auto fb_dim : *fb_dims) {
    dims_data.push_back(static_cast<T>(fb_dim));
  }
  return dims_data;
}

/*
Hex FNV-1a of a byte range, for naming quantization parameters in the weights
cache. The hash is part of the cache entry's name, so a collision between two
parameter sets would hand one kernel the other's packing: 64 bits keep that
negligible for the few thousand tensors of a program, and nothing here needs
to resist a deliberate collision.
*/
std::string hashBytesHex(const void* data, size_t size) {
  const uint8_t* bytes = static_cast<const uint8_t*>(data);
  uint64_t hash = 1469598103934665603ULL;
  for (size_t i = 0; i < size; i++) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  char out[17];
  snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(hash));
  return std::string(out);
}

/*
Name of a constant_data entry, empty for constant_buffer entries and entries
without a name.
*/
std::string constantDataName(GraphPtr flatbuffer_graph, uint32_t buffer_idx) {
  auto* cd = flatbuffer_graph->constant_data();
  if (cd == nullptr || buffer_idx >= cd->size()) {
    return "";
  }
  ConstantDataOffsetPtr entry = cd->Get(buffer_idx);
  if (entry == nullptr || entry->named_key() == nullptr) {
    return "";
  }
  return entry->named_key()->str();
}

/*
Identifies the scales of a quantized kernel for its weights-cache qualifier.
The exporter names a scale buffer after the sha256 of its bytes, so the name
identifies the content without reading it; only inline scales are hashed here.
`scales`/`scales_size` are the bytes handed to XNNPACK.
*/
std::string scaleIdentity(
    GraphPtr flatbuffer_graph,
    uint32_t scale_buffer_idx,
    const void* scales,
    size_t scales_size) {
  std::string name = constantDataName(flatbuffer_graph, scale_buffer_idx);
  return name.empty() ? hashBytesHex(scales, scales_size) : name;
}

/*
The part of a quantized kernel's weights-cache qualifier that comes from the
kernel itself: its serialized datatype and shape, which the content hash in
its name does not cover, and the quantization parameters XNNPACK packs
together with it.

The qualifier, this part with packingGeometry and activationQuantSuffix
below, is part of the entry names in the cache file. Any change to its format
needs a kCacheVersion bump in XNNWeightsCache.h: a file written by the previous
format would still load, and every quantized kernel would then miss and re-pack
to heap on each launch.
*/
std::string quantizedKernelQualifier(
    const char* kind,
    const fb_xnnpack::XNNTensorValue* tensor_value,
    const std::vector<size_t>& dims,
    const std::string& scales,
    const std::string& extra) {
  std::string qualifier = std::string("|") + kind + ":" +
      std::to_string(static_cast<int>(tensor_value->datatype())) + ":";
  for (size_t i = 0; i < dims.size(); i++) {
    qualifier += (i == 0 ? "" : "x") + std::to_string(dims[i]);
  }
  return qualifier + ":" + scales + ":" + extra;
}

/*
Per-compile state for weights-cache naming. XNNPACK packs a quantized
kernel together with its requantization scales (input scale * kernel scale
/ output scale), so the packed bytes depend on the activation quantization
of the node that consumes the kernel, not only on the kernel's bytes. The
kernel's cache name is qualified with the kernel's own quantization and
those parameters, in one go per consuming node: the cache keys packed data
by the kernel pointer alone, so a kernel whose consumers disagree on the
qualifier gets a separate unnamed packing per node, and the cache can only
tell them apart when each node reports its full qualifier.
*/
struct KernelNaming {
  const void* data = nullptr;
  std::string qualifier;
};
struct CacheNamingContext {
  XNNWeightsCache* weights_cache = nullptr;
  bool use_weight_cache = false;
  // serialized value id -> constant data pointer and the qualifier from the
  // value's own quantization (set while defining tensors)
  std::unordered_map<uint32_t, KernelNaming> value_data;
  // serialized value id -> value (for quantization parameters)
  std::unordered_map<uint32_t, const fb_xnnpack::XValue*> values;
};

std::string activationQuantSuffix(const fb_xnnpack::XValue* value) {
  if (value == nullptr ||
      value->xvalue_union_type() !=
          fb_xnnpack::XValueUnion::XNNQuantizedTensorValue) {
    return "f";
  }
  auto q = value->xvalue_union_as_XNNQuantizedTensorValue();
  switch (q->quant_params_type()) {
    case fb_xnnpack::XNNQuantParams::PerTensorQuant: {
      auto p = q->quant_params_as_PerTensorQuant();
      const float scale = p->scale();
      return hashBytesHex(&scale, sizeof(scale)) + ":" +
          std::to_string(p->zero_point());
    }
    case fb_xnnpack::XNNQuantParams::PerTokenDynamicQuant:
      return "dyn";
    default:
      return "q";
  }
}

void qualifyPackedKernel(
    const CacheNamingContext& ctx,
    uint32_t filter_id,
    uint32_t input_id,
    uint32_t output_id,
    const std::string& geometry) {
  auto data = ctx.value_data.find(filter_id);
  auto filter = ctx.values.find(filter_id);
  if (data == ctx.value_data.end() || filter == ctx.values.end() ||
      filter->second->xvalue_union_type() !=
          fb_xnnpack::XValueUnion::XNNQuantizedTensorValue) {
    return;
  }
  auto in = ctx.values.find(input_id);
  auto out = ctx.values.find(output_id);
  std::string suffix = data->second.qualifier + geometry + "|io:" +
      activationQuantSuffix(in == ctx.values.end() ? nullptr : in->second) +
      "/" +
      activationQuantSuffix(out == ctx.values.end() ? nullptr : out->second);
  ctx.weights_cache->qualify_unpacked_name(data->second.data, suffix);
}

struct PackingNodeIds {
  uint32_t filter_id;
  uint32_t bias_id;
  uint32_t input_id;
  uint32_t output_id;
  std::string geometry;
};

/*
What the packing of a convolution kernel depends on besides the kernel's bytes,
shape and quantization. The grouping is not recoverable from the kernel's
shape, and XNNPACK's cache seed XORs groups with the channels per group, so it
does not tell exchanged values apart. A transposed convolution orders its
packed weights by both strides, which the seed does not cover at all.
*/
template <typename ConvNode>
std::string packingGeometry(const ConvNode* n, bool with_strides) {
  std::string geometry = "|g:" + std::to_string(n->groups()) + ":" +
      std::to_string(n->group_input_channels()) + ":" +
      std::to_string(n->group_output_channels());
  if (with_strides) {
    geometry += "|s:" + std::to_string(n->subsampling_height()) + "x" +
        std::to_string(n->subsampling_width());
  }
  return geometry;
}

/*
Serialized ids of a node whose filter and bias XNNPACK copies into its own
packed storage while the runtime is created; nullopt for every other node,
whose constants are referenced by raw pointer for the lifetime of the runtime.
*/
std::optional<PackingNodeIds> getPackingNodeIds(NodePtr node) {
  // Deliberately an if-chain rather than a switch: XNodeUnion has ~50
  // enumerators and -Wswitch-enum requires every one of them to be listed.
  auto type = node->xnode_union_type();
  if (type == fb_xnnpack::XNodeUnion::XNNFullyConnected) {
    auto n = node->xnode_union_as_XNNFullyConnected();
    return PackingNodeIds{
        n->filter_id(), n->bias_id(), n->input1_id(), n->output_id(), ""};
  }
  if (type == fb_xnnpack::XNodeUnion::XNNConv2d) {
    auto n = node->xnode_union_as_XNNConv2d();
    return PackingNodeIds{
        n->filter_id(),
        n->bias_id(),
        n->input1_id(),
        n->output_id(),
        packingGeometry(n, false)};
  }
  if (type == fb_xnnpack::XNodeUnion::XNNDepthwiseConv2d) {
    auto n = node->xnode_union_as_XNNDepthwiseConv2d();
    return PackingNodeIds{
        n->filter_id(),
        n->bias_id(),
        n->input1_id(),
        n->output_id(),
        packingGeometry(n, false)};
  }
  if (type == fb_xnnpack::XNodeUnion::XNNConvTranspose2d) {
    auto n = node->xnode_union_as_XNNConvTranspose2d();
    return PackingNodeIds{
        n->filter_id(),
        n->bias_id(),
        n->input1_id(),
        n->output_id(),
        packingGeometry(n, true)};
  }
  return std::nullopt;
}

/*
Qualifies the cache name of the node's kernel with the kernel's own qualifier,
the node's packing geometry and its input and output activation quantization,
when the node packs a quantized constant the cache loaded.
*/
void qualifyPackedNodeKernel(const CacheNamingContext& ctx, NodePtr node) {
  if (!ctx.use_weight_cache || ctx.weights_cache == nullptr) {
    return;
  }
  if (auto ids = getPackingNodeIds(node)) {
    qualifyPackedKernel(
        ctx, ids->filter_id, ids->input_id, ids->output_id, ids->geometry);
  }
}

/**
Gets the constant data pointer associated with the given tensor value.
Obtaining the constant data pointer can either be from within the flatbuffer
payload (deprecated) or via offsets to the constant_data_ptr.

Failures are returned as an Error, and the successful value may be nullptr
when the tensor has no associated constant data.
*/
Result<const uint8_t*> getConstantDataPtr(
    uint32_t buffer_idx,
    GraphPtr flatbuffer_graph,
    const uint8_t* constant_data_ptr,
    uint64_t constant_data_size,
    const NamedDataMap* named_data_map,
    std::vector<FreeableBuffer>& freeable_buffers,
    XNNWeightsCache* weights_cache,
    bool use_weight_cache) {
  if (buffer_idx) {
    if (!constant_data_ptr) {
      // TODO(T172265611): Remove constant_buffer in flatbuffer path after BC
      // window
      auto* cb = flatbuffer_graph->constant_buffer();
      ET_CHECK_OR_RETURN_ERROR(
          cb != nullptr, InvalidProgram, "constant_buffer is null");
      ET_CHECK_OR_RETURN_ERROR(
          buffer_idx < cb->size(),
          InvalidProgram,
          "buffer_idx %u out of bounds for constant_buffer of size %u",
          buffer_idx,
          cb->size());
      auto* buffer_entry = (*cb)[buffer_idx];
      ET_CHECK_OR_RETURN_ERROR(
          buffer_entry != nullptr && buffer_entry->storage() != nullptr,
          InvalidProgram,
          "Null constant_buffer entry at buffer_idx %u",
          buffer_idx);
      return buffer_entry->storage()->data();
    } else {
      auto* cd = flatbuffer_graph->constant_data();
      ET_CHECK_OR_RETURN_ERROR(
          cd != nullptr, InvalidProgram, "constant_data is null");
      ET_CHECK_OR_RETURN_ERROR(
          buffer_idx < cd->size(),
          InvalidProgram,
          "buffer_idx %u out of bounds for constant_data of size %u",
          buffer_idx,
          cd->size());
      ConstantDataOffsetPtr constant_data_offset = cd->Get(buffer_idx);
      ET_CHECK_OR_RETURN_ERROR(
          constant_data_offset != nullptr,
          InvalidProgram,
          "Null constant_data entry at buffer_idx %u",
          buffer_idx);
      uint64_t offset = constant_data_offset->offset();
      uint64_t entry_size = constant_data_offset->size();
      bool has_named_key = flatbuffers::IsFieldPresent(
          constant_data_offset, fb_xnnpack::ConstantDataOffset::VT_NAMED_KEY);
      // If there is no tensor name
      if (!has_named_key) {
        ET_CHECK_OR_RETURN_ERROR(
            offset <= constant_data_size &&
                entry_size <= constant_data_size - offset,
            InvalidProgram,
            "ConstantDataOffset {offset=%" PRIu64 ", size=%" PRIu64
            "} out of bounds for constant_data region of size %" PRIu64,
            offset,
            entry_size,
            constant_data_size);
        return constant_data_ptr + offset;
      } else {
        ET_CHECK_OR_RETURN_ERROR(
            constant_data_offset->named_key() != nullptr,
            InvalidProgram,
            "Named key is null");
        const std::string& data_name = constant_data_offset->named_key()->str();
        if (use_weight_cache) {
          Result<const uint8_t*> data_ptr =
              weights_cache->load_unpacked_data(data_name);
          if (!data_ptr.ok()) {
            ET_LOG(Error, "Failed to load weights from cache");
            return data_ptr.error();
          }
          return data_ptr.get();
        } else {
          Result<FreeableBuffer> buffer =
              named_data_map->get_data(data_name.c_str());
          if (!buffer.ok()) {
            ET_LOG(
                Error,
                "Failed to get constant data for key %s from named_data_map. Error code: %u",
                data_name.c_str(),
                static_cast<uint32_t>(buffer.error()));
            return buffer.error();
          }
          const uint8_t* data_ptr =
              static_cast<const uint8_t*>(buffer.get().data());
          freeable_buffers.push_back(std::move(buffer.get()));
          return data_ptr;
        }
      }
    }
  }

  return nullptr;
}

Result<const uint8_t*> getConstantDataPtr(
    const fb_xnnpack::XNNTensorValue* tensor_value,
    GraphPtr flatbuffer_graph,
    const uint8_t* constant_data_ptr,
    uint64_t constant_data_size,
    const NamedDataMap* named_data_map,
    std::vector<FreeableBuffer>& freeable_buffers,
    XNNWeightsCache* weights_cache,
    bool use_weight_cache) {
  return getConstantDataPtr(
      tensor_value->constant_buffer_idx(),
      flatbuffer_graph,
      constant_data_ptr,
      constant_data_size,
      named_data_map,
      freeable_buffers,
      weights_cache,
      use_weight_cache);
}

/**
Define serialized tensor value into
the subgraph. While also keeping track of the remapped ids from
the serialized id to the newly generated id.
*/
Error defineTensor(
    xnn_subgraph_t subgraph_ptr,
    std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    ValuePtr value,
    GraphPtr flatbuffer_graph,
    const uint8_t* constant_data_ptr,
    uint64_t constant_data_size,
    std::vector<uint32_t>& input_ids,
    std::vector<uint32_t>& output_ids,
    CompileAllocator& allocator,
    const NamedDataMap* named_data_map,
    std::vector<FreeableBuffer>& freeable_buffers,
    XNNWeightsCache* weights_cache,
    bool use_weight_cache,
    CacheNamingContext& cache_naming) {
  const fb_xnnpack::XNNTensorValue* tensor_value = nullptr;
  const fb_xnnpack::XNNQuantizedTensorValue* qtensor_value = nullptr;

  switch (value->xvalue_union_type()) {
    case fb_xnnpack::XValueUnion::XNNTensorValue: {
      tensor_value = value->xvalue_union_as_XNNTensorValue();
      break;
    }
    case fb_xnnpack::XValueUnion::XNNQuantizedTensorValue: {
      qtensor_value = value->xvalue_union_as_XNNQuantizedTensorValue();
      tensor_value = qtensor_value->tensor_value();
      break;
    }
    default: {
      ET_CHECK_OR_RETURN_ERROR(
          false,
          NotImplemented,
          "Unhandled value type: %s",
          fb_xnnpack::EnumNameXValueUnion(value->xvalue_union_type()));
    }
  }

  ET_CHECK_OR_RETURN_ERROR(
      tensor_value != nullptr, InvalidProgram, "Deserialized tensor is null");

  // Validate that tensor_value->flags() is a subset of the allowed flags.
  constexpr uint32_t kAllowedFlagsMask =
      XNN_VALUE_FLAG_EXTERNAL_INPUT | XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
  ET_CHECK_OR_RETURN_ERROR(
      (tensor_value->flags() & ~kAllowedFlagsMask) == 0,
      InvalidProgram,
      "Tensor value has unsupported flag bits 0x%x",
      tensor_value->flags());

  // Get tensor dims, here we need to use a vector in order to properly
  // convert the uint32_t* to size_t*. Scalar tensors (rank 0) are permitted
  // to have a null dims vector; in that case dims_data is empty.
  std::vector<size_t> dims_data;
  if (tensor_value->dims() != nullptr) {
    dims_data = flatbufferDimsToVector(tensor_value->dims());
  }

  // XNNPACK Id
  uint32_t id = XNN_INVALID_VALUE_ID;

  // Get Pointer to constant data from flatbuffer, if its non-constant
  // it is a nullptr
  auto buffer_result = getConstantDataPtr(
      tensor_value,
      flatbuffer_graph,
      constant_data_ptr,
      constant_data_size,
      named_data_map,
      freeable_buffers,
      weights_cache,
      use_weight_cache);
  if (!buffer_result.ok()) {
    return buffer_result.error();
  }
  const uint8_t* buffer_ptr = buffer_result.get();
  // weights-cache qualifier from a quantized kernel's own parameters
  std::string kernel_qualifier;

  xnn_status status;
  // The type we might have to convert to
  auto dq_datatype = getDataType(tensor_value->dq_datatype());

  if (dq_datatype != xnn_datatype::xnn_datatype_invalid) {
    if (dq_datatype != xnn_datatype::xnn_datatype_qint8) {
      ET_CHECK_OR_RETURN_ERROR(
          false,
          Internal,
          "Only int8_t is supported for dq_datatype for now, got: %d",
          dq_datatype);
    } else {
      ET_CHECK_OR_RETURN_ERROR(
          (tensor_value->flags() & XNN_VALUE_FLAG_EXTERNAL_INPUT),
          Internal,
          "Dynamic quantization of tensor is only allowed for the external input tensor value for now! got flags: %u",
          tensor_value->flags());
    }
  }

  if (qtensor_value == nullptr) {
    // FP32 tensor
    if (!isQuantizedDataType(dq_datatype)) {
      // Define non-quantied tensor
      status = xnn_define_tensor_value(
          /*subgraph=*/subgraph_ptr,
          /*datatype=*/getDataType(tensor_value->datatype()),
          /*num_dims=*/dims_data.size(),
          /*dims=*/dims_data.data(),
          /*data=*/buffer_ptr,
          /*external_id=*/tensor_value->external_id(),
          /*flags=*/tensor_value->flags(),
          /*id_out=*/&id);
    } else if (dq_datatype != xnn_datatype::xnn_datatype_invalid) {
      ET_CHECK_OR_RETURN_ERROR(
          isQuantizedDataType(dq_datatype),
          Internal,
          "Dynamic quantization can only produce supported quantized dtypes");
      ET_CHECK_OR_RETURN_ERROR(
          tensor_value->external_id() != XNN_INVALID_VALUE_ID,
          Internal,
          "Dynamic quantization can only work with external inputs for now, got an internal ID");
      ET_CHECK_OR_RETURN_ERROR(
          buffer_ptr == nullptr,
          Internal,
          "Dynamic quantization can only work with external inputs for now, got const data");

      switch (dq_datatype) {
        case xnn_datatype::xnn_datatype_qint8: {
          // HACK TO Maintain FC/BC for ASR this will be removed after 01/2024

          // When encountering a dynamically quantized tensor via dq_datatype,
          // which is the old flow for serializing dynamically quantized linear.
          // We replace the definition of a single tensor with a new dynamic
          // Quantization pattern. We change the pattern from:
          //     serialized_qd_input
          //           to
          // (fp32_input --> convert --> qdint8_input)

          status = xnn_define_dynamically_quantized_tensor_value(
              /*subgraph=*/subgraph_ptr,
              /*datatype=*/xnn_datatype_qdint8,
              /*num_dims=*/dims_data.size(),
              /*num_nonbatch_dims=*/1, // always do per token quantization
              /*dims=*/dims_data.data(),
              /*external_id=*/XNN_INVALID_VALUE_ID, // always internal value id
              /*flags=*/0, // this is netiher external input or output
              /*id_out=*/&id);

          // this is the FP16 or FP32 external value that is being dynamically
          // quantized
          uint32_t float_id;
          enum xnn_datatype fp_datatype = getDataType(tensor_value->datatype());
          status = xnn_define_tensor_value(
              /*subgraph=*/subgraph_ptr,
              /*datatype=*/fp_datatype,
              /*num_dims=*/dims_data.size(),
              /*dims=*/dims_data.data(),
              /*data=*/buffer_ptr,
              /*external_id=*/tensor_value->external_id(),
              /*flags=*/tensor_value->flags(),
              /*id_out=*/&float_id);

          // Define dynamic conversion from float to qdint8
          status = xnn_define_convert(
              /*subgraph=*/subgraph_ptr,
              /*input_id=*/float_id,
              /*output_id=*/id,
              /*flags=*/0);
          break;
        }
        default:
          ET_CHECK_OR_RETURN_ERROR(
              false,
              NotImplemented,
              "Unhandled Dyanmic Quantization dtype: %d",
              dq_datatype);
      }
    } else {
      ET_CHECK_OR_RETURN_ERROR(false, NotImplemented, "Unhandled fp32 tensor");
    }
  } else {
    // define tensor for quantized
    switch (qtensor_value->quant_params_type()) {
      case fb_xnnpack::XNNQuantParams::PerTensorQuant: {
        auto qparams = qtensor_value->quant_params_as_PerTensorQuant();
        ET_LOG(
            Debug,
            "define quant tensor (per tensor): buffer_ptr: %p, scale: %f, zp: %d\n",
            buffer_ptr,
            qparams->scale(),
            qparams->zero_point());
        status = xnn_define_quantized_tensor_value(
            /*subgraph=*/subgraph_ptr,
            /*datatype=*/getDataType(tensor_value->datatype()),
            /*zero_point=*/qparams->zero_point(),
            /*scale=*/qparams->scale(),
            /*num_dims=*/dims_data.size(),
            /*dims=*/dims_data.data(),
            /*data=*/buffer_ptr,
            /*external_id=*/tensor_value->external_id(),
            /*flags=*/tensor_value->flags(),
            /*id_out=*/&id);
        if (use_weight_cache) {
          const float scale_value = qparams->scale();
          kernel_qualifier = quantizedKernelQualifier(
              "pt",
              tensor_value,
              dims_data,
              hashBytesHex(&scale_value, sizeof(scale_value)),
              std::to_string(qparams->zero_point()));
        }
        break;
      }
      case fb_xnnpack::XNNQuantParams::PerChannelQuant: {
        auto qparams = qtensor_value->quant_params_as_PerChannelQuant();
        enum xnn_datatype dtype = getDataType(tensor_value->datatype());
        int32_t zero_point =
            (dtype == xnn_datatype::xnn_datatype_qcint4 ? 8 : 0);

        ET_LOG(
            Debug,
            "define quant tensor (per channel): buffer_ptr: %p, scale.numel(): %u, channel_dim: %u, dtype: %u, zero_point: %d\n",
            buffer_ptr,
            qparams->scale()->size(),
            qparams->channel_dim(),
            dtype,
            zero_point);

        const float* scale = qparams->scale()->data();
        uint32_t scale_numel = qparams->scale()->size();

        if (qparams->scale_buffer_idx() != 0) {
          auto scale_result = getConstantDataPtr(
              qparams->scale_buffer_idx(),
              flatbuffer_graph,
              constant_data_ptr,
              constant_data_size,
              named_data_map,
              freeable_buffers,
              weights_cache,
              use_weight_cache);
          if (!scale_result.ok()) {
            return scale_result.error();
          }
          scale = reinterpret_cast<const float*>(scale_result.get());
          ET_CHECK_OR_RETURN_ERROR(
              scale != nullptr, Internal, "Failed to load scale data.");
          scale_numel = qparams->num_scales();
        }
        ET_CHECK_OR_RETURN_ERROR(
            qparams->channel_dim() < dims_data.size(),
            InvalidProgram,
            "channel_dim %u out of range for a %zu-dimensional tensor",
            qparams->channel_dim(),
            dims_data.size());
        ET_CHECK_OR_RETURN_ERROR(
            scale_numel == dims_data[qparams->channel_dim()],
            InvalidProgram,
            "scale size %u != %zu channels along dim %u",
            scale_numel,
            dims_data[qparams->channel_dim()],
            qparams->channel_dim());
        status = xnn_define_channelwise_quantized_tensor_value_v2(
            /*subgraph=*/subgraph_ptr,
            /*datatype=*/dtype,
            /*zero_point=*/zero_point,
            /*scale=*/scale,
            /*num_dims=*/dims_data.size(),
            /*channel_dim*/ qparams->channel_dim(),
            /*dims=*/dims_data.data(),
            /*data=*/buffer_ptr,
            /*external_id=*/tensor_value->external_id(),
            /*flags=*/tensor_value->flags(),
            /*id_out=*/&id);
        if (use_weight_cache) {
          kernel_qualifier = quantizedKernelQualifier(
              "pc",
              tensor_value,
              dims_data,
              scaleIdentity(
                  flatbuffer_graph,
                  qparams->scale_buffer_idx(),
                  scale,
                  scale_numel * sizeof(float)),
              std::to_string(qparams->channel_dim()));
        }
        break;
      }
      case fb_xnnpack::XNNQuantParams::PerChannelGroupQuant: {
        xnn_datatype datatype = getDataType(tensor_value->datatype());
        ET_CHECK_OR_RETURN_ERROR(
            datatype == xnn_datatype::xnn_datatype_qbint4,
            Internal,
            "Unsupported datatype for per channel group quantization: %d",
            datatype);
        auto qparams = qtensor_value->quant_params_as_PerChannelGroupQuant();
        size_t group_size = qparams->group_size();
        size_t output_channels = tensor_value->dims()->Get(0);
        size_t input_channels = tensor_value->dims()->Get(1);

        const uint16_t* scale_data = nullptr;
        uint32_t scale_numel = 0;

        // Block scales are preferably serialized as bf16 but can also be
        // serialized as fp32 for backwards compatibility.
        if (qparams->scale_buffer_idx() != 0) {
          auto scale_data_result = getConstantDataPtr(
              qparams->scale_buffer_idx(),
              flatbuffer_graph,
              constant_data_ptr,
              constant_data_size,
              named_data_map,
              freeable_buffers,
              weights_cache,
              use_weight_cache);
          if (!scale_data_result.ok()) {
            return scale_data_result.error();
          }
          scale_data =
              reinterpret_cast<const uint16_t*>(scale_data_result.get());
          ET_CHECK_OR_RETURN_ERROR(
              scale_data != nullptr, Internal, "Failed to load scale data.");
          scale_numel = qparams->num_scales();
        } else {
          // Read fp32 scales, convert to bf16.
          auto conv_buffer = static_cast<uint16_t*>(allocator.allocateTemporary(
              qparams->scale()->size() * sizeof(uint16_t)));
          scale_numel = qparams->scale()->size();
          convertF32TensorToBF16(
              qparams->scale()->data(), conv_buffer, scale_numel);
          scale_data = conv_buffer;
        }

        ET_CHECK_OR_RETURN_ERROR(
            scale_numel == output_channels * input_channels / group_size,
            Internal,
            "scale size %zu != output channels %zu * group size %zu",
            static_cast<size_t>(scale_numel),
            output_channels,
            group_size);
        int32_t zero_point =
            (datatype == xnn_datatype::xnn_datatype_qbint4 ? 8 : 0);
        ET_LOG(
            Debug,
            "define quant tensor (per channel group): buffer_ptr: %p, scale.numel(): %u, channel_dim: %u, grpup_size: %zu, output_channels: %zu, dtype: %u, zero_point: %d, datatype: %d\n",
            buffer_ptr,
            scale_numel,
            qparams->channel_dim(),
            group_size,
            output_channels,
            datatype,
            zero_point,
            datatype);

        status = xnn_define_blockwise_quantized_tensor_value(
            /*subgraph=*/subgraph_ptr,
            /*datatype=*/datatype,
            /*zero_point=*/zero_point,
            /*scale=*/scale_data,
            /*num_dims=*/dims_data.size(),
            /*channel_dim=*/qparams->channel_dim(),
            /*block_size=*/qparams->group_size(),
            /*dims=*/dims_data.data(),
            /*data=*/buffer_ptr,
            /*external_id=*/tensor_value->external_id(),
            /*flags=*/tensor_value->flags(),
            /*id_out=*/&id);
        if (use_weight_cache) {
          kernel_qualifier = quantizedKernelQualifier(
              "pcg",
              tensor_value,
              dims_data,
              scaleIdentity(
                  flatbuffer_graph,
                  qparams->scale_buffer_idx(),
                  scale_data,
                  scale_numel * sizeof(uint16_t)),
              std::to_string(group_size) + ":" +
                  std::to_string(qparams->channel_dim()));
        }
        break;
      }
      case fb_xnnpack::XNNQuantParams::PerTokenDynamicQuant: {
        auto qparams = qtensor_value->quant_params_as_PerTokenDynamicQuant();
        ET_LOG(
            Debug,
            "define quant tensor (dynamic): num_dims: %zu, num_nonbatch_dims: %i\n",
            dims_data.size(),
            qparams->num_nonbatch_dims());
        ET_CHECK_OR_RETURN_ERROR(
            buffer_ptr == nullptr,
            Internal,
            "Dynamically quantized tensor should not have constant data but found non-nullptr");
        status = xnn_define_dynamically_quantized_tensor_value(
            /*subgraph=*/subgraph_ptr,
            /*datatype=*/getDataType(tensor_value->datatype()),
            /*num_dims=*/dims_data.size(),
            /*num_nonbatch_dims*/ qparams->num_nonbatch_dims(),
            /*dims=*/dims_data.data(),
            /*external_id=*/tensor_value->external_id(),
            /*flags=*/tensor_value->flags(),
            /*id_out=*/&id);
        break;
      }
      default: {
        ET_CHECK_OR_RETURN_ERROR(
            false,
            NotImplemented,
            "Unhandled Quantization Parameters: %s",
            fb_xnnpack::EnumNameXNNQuantParams(
                qtensor_value->quant_params_type()));
      }
    }
  }

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to define tensor %i with code: %s",
      tensor_value->id_out(),
      xnn_status_to_string(status));

  // map serialized id to newly generated id
  remapped_ids.emplace(std::make_pair(tensor_value->id_out(), id));
  if (cache_naming.use_weight_cache && buffer_ptr != nullptr) {
    cache_naming.value_data[tensor_value->id_out()] = {
        buffer_ptr, std::move(kernel_qualifier)};
  }

  // Add external ids to either list of input or output ids
  if (tensor_value->flags() & XNN_VALUE_FLAG_EXTERNAL_INPUT) {
    input_ids.push_back(tensor_value->external_id());
  }
  if (tensor_value->flags() & XNN_VALUE_FLAG_EXTERNAL_OUTPUT) {
    output_ids.push_back(tensor_value->external_id());
  }

  return Error::Ok;
};

#define MAYBE_UNUSED(x) (void)(x)

// Safely look up a remapped tensor id. Declares `out_var` initialized to the
// value mapped from `key`, or returns Error::Internal if the key is missing.
// Avoids std::unordered_map::at(), which throws std::out_of_range inside
// noexcept functions and causes std::terminate(). Portable across MSVC,
// Clang, and GCC (no statement-expression extension).
#define REMAP_ID(map, key, out_var)            \
  uint32_t out_var = 0;                        \
  {                                            \
    const auto _et_remap_it = (map).find(key); \
    ET_CHECK_OR_RETURN_ERROR(                  \
        _et_remap_it != (map).end(),           \
        Internal,                              \
        "Remapped id not found for key %u",    \
        static_cast<unsigned>(key));           \
    out_var = _et_remap_it->second;            \
  }

#ifdef ENABLE_XNNPACK_KLEIDI
bool isQP8(const fb_xnnpack::XNNGraph* graph, const NodePtr node) {
  assert(node->xnode_union_type() == fb_xnnpack::XNodeUnion::XNNConvert);
  auto graph_node = node->xnode_union_as_XNNConvert();
  auto cvt_output_id = graph_node->output_id();

  auto check_dtype = [graph](uint32_t id, DataType dtype) -> bool {
    for (auto value : *graph->xvalues()) {
      if (value->xvalue_union_type() !=
          fb_xnnpack::XValueUnion::XNNQuantizedTensorValue) {
        continue;
      }
      auto tensor =
          value->xvalue_union_as_XNNQuantizedTensorValue()->tensor_value();
      if (tensor->id_out() == id) {
        return tensor->datatype() == dtype;
      }
    }
    return false;
  };

  // Check if the output tensor is qint8 else bail early.
  if (!check_dtype(cvt_output_id, DataType::xnn_datatype_qdint8)) {
    return false;
  }

  // XNNPACK dtypes which have qp8 support.
  const std::vector<DataType> supported_filter_dtypes = {
      DataType::xnn_datatype_qbint4,
      DataType::xnn_datatype_qcint4,
      DataType::xnn_datatype_qcint8};

  // Find if the convert output is going to the right linear node.
  // Assuming if we can find one valid linear node, then we can use QP8
  // for all the linear nodes consuming this convert output.
  for (auto node : *graph->xnodes()) {
    if (node->xnode_union_type() == fb_xnnpack::XNodeUnion::XNNFullyConnected) {
      auto linear_node = node->xnode_union_as_XNNFullyConnected();
      if (linear_node->input1_id() == cvt_output_id) {
        for (auto supported_filter_dtype : supported_filter_dtypes) {
          if (check_dtype(linear_node->filter_id(), supported_filter_dtype)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}
#endif // ENABLE_XNNPACK_KLEIDI

/*
Define Convert operator Node into the subgraph
*/
Error defineConvertNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* flatbuffer_graph) noexcept {
  MAYBE_UNUSED(flatbuffer_graph);
  auto graph_node = node->xnode_union_as_XNNConvert();

  int32_t flags = graph_node->flags();
#ifdef ENABLE_XNNPACK_KLEIDI
// This is not currently exposed at include/xnnpack.h yet once it is
// we can remove this runtime logic and do this ahead-of-time
#define XNN_FLAG_MAYBE_PACK_FOR_QB4W_GEMM 0x00000100;
  if (isQP8(flatbuffer_graph, node)) {
    flags |= XNN_FLAG_MAYBE_PACK_FOR_QB4W_GEMM;
    ET_LOG(
        Debug,
        "Setting XNN_FLAG_MAYBE_PACK_FOR_QB4W_GEMM flag for convert node %i",
        node->debug_handle());
  }
#endif

  REMAP_ID(remapped_ids, graph_node->input_id(), cvt_input_id);
  REMAP_ID(remapped_ids, graph_node->output_id(), cvt_output_id);

  xnn_status status =
      xnn_define_convert(subgraph_ptr, cvt_input_id, cvt_output_id, flags);

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create convert node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
};

const fb_xnnpack::XNNTensorValue* getTensorValue(ValuePtr value) noexcept {
  if (const auto* quantized =
          value->xvalue_union_as_XNNQuantizedTensorValue()) {
    return quantized->tensor_value();
  }
  return value->xvalue_union_as_XNNTensorValue();
}

const fb_xnnpack::XNNTensorValue* getSerializedTensorValue(
    const fb_xnnpack::XNNGraph* graph,
    uint32_t id) noexcept {
  if (graph == nullptr || graph->xvalues() == nullptr) {
    return nullptr;
  }
  const auto* values = graph->xvalues();
  // The serializer normally assigns each value its index in xvalues.
  if (id < values->size()) {
    const auto* tensor = getTensorValue(values->Get(id));
    if (tensor != nullptr && tensor->id_out() == id) {
      return tensor;
    }
  }
  for (auto value : *values) {
    const auto* tensor = getTensorValue(value);
    if (tensor != nullptr && tensor->id_out() == id) {
      return tensor;
    }
  }
  return nullptr;
}

/*
Defines an internal fp32 value with the shape of a serialized value, for an op
that XNNPACK computes only in fp32 on bf16 data. The caller converts between
the two values with convertIfDistinct(), so the delegate boundary stays bf16.
*/
Error defineFp32ValueLike(
    xnn_subgraph_t subgraph_ptr,
    const fb_xnnpack::XNNTensorValue* value,
    const NodePtr node,
    uint32_t* fp32_id) noexcept {
  // Like defineTensor(), treat a null dims vector as rank 0.
  std::vector<size_t> dims;
  if (value->dims() != nullptr) {
    dims = flatbufferDimsToVector<size_t>(value->dims());
  }
  xnn_status status = xnn_define_tensor_value(
      subgraph_ptr,
      xnn_datatype_fp32,
      dims.size(),
      dims.data(),
      /*data=*/nullptr,
      /*external_id=*/XNN_INVALID_VALUE_ID,
      /*flags=*/0,
      fp32_id);
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to define an fp32 value for bf16 node %i: %s",
      node->debug_handle(),
      xnn_status_to_string(status));
  return Error::Ok;
}

Error convertIfDistinct(
    xnn_subgraph_t subgraph_ptr,
    uint32_t from_id,
    uint32_t to_id,
    const NodePtr node) noexcept {
  if (from_id == to_id) {
    return Error::Ok;
  }
  xnn_status status =
      xnn_define_convert(subgraph_ptr, from_id, to_id, /*flags=*/0);
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to convert a value of bf16 node %i: %s",
      node->debug_handle(),
      xnn_status_to_string(status));
  return Error::Ok;
}

/*
XNNPACK writes the result of bf16 fully connected, batch matrix multiplication
and convolution into an fp32 value. If the serialized output is bf16, the caller
converts this intermediate result to the declared output.
*/
Error defineFp32ResultForBf16Inputs(
    xnn_subgraph_t subgraph_ptr,
    const fb_xnnpack::XNNGraph* graph,
    uint32_t input1_id,
    uint32_t input2_id,
    uint32_t output_id,
    uint32_t remapped_output_id,
    const NodePtr node,
    uint32_t* result_id) noexcept {
  *result_id = remapped_output_id;
  for (uint32_t id : {input1_id, input2_id}) {
    const auto* input = getSerializedTensorValue(graph, id);
    if (input == nullptr || input->datatype() != DataType::xnn_datatype_bf16) {
      return Error::Ok;
    }
  }
  const auto* output = getSerializedTensorValue(graph, output_id);
  if (output == nullptr || output->datatype() != DataType::xnn_datatype_bf16) {
    return Error::Ok;
  }
  return defineFp32ValueLike(subgraph_ptr, output, node, result_id);
}

/*
Define serialized linear(fully-connected) node into the subgraph using
the remapped ids to map the serialized ids, to the new ids generated
when defining the tensor values
*/
Error defineFullyConnectedNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  auto graph_node = node->xnode_union_as_XNNFullyConnected();
  std::pair<float, float> min_max = getOutputMinMax(node);
  REMAP_ID(remapped_ids, graph_node->input1_id(), fc_input1);
  REMAP_ID(remapped_ids, graph_node->filter_id(), fc_filter);
  REMAP_ID(remapped_ids, graph_node->bias_id(), fc_bias);
  REMAP_ID(remapped_ids, graph_node->output_id(), fc_output);

  uint32_t fc_result = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ResultForBf16Inputs(
      subgraph_ptr,
      graph,
      graph_node->input1_id(),
      graph_node->filter_id(),
      graph_node->output_id(),
      fc_output,
      node,
      &fc_result));

  xnn_status status = xnn_define_fully_connected(
      subgraph_ptr,
      min_max.first,
      min_max.second,
      fc_input1,
      fc_filter,
      fc_bias,
      fc_result,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create linear node %i, with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return convertIfDistinct(subgraph_ptr, fc_result, fc_output, node);
};

/*
XNNPACK defines some ops, such as softmax and reductions, only on fp32 and
fp16 tensors. When a serialized value of such an op is bf16, define an fp32
value for the op to use instead. Otherwise the op uses the value itself.
*/
Error defineFp32ValueForBf16(
    xnn_subgraph_t subgraph_ptr,
    const fb_xnnpack::XNNGraph* graph,
    uint32_t serialized_id,
    uint32_t remapped_id,
    const NodePtr node,
    uint32_t* fp32_id) noexcept {
  *fp32_id = remapped_id;
  const auto* value = getSerializedTensorValue(graph, serialized_id);
  if (value == nullptr || value->datatype() != DataType::xnn_datatype_bf16) {
    return Error::Ok;
  }
  return defineFp32ValueLike(subgraph_ptr, value, node, fp32_id);
}

/*
Define serialized softmax node into the subgraph, using the remapped ids
to map the serialized ids, to the new ids generated when defining
the tensor value
*/
Error defineSoftmaxNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  auto graph_node = node->xnode_union_as_XNNSoftmax();
  REMAP_ID(remapped_ids, graph_node->input_id(), sm_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), sm_output);

  uint32_t softmax_input = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ValueForBf16(
      subgraph_ptr,
      graph,
      graph_node->input_id(),
      sm_input,
      node,
      &softmax_input));
  uint32_t softmax_output = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ValueForBf16(
      subgraph_ptr,
      graph,
      graph_node->output_id(),
      sm_output,
      node,
      &softmax_output));

  ET_CHECK_OK_OR_RETURN_ERROR(
      convertIfDistinct(subgraph_ptr, sm_input, softmax_input, node));

  xnn_status status = xnn_define_softmax(
      subgraph_ptr, softmax_input, softmax_output, graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create softmax node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return convertIfDistinct(subgraph_ptr, softmax_output, sm_output, node);
}

Error defineGlobalAvgPooling2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNGlobalAvgPooling2d();
  std::pair<float, float> min_max = getOutputMinMax(node);
  REMAP_ID(remapped_ids, graph_node->input_id(), gap_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), gap_output);

  xnn_status status = xnn_define_global_average_pooling_2d(
      subgraph_ptr,
      min_max.first,
      min_max.second,
      gap_input,
      gap_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create global average pooling node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

Error defineAvgPooling2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNAvgPooling2d();
  std::pair<float, float> min_max = getOutputMinMax(node);
  REMAP_ID(remapped_ids, graph_node->input_id(), ap_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), ap_output);

  xnn_status status = xnn_define_average_pooling_2d(
      subgraph_ptr,
      graph_node->padding_top(),
      graph_node->padding_right(),
      graph_node->padding_bottom(),
      graph_node->padding_left(),
      graph_node->pooling_height(),
      graph_node->pooling_width(),
      graph_node->stride_height(),
      graph_node->stride_width(),
      min_max.first,
      min_max.second,
      ap_input,
      ap_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create average pooling node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized conv2d node into the subgraph, using the remapped ids
to map the serialized ids, to the new ids generated when defining the
tensor value
*/
Error defineConv2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  auto graph_node = node->xnode_union_as_XNNConv2d();
  std::pair<float, float> min_max = getOutputMinMax(node);
  REMAP_ID(remapped_ids, graph_node->input1_id(), conv_input1);
  REMAP_ID(remapped_ids, graph_node->filter_id(), conv_filter);
  REMAP_ID(remapped_ids, graph_node->bias_id(), conv_bias);
  REMAP_ID(remapped_ids, graph_node->output_id(), conv_output);

  uint32_t conv_result = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ResultForBf16Inputs(
      subgraph_ptr,
      graph,
      graph_node->input1_id(),
      graph_node->filter_id(),
      graph_node->output_id(),
      conv_output,
      node,
      &conv_result));

  xnn_status status = xnn_define_convolution_2d(
      subgraph_ptr,
      graph_node->padding_top(),
      graph_node->padding_right(),
      graph_node->padding_bottom(),
      graph_node->padding_left(),
      graph_node->kernel_height(),
      graph_node->kernel_width(),
      graph_node->subsampling_height(),
      graph_node->subsampling_width(),
      graph_node->dilation_height(),
      graph_node->dilation_width(),
      graph_node->groups(),
      graph_node->group_input_channels(),
      graph_node->group_output_channels(),
      min_max.first,
      min_max.second,
      conv_input1,
      conv_filter,
      conv_bias,
      conv_result,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create convolution node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return convertIfDistinct(subgraph_ptr, conv_result, conv_output, node);
}

/*
Define serialized conv_transpose2d node into the subgraph, using the remapped
ids to map the serialized ids, to the new ids generated when defining the tensor
value
*/
Error defineConvTranspose2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);
  auto graph_node = node->xnode_union_as_XNNConvTranspose2d();

  std::pair<float, float> min_max = getOutputMinMax(node);
  REMAP_ID(remapped_ids, graph_node->input1_id(), dconv_input1);
  REMAP_ID(remapped_ids, graph_node->filter_id(), dconv_filter);
  REMAP_ID(remapped_ids, graph_node->bias_id(), dconv_bias);
  REMAP_ID(remapped_ids, graph_node->output_id(), dconv_output);

  xnn_status status = xnn_define_deconvolution_2d(
      subgraph_ptr,
      graph_node->padding_top(),
      graph_node->padding_right(),
      graph_node->padding_bottom(),
      graph_node->padding_left(),
      graph_node->adjustment_height(),
      graph_node->adjustment_width(),
      graph_node->kernel_height(),
      graph_node->kernel_width(),
      graph_node->subsampling_height(),
      graph_node->subsampling_width(),
      graph_node->dilation_height(),
      graph_node->dilation_width(),
      graph_node->groups(),
      graph_node->group_input_channels(),
      graph_node->group_output_channels(),
      min_max.first,
      min_max.second,
      dconv_input1,
      dconv_filter,
      dconv_bias,
      dconv_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create deconvolution node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized maxpool2d node into the subgraph, using the remapped ids
to map the serialized ids, to the new ids generated when defining the
tensor value
*/
Error defineMaxPooling2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNMaxPooling2d();
  std::pair<float, float> min_max = getOutputMinMax(node);
  REMAP_ID(remapped_ids, graph_node->input_id(), mp_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), mp_output);

  xnn_status status = xnn_define_max_pooling_2d(
      subgraph_ptr,
      graph_node->padding_top(),
      graph_node->padding_right(),
      graph_node->padding_bottom(),
      graph_node->padding_left(),
      graph_node->pooling_height(),
      graph_node->pooling_width(),
      graph_node->stride_height(),
      graph_node->stride_width(),
      graph_node->dilation_height(),
      graph_node->dilation_width(),
      min_max.first,
      min_max.second,
      mp_input,
      mp_output,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create maxpool2d node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized static transpose node into the subgraph, using the remapped
ids to map the serialized ids, to the new ids generated when defining the
tensor value
*/
Error defineStaticTransposeNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNStaticTranspose();

  // Get tensor dims, we need to convert the uint32_t* to size_t*
  ET_CHECK_OR_RETURN_ERROR(
      graph_node->perm() != nullptr,
      InvalidProgram,
      "StaticTranspose: perm is null");
  std::vector<size_t> dims_data = flatbufferDimsToVector(graph_node->perm());

  REMAP_ID(remapped_ids, graph_node->input_id(), st_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), st_output);

  xnn_status status = xnn_define_static_transpose(
      subgraph_ptr,
      dims_data.size(),
      dims_data.data(),
      st_input,
      st_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create static transpose node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized static resize bilinear 2d node into the subgraph, using the
remapped ids to map the serialized ids, to the new ids generated when defining
the tensor value
*/
Error defineStaticResizeBilinear2DNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  const fb_xnnpack::XNNStaticResizeBilinear2D* graph_node =
      node->xnode_union_as_XNNStaticResizeBilinear2D();
  REMAP_ID(remapped_ids, graph_node->input_id(), rb_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), rb_output);

  xnn_status status = xnn_define_static_resize_bilinear_2d(
      subgraph_ptr,
      graph_node->new_height(),
      graph_node->new_width(),
      rb_input,
      rb_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create StaticResizeBilinear2DNode node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized static constant pad node into the subgraph, using the
remapped ids to map the serialized ids, to the new ids generated when defining
the tensor value
*/
Error defineStaticConstantPadNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  const fb_xnnpack::XNNStaticConstantPad* graph_node =
      node->xnode_union_as_XNNStaticConstantPad();

  ET_CHECK_OR_RETURN_ERROR(
      graph_node->pre_paddings() != nullptr &&
          graph_node->post_paddings() != nullptr,
      InvalidProgram,
      "StaticConstantPad: pre_paddings or post_paddings is null");
  std::vector<size_t> pre_paddings_dims =
      flatbufferDimsToVector(graph_node->pre_paddings());
  std::vector<size_t> post_paddings_dims =
      flatbufferDimsToVector(graph_node->post_paddings());

  REMAP_ID(remapped_ids, graph_node->input_id(), scp_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), scp_output);

  xnn_status status = xnn_define_static_constant_pad(
      subgraph_ptr,
      pre_paddings_dims.data(),
      post_paddings_dims.data(),
      graph_node->padding_value(),
      scp_input,
      scp_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create StaticConstantPad node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized depthwise conv2d node into the subgraph, using the remapped
ids to map the serialized ids, to the new ids generated when defining the
tensor value
*/
Error defineDepthwiseConv2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  auto graph_node = node->xnode_union_as_XNNDepthwiseConv2d();
  std::pair<float, float> min_max = getOutputMinMax(node);
  REMAP_ID(remapped_ids, graph_node->input1_id(), dw_input1);
  REMAP_ID(remapped_ids, graph_node->filter_id(), dw_filter);
  REMAP_ID(remapped_ids, graph_node->bias_id(), dw_bias);
  REMAP_ID(remapped_ids, graph_node->output_id(), dw_output);

  uint32_t dw_result = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ResultForBf16Inputs(
      subgraph_ptr,
      graph,
      graph_node->input1_id(),
      graph_node->filter_id(),
      graph_node->output_id(),
      dw_output,
      node,
      &dw_result));

  xnn_status status = xnn_define_depthwise_convolution_2d(
      subgraph_ptr,
      graph_node->padding_top(),
      graph_node->padding_right(),
      graph_node->padding_bottom(),
      graph_node->padding_left(),
      graph_node->kernel_height(),
      graph_node->kernel_width(),
      graph_node->subsampling_height(),
      graph_node->subsampling_width(),
      graph_node->dilation_height(),
      graph_node->dilation_width(),
      graph_node->group_output_channels() /
          graph_node->group_input_channels(), // depth_multiplier
      graph_node->groups(), // input_channels = groups for depthwise conv
      min_max.first,
      min_max.second,
      dw_input1,
      dw_filter,
      dw_bias,
      dw_result,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create depthwise convolution node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return convertIfDistinct(subgraph_ptr, dw_result, dw_output, node);
}

Error defineStaticReshapeNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNStaticReshape();

  // Get tensor dims, we need to convert the uint32_t* to size_t*
  ET_CHECK_OR_RETURN_ERROR(
      graph_node->new_shape() != nullptr,
      InvalidProgram,
      "StaticReshape: new_shape is null");
  std::vector<size_t> dims_data =
      flatbufferDimsToVector(graph_node->new_shape());

  REMAP_ID(remapped_ids, graph_node->input_id(), sr_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), sr_output);

  xnn_status status = xnn_define_static_reshape(
      subgraph_ptr,
      dims_data.size(),
      dims_data.data(),
      sr_input,
      sr_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create squeeze node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized maxpool2d node into the subgraph, using the remapped ids
to map the serialized ids, to the new ids generated when defining the
tensor value
*/
Error defineArgMaxPooling2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNArgMaxPooling2d();
  REMAP_ID(remapped_ids, graph_node->input_id(), amp_input);
  REMAP_ID(remapped_ids, graph_node->output_value_id(), amp_out_val);
  REMAP_ID(remapped_ids, graph_node->output_index_id(), amp_out_idx);

  xnn_status status = xnn_define_argmax_pooling_2d(
      subgraph_ptr,
      graph_node->padding_top(),
      graph_node->padding_right(),
      graph_node->padding_bottom(),
      graph_node->padding_left(),
      graph_node->pooling_height(),
      graph_node->pooling_width(),
      amp_input,
      amp_out_val,
      amp_out_idx,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create argmaxpool2d node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized exp node into the subgraph, using the remapped ids
to map the serialized ids, to the new ids generated when defining the
tensor value
*/
Error defineExpNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNExp();
  REMAP_ID(remapped_ids, graph_node->input_id(), exp_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), exp_output);

  xnn_status status =
      xnn_define_exp(subgraph_ptr, exp_input, exp_output, graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create exp node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Define serialized tanh node into the subgraph, using the remapped ids
to map the serialized ids, to the new ids generated when defining the
tensor value
*/
Error defineTanhNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNTanh();
  REMAP_ID(remapped_ids, graph_node->input_id(), tanh_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), tanh_output);

  xnn_status status = xnn_define_tanh(
      subgraph_ptr, tanh_input, tanh_output, graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create tanh node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines serialized prelu node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error definePReLUNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNPReLU();
  REMAP_ID(remapped_ids, graph_node->input1_id(), prelu_input1);
  REMAP_ID(remapped_ids, graph_node->input2_id(), prelu_input2);
  REMAP_ID(remapped_ids, graph_node->output_id(), prelu_output);

  xnn_status status = xnn_define_prelu(
      subgraph_ptr,
      prelu_input1,
      prelu_input2,
      prelu_output,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create prelu node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines serialized concatenate2 node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error defineConcatenate2Node(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNConcatenate2();
  REMAP_ID(remapped_ids, graph_node->input1_id(), cat2_in1);
  REMAP_ID(remapped_ids, graph_node->input2_id(), cat2_in2);
  REMAP_ID(remapped_ids, graph_node->output_id(), cat2_out);

  xnn_status status = xnn_define_concatenate2(
      subgraph_ptr,
      graph_node->axis(),
      cat2_in1,
      cat2_in2,
      cat2_out,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create cat2 node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines serialized concatenate3 node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error defineConcatenate3Node(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNConcatenate3();
  REMAP_ID(remapped_ids, graph_node->input1_id(), cat3_in1);
  REMAP_ID(remapped_ids, graph_node->input2_id(), cat3_in2);
  REMAP_ID(remapped_ids, graph_node->input3_id(), cat3_in3);
  REMAP_ID(remapped_ids, graph_node->output_id(), cat3_out);

  xnn_status status = xnn_define_concatenate3(
      subgraph_ptr,
      graph_node->axis(),
      cat3_in1,
      cat3_in2,
      cat3_in3,
      cat3_out,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create cat3 node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines serialized concatenate4 node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error defineConcatenate4Node(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNConcatenate4();
  REMAP_ID(remapped_ids, graph_node->input1_id(), cat4_in1);
  REMAP_ID(remapped_ids, graph_node->input2_id(), cat4_in2);
  REMAP_ID(remapped_ids, graph_node->input3_id(), cat4_in3);
  REMAP_ID(remapped_ids, graph_node->input4_id(), cat4_in4);
  REMAP_ID(remapped_ids, graph_node->output_id(), cat4_out);

  xnn_status status = xnn_define_concatenate4(
      subgraph_ptr,
      graph_node->axis(),
      cat4_in1,
      cat4_in2,
      cat4_in3,
      cat4_in4,
      cat4_out,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create cat4 node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines serialized concatenate5 node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error defineConcatenate5Node(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNConcatenate5();
  REMAP_ID(remapped_ids, graph_node->input1_id(), cat5_in1);
  REMAP_ID(remapped_ids, graph_node->input2_id(), cat5_in2);
  REMAP_ID(remapped_ids, graph_node->input3_id(), cat5_in3);
  REMAP_ID(remapped_ids, graph_node->input4_id(), cat5_in4);
  REMAP_ID(remapped_ids, graph_node->input5_id(), cat5_in5);
  REMAP_ID(remapped_ids, graph_node->output_id(), cat5_out);

  xnn_status status = xnn_define_concatenate5(
      subgraph_ptr,
      graph_node->axis(),
      cat5_in1,
      cat5_in2,
      cat5_in3,
      cat5_in4,
      cat5_in5,
      cat5_out,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create cat5 node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines serialized depth_to_space_2d node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error defineDepthToSpace2dNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNDepthToSpace2d();

  REMAP_ID(remapped_ids, graph_node->input_id(), d2s_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), d2s_output);

  xnn_status status = xnn_define_depth_to_space_2d(
      subgraph_ptr,
      graph_node->block_size(),
      d2s_input,
      d2s_output,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create depth_to_space node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines serialized static_slice node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error defineStaticSliceNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNStaticSlice();

  ET_CHECK_OR_RETURN_ERROR(
      graph_node->offsets() != nullptr && graph_node->sizes() != nullptr,
      InvalidProgram,
      "StaticSlice: offsets or sizes is null");
  std::vector<size_t> offsets = flatbufferDimsToVector(graph_node->offsets());
  std::vector<size_t> sizes = flatbufferDimsToVector(graph_node->sizes());

  ET_CHECK_OR_RETURN_ERROR(
      offsets.size() == sizes.size(),
      InvalidProgram,
      "StaticSlice: offsets size %zu does not match sizes size %zu",
      offsets.size(),
      sizes.size());

  REMAP_ID(remapped_ids, graph_node->input_id(), ss_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), ss_output);

  xnn_status status = xnn_define_static_slice(
      subgraph_ptr,
      offsets.size(),
      offsets.data(),
      sizes.data(),
      ss_input,
      ss_output,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create static slice node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Defines batch matrix multiply node into the subgraph,
using the remapped ids to map the serialized ids,
to the new ids generated when defining the tensor value
*/
Error defineBatchMatrixMultiplyNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  auto graph_node = node->xnode_union_as_XNNBatchMatrixMultiply();
  REMAP_ID(remapped_ids, graph_node->input1_id(), bmm_in1);
  REMAP_ID(remapped_ids, graph_node->input2_id(), bmm_in2);
  REMAP_ID(remapped_ids, graph_node->output_id(), bmm_out);

  uint32_t bmm_result = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ResultForBf16Inputs(
      subgraph_ptr,
      graph,
      graph_node->input1_id(),
      graph_node->input2_id(),
      graph_node->output_id(),
      bmm_out,
      node,
      &bmm_result));

  xnn_status status = xnn_define_batch_matrix_multiply(
      subgraph_ptr, bmm_in1, bmm_in2, bmm_result, graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create BMM node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return convertIfDistinct(subgraph_ptr, bmm_result, bmm_out, node);
}

/*
 * Defines a copy node in the XNN subgraph.
 */
Error defineCopyNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  auto graph_node = node->xnode_union_as_XNNCopy();
  REMAP_ID(remapped_ids, graph_node->input_id(), copy_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), copy_output);

  xnn_status status = xnn_define_copy(
      subgraph_ptr, copy_input, copy_output, graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create copy node %i with code: %s",
      node->debug_handle(),
      xnn_status_to_string(status));

  return Error::Ok;
}

/*
Returns not Implemented Error code. This function is meant to be
called when the compiler encountes a XNodeType from the flatbuffer
that has not yet been implemented
*/
Error defineNotImplementedNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  MAYBE_UNUSED(graph);

  ET_CHECK_OR_RETURN_ERROR(
      false,
      NotImplemented,
      "Unhandled node type: %s",
      fb_xnnpack::EnumNameXNodeUnion(node->xnode_union_type()));
}

// Generic helper function for unary operations
Error defineGenericUnaryNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    uint32_t input_id,
    uint32_t output_id,
    uint32_t flags,
    xnn_unary_operator op_type,
    const union xnn_unary_params* params,
    fb_xnnpack::XNodeUnion node_type,
    uint32_t debug_handle) noexcept {
  REMAP_ID(remapped_ids, input_id, remapped_input);
  REMAP_ID(remapped_ids, output_id, remapped_output);

  xnn_status status = xnn_define_unary(
      subgraph_ptr, op_type, params, remapped_input, remapped_output, flags);

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create %s node %i with code: %s",
      fb_xnnpack::EnumNameXNodeUnion(node_type),
      debug_handle,
      xnn_status_to_string(status));

  return Error::Ok;
}

// Macro for unary operations with no parameters
#define _DEFINE_UNARY_NODE_NO_PARAMS(name, op_type)               \
  Error define##name##Node(                                       \
      xnn_subgraph_t subgraph_ptr,                                \
      const std::unordered_map<uint32_t, uint32_t>& remapped_ids, \
      const NodePtr node,                                         \
      const fb_xnnpack::XNNGraph* graph) noexcept {               \
    MAYBE_UNUSED(graph);                                          \
    auto graph_node = node->xnode_union_as_XNN##name();           \
    return defineGenericUnaryNode(                                \
        subgraph_ptr,                                             \
        remapped_ids,                                             \
        graph_node->input_id(),                                   \
        graph_node->output_id(),                                  \
        graph_node->flags(),                                      \
        op_type,                                                  \
        nullptr,                                                  \
        node->xnode_union_type(),                                 \
        node->debug_handle());                                    \
  }

// Macro for unary operations with min/max parameters
#define _DEFINE_UNARY_NODE_WITH_MINMAX(name, op_type)             \
  Error define##name##Node(                                       \
      xnn_subgraph_t subgraph_ptr,                                \
      const std::unordered_map<uint32_t, uint32_t>& remapped_ids, \
      const NodePtr node,                                         \
      const fb_xnnpack::XNNGraph* graph) noexcept {               \
    MAYBE_UNUSED(graph);                                          \
    auto graph_node = node->xnode_union_as_XNN##name();           \
    std::pair<float, float> min_max = getOutputMinMax(node);      \
    union xnn_unary_params params;                                \
    params.clamp.min = min_max.first;                             \
    params.clamp.max = min_max.second;                            \
    return defineGenericUnaryNode(                                \
        subgraph_ptr,                                             \
        remapped_ids,                                             \
        graph_node->input_id(),                                   \
        graph_node->output_id(),                                  \
        graph_node->flags(),                                      \
        op_type,                                                  \
        &params,                                                  \
        node->xnode_union_type(),                                 \
        node->debug_handle());                                    \
  }

// Macro for unary operations with leaky_relu parameters
#define _DEFINE_UNARY_NODE_WITH_LEAKY_RELU(name)                     \
  Error define##name##Node(                                          \
      xnn_subgraph_t subgraph_ptr,                                   \
      const std::unordered_map<uint32_t, uint32_t>& remapped_ids,    \
      const NodePtr node,                                            \
      const fb_xnnpack::XNNGraph* graph) noexcept {                  \
    MAYBE_UNUSED(graph);                                             \
    auto graph_node = node->xnode_union_as_XNNLeakyReLU();           \
    union xnn_unary_params params;                                   \
    params.leaky_relu.negative_slope = graph_node->negative_slope(); \
    return defineGenericUnaryNode(                                   \
        subgraph_ptr,                                                \
        remapped_ids,                                                \
        graph_node->input_id(),                                      \
        graph_node->output_id(),                                     \
        graph_node->flags(),                                         \
        xnn_unary_leaky_relu,                                        \
        &params,                                                     \
        node->xnode_union_type(),                                    \
        node->debug_handle());                                       \
  }

// Macro for unary operations with elu parameters
#define _DEFINE_UNARY_NODE_WITH_ELU(name)                         \
  Error define##name##Node(                                       \
      xnn_subgraph_t subgraph_ptr,                                \
      const std::unordered_map<uint32_t, uint32_t>& remapped_ids, \
      const NodePtr node,                                         \
      const fb_xnnpack::XNNGraph* graph) noexcept {               \
    MAYBE_UNUSED(graph);                                          \
    auto graph_node = node->xnode_union_as_XNNELU();              \
    union xnn_unary_params params;                                \
    params.elu.alpha = graph_node->alpha();                       \
    return defineGenericUnaryNode(                                \
        subgraph_ptr,                                             \
        remapped_ids,                                             \
        graph_node->input_id(),                                   \
        graph_node->output_id(),                                  \
        graph_node->flags(),                                      \
        xnn_unary_elu,                                            \
        &params,                                                  \
        node->xnode_union_type(),                                 \
        node->debug_handle());                                    \
  }

// Generic helper function for binary operations
Error defineGenericBinaryNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const fb_xnnpack::_XNNNode2x1* graph_node,
    xnn_binary_operator op_type,
    const struct xnn_binary_params* params,
    fb_xnnpack::XNodeUnion node_type,
    uint32_t debug_handle) noexcept {
  REMAP_ID(remapped_ids, graph_node->input1_id(), bin_in1);
  REMAP_ID(remapped_ids, graph_node->input2_id(), bin_in2);
  REMAP_ID(remapped_ids, graph_node->output_id(), bin_out);

  xnn_status status = xnn_define_binary(
      subgraph_ptr,
      op_type,
      params,
      bin_in1,
      bin_in2,
      bin_out,
      graph_node->flags());

  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create %s node %i with code: %s",
      fb_xnnpack::EnumNameXNodeUnion(node_type),
      debug_handle,
      xnn_status_to_string(status));

  return Error::Ok;
}

// Macro for binary operations with min/max parameters
#define _DEFINE_BINARY_NODE_WITH_MINMAX(name, op_type)            \
  Error define##name##Node(                                       \
      xnn_subgraph_t subgraph_ptr,                                \
      const std::unordered_map<uint32_t, uint32_t>& remapped_ids, \
      const NodePtr node,                                         \
      const fb_xnnpack::XNNGraph* graph) noexcept {               \
    MAYBE_UNUSED(graph);                                          \
    auto graph_node = node->xnode_union_as_XNN##name();           \
    std::pair<float, float> min_max = getOutputMinMax(node);      \
    struct xnn_binary_params params;                              \
    params.output_min = min_max.first;                            \
    params.output_max = min_max.second;                           \
    return defineGenericBinaryNode(                               \
        subgraph_ptr,                                             \
        remapped_ids,                                             \
        graph_node,                                               \
        op_type,                                                  \
        &params,                                                  \
        node->xnode_union_type(),                                 \
        node->debug_handle());                                    \
  }

// Macro for binary operations without parameters
#define _DEFINE_BINARY_NODE_NO_PARAMS(name, op_type)              \
  Error define##name##Node(                                       \
      xnn_subgraph_t subgraph_ptr,                                \
      const std::unordered_map<uint32_t, uint32_t>& remapped_ids, \
      const NodePtr node,                                         \
      const fb_xnnpack::XNNGraph* graph) noexcept {               \
    MAYBE_UNUSED(graph);                                          \
    auto graph_node = node->xnode_union_as_XNN##name();           \
    return defineGenericBinaryNode(                               \
        subgraph_ptr,                                             \
        remapped_ids,                                             \
        graph_node,                                               \
        op_type,                                                  \
        nullptr,                                                  \
        node->xnode_union_type(),                                 \
        node->debug_handle());                                    \
  }

// Generic helper function for reduce operations
Error defineGenericReduceNode(
    xnn_subgraph_t subgraph_ptr,
    const std::unordered_map<uint32_t, uint32_t>& remapped_ids,
    const fb_xnnpack::_XNNStaticReduce* graph_node,
    xnn_reduce_operator op_type,
    const NodePtr node,
    const fb_xnnpack::XNNGraph* graph) noexcept {
  const char* name = fb_xnnpack::EnumNameXNodeUnion(node->xnode_union_type());
  ET_CHECK_OR_RETURN_ERROR(
      graph_node->reduction_axes() != nullptr,
      InvalidProgram,
      "%s: reduction_axes is null",
      name);
  std::vector<int64_t> reduction_axes =
      flatbufferDimsToVector<int64_t>(graph_node->reduction_axes());

  REMAP_ID(remapped_ids, graph_node->input_id(), reduce_input);
  REMAP_ID(remapped_ids, graph_node->output_id(), reduce_output);

  uint32_t reduce_source = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ValueForBf16(
      subgraph_ptr,
      graph,
      graph_node->input_id(),
      reduce_input,
      node,
      &reduce_source));
  uint32_t reduce_result = XNN_INVALID_VALUE_ID;
  ET_CHECK_OK_OR_RETURN_ERROR(defineFp32ValueForBf16(
      subgraph_ptr,
      graph,
      graph_node->output_id(),
      reduce_output,
      node,
      &reduce_result));

  ET_CHECK_OK_OR_RETURN_ERROR(
      convertIfDistinct(subgraph_ptr, reduce_input, reduce_source, node));

  xnn_status status = xnn_define_static_reduce_v2(
      subgraph_ptr,
      op_type,
      reduction_axes.size(),
      reduction_axes.data(),
      reduce_source,
      reduce_result,
      graph_node->flags());
  ET_CHECK_OR_RETURN_ERROR(
      status == xnn_status_success,
      Internal,
      "Failed to create %s node %i with code: %s",
      name,
      node->debug_handle(),
      xnn_status_to_string(status));

  return convertIfDistinct(subgraph_ptr, reduce_result, reduce_output, node);
}

#define _DEFINE_REDUCE_NODE(name, op_type)                        \
  Error define##name##Node(                                       \
      xnn_subgraph_t subgraph_ptr,                                \
      const std::unordered_map<uint32_t, uint32_t>& remapped_ids, \
      const NodePtr node,                                         \
      const fb_xnnpack::XNNGraph* graph) noexcept {               \
    return defineGenericReduceNode(                               \
        subgraph_ptr,                                             \
        remapped_ids,                                             \
        node->xnode_union_as_XNN##name(),                         \
        op_type,                                                  \
        node,                                                     \
        graph);                                                   \
  }

/*
Returns the pointer to the defineNode function that handles the given
XNode type
*/
#define _DEFINE(name)                     \
  case fb_xnnpack::XNodeUnion::XNN##name: \
    return &define##name##Node;

// Unary Ops with no params
_DEFINE_UNARY_NODE_NO_PARAMS(Sigmoid, xnn_unary_sigmoid)
_DEFINE_UNARY_NODE_NO_PARAMS(Floor, xnn_unary_floor)
_DEFINE_UNARY_NODE_NO_PARAMS(SquareRoot, xnn_unary_square_root)
_DEFINE_UNARY_NODE_NO_PARAMS(
    ReciprocalSquareRoot,
    xnn_unary_reciprocal_square_root)
_DEFINE_UNARY_NODE_NO_PARAMS(Ceiling, xnn_unary_ceiling)
_DEFINE_UNARY_NODE_NO_PARAMS(Gelu, xnn_unary_gelu)
_DEFINE_UNARY_NODE_NO_PARAMS(ApproxGelu, xnn_unary_approxgelu)
_DEFINE_UNARY_NODE_NO_PARAMS(Hardswish, xnn_unary_hardswish)
_DEFINE_UNARY_NODE_NO_PARAMS(Log, xnn_unary_log)
_DEFINE_UNARY_NODE_NO_PARAMS(Negate, xnn_unary_negate)
_DEFINE_UNARY_NODE_NO_PARAMS(Square, xnn_unary_square)
_DEFINE_UNARY_NODE_NO_PARAMS(Abs, xnn_unary_abs)
_DEFINE_UNARY_NODE_NO_PARAMS(Sin, xnn_unary_sine)
_DEFINE_UNARY_NODE_NO_PARAMS(Cos, xnn_unary_cosine)

// Unary Ops with min/max params
_DEFINE_UNARY_NODE_WITH_MINMAX(Clamp, xnn_unary_clamp)

// Unary Ops with specific params
_DEFINE_UNARY_NODE_WITH_LEAKY_RELU(LeakyReLU)
_DEFINE_UNARY_NODE_WITH_ELU(ELU)

// Binary Ops with params
_DEFINE_BINARY_NODE_WITH_MINMAX(Add, xnn_binary_add)
_DEFINE_BINARY_NODE_WITH_MINMAX(Subtract, xnn_binary_subtract)
_DEFINE_BINARY_NODE_WITH_MINMAX(Multiply, xnn_binary_multiply)
_DEFINE_BINARY_NODE_WITH_MINMAX(Div, xnn_binary_divide)

// Binary Ops without params
_DEFINE_BINARY_NODE_NO_PARAMS(Minimum, xnn_binary_minimum)
_DEFINE_BINARY_NODE_NO_PARAMS(Maximum, xnn_binary_maximum)

// Reduce Ops
_DEFINE_REDUCE_NODE(StaticMean, xnn_reduce_mean)

DefineNodeFunc getDefineNodeFunc(fb_xnnpack::XNodeUnion nodeType) {
  switch (nodeType) {
    // Binary ops
    _DEFINE(Add)
    _DEFINE(Subtract)
    _DEFINE(Multiply)
    _DEFINE(Div)
    _DEFINE(Minimum)
    _DEFINE(Maximum)

    // Unary ops
    _DEFINE(Softmax)
    _DEFINE(SquareRoot)
    _DEFINE(ReciprocalSquareRoot)
    _DEFINE(Ceiling)
    _DEFINE(Gelu)
    _DEFINE(ApproxGelu)
    _DEFINE(Hardswish)
    _DEFINE(Log)
    _DEFINE(Tanh)
    _DEFINE(Negate)
    _DEFINE(Square)
    _DEFINE(Clamp)
    _DEFINE(LeakyReLU)
    _DEFINE(ELU)
    _DEFINE(Exp)
    _DEFINE(Abs)
    _DEFINE(Floor)
    _DEFINE(PReLU)
    _DEFINE(Sigmoid)
    _DEFINE(Sin)
    _DEFINE(Cos)

    // Others
    _DEFINE(FullyConnected)
    _DEFINE(StaticTranspose)
    _DEFINE(Conv2d)
    _DEFINE(ConvTranspose2d)
    _DEFINE(StaticResizeBilinear2D)
    _DEFINE(StaticConstantPad)
    _DEFINE(AvgPooling2d)
    _DEFINE(DepthwiseConv2d)
    _DEFINE(MaxPooling2d)
    _DEFINE(Convert)
    _DEFINE(GlobalAvgPooling2d)
    _DEFINE(StaticMean)
    _DEFINE(StaticReshape)
    _DEFINE(DepthToSpace2d)
    _DEFINE(ArgMaxPooling2d)
    _DEFINE(Concatenate2)
    _DEFINE(Concatenate3)
    _DEFINE(Concatenate4)
    _DEFINE(Concatenate5)
    _DEFINE(StaticSlice)
    _DEFINE(BatchMatrixMultiply)
    _DEFINE(Copy)
    case fb_xnnpack::XNodeUnion::NONE:
    default: // Adding here as a catch all, just in case
      return &defineNotImplementedNode;
  }
}
#undef _DEFINE

/*
Serialized id of an xvalue, or XNN_INVALID_VALUE_ID if it is not a tensor.
*/
uint32_t getSerializedValueId(ValuePtr value) noexcept {
  const auto* tensor_value = getTensorValue(value);
  return tensor_value != nullptr ? tensor_value->id_out()
                                 : XNN_INVALID_VALUE_ID;
}

/*
Serialized ids of the values that XNNPACK copies into its own packed storage
while the runtime is created. Every other constant value is referenced by raw
pointer for the lifetime of the runtime, including a packed weight or bias that
another node also reads (a bias reused by a subtract, for example).
*/
std::unordered_set<uint32_t> getPackedValueIds(GraphPtr flatbuffer_graph) {
  using fb_xnnpack::XNodeUnion;
  static_assert(
      XNodeUnion::MAX == XNodeUnion::XNNStaticMean,
      "Handle the new XNodeUnion member in the switch below");
  std::unordered_set<uint32_t> packed_ids;
  std::vector<uint32_t> read_ids;
  auto reads = [&read_ids](std::initializer_list<uint32_t> ids) {
    read_ids.insert(read_ids.end(), ids);
  };
  auto unary = [&reads](auto n) { reads({n->input_id()}); };
  auto binary = [&reads](auto n) { reads({n->input1_id(), n->input2_id()}); };
  auto concat = [&reads](auto n) {
    reads(
        {n->input1_id(),
         n->input2_id(),
         n->input3_id(),
         n->input4_id(),
         n->input5_id()});
  };
  auto sdpa = [&reads](auto n) {
    reads(
        {n->query_id(),
         n->key_id(),
         n->value_id(),
         n->scale_id(),
         n->mask_id()});
  };
  auto packs = [&reads, &packed_ids](NodePtr node) {
    std::optional<PackingNodeIds> ids = getPackingNodeIds(node);
    if (!ids) {
      return false;
    }
    reads({ids->input_id});
    packed_ids.insert(ids->filter_id);
    if (ids->bias_id != XNN_INVALID_VALUE_ID) {
      packed_ids.insert(ids->bias_id);
    }
    return true;
  };

  for (auto node : *flatbuffer_graph->xnodes()) {
    const XNodeUnion type = node->xnode_union_type();
    if (node->xnode_union() != nullptr) {
      switch (type) {
        case XNodeUnion::XNNAdd:
          binary(node->xnode_union_as_XNNAdd());
          continue;
        case XNodeUnion::XNNDiv:
          binary(node->xnode_union_as_XNNDiv());
          continue;
        case XNodeUnion::XNNMinimum:
          binary(node->xnode_union_as_XNNMinimum());
          continue;
        case XNodeUnion::XNNMultiply:
          binary(node->xnode_union_as_XNNMultiply());
          continue;
        case XNodeUnion::XNNSubtract:
          binary(node->xnode_union_as_XNNSubtract());
          continue;
        case XNodeUnion::XNNMaximum:
          binary(node->xnode_union_as_XNNMaximum());
          continue;
        case XNodeUnion::XNNPReLU:
          binary(node->xnode_union_as_XNNPReLU());
          continue;
        case XNodeUnion::XNNBatchMatrixMultiply:
          binary(node->xnode_union_as_XNNBatchMatrixMultiply());
          continue;
        case XNodeUnion::XNNSoftmax:
          unary(node->xnode_union_as_XNNSoftmax());
          continue;
        case XNodeUnion::XNNSigmoid:
          unary(node->xnode_union_as_XNNSigmoid());
          continue;
        case XNodeUnion::XNNClamp:
          unary(node->xnode_union_as_XNNClamp());
          continue;
        case XNodeUnion::XNNFloor:
          unary(node->xnode_union_as_XNNFloor());
          continue;
        case XNodeUnion::XNNConvert:
          unary(node->xnode_union_as_XNNConvert());
          continue;
        case XNodeUnion::XNNGlobalAvgPooling2d:
          unary(node->xnode_union_as_XNNGlobalAvgPooling2d());
          continue;
        case XNodeUnion::XNNSquareRoot:
          unary(node->xnode_union_as_XNNSquareRoot());
          continue;
        case XNodeUnion::XNNCeiling:
          unary(node->xnode_union_as_XNNCeiling());
          continue;
        case XNodeUnion::XNNHardswish:
          unary(node->xnode_union_as_XNNHardswish());
          continue;
        case XNodeUnion::XNNNegate:
          unary(node->xnode_union_as_XNNNegate());
          continue;
        case XNodeUnion::XNNSquare:
          unary(node->xnode_union_as_XNNSquare());
          continue;
        case XNodeUnion::XNNAbs:
          unary(node->xnode_union_as_XNNAbs());
          continue;
        case XNodeUnion::XNNReciprocalSquareRoot:
          unary(node->xnode_union_as_XNNReciprocalSquareRoot());
          continue;
        case XNodeUnion::XNNLog:
          unary(node->xnode_union_as_XNNLog());
          continue;
        case XNodeUnion::XNNGelu:
          unary(node->xnode_union_as_XNNGelu());
          continue;
        case XNodeUnion::XNNTanh:
          unary(node->xnode_union_as_XNNTanh());
          continue;
        case XNodeUnion::XNNExp:
          unary(node->xnode_union_as_XNNExp());
          continue;
        case XNodeUnion::XNNSin:
          unary(node->xnode_union_as_XNNSin());
          continue;
        case XNodeUnion::XNNCopy:
          unary(node->xnode_union_as_XNNCopy());
          continue;
        case XNodeUnion::XNNCos:
          unary(node->xnode_union_as_XNNCos());
          continue;
        case XNodeUnion::XNNApproxGelu:
          unary(node->xnode_union_as_XNNApproxGelu());
          continue;
        case XNodeUnion::XNNStaticTranspose:
          unary(node->xnode_union_as_XNNStaticTranspose());
          continue;
        case XNodeUnion::XNNStaticResizeBilinear2D:
          unary(node->xnode_union_as_XNNStaticResizeBilinear2D());
          continue;
        case XNodeUnion::XNNStaticConstantPad:
          unary(node->xnode_union_as_XNNStaticConstantPad());
          continue;
        case XNodeUnion::XNNAvgPooling2d:
          unary(node->xnode_union_as_XNNAvgPooling2d());
          continue;
        case XNodeUnion::XNNMaxPooling2d:
          unary(node->xnode_union_as_XNNMaxPooling2d());
          continue;
        case XNodeUnion::XNNStaticReshape:
          unary(node->xnode_union_as_XNNStaticReshape());
          continue;
        case XNodeUnion::XNNArgMaxPooling2d:
          unary(node->xnode_union_as_XNNArgMaxPooling2d());
          continue;
        case XNodeUnion::XNNLeakyReLU:
          unary(node->xnode_union_as_XNNLeakyReLU());
          continue;
        case XNodeUnion::XNNELU:
          unary(node->xnode_union_as_XNNELU());
          continue;
        case XNodeUnion::XNNStaticSlice:
          unary(node->xnode_union_as_XNNStaticSlice());
          continue;
        case XNodeUnion::XNNDepthToSpace2d:
          unary(node->xnode_union_as_XNNDepthToSpace2d());
          continue;
        case XNodeUnion::XNNStaticMean:
          unary(node->xnode_union_as_XNNStaticMean());
          continue;
        case XNodeUnion::XNNConcatenate2:
          concat(node->xnode_union_as_XNNConcatenate2());
          continue;
        case XNodeUnion::XNNConcatenate3:
          concat(node->xnode_union_as_XNNConcatenate3());
          continue;
        case XNodeUnion::XNNConcatenate4:
          concat(node->xnode_union_as_XNNConcatenate4());
          continue;
        case XNodeUnion::XNNConcatenate5:
          concat(node->xnode_union_as_XNNConcatenate5());
          continue;
        case XNodeUnion::XNNFullyConnected:
        case XNodeUnion::XNNConv2d:
        case XNodeUnion::XNNDepthwiseConv2d:
        case XNodeUnion::XNNConvTranspose2d:
          if (packs(node)) {
            continue;
          }
          ET_LOG(
              Error,
              "Node type %u packs but getPackingNodeIds does not list it",
              static_cast<uint32_t>(type));
          return {};
        case XNodeUnion::XNNScaledDotProductAttention:
          sdpa(node->xnode_union_as_XNNScaledDotProductAttention());
          continue;
        case XNodeUnion::NONE:
          break;
      }
    }
    ET_LOG(
        Error,
        "Unknown XNNPACK node type %u: keeping every constant alive after init",
        static_cast<uint32_t>(type));
    return {};
  }

  for (uint32_t id : read_ids) {
    packed_ids.erase(id);
  }
  return packed_ids;
}

/*
Builds the xnnpack runtime object using the buffer pointer. The buffer pointer
must be a valid pointer to the serialized xnnpack object. It also fills the
XNNExecutor object with the built xnn_runtime and the input/output ids.
*/
ET_NODISCARD Error XNNCompiler::compileModel(
    const void* buffer_pointer,
    size_t num_bytes,
    XNNExecutor* executor,
    XNNWeightsCache* weights_cache,
    xnn_workspace_t workspace,
    const NamedDataMap* named_data_map,
    const XNNCompilerOptions& options) {
  Result<XNNHeader> header = XNNHeader::Parse(buffer_pointer, num_bytes);
  const uint8_t* flatbuffer_data = nullptr;
  const uint8_t* constant_data = nullptr;
  uint64_t constant_data_size = 0;
  size_t flatbuffer_size = 0;
  CompileAllocator compile_allocator;

  // Header status can only either be Error::Ok or Error::NotFound
  if (header.ok()) {
    flatbuffer_data = reinterpret_cast<const uint8_t*>(buffer_pointer) +
        header->flatbuffer_offset;
    flatbuffer_size = header->flatbuffer_size;
    constant_data = reinterpret_cast<const uint8_t*>(buffer_pointer) +
        header->constant_data_offset;
    constant_data_size = header->constant_data_size;
  } else if (header.error() == Error::NotFound) {
    flatbuffer_data = reinterpret_cast<const uint8_t*>(buffer_pointer);
    flatbuffer_size = num_bytes;
  } else {
    ET_LOG(Error, "XNNHeader may be corrupt");
    return header.error();
  }

  // Temporarily support identifier XN00 and XN01
  bool is_supported_version =
      strncmp(flatbuffers::GetBufferIdentifier(flatbuffer_data), "XN00", 4) ==
          0 ||
      strncmp(flatbuffers::GetBufferIdentifier(flatbuffer_data), "XN01", 4) ==
          0;
  ET_CHECK_OR_RETURN_ERROR(
      is_supported_version,
      DelegateInvalidCompatibility,
      "XNNPACK Delegate Serialization Format version identifier '%.4s' != expected XN00 or XN01'",
      flatbuffers::GetBufferIdentifier(flatbuffer_data));

  // Verify the FlatBuffer data integrity before accessing it. Without this,
  // malformed data could cause out-of-bounds reads when traversing the
  // FlatBuffer's internal offset tables.
  flatbuffers::Verifier verifier(flatbuffer_data, flatbuffer_size);
  ET_CHECK_OR_RETURN_ERROR(
      verifier.VerifyBuffer<fb_xnnpack::XNNGraph>(nullptr),
      DelegateInvalidCompatibility,
      "FlatBuffer verification failed; data may be truncated or corrupt");

  auto flatbuffer_graph = fb_xnnpack::GetXNNGraph(flatbuffer_data);
  ET_CHECK_OR_RETURN_ERROR(
      flatbuffer_graph != nullptr && flatbuffer_graph->xvalues() != nullptr &&
          flatbuffer_graph->xnodes() != nullptr,
      InvalidProgram,
      "Failed to deserialize XNNPACK flatbuffer graph; null graph, xvalues, or xnodes.");

  // initialize xnnpack
  xnn_status status = xnn_initialize(/*allocator =*/nullptr);
  ET_CHECK_OR_RETURN_ERROR(
      xnn_status_success == status,
      Internal,
      "XNN Initialize failed with code: %s",
      xnn_status_to_string(status));

  // create xnnpack subgraph
  uint32_t num_externs = flatbuffer_graph->num_externs();
  ET_CHECK_OR_RETURN_ERROR(
      num_externs <= 4096,
      InvalidProgram,
      "XNNPACK flatbuffer blob has num_externs (%u) which exceeds maximum (4096)."
      " This likely indicates a corrupted or invalid serialized graph",
      num_externs);

  xnn_subgraph_t subgraph_ptr = nullptr;
  status = xnn_create_subgraph(
      /*external_value_ids=*/num_externs,
      /*flags=*/0,
      &subgraph_ptr);
  ET_CHECK_OR_RETURN_ERROR(
      xnn_status_success == status,
      Internal,
      "XNN Subgraph creation failed with code: %s",
      xnn_status_to_string(status));

  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph(
      subgraph_ptr, &xnn_delete_subgraph);

  // mapping from old ids to new created value ids
  // The old ids that were serialied were generated AoT, since
  // we are re-defining tensor values, the defined IDs could be
  // different from the ones generated AoT, as a result, we need
  // a new mapping from the old ids to the newly created ones
  std::unordered_map<uint32_t, uint32_t> remapped_ids;
  // Invalid ids do not need to be remapped
  remapped_ids.emplace(XNN_INVALID_VALUE_ID, XNN_INVALID_VALUE_ID);

  // Buffers loaded from the named data map for values whose data XNNPACK packs
  // during runtime creation. They stay alive until the runtime exists and are
  // freed afterwards.
  std::vector<FreeableBuffer> unpacked_buffers;
  const std::unordered_set<uint32_t> packed_value_ids =
      getPackedValueIds(flatbuffer_graph);

  // External Ids for inputs and outputs
  std::vector<uint32_t> input_ids;
  std::vector<uint32_t> output_ids;
  Error err = Error::Ok;

  CacheNamingContext cache_naming;
  cache_naming.weights_cache = weights_cache;
  cache_naming.use_weight_cache = options.use_weight_cache;
  if (options.use_weight_cache) {
    for (auto value : *flatbuffer_graph->xvalues()) {
      cache_naming.values[getSerializedValueId(value)] = value;
    }
  }

  for (auto value : *flatbuffer_graph->xvalues()) {
    size_t prev_buffers = unpacked_buffers.size();
    // With the weights cache the buffers land in the cache rather than in
    // unpacked_buffers, so track its list too.
    size_t prev_cached_buffers =
        options.use_weight_cache ? weights_cache->get_num_unpacked_data() : 0;
    err = defineTensor(
        subgraph.get(),
        remapped_ids,
        value,
        flatbuffer_graph,
        constant_data,
        constant_data_size,
        input_ids,
        output_ids,
        compile_allocator,
        named_data_map,
        unpacked_buffers,
        weights_cache,
        options.use_weight_cache,
        cache_naming);

    if (err != Error::Ok) {
      return err;
    }

    // Operators that don't pack (PReLU, for example) keep raw pointers into
    // the constant data, so hand their buffers to the executor. A single value
    // can contribute more than one buffer: a quantized weight also loads its
    // scales.
    if (packed_value_ids.count(getSerializedValueId(value)) == 0) {
      for (size_t i = prev_buffers; i < unpacked_buffers.size(); i++) {
        executor->unpacked_buffers_.push_back(std::move(unpacked_buffers[i]));
      }
      unpacked_buffers.resize(prev_buffers);
      if (options.use_weight_cache) {
        weights_cache->take_unpacked_data_from(
            prev_cached_buffers, executor->unpacked_buffers_);
      }
    }
  }

  for (auto node : *flatbuffer_graph->xnodes()) {
    qualifyPackedNodeKernel(cache_naming, node);
    err = getDefineNodeFunc(node->xnode_union_type())(
        subgraph.get(), remapped_ids, node, flatbuffer_graph);
    if (err != Error::Ok) {
      return err;
    }
  }
  uint32_t runtime_flags = 0;

#if defined(ENABLE_XNNPACK_PROFILING) || defined(ET_EVENT_TRACER_ENABLED)
  runtime_flags |= XNN_FLAG_BASIC_PROFILING;
#endif

  xnn_runtime_t runtime_ptr = nullptr;

  xnn_weights_cache_t weights_cache_ptr = nullptr;
  if (options.use_weight_cache) {
    ET_CHECK_OR_RETURN_ERROR(
        unpacked_buffers.size() == 0,
        Internal,
        "Weight Cache is enabled, which means unpacked buffers should be owned by the cache");
    weights_cache_ptr = weights_cache->get_num_unpacked_data() > 0
        ? weights_cache->get()
        : nullptr;
  }

  executor->threadpool_ =
      ::executorch::extension::threadpool::get_shared_pthreadpool();
  // NOLINTBEGIN(facebook-hte-NullableDereference) - weights cache is allowed to
  // be null
  status = xnn_create_runtime_v4(
      subgraph.get(),
      weights_cache_ptr,
      workspace,
      executor->threadpool_.get(),
      runtime_flags,
      &runtime_ptr);
  // NOLINTEND(facebook-hte-NullableDereference)

  ET_CHECK_OR_RETURN_ERROR(
      xnn_status_success == status,
      Internal,
      "XNN Runtime creation failed with code: %s",
      xnn_status_to_string(status));

  std::vector<std::string> packed_weights_names;
  if (options.use_weight_cache) {
    // Constants XNNPACK does not pack were already moved to the executor in
    // the value loop above, so everything left here is safe to free.
    auto packed_weights_names_result = weights_cache->finalize_for_runtime();
    ET_CHECK_OR_RETURN_ERROR(
        packed_weights_names_result.ok(),
        Internal,
        "Failed to finalize weights cache after creating the xnn runtime");
    packed_weights_names = std::move(packed_weights_names_result.get());
  } else {
    // XNNPACK has copied these into its own packed storage.
    for (auto& buffer : unpacked_buffers) {
      buffer.Free();
    }
  }

  err = executor->initialize( // NOLINT: runtime_ptr is non-null
      runtime_ptr,
      std::move(input_ids),
      std::move(output_ids),
      std::move(packed_weights_names));

  return err;
};

} // namespace delegate
} // namespace xnnpack
} // namespace backends
} // namespace executorch
