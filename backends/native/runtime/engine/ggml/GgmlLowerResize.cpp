// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlGraphBuilder.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ggml-backend.h>
#include <ggml.h>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>

namespace ptn::ggml_detail {
namespace {

struct ResizeTapSpan {
  int64_t first;
  std::vector<float> weights;
};

enum class ResizeFilter { Linear, Cubic };

float aa_linear(float x) {
  x = std::abs(x);
  return x < 1.0f ? 1.0 - x : 0.0;
}

float aa_cubic(float x) {
  constexpr float a = -0.5f;
  x = std::abs(x);
  // ATen's AVX2 filter fuses these multiply-adds. Rounding a tiny tap to
  // zero changes its product with infinity to NaN.
  if (x < 1.0f) {
    const float p = std::fma(a + 2, x, -(a + 3));
    return std::fma(p * x, x, 1.0f);
  }
  if (x < 2.0f) {
    const float p = std::fma(a, x, -5 * a);
    return std::fma(std::fma(p, x, 8 * a), x, -4 * a);
  }
  return 0.0f;
}

// ATen's CPU AA filter uses F32 weights, clipped spans and half-pixel centers.
std::vector<ResizeTapSpan> resize_taps(
    int64_t input,
    int64_t output,
    ResizeFilter filter) {
  const float scale = static_cast<float>(input) / output;
  const float radius = filter == ResizeFilter::Linear ? 1.0f : 2.0f;
  const float support = scale >= 1.0f ? radius * scale : radius;
  const int64_t max_taps = static_cast<int64_t>(std::ceil(support)) * 2 + 1;
  const float invscale = scale >= 1.0f ? 1.0 / scale : 1.0;
  std::vector<ResizeTapSpan> spans;
  spans.reserve(output);
  for (int64_t i = 0; i < output; ++i) {
    const float center = scale * (i + 0.5);
    const int64_t first = std::max<int64_t>(center - support + 0.5, 0);
    const int64_t count = std::clamp<int64_t>(
        std::min<int64_t>(center + support + 0.5, input) - first, 0, max_taps);
    if (first < 0 || count <= 0 || first > input - count) {
      throw std::runtime_error(filter == ResizeFilter::Linear
              ? "ggml: bilinear AA tap span is out of range"
              : "ggml: bicubic AA tap span is out of range");
    }
    if (count > kResizeMaxTapSpan) {
      throw std::runtime_error("ggml: resize tap span exceeds resource limit");
    }
    ResizeTapSpan span{first, std::vector<float>(count)};
    float total = 0.0f;
    for (int64_t j = 0; j < count; ++j) {
      const float x = (j + first - center + 0.5) * invscale;
      span.weights[j] =
          filter == ResizeFilter::Linear ? aa_linear(x) : aa_cubic(x);
      total += span.weights[j];
    }
    if (total != 0.0f) {
      std::ranges::transform(
          span.weights, span.weights.begin(), [total](float w) {
            return w / total;
          });
    }
    spans.push_back(std::move(span));
  }
  return spans;
}

template <typename T>
ggml_tensor* resize_constant(
    ggml_context* ctx,
    std::vector<Upload>& uploads,
    ggml_type type,
    const std::vector<T>& values,
    int64_t ne0,
    int64_t ne1 = 1,
    int64_t ne2 = 1) {
  ggml_tensor* tensor = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  ggml_set_input(tensor);
  uploads.push_back(Upload{tensor, std::move(bytes), std::nullopt});
  return tensor;
}

// The resized axis is ne[0]; all remaining axes are independent features.
ggml_tensor* resize_axis(
    ggml_context* ctx,
    std::vector<Upload>& uploads,
    ggml_tensor* input,
    int64_t output,
    ResizeFilter filter) {
  const int64_t extent = input->ne[0];
  if (extent == output) {
    return input;
  }
  const auto spans = resize_taps(extent, output, filter);
  std::map<int64_t, std::vector<int64_t>> groups;
  for (int64_t i = 0; i < output; ++i) {
    groups[spans[i].weights.size()].push_back(i);
  }
  const int64_t features = ggml_nelements(input) / extent;
  ggml_tensor* table = ggml_cont(
      ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, input, extent, features)));
  std::vector<int32_t> restore(output);
  int32_t position = 0;
  ggml_tensor* combined = nullptr;
  for (const auto& [taps, outputs] : groups) {
    const int64_t count = static_cast<int64_t>(outputs.size());
    const size_t cells = checked_numel({count, taps});
    if (cells > static_cast<size_t>(kResizeMaxGatherRows)) {
      throw std::runtime_error("ggml: resize gather rows exceed I32 limit");
    }
    checked_nbytes({features, count, taps}, ScalarType::Float);
    std::vector<int32_t> indices(cells);
    std::vector<float> weights(cells);
    for (int64_t k = 0; k < count; ++k) {
      const ResizeTapSpan& span = spans[outputs[k]];
      restore[outputs[k]] = position++;
      for (int64_t j = 0; j < taps; ++j) {
        const size_t at = j * count + k;
        indices[at] = static_cast<int32_t>(span.first + j);
        weights[at] = span.weights[j];
      }
    }
    ggml_tensor* gathered = ggml_get_rows(
        ctx,
        table,
        resize_constant(ctx, uploads, GGML_TYPE_I32, indices, cells));
    gathered = ggml_reshape_3d(ctx, gathered, features, count, taps);
    ggml_tensor* products = ggml_mul(
        ctx,
        gathered,
        resize_constant(ctx, uploads, GGML_TYPE_F32, weights, 1, count, taps));
    // Even zero weights inside the native span must multiply NaN/Inf. Outside
    // it nothing is gathered. Sequential F32 adds avoid sum_rows' double sum.
    ggml_tensor* sum =
        ggml_view_2d(ctx, products, features, count, products->nb[1], 0);
    for (int64_t j = 1; j < taps; ++j) {
      sum = ggml_add(
          ctx,
          sum,
          ggml_view_2d(
              ctx,
              products,
              features,
              count,
              products->nb[1],
              j * products->nb[2]));
    }
    combined = combined == nullptr ? sum : ggml_concat(ctx, combined, sum, 1);
  }
  ggml_tensor* ordered = ggml_get_rows(
      ctx,
      combined,
      resize_constant(ctx, uploads, GGML_TYPE_I32, restore, output));
  return ggml_reshape_4d(
      ctx,
      ggml_cont(ctx, ggml_transpose(ctx, ordered)),
      output,
      input->ne[1],
      input->ne[2],
      input->ne[3]);
}

} // namespace

void GraphBuilder::lower_resize2d_aa(const Node& node) {
  const bool bilinear =
      op_key(node.target) == "aten._upsample_bilinear2d_aa.default";
  const ResizeFilter filter =
      bilinear ? ResizeFilter::Linear : ResizeFilter::Cubic;
  const std::string mode = bilinear ? "bilinear" : "bicubic";
  if (gpu_) {
    const std::string_view registry =
        ggml_backend_reg_name(ggml_backend_dev_backend_reg(gpu_));
    if (registry != "CUDA" && registry != "ROCm") {
      throw std::runtime_error("ggml: " + mode + " AA requires CPU, CUDA or HIP");
    }
  }
  const ValueId input_id = tensor_arg_id(node, "self", 0);
  const TensorRef input = tensor(input_id);
  const TensorMeta& meta = method_.graph.value(input_id).tensor_meta();
  const auto ids = output_ids(node);
  if (meta.dtype != ScalarType::Float || meta.quant ||
      input.tensor->type != GGML_TYPE_F32 || input.sizes.size() != 4 ||
      ids.size() != 1 ||
      method_.graph.value(ids.front()).tensor_meta().dtype !=
          ScalarType::Float ||
      bool_arg(node, "align_corners", 2, false)) {
    throw std::runtime_error(
        "ggml: " + mode + " AA supports only unquantized F32 NCHW rank-4 "
        "tensors with align_corners=False");
  }
  for (const auto& [name, at] :
       {std::pair{"scales_h", size_t{3}}, std::pair{"scales_w", size_t{4}}}) {
    const NamedArgument* scale = find_arg(node, name, at);
    if (scale != nullptr && scale->arg.kind() != ArgKind::None) {
      throw std::runtime_error(
          "ggml: " + mode + " AA requires output_size without explicit scales");
    }
  }
  const auto output = int_list(require_arg(node, "output_size", 1).arg);
  constexpr int64_t kMaxExtent = std::numeric_limits<int32_t>::max() / 4;
  if (output.size() != 2 ||
      std::ranges::any_of(
          input.sizes, [](int64_t size) { return size <= 0; }) ||
      std::ranges::any_of(
          output,
          [](int64_t size) { return size <= 0 || size > kMaxExtent; }) ||
      input.sizes[2] > kMaxExtent || input.sizes[3] > kMaxExtent) {
    throw std::runtime_error(
        "ggml: " + mode + " AA needs positive dimensions and spatial extents "
        "within the I32 tap range");
  }
  const std::vector<int64_t> sizes{
      input.sizes[0], input.sizes[1], output[0], output[1]};
  checked_nbytes(sizes, ScalarType::Float);
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* result =
      resize_axis(ctx, instance_.uploads, contiguous(input.tensor), output[1], filter);
  if (input.sizes[2] != output[0]) {
    result = ggml_cont(ctx, ggml_permute(ctx, result, 1, 0, 2, 3));
    result = resize_axis(ctx, instance_.uploads, result, output[0], filter);
    result = ggml_cont(ctx, ggml_permute(ctx, result, 1, 0, 2, 3));
  }
  if (result == input.tensor) {
    result = materialize(result);
  }
  set_single_output(node, TensorRef{result, sizes});
}

} // namespace ptn::ggml_detail
