// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_encoder.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include <executorch/backends/native/runtime/Annotations.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/examples/models/muse-glimmer/vision/preprocess.h>

namespace executorch::extension::llm {
namespace {
namespace vision = executorch::examples::muse_glimmer_vision;
using ptn::ScalarType;
constexpr char kMethod[] = "vision_encoder";
constexpr int64_t kPatchWidth = vision::kPatchDim;
constexpr int64_t kRopeWidth = vision::kHeadDim;
constexpr int64_t kMaxSerializedPatches = 16384;
struct InputSpec {
  std::string_view name;
  ScalarType dtype;
};
constexpr std::array<InputSpec, 9> kInputs = {{
    {"patches", ScalarType::Float},
    {"window_index", ScalarType::Long},
    {"reverse_index", ScalarType::Long},
    {"rope_cos", ScalarType::Float},
    {"rope_sin", ScalarType::Float},
    {"interp_indices", ScalarType::Long},
    {"interp_weights", ScalarType::Float},
    {"pixel_index", ScalarType::Long},
    {"window_mask", ScalarType::Float},
}};

struct Shape {
  std::vector<int64_t> lower;
  std::vector<int64_t> upper;
};

std::array<Shape, 9> input_shapes(int64_t lo, int64_t hi) {
  return {
      {{{lo, kPatchWidth}, {hi, kPatchWidth}},
       {{lo}, {hi}},
       {{lo}, {hi}},
       {{lo, kRopeWidth}, {hi, kRopeWidth}},
       {{lo, kRopeWidth}, {hi, kRopeWidth}},
       {{lo, 4}, {hi, 4}},
       {{lo, 4}, {hi, 4}},
       {{lo}, {hi}},
       {{1, 1, lo, lo}, {1, 1, hi, hi}}}};
}

bool tensor_matches(
    const ptn::TensorMeta& meta,
    ScalarType type,
    const Shape& shape) {
  const auto& lower =
      meta.lower_bounds.empty() ? meta.sizes : meta.lower_bounds;
  return meta.dtype == type && !meta.quant && meta.is_contiguous() &&
      lower == shape.lower && meta.sizes == shape.upper;
}

struct VisionContract {
  int64_t merge;
  PositionOrder order;
};

// The merge size and position order of a vision PTN that declares the vision
// namespace's vision_encoder and its strict vision.* metadata, which the host
// serves.
VisionContract check_vision_contract(const ptn::Package& package) {
  try {
    if (!ptn::Annotations(package, "vision", ptn::kVisionAnnotationsVersion)
             .has_method(kMethod)) {
      throw std::invalid_argument(
          "vision PTN declares no vision_encoder in its vision annotations");
    }
    const auto merge = package.metadata_int("vision.spatial_merge_size");
    const auto projected = package.metadata_bool("vision.includes_projection");
    const auto order = package.metadata_string("vision.position_order");
    if (!merge || !projected || !order) {
      throw std::invalid_argument(
          "vision PTN needs vision.spatial_merge_size, "
          "vision.includes_projection and vision.position_order");
    }
    if (*merge < 1) {
      throw std::invalid_argument("vision.spatial_merge_size must be >= 1");
    }
    if (!*projected) {
      throw std::invalid_argument(
          "vision.includes_projection false: rows without the projector are "
          "unsupported in vision 0.1");
    }
    const auto position_order = parse_position_order(*order);
    if (*merge != vision::kDownsample) {
      throw std::invalid_argument(
          "vision.spatial_merge_size " + std::to_string(*merge) +
          ": the host preprocessor merges " +
          std::to_string(vision::kDownsample) + " x " +
          std::to_string(vision::kDownsample) + " patches");
    }
    return {*merge, position_order};
  } catch (const std::invalid_argument&) {
    throw;
  } catch (const std::exception& error) {
    throw std::invalid_argument(std::string("vision PTN: ") + error.what());
  }
}

std::pair<size_t, size_t> check_vision_signature(
    const ptn::Method& method,
    int64_t merge) {
  const auto& g = method.graph;
  if (g.input_ids.size() != kInputs.size() || g.output_ids.size() != 1 ||
      method.output_specs.size() != 1 ||
      method.output_specs[0].kind != ptn::OutputKind::UserOutput) {
    throw std::invalid_argument(
        "vision_encoder must have nine inputs and one result");
  }
  if (!g.value(g.input_ids[0]).is_tensor()) {
    throw std::invalid_argument("vision_encoder patches must be a tensor");
  }
  const auto& patches = g.value(g.input_ids[0]).tensor_meta();
  if (patches.sizes.size() != 2) {
    throw std::invalid_argument("vision_encoder patches must have rank two");
  }
  const int64_t group = merge * merge;
  const int64_t max = patches.sizes[0];
  if (max < 2 * group || max > kMaxSerializedPatches || max % group) {
    throw std::invalid_argument("vision_encoder has invalid patch bounds");
  }
  const auto shapes = input_shapes(2 * group, max);
  for (size_t i = 0; i < kInputs.size(); ++i) {
    const auto& value = g.value(g.input_ids[i]);
    if (value.name != kInputs[i].name || !value.is_tensor() ||
        !tensor_matches(value.tensor_meta(), kInputs[i].dtype, shapes[i])) {
      throw std::invalid_argument(
          "invalid vision_encoder input: " + std::string(kInputs[i].name));
    }
  }
  // [1, N, H]: N merged rows of an image's patches.
  const auto& out = g.value(g.output_ids[0]).tensor_meta();
  if (out.sizes.size() != 3 || out.sizes[2] <= 0 ||
      !tensor_matches(
          out,
          ScalarType::Float,
          {{1, 2, out.sizes[2]}, {1, max / group, out.sizes[2]}})) {
    throw std::invalid_argument("invalid vision_encoder output rows");
  }
  return {static_cast<size_t>(max), static_cast<size_t>(out.sizes[2])};
}
} // namespace

std::string NativeVisionEncoder::mmproj_sha256() const {
  return package_->metadata_string("general.source.gguf.sha256").value_or("");
}

NativeVisionEncoder::NativeVisionEncoder(
    const std::string& path,
    size_t operator_max_patches) {
  package_ = std::make_shared<const ptn::Package>(ptn::Package::load(path));
  const auto bytes = package_->program_bytes();
  program_ = std::make_shared<const ptn::Program>(
      ptn::Program::load(bytes.data(), bytes.size()));
  const auto contract = check_vision_contract(*package_);
  merge_ = contract.merge;
  position_order_ = contract.order;
  const auto [bound, width] =
      check_vision_signature(program_->get_method(kMethod), merge_);
  const auto group = static_cast<size_t>(merge_ * merge_);
  max_patches_ = std::min(bound, kNativeDenseMaskMaxPatches);
  if (operator_max_patches) {
    max_patches_ = std::min(max_patches_, operator_max_patches);
  }
  max_patches_ -= max_patches_ % group;
  if (max_patches_ < 2 * group) {
    throw std::invalid_argument("vision patch limit must fit two merge groups");
  }
  hidden_width_ = width;
}

NativeVisionEncoder::~NativeVisionEncoder() = default;

void NativeVisionEncoder::initialize(
    ptn::EngineHost& host,
    const ptn::EngineExecutionPolicy& policy) {
  context_ = host.create_context_with_policy(program_, package_, {}, policy);
  executable_ = context_->compile(kMethod);
}

std::vector<float> NativeVisionEncoder::encode(
    const MuseGlimmerRGBImage& image,
    const MuseGlimmerImageGrid& grid) {
  if (!executable_) {
    throw std::logic_error("vision encoder was not initialized");
  }
  const auto data = make_native_vision_inputs(
      image, grid, max_patches_, merge_, position_order_);
  const auto p = static_cast<int64_t>(data.count);
  const int64_t rows = p / (merge_ * merge_);
  const auto shapes = input_shapes(p, p);
  const auto bind = [&](size_t i, const auto& values, ScalarType type) {
    executable_->resize_input(i, shapes[i].upper);
    executable_->set_input(i, values.data(), values.size(), type);
  };
  bind(0, data.patches, ScalarType::Float);
  bind(1, data.window_index, ScalarType::Long);
  bind(2, data.reverse_index, ScalarType::Long);
  bind(3, data.rope_cos, ScalarType::Float);
  bind(4, data.rope_sin, ScalarType::Float);
  bind(5, data.interp_indices, ScalarType::Long);
  bind(6, data.interp_weights, ScalarType::Float);
  bind(7, data.pixel_index, ScalarType::Long);
  bind(8, data.window_mask, ScalarType::Float);
  executable_->execute();
  if (executable_->output_sizes(0) !=
      std::vector<int64_t>{1, rows, static_cast<int64_t>(hidden_width_)}) {
    throw std::runtime_error("vision_encoder returned the wrong image rows");
  }
  std::vector<float> out(static_cast<size_t>(rows) * hidden_width_);
  executable_->get_output(0, out.data(), out.size(), ScalarType::Float);
  return out;
}

} // namespace executorch::extension::llm
