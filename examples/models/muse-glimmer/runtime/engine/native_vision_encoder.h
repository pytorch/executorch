// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_inputs.h>

namespace executorch::extension::llm {

class NativeVisionEncoder final {
 public:
  // An operator_max_patches of zero leaves the PTN's bound and
  // kNativeDenseMaskMaxPatches as the limit.
  NativeVisionEncoder(const std::string& path, size_t operator_max_patches);
  ~NativeVisionEncoder();

  // These operations run on the decoder's engine thread.
  void initialize(
      ptn::EngineHost& host,
      const ptn::EngineExecutionPolicy& policy);
  std::vector<float> encode(
      const MuseGlimmerRGBImage& image,
      const MuseGlimmerImageGrid& grid);

  size_t max_patches() const {
    return max_patches_;
  }
  size_t hidden_width() const {
    return hidden_width_;
  }
  // The mmproj SHA-256 the vision PTN records, or empty.
  std::string mmproj_sha256() const;
  // The side of the patch blocks that merge into one row.
  int64_t merge() const {
    return merge_;
  }
  PositionOrder position_order() const {
    return position_order_;
  }

 private:
  std::shared_ptr<const ptn::Package> package_;
  std::shared_ptr<const ptn::Program> program_;
  std::unique_ptr<ptn::EngineContext> context_;
  std::unique_ptr<ptn::EngineExecutable> executable_;
  size_t max_patches_ = 0;
  size_t hidden_width_ = 0;
  int64_t merge_ = 0;
  PositionOrder position_order_ = PositionOrder::kWidthHeight;
};

} // namespace executorch::extension::llm
