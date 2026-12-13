/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/examples/models/muse-glimmer/runtime/prompt_preparation.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <functional>

namespace executorch::extension::llm {

// Executor-private physical slice assembly. Image encodings are shared by all
// slices of one prepared input. Both callbacks run on the engine thread.
class MuseGlimmerMaterializer final {
 public:
  using EncodeImage = std::function<runtime::Result<PreparedMuseGlimmerImage>(
      const MuseGlimmerRGBImage&)>;
  using EmbedText =
      std::function<runtime::Result<TensorPtr>(const std::vector<int64_t>&)>;

  // Rows [row, row + count) of the slices are rows [source_row, source_row +
  // count) of an image's [1, soft_tokens, hidden] encoding, in host or device
  // memory as encode_image returned it.
  struct ImageRows {
    size_t row;
    size_t count;
    TensorPtr embeddings;
    size_t source_row;
  };
  // Every row of the slices, in order: its token, a placeholder for image
  // rows, and the runs of image rows.
  struct Rows {
    std::vector<int64_t> tokens;
    std::vector<ImageRows> images;
  };

  explicit MuseGlimmerMaterializer(
      std::shared_ptr<const MuseGlimmerPreparationSpec> spec)
      : spec_(std::move(spec)) {}
  bool accepts(const batching::PreparedInput& input) const;
  // Encodes each image the slices reach that has no encoding: not encoded yet,
  // or whose device rows a plan reaching its last row released.
  runtime::Result<Rows> plan(
      const std::vector<batching::Input>& inputs,
      const EncodeImage& encode_image) const;
  // The planned rows as one host [1, rows, hidden] tensor. Image encodings
  // must be on the host.
  runtime::Result<TensorPtr> materialize(
      const std::vector<batching::Input>& inputs,
      const EncodeImage& encode_image,
      const EmbedText& embed_text) const;

 private:
  std::shared_ptr<const MuseGlimmerPreparationSpec> spec_;
};

} // namespace executorch::extension::llm
