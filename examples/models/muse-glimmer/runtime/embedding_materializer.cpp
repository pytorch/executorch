/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/embedding_materializer.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <algorithm>
#include <cstring>

namespace executorch::extension::llm {
using runtime::Error;

bool MuseGlimmerMaterializer::accepts(
    const batching::PreparedInput& input) const {
  return spec_ && input.kind() == MuseGlimmerPreparedInput::kind_tag() &&
      static_cast<const MuseGlimmerPreparedInput&>(input).compatible(*spec_);
}

runtime::Result<MuseGlimmerMaterializer::Rows> MuseGlimmerMaterializer::plan(
    const std::vector<batching::Input>& inputs,
    const EncodeImage& encode_image) const {
  if (!spec_ || spec_->hidden_dim <= 0 || spec_->max_forward_tokens <= 0 ||
      (spec_->activation_dtype != aten::ScalarType::Half &&
       spec_->activation_dtype != aten::ScalarType::BFloat16)) {
    return Error::InvalidArgument;
  }
  size_t total_rows = 0;
  for (const auto& input : inputs) {
    size_t total = 0;
    if (const auto* raw =
            std::get_if<batching::TokenInputPtr>(&input.payload)) {
      if (!*raw)
        return Error::InvalidArgument;
      total = (*raw)->size();
    } else {
      const auto& prepared =
          std::get<batching::PreparedInputPtr>(input.payload);
      if (!prepared || !accepts(*prepared))
        return Error::InvalidArgument;
      total = prepared->size();
    }
    if (input.offset > total || input.size == 0 ||
        input.size > total - input.offset ||
        input.size >
            static_cast<size_t>(spec_->max_forward_tokens) - total_rows) {
      return Error::InvalidArgument;
    }
    if (const auto* raw =
            std::get_if<batching::TokenInputPtr>(&input.payload)) {
      for (size_t i = input.offset; i < input.offset + input.size; ++i) {
        if ((**raw)[i] >= static_cast<uint64_t>(spec_->vocab_size)) {
          return Error::InvalidArgument;
        }
      }
    }
    total_rows += input.size;
  }
  if (total_rows == 0)
    return Error::InvalidArgument;
  const size_t hidden = spec_->hidden_dim;
  Rows rows;
  rows.tokens.reserve(total_rows);
  // Images planned to their last row; their device rows go once every input
  // is planned, so a later input of the same step reuses them.
  std::vector<const MuseGlimmerPreparedInput::ImageSlot*> finished;
  for (const auto& input : inputs) {
    const auto* raw = std::get_if<batching::TokenInputPtr>(&input.payload);
    const auto* prepared = raw
        ? nullptr
        : static_cast<const MuseGlimmerPreparedInput*>(
              std::get<batching::PreparedInputPtr>(input.payload).get());
    const auto* backing = prepared ? prepared->backing_.get() : nullptr;
    const auto& tokens = raw ? **raw : *backing->tokens_;
    size_t index = input.offset + (prepared ? prepared->start_ : 0);
    const size_t end = index + input.size;
    size_t image_index = 0;
    while (index < end) {
      while (backing && image_index < backing->images_.size()) {
        const auto span = backing->images_[image_index].span;
        if (index < span.offset + span.size)
          break;
        ++image_index;
      }
      const auto* slot = backing && image_index < backing->images_.size()
          ? &backing->images_[image_index]
          : nullptr;
      size_t count = 1;
      if (slot && index >= slot->span.offset) {
        if (!slot->rows) {
          ET_ASSIGN_OR_RETURN(image, encode_image(*slot->rgb));
          const auto& device = image.device_embeddings;
          if (image.hidden_dim != spec_->hidden_dim ||
              image.num_soft_tokens != slot->grid.soft_tokens ||
              (device ? !image.embeddings.empty() ||
                       static_cast<size_t>(device->numel()) !=
                           slot->span.size * hidden
                      : image.embeddings.size() != slot->span.size * hidden)) {
            return Error::InvalidProgram;
          }
          if (device) {
            slot->rows = device;
          } else {
            auto host = std::make_shared<std::vector<uint16_t>>(
                std::move(image.embeddings));
            slot->rows = make_tensor_ptr(
                {1,
                 static_cast<aten::SizesType>(slot->span.size),
                 static_cast<aten::SizesType>(hidden)},
                host->data(),
                spec_->activation_dtype,
                aten::Device(aten::DeviceType::CPU),
                aten::TensorShapeDynamism::STATIC,
                [host](void*) {});
            slot->rgb.reset();
          }
        }
        const size_t source_row = index - slot->span.offset;
        count = std::min(end - index, slot->span.size - source_row);
        rows.images.push_back(
            {rows.tokens.size(), count, slot->rows, source_row});
        // Device rows are released once planned to the image's end: the plan
        // holds them until its step is done.
        if (source_row + count == slot->span.size &&
            !slot->rows->device().is_cpu()) {
          finished.push_back(slot);
        }
      }
      for (size_t i = index; i < index + count; ++i) {
        rows.tokens.push_back(static_cast<int64_t>(tokens[i]));
      }
      index += count;
    }
  }
  for (const auto* slot : finished) {
    slot->rows.reset();
  }
  return rows;
}

runtime::Result<TensorPtr> MuseGlimmerMaterializer::materialize(
    const std::vector<batching::Input>& inputs,
    const EncodeImage& encode_image,
    const EmbedText& embed_text) const {
  ET_ASSIGN_OR_RETURN(rows, plan(inputs, encode_image));
  auto output = zeros(
      {1, static_cast<aten::SizesType>(rows.tokens.size()), spec_->hidden_dim},
      spec_->activation_dtype);
  auto* destination = static_cast<uint16_t*>(output->mutable_data_ptr());
  const size_t hidden = spec_->hidden_dim;
  std::vector<int64_t> text_tokens;
  std::vector<size_t> text_rows;
  size_t image = 0;
  for (size_t row = 0; row < rows.tokens.size();) {
    if (image < rows.images.size() && rows.images[image].row == row) {
      const auto& run = rows.images[image++];
      if (!run.embeddings->device().is_cpu()) {
        return Error::InvalidProgram;
      }
      std::memcpy(
          destination + row * hidden,
          static_cast<const uint16_t*>(run.embeddings->const_data_ptr()) +
              run.source_row * hidden,
          run.count * hidden * sizeof(uint16_t));
      row += run.count;
    } else {
      text_tokens.push_back(rows.tokens[row]);
      text_rows.push_back(row++);
    }
  }
  // All vision outputs are copied to host before embed_text can reuse arenas.
  if (!text_tokens.empty()) {
    ET_ASSIGN_OR_RETURN(text, embed_text(text_tokens));
    if (!text || text->dim() != 3 || text->size(0) != 1 ||
        text->size(1) != static_cast<int64_t>(text_tokens.size()) ||
        text->size(2) != spec_->hidden_dim ||
        text->scalar_type() != spec_->activation_dtype ||
        !text->device().is_cpu() || text->strides()[2] != 1 ||
        text->strides()[1] != spec_->hidden_dim ||
        text->const_data_ptr() == nullptr) {
      return Error::InvalidProgram;
    }
    const auto* source = static_cast<const uint16_t*>(text->const_data_ptr());
    for (size_t i = 0; i < text_rows.size(); ++i) {
      std::memcpy(
          destination + text_rows[i] * hidden,
          source + i * hidden,
          hidden * sizeof(uint16_t));
    }
  }
  return output;
}

} // namespace executorch::extension::llm
