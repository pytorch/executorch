/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/embedding_materializer.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_video_sampling.h>
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/batching/test/fake_executor.h>
#include <executorch/extension/llm/serving/serving_runtime.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <nlohmann/json.hpp>
#include <pytorch/tokenizers/tokenizer.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm = executorch::extension::llm;
namespace batch = llm::batching;
namespace serving = llm::serving;
namespace ext = executorch::extension;
using executorch::aten::ScalarType;
using executorch::runtime::Error;
using executorch::runtime::Result;

namespace {
void require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::shared_ptr<const llm::MuseGlimmerPreparationSpec> spec(
    ScalarType dtype = ScalarType::Half,
    bool vision = true,
    llm::MuseGlimmerImageLimits limits = {1024, 128, 4096}) {
  return std::make_shared<const llm::MuseGlimmerPreparationSpec>(
      llm::MuseGlimmerPreparationSpec{
          dtype, 2, 100, 4, 201000, vision, 16, limits});
}
std::shared_ptr<llm::MuseGlimmerPreparedInput> image_input(
    std::shared_ptr<const llm::MuseGlimmerPreparationSpec> identity,
    uint8_t pixel = 1,
    int32_t width = 56,
    int32_t height = 28) {
  return std::make_shared<llm::MuseGlimmerPreparedInput>(
      std::move(identity),
      std::vector<batch::Token>{200000, 11, 200092, 200092, 12},
      llm::MuseGlimmerRGBImage{
          std::vector<uint8_t>(static_cast<size_t>(width) * height * 3, pixel),
          width,
          height},
      llm::MuseGlimmerImageGrid{height, width, 2},
      llm::MuseGlimmerImageSpan{2, 2});
}

class Tokenizer final : public tokenizers::Tokenizer {
 public:
  mutable size_t encodes = 0;
  tokenizers::Error load(const std::string&) override {
    return tokenizers::Error::Ok;
  }
  tokenizers::Result<std::vector<uint64_t>>
  encode(const std::string& text, int8_t, int8_t) const override {
    ++encodes;
    if (text == "bos")
      return std::vector<uint64_t>{200000, 11};
    std::vector<uint64_t> tokens;
    for (unsigned char c : text)
      tokens.push_back(c);
    return tokens;
  }
  tokenizers::Result<std::string> decode(uint64_t, uint64_t value, bool)
      const override {
    return std::to_string(value);
  }
  tokenizers::Result<std::string> id_to_piece(uint64_t value) const override {
    return std::to_string(value);
  }
  tokenizers::Result<uint64_t> piece_to_id(const std::string&) const override {
    return tokenizers::Error::Internal;
  }
};

serving::ModelPreparationResult prepare(
    const nlohmann::json& request,
    const serving::PromptPreparationContext& context,
    std::shared_ptr<const llm::MuseGlimmerPreparationSpec> identity) {
  auto source = llm::prepare_muse_glimmer_prompt(request, context, identity);
  if (auto* error = std::get_if<serving::ServingError>(&source))
    return *error;
  return llm::prepare_muse_glimmer_input(
      context, std::get<serving::PromptInput>(source), std::move(identity));
}

class PositionalTableFile final {
 public:
  PositionalTableFile()
      : path_((std::filesystem::temp_directory_path() /
               "muse-glimmer-pos-embed-XXXXXX")
                  .string()),
        fd_(mkstemp(path_.data())) {
    require(fd_ >= 0, "cannot create positional-table fixture");
  }
  ~PositionalTableFile() {
    close(fd_);
    std::remove(path_.c_str());
  }
  PositionalTableFile(const PositionalTableFile&) = delete;
  PositionalTableFile& operator=(const PositionalTableFile&) = delete;

  const std::string& path() const {
    return path_;
  }
  void resize(int64_t bytes) const {
    require(
        ftruncate(fd_, bytes) == 0, "cannot resize positional-table fixture");
  }

 private:
  std::string path_;
  int fd_;
};

void materialization() {
  for (auto dtype : {ScalarType::Half, ScalarType::BFloat16}) {
    auto identity = spec(dtype);
    auto backing = image_input(identity);
    auto before = backing->suffix(1);
    auto inside = backing->suffix(3);
    auto after = backing->suffix(4);
    require(
        before && inside && after && before->size() == 4 &&
            inside->size() == 2 && after->size() == 1,
        "valid suffix rejected or sized incorrectly");
    require(
        !backing->suffix(5) && !backing->suffix(6),
        "empty/OOB suffix accepted");
    require(backing->suffix(0)->size() == 5, "full suffix lost positions");
    llm::MuseGlimmerMaterializer materializer(identity);
    int encodes = 0;
    int embeds = 0;
    auto encode = [&](const llm::MuseGlimmerRGBImage&)
        -> Result<llm::PreparedMuseGlimmerImage> {
      ++encodes;
      return llm::PreparedMuseGlimmerImage{{101, 102, 103, 104}, 2, 2, 0};
    };
    auto embed =
        [&](const std::vector<int64_t>& tokens) -> Result<ext::TensorPtr> {
      ++embeds;
      auto result =
          ext::zeros({1, static_cast<int32_t>(tokens.size()), 2}, dtype);
      auto* data = static_cast<uint16_t*>(result->mutable_data_ptr());
      for (size_t i = 0; i < tokens.size(); ++i)
        data[2 * i] = data[2 * i + 1] = static_cast<uint16_t>(tokens[i]);
      return result;
    };
    auto text_tail =
        materializer.materialize({{1, false, 0, 1, after, 0}}, encode, embed);
    require(
        text_tail.ok() && encodes == 0 &&
            static_cast<const uint16_t*>((*text_tail)->const_data_ptr())[0] ==
                12,
        "text suffix encoded unused image or selected wrong token");
    embeds = 0;
    auto raw = std::make_shared<const std::vector<batch::Token>>(
        std::vector<batch::Token>{99});
    auto a = materializer.materialize(
        {{1, false, 0, 3, batch::PreparedInputPtr(backing), 0}}, encode, embed);
    require(a.ok(), "first slice failed");
    const auto* ad = static_cast<const uint16_t*>((*a)->const_data_ptr());
    require(
        ad[2] == 11 && ad[4] == 101 && ad[5] == 102,
        "text/image first splice wrong");
    auto b = materializer.materialize(
        {{1, true, 3, 2, batch::PreparedInputPtr(backing), 0},
         {2, true, 0, 1, raw, 50}},
        encode,
        embed);
    require(b.ok(), "split image plus raw feedback failed");
    const auto* bd = static_cast<const uint16_t*>((*b)->const_data_ptr());
    require(
        bd[0] == 103 && bd[1] == 104 && bd[2] == 12 && bd[4] == 99,
        "offset-based scatter wrong");
    require(
        encodes == 1 && embeds == 2,
        "image not once or text not gathered once per step");
    require(ad[4] == 101, "returned physical tensor was borrowed");
    auto repeated = materializer.materialize(
        {{3, false, 2, 2, batch::PreparedInputPtr(backing), 0}}, encode, embed);
    require(
        repeated.ok() && encodes == 1 && embeds == 2,
        "image-only replay used embed/cursor");
    auto other = image_input(identity);
    auto pair = materializer.materialize(
        {{1, false, 2, 1, batch::PreparedInputPtr(backing), 0},
         {2, false, 3, 1, batch::PreparedInputPtr(other), 0}},
        encode,
        embed);
    require(
        pair.ok() && encodes == 2,
        "packed independent backing encoding incorrect");
    auto nested = before->suffix(1);
    auto late = backing->suffix(3);
    require(
        nested && late && nested->size() == 3 && late->size() == 2,
        "nested or post-encode suffix size wrong");
    backing.reset();
    for (const auto& view : {before, inside, after, nested, late}) {
      require(
          view->kind() == llm::MuseGlimmerPreparedInput::kind_tag() &&
              view->prefix_identity() &&
              view->prefix_identity()->size() == view->size(),
          "suffix type or identity changed");
    }
    auto slices = materializer.materialize(
        {{1, false, 1, 1, before, 30},
         {2, false, 0, 1, inside, 40},
         {3, false, 1, 1, nested, 50},
         {4, false, 0, 1, late, 60}},
        encode,
        embed);
    require(
        slices.ok() && encodes == 2 && embeds == 2,
        "suffix cache not shared after original destruction");
    const auto* sd = static_cast<const uint16_t*>((*slices)->const_data_ptr());
    require(
        sd[0] == 101 && sd[2] == 103 && sd[4] == 103 && sd[6] == 103,
        "view-relative or nested nonzero offset splice wrong");
    require(
        !materializer.materialize({{1, false, 1, 2, inside, 0}}, encode, embed)
             .ok(),
        "suffix-local bounds ignored");
  }
}

llm::MultimodalInput two_row_image(uint8_t pixel) {
  return llm::make_image_input(
      llm::Image(std::vector<uint8_t>(56 * 28 * 3, pixel), 56, 28, 3));
}

void multi_image_slices() {
  Tokenizer tokenizer;
  auto identity = spec();
  serving::PromptPreparationContext context{tokenizer, 99, {}};
  auto prepare_pair = [&](uint8_t second) {
    serving::PromptInput input{
        {two_row_image(1), two_row_image(second), llm::make_token_input({19})}};
    return std::get<batch::PreparedInputPtr>(
        llm::prepare_muse_glimmer_input(context, std::move(input), identity));
  };
  auto ab = prepare_pair(2);
  auto prefix = ab->prefix_identity();
  require(
      prefix && prefix->spans.size() == 5 && prefix->size() == 10 &&
          *std::get<batch::TokenSpan>(prefix->spans[0]).tokens ==
              std::vector<batch::Token>(
                  {200000,
                   200080,
                   200092,
                   200092,
                   200081,
                   200080,
                   200092,
                   200092,
                   200081,
                   19}) &&
          batch::common_prefix(*prefix, *prepare_pair(2)->prefix_identity()) ==
              10 &&
          batch::common_prefix(*prefix, *prepare_pair(3)->prefix_identity()) ==
              6,
      "adjacent A+B must frame both images and match A+C through B start");
  auto inside = ab->suffix(3);
  auto nested = inside->suffix(4);
  const auto middle = inside->prefix_identity();
  const auto& a = std::get<batch::OpaqueSpan>(middle->spans[0]);
  const auto& b = std::get<batch::OpaqueSpan>(middle->spans[2]);
  require(
      a.offset == 1 && a.size == 1 && b.offset == 0 && b.size == 2 &&
          a.key != b.key &&
          std::get<batch::OpaqueSpan>(nested->prefix_identity()->spans[0])
                  .offset == 1,
      "partial suffix lost image-local row identity");

  llm::MuseGlimmerMaterializer materializer(identity);
  std::vector<uint8_t> calls;
  std::vector<std::vector<int64_t>> embedded_ids;
  auto encode = [&](const llm::MuseGlimmerRGBImage& rgb)
      -> Result<llm::PreparedMuseGlimmerImage> {
    const uint8_t pixel = rgb.rgb.front();
    calls.push_back(pixel);
    std::vector<uint16_t> data(4);
    for (size_t i = 0; i < data.size(); ++i)
      data[i] = 100 * pixel + i;
    return llm::PreparedMuseGlimmerImage{std::move(data), 2, 2, 0};
  };
  auto embed = [&](const std::vector<int64_t>& ids) -> Result<ext::TensorPtr> {
    embedded_ids.push_back(ids);
    return ext::zeros(
        {1, static_cast<int32_t>(ids.size()), 2}, ScalarType::Half);
  };
  auto check = [&](const batch::PreparedInputPtr& view,
                   size_t offset,
                   const std::vector<uint16_t>& expected) {
    auto tensor = materializer.materialize(
        {{1, false, offset, expected.size() / 2, view, 0}}, encode, embed);
    require(
        tensor.ok() &&
            std::equal(
                expected.begin(),
                expected.end(),
                static_cast<const uint16_t*>((*tensor)->const_data_ptr())),
        "multi-image slice selected wrong embedding rows");
  };
  check(nested, 0, {202, 203, 0, 0, 0, 0});
  require(calls == std::vector<uint8_t>{2}, "suffix encoded skipped image A");
  check(ab, 2, {100, 101});
  ab.reset();
  check(inside, 0, {102, 103, 0, 0, 0, 0, 200, 201});
  require(
      calls == std::vector<uint8_t>({2, 1}) &&
          embedded_ids ==
              std::vector<std::vector<int64_t>>(
                  {{200081, 19}, {200081, 200080}}),
      "replayed slice re-encoded an image or embedded wrong boundary IDs");
}

// Uppercase letters denote solid-color images; lowercase letters are text.
// A logical row is (token, 0) or (pixel, one-based image row). Equal images
// share a logical identity but each occurrence has its own lazy encoding.
struct MatrixPrompt {
  std::vector<std::pair<int, int>> rows{{200000, 0}}; // BOS
  std::vector<batch::PrefixIdentityPtr> suffixes;
};

MatrixPrompt check_matrix_prompt(
    const std::string& layout,
    const serving::PromptPreparationContext& context,
    const std::shared_ptr<const llm::MuseGlimmerPreparationSpec>& identity) {
  MatrixPrompt prompt;
  serving::PromptInput input;
  for (char c : layout) {
    if (c >= 'a') {
      input.segments.push_back(llm::make_text_input(std::string(1, c)));
      prompt.rows.emplace_back(c, 0);
    } else {
      const int count = 1 + (c - 'A') % 3;
      const int width = 28 * count;
      input.segments.push_back(llm::make_image_input(
          llm::Image(std::vector<uint8_t>(width * 28 * 3, c), width, 28, 3)));
      prompt.rows.emplace_back(static_cast<int>(identity->image_start_id), 0);
      for (int row = 1; row <= count; ++row)
        prompt.rows.emplace_back(c, row);
      prompt.rows.emplace_back(static_cast<int>(identity->image_end_id), 0);
    }
  }
  const size_t size = prompt.rows.size();
  const size_t chunk = identity->max_forward_tokens;
  prompt.suffixes.resize(size);
  auto check = [&](bool ok, const char* what, size_t row) {
    if (!ok)
      throw std::runtime_error(
          layout + " row " + std::to_string(row) + ": " + what);
  };
  llm::MuseGlimmerMaterializer materializer(identity);
  for (bool nested : {false, true}) {
    auto prepared = std::get<batch::PreparedInputPtr>(
        llm::prepare_muse_glimmer_input(context, input, identity));
    check(prepared && prepared->size() == size, "prepared size", 0);
    std::set<size_t> encoded_starts;
    std::multiset<int> calls;
    auto encode = [&](const llm::MuseGlimmerRGBImage& rgb)
        -> Result<llm::PreparedMuseGlimmerImage> {
      calls.insert(rgb.rgb.front());
      const int count = rgb.width / 28;
      std::vector<uint16_t> data;
      for (int i = 0; i < count; ++i) {
        data.push_back(rgb.rgb.front());
        data.push_back(i + 1);
      }
      return llm::PreparedMuseGlimmerImage{std::move(data), count, 2, 0};
    };
    auto embed = [](const std::vector<int64_t>& ids) -> Result<ext::TensorPtr> {
      auto tensor = ext::zeros(
          {1, static_cast<int32_t>(ids.size()), 2}, ScalarType::Half);
      auto* data = static_cast<uint16_t*>(tensor->mutable_data_ptr());
      for (size_t i = 0; i < ids.size(); ++i)
        data[2 * i] = static_cast<uint16_t>(ids[i]);
      return tensor;
    };
    // Cold prefill goes forwards; the independent replay backing starts at
    // the tail, so a skipped image cannot hide behind an earlier cache fill.
    for (size_t start = nested ? size : 1; start-- > 0;) {
      auto view = prepared;
      if (nested) {
        auto half = prepared->suffix(start / 2);
        view = half ? half->suffix(start - start / 2) : nullptr;
        check(view && view->size() == size - start, "nested suffix", start);
      }
      for (size_t pos = start; pos < size; pos += chunk) {
        const size_t len = std::min(chunk, size - pos);
        auto tensor = materializer.materialize(
            {{1, false, pos - start, len, view, 0}}, encode, embed);
        check(
            tensor.ok() && (*tensor)->numel() == static_cast<int64_t>(2 * len),
            "chunk size",
            pos);
        const auto* data =
            static_cast<const uint16_t*>((*tensor)->const_data_ptr());
        std::multiset<int> expected_calls;
        for (size_t i = 0; i < len; ++i) {
          const auto [id, row] = prompt.rows[pos + i];
          check(
              data[2 * i] == static_cast<uint16_t>(id) &&
                  data[2 * i + 1] == row,
              "materialized row",
              pos + i);
          if (row && encoded_starts.insert(pos + i - (row - 1)).second)
            expected_calls.insert(id);
        }
        check(calls == expected_calls, "lazy image encoder calls", pos);
        calls.clear();
      }
      if (nested) {
        auto prefix = view->prefix_identity();
        check(
            prefix && prefix->size() == view->size(),
            "suffix identity size",
            start);
        prompt.suffixes[start] = std::move(prefix);
      }
    }
  }
  return prompt;
}

void multi_image_row_matrix() {
  Tokenizer tokenizer;
  serving::PromptPreparationContext context{tokenizer, 99, {}};
  auto identity = spec(ScalarType::Half, true, {1024, 128, 8 * 84 * 28});
  const std::string colors = "BAABCACB";
  for (size_t n = 1; n <= colors.size(); ++n) {
    const auto images = colors.substr(0, n);
    for (const auto& layout :
         {images,
          "x" + images.substr(0, n / 2) + "y" + images.substr(n / 2) + "z"}) {
      auto base = check_matrix_prompt(layout, context, identity);
      std::set<std::string> edits{layout};
      for (size_t i = 0; i < layout.size(); ++i) {
        edits.insert(
            std::string(layout).replace(i, 1, layout[i] >= 'a' ? "w" : "D"));
        if (layout[i] >= 'a' || n > 1)
          edits.insert(std::string(layout).erase(i, 1));
        if (n < colors.size())
          edits.insert(std::string(layout).insert(i, "B"));
        for (size_t j = i + 1; j < layout.size(); ++j) {
          auto swapped = layout;
          std::swap(swapped[i], swapped[j]);
          edits.insert(std::move(swapped));
        }
      }
      if (n < colors.size())
        edits.insert(layout + "B");
      for (const auto& edit : edits) {
        auto other = check_matrix_prompt(edit, context, identity);
        for (size_t i = 0; i < base.rows.size(); ++i) {
          for (size_t j = 0; j < other.rows.size(); ++j) {
            auto first = base.rows.begin() + i;
            const size_t expected = std::mismatch(
                                        first,
                                        base.rows.end(),
                                        other.rows.begin() + j,
                                        other.rows.end())
                                        .first -
                first;
            if (batch::common_prefix(*base.suffixes[i], *other.suffixes[j]) !=
                expected)
              throw std::runtime_error(
                  "common_prefix: " + layout + "@" + std::to_string(i) +
                  " vs " + edit + "@" + std::to_string(j));
          }
        }
      }
    }
  }
}

void preparation() {
  Tokenizer tokenizer;
  auto identity = spec();
  serving::PromptPreparationContext context{
      tokenizer, 99, [] { return false; }};
  auto text = prepare({{"prompt", "bos"}}, context, identity);
  auto text_prompt = std::get<batch::PreparedInputPtr>(text)->prefix_identity();
  require(
      *std::get<batch::TokenSpan>(text_prompt->spans[0]).tokens ==
          std::vector<uint64_t>({200000, 11}),
      "BOS duplicated");
  // Valid 1x1 PNG, decoded under independent byte/pixel limits.
  nlohmann::json image{
      {"encoding", "base64"},
      {"mime_type", "image/png"},
      {"data",
       "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aY1sAAAAASUVORK5CYII="}};
  auto prepared =
      prepare({{"prompt", "a<img>b"}, {"image", image}}, context, identity);
  auto opaque = std::get<batch::PreparedInputPtr>(prepared);
  const auto tail =
      std::get<batch::TokenSpan>(opaque->prefix_identity()->spans.back());
  require(
      opaque->size() == 6 && tail.size == 2 &&
          (*tail.tokens)[tail.offset] == 200081 &&
          (*tail.tokens)[tail.offset + 1] == 98,
      "decoder layout/text tail incorrect");
  auto end_image =
      prepare({{"prompt", "a<img>"}, {"image", image}}, context, identity);
  const auto image_tail = std::get<batch::PreparedInputPtr>(end_image);
  const auto end_spans = image_tail->prefix_identity()->spans;
  require(
      image_tail->size() == 5 && end_spans.size() == 3 &&
          std::holds_alternative<batch::OpaqueSpan>(end_spans[1]) &&
          std::get<batch::TokenSpan>(end_spans[2]).size == 1 &&
          (*std::get<batch::TokenSpan>(end_spans[2])
                .tokens)[std::get<batch::TokenSpan>(end_spans[2]).offset] ==
              200081,
      "image tail must end with opaque patch span followed by image_end");
  context.max_prompt_positions = 5;
  const auto overflow = std::get<serving::ServingError>(
      prepare({{"prompt", "a<img>b"}, {"image", image}}, context, identity));
  require(
      overflow.code == serving::ErrorCode::ContextLengthExceeded &&
          overflow.context_overflow &&
          overflow.context_overflow->prompt_tokens == 6 &&
          overflow.context_overflow->context_length == 5,
      "image overflow lost exact BOS/image/text-tail counts");
  context.max_prompt_positions = 3;
  const auto token_overflow = std::get<serving::ServingError>(prepare(
      {{"prompt_segments", {{{"ids", {200000, 1, 2, 3}}}, {{"text", "tail"}}}}},
      context,
      identity));
  require(
      token_overflow.context_overflow &&
          token_overflow.context_overflow->prompt_tokens == 8,
      "oversized ID prefix lost its BOS or trailing text count");
  context.max_prompt_positions = 99;
  nlohmann::json pair{
      {"prompt_segments",
       {{{"image", image}}, {{"ids", {7}}}, {{"image", image}}}}};
  const auto bytes = llm::decode_muse_glimmer_base64_strict(
      image["data"].get_ref<const std::string&>(), 1024);
  require(bytes.ok(), "invalid PNG fixture");
  const size_t pair_bytes = 2 * bytes->size();
  auto at_limit = spec(ScalarType::Half, true, {pair_bytes, 128, 2});
  auto two =
      std::get<batch::PreparedInputPtr>(prepare(pair, context, at_limit));
  const auto layout = two->prefix_identity();
  require(
      layout->size() == 8 && layout->spans.size() == 5 &&
          std::get<batch::TokenSpan>(layout->spans[2]).size == 3 &&
          std::get<batch::OpaqueSpan>(layout->spans[1]).key ==
              std::get<batch::OpaqueSpan>(layout->spans[3]).key,
      "two PNGs at exact aggregate limits lost order/identity");
  for (const auto& limits :
       {llm::MuseGlimmerImageLimits{pair_bytes - 1, 128, 2},
        llm::MuseGlimmerImageLimits{pair_bytes, 128, 1}}) {
    require(
        std::holds_alternative<serving::ServingError>(
            llm::prepare_muse_glimmer_prompt(
                pair, context, spec(ScalarType::Half, true, limits))),
        "source exceeded aggregate byte/pixel budget");
  }
  auto typed = std::get<serving::PromptInput>(
      llm::prepare_muse_glimmer_prompt(pair, context, at_limit));
  require(
      std::holds_alternative<serving::ServingError>(
          llm::prepare_muse_glimmer_input(
              context,
              typed,
              spec(ScalarType::Half, true, {pair_bytes, 128, 1}))),
      "typed input bypassed aggregate pixel budget");
  context.max_prompt_positions = 8;
  auto pair_overflow =
      std::get<serving::ServingError>(prepare(pair, context, at_limit));
  require(
      pair_overflow.context_overflow &&
          pair_overflow.context_overflow->prompt_tokens == 8,
      "multi-image context limit did not include all positions");
  context.max_prompt_positions = 99;
  nlohmann::json many{{"prompt_segments", nlohmann::json::array()}};
  for (int i = 0; i < 8; ++i)
    many["prompt_segments"].push_back({{"image", image}});
  require(
      std::get<batch::PreparedInputPtr>(prepare(many, context, identity))
              ->size() == 25,
      "eight adjacent images should fit");
  many["prompt_segments"].push_back({{"image", image}});
  require(
      std::holds_alternative<serving::ServingError>(
          llm::prepare_muse_glimmer_prompt(many, context, identity)),
      "wire image count limit bypassed");
  serving::PromptInput nine{
      std::vector<llm::MultimodalInput>(9, typed.segments.front())};
  require(
      std::holds_alternative<serving::ServingError>(
          llm::prepare_muse_glimmer_input(context, std::move(nine), identity)),
      "typed image count limit bypassed");
  image["data"] = "not-base64";
  require(
      std::holds_alternative<serving::ServingError>(
          llm::prepare_muse_glimmer_prompt(
              {{"prompt", "<img>"}, {"image", image}}, context, identity)),
      "malformed image accepted");
  context.cancelled = [] { return true; };
  require(
      std::holds_alternative<serving::ServingError>(
          llm::prepare_muse_glimmer_prompt(
              {{"prompt", "a"}}, context, identity)),
      "cancel ignored");
}

void mixed_identity() {
  auto identity = spec();
  auto original = image_input(identity);
  auto prefix = original->prefix_identity();
  require(
      prefix && prefix->size() == 5 && prefix->spans.size() == 3,
      "mixed identity does not cover exact layout");
  // Independent SHA-256 fixture for the canonical 56x28 image.
  const batch::ContentKey expected_key = {
      0xfc, 0x2b, 0x2a, 0x3a, 0xe1, 0x5e, 0xe2, 0xe4, 0x3e, 0x9a, 0x21,
      0x0b, 0xad, 0xe5, 0x6f, 0x16, 0x54, 0x16, 0x5c, 0xab, 0x11, 0x33,
      0x0a, 0x55, 0x5d, 0x62, 0x07, 0x8d, 0x11, 0x08, 0xe7, 0xa7};
  require(
      std::get<batch::OpaqueSpan>(prefix->spans[1]).key == expected_key,
      "canonical image digest changed");
  auto same = image_input(identity)->prefix_identity();
  require(
      batch::common_prefix(*prefix, *same) == 5,
      "separate equal-pixel allocations have different identity");
  for (auto changed :
       {image_input(identity, 2), image_input(identity, 1, 28, 56)}) {
    auto different = changed->prefix_identity();
    require(
        batch::common_prefix(*prefix, *different) == 2 &&
            std::get<batch::OpaqueSpan>(prefix->spans[1]).key !=
                std::get<batch::OpaqueSpan>(different->spans[1]).key,
        "changed pixels/geometry retained opaque key or lost text prefix");
  }
  auto suffix = original->suffix(3)->prefix_identity();
  const auto& image = std::get<batch::OpaqueSpan>(suffix->spans[0]);
  const auto& tail = std::get<batch::TokenSpan>(suffix->spans[1]);
  require(
      suffix->size() == 2 && suffix->spans.size() == 2 && image.offset == 1 &&
          image.size == 1 &&
          image.key == std::get<batch::OpaqueSpan>(prefix->spans[1]).key &&
          tail.size == 1 && (*tail.tokens)[tail.offset] == 12,
      "partial image identity lost content-relative offset or text tail");
  auto fresh_spec = spec();
  std::weak_ptr<const llm::MuseGlimmerPreparationSpec> weak_spec = fresh_spec;
  auto owner = image_input(fresh_spec);
  auto retained = owner->prefix_identity();
  auto retained_suffix = owner->suffix(3)->prefix_identity();
  auto tokens = std::get<batch::TokenSpan>(retained->spans[0]).tokens;
  owner.reset();
  fresh_spec.reset();
  require(weak_spec.expired(), "identity retained execution backing/spec");
  require(
      *tokens == std::vector<batch::Token>({200000, 11, 200092, 200092, 12}) &&
          batch::common_prefix(*retained, *prefix) == 5 &&
          batch::common_prefix(*retained_suffix, *suffix) == 2,
      "identity tokens or digest died with execution backing");
}

void source_and_model_preparation() {
  Tokenizer tokenizer;
  auto identity = spec();
  serving::PromptPreparationContext context{
      tokenizer, 99, [] { return false; }};
  // RGB8 PNG, 2x1: red, then (0,255,127); no image fixture files.
  nlohmann::json png{
      {"encoding", "base64"},
      {"mime_type", "image/png"},
      {"data",
       "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4"
       "z8DA8L8eAAh+An41RIHhAAAAAElFTkSuQmCC"}};
  const nlohmann::json request{{"prompt", "bos<img>x"}, {"image", png}};
  auto source = std::get<serving::PromptInput>(
      llm::prepare_muse_glimmer_prompt(request, context, identity));
  require(
      tokenizer.encodes == 0 && source.segments.size() == 3 &&
          source.segments[0].get_text() == "bos" &&
          source.segments[2].get_text() == "x",
      "source stage tokenized or reordered text");
  const auto& decoded = source.segments[1].get_image();
  require(
      decoded.width() == 2 && decoded.height() == 1 &&
          decoded.channels() == 3 &&
          decoded.get_uint8_data() ==
              std::vector<uint8_t>({255, 0, 0, 255, 0, 127}),
      "source PNG did not decode to CHW");
  auto direct = source;
  direct.segments[1] = llm::make_image_input(
      llm::Image(std::vector<uint8_t>{255, 0, 0, 255, 0, 127}, 2, 1, 3));
  // Same two RGB pixels, encoded with an uncompressed DEFLATE block.
  auto alternate = request;
  alternate["image"]["data"] =
      "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAEklEQVR4AQEHAPj/"
      "AP8AAAD/fwh+An63ihTgAAAAAElFTkSuQmCC";
  auto reencoded = std::get<serving::PromptInput>(
      llm::prepare_muse_glimmer_prompt(alternate, context, identity));
  batch::PrefixIdentityPtr previous;
  int encodes = 0;
  for (const auto& input : {source, reencoded, direct}) {
    auto prepared = std::get<batch::PreparedInputPtr>(
        llm::prepare_muse_glimmer_input(context, input, identity));
    auto prefix = prepared->prefix_identity();
    require(
        !previous ||
            batch::common_prefix(*previous, *prefix) == prepared->size(),
        "PNG and direct CHW disagree on identity");
    previous = prefix;
    auto encoded = llm::MuseGlimmerMaterializer(identity).materialize(
        {{1, false, 3, 1, prepared, 0}},
        [&](const llm::MuseGlimmerRGBImage& rgb)
            -> Result<llm::PreparedMuseGlimmerImage> {
          ++encodes;
          require(
              rgb.width == 2 && rgb.height == 1 &&
                  rgb.rgb == std::vector<uint8_t>({255, 0, 0, 0, 255, 127}),
              "model preparation did not restore HWC");
          return llm::PreparedMuseGlimmerImage{{7, 8}, 1, 2, 0};
        },
        [](const auto&) -> Result<ext::TensorPtr> { return Error::Internal; });
    require(encoded.ok(), "colored image-only materialization failed");
  }
  require(encodes == 3, "independent preparations shared embedding cache");
  auto ids = std::get<serving::PromptInput>(llm::prepare_muse_glimmer_prompt(
      {{"prompt_segments", {{{"ids", {200000, 11}}}, {{"text", "x"}}}}},
      context,
      identity));
  auto normalized = std::get<batch::PreparedInputPtr>(
                        llm::prepare_muse_glimmer_input(context, ids, identity))
                        ->prefix_identity();
  require(
      ids.segments[0].get_tokens() == std::vector<uint64_t>({200000, 11}) &&
          *std::get<batch::TokenSpan>(normalized->spans[0]).tokens ==
              std::vector<uint64_t>({200000, 11, 120}),
      "ordered IDs/text or BOS normalization changed");
  auto rejects = [&](const serving::PromptInput& input) {
    return std::holds_alternative<serving::ServingError>(
        llm::prepare_muse_glimmer_input(context, input, identity));
  };
  for (auto bad :
       {llm::Image{},
        llm::Image(std::vector<uint8_t>{1}, 1, 1, 3),
        llm::Image(std::vector<uint8_t>(4), 1, 1, 4),
        llm::Image(std::vector<float>(3), 1, 1, 3),
        llm::Image(std::vector<uint8_t>(129 * 3), 129, 1, 3),
        llm::Image(std::vector<uint8_t>(65 * 65 * 3), 65, 65, 3)}) {
    require(
        rejects({{llm::make_image_input(bad)}}),
        "direct malformed image bypassed validation");
  }
  for (auto invalid :
       {serving::PromptInput{{llm::make_audio_input(llm::Audio{})}},
        serving::PromptInput{
            {direct.segments[1],
             llm::make_token_input({200092}),
             direct.segments[1]}},
        serving::PromptInput{{llm::make_token_input({201000})}},
        serving::PromptInput{{llm::make_token_input({200092})}}}) {
    require(
        rejects(invalid), "direct modality/image/token validation bypassed");
  }
  for (auto invalid :
       {nlohmann::json{{"prompt_segments", {{{"audio", "x"}}}}},
        nlohmann::json{{"prompt_segments", {{{"ids", {-1}}}}}},
        nlohmann::json{{"prompt", "<img><img>"}, {"image", png}}}) {
    require(
        std::holds_alternative<serving::ServingError>(
            llm::prepare_muse_glimmer_prompt(invalid, context, identity)),
        "source validation bypassed");
  }
  auto text_only = spec(ScalarType::Half, false);
  require(
      std::holds_alternative<serving::ServingError>(
          llm::prepare_muse_glimmer_prompt(request, context, text_only)) &&
          std::holds_alternative<serving::ServingError>(
              llm::prepare_muse_glimmer_input(context, direct, text_only)),
      "vision-disabled source/model accepted image");
  context.max_prompt_positions = 5;
  require(rejects(direct), "direct expanded context limit ignored");
  context.max_prompt_positions = 99;
  context.cancelled = [] { return true; };
  require(rejects(direct), "direct cancellation ignored");
}

class ServingExecutor final : public batch::testing::FakeExecutor {
 public:
  std::shared_ptr<const llm::MuseGlimmerPreparationSpec> identity = spec();
  std::atomic<size_t> last_size{0}, clones{0};
  std::atomic<batch::Token> last_text_token{0};
  bool accepts(const batch::PreparedInput& input) const override {
    return input.kind() == llm::MuseGlimmerPreparedInput::kind_tag() &&
        static_cast<const llm::MuseGlimmerPreparedInput&>(input).compatible(
            *identity);
  }
  std::optional<batch::SessionId> clone(batch::SessionId, batch::Position)
      override {
    // Only routing is simulated here; materialization is checked separately.
    ++clones;
    return open_session();
  }
  bool execute(const batch::BatchInput& input, batch::BatchOutput& output)
      override {
    for (const auto& slice : input.inputs) {
      if (auto* ptr = std::get_if<batch::PreparedInputPtr>(&slice.payload)) {
        const auto& prepared = *ptr;
        if (!prepared || !accepts(*prepared) || !prepared->prefix_identity() ||
            prepared->prefix_identity()->size() != prepared->size() ||
            slice.offset + slice.size > prepared->size())
          return false;
        last_size = prepared->size();
        const auto tail = std::get<batch::TokenSpan>(
            prepared->prefix_identity()->spans.back());
        last_text_token = (*tail.tokens)[tail.offset + tail.size - 1];
      }
    }
    return FakeExecutor::execute(input, output);
  }
};

void serving_reuse(bool change_second_image) {
  ServingExecutor executor;
  Tokenizer tokenizer;
  serving::ServingRuntimeConfig config;
  config.max_sessions = 2;
  config.max_context_length = 100;
  config.prefix_cache_capacity = 1;
  serving::ServingRuntime runtime(
      executor,
      batch::DecodeFirstScheduler::create(4, 1, 3),
      tokenizer,
      config,
      [&](const auto& context, const auto& input) {
        return llm::prepare_muse_glimmer_input(
            context, input, executor.identity);
      });
  serving::PromptInput prompt{
      {llm::make_text_input("bos"),
       two_row_image(1),
       llm::make_text_input("b")}};
  auto generate = [&](const char* key, serving::PromptInput input) {
    auto terminal = std::make_shared<std::promise<serving::TerminalEvent>>();
    auto result = terminal->get_future();
    serving::GenerationOptions options;
    options.max_new_tokens = 1;
    options.seed = 42;
    auto admitted = runtime.generate(
        key,
        std::move(input),
        options,
        [terminal](serving::GenerationEvent event) {
          if (auto* end = std::get_if<serving::TerminalEvent>(&event))
            terminal->set_value(*end);
        });
    require(
        std::holds_alternative<serving::RequestHandle>(admitted),
        "generation rejected");
    require(
        result.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
        "generation timed out");
    std::get<serving::RequestHandle>(admitted).wait();
    auto end = result.get();
    require(
        !end.error && end.finish_reason == serving::FinishReason::Length,
        "fake MG generation failed");
    return end.stats;
  };
  if (change_second_image) {
    prompt.segments.insert(prompt.segments.begin() + 2, two_row_image(2));
    auto ab = generate("AB", prompt);
    prompt.segments[2] = two_row_image(3);
    auto ac = generate("AC", std::move(prompt));
    require(
        ab.prompt_tokens == 11 && ab.reused_prompt_tokens == 0 &&
            ac.reused_prompt_tokens == 7 && ac.prefilled_prompt_tokens == 4 &&
            executor.last_size == 4,
        "A+B snapshot must reuse through A + B start and replay C tail");
    return;
  }
  auto first = generate("named", prompt);
  require(
      first.prompt_tokens == 7 && first.reused_prompt_tokens == 0 &&
          first.generated_token_ids && first.generated_token_ids->size() == 1,
      "initial mixed generation failed");
  auto continued = prompt;
  continued.segments.push_back(
      llm::make_token_input(*first.generated_token_ids));
  continued.segments.push_back(llm::make_text_input("c"));
  auto next = generate("named", std::move(continued));
  require(
      next.reused_prompt_tokens == 7 && next.prefilled_prompt_tokens == 2 &&
          next.session_reset_reason == "exact_prefix" && executor.clones == 1 &&
          executor.last_size == 1 && executor.last_text_token == 99,
      "named mixed continuation did not execute MG suffix");
  // The retained prompt end is cloned for the lookup, not captured again.
  auto hit = generate("snapshot", prompt);
  require(
      hit.reused_prompt_tokens == 6 && hit.prefilled_prompt_tokens == 1 &&
          executor.clones == 2 && executor.last_size == 1 &&
          executor.last_text_token == 98,
      "mixed snapshot did not reuse image identity and execute MG suffix");
}

void unsafe_inputs() {
  auto identity = spec();
  batch::PreparedInputPtr backing = image_input(identity);
  llm::MuseGlimmerMaterializer materializer(identity);
  require(!image_input(nullptr)->compatible(*identity), "null spec accepted");
  llm::MuseGlimmerPreparedInput malformed(
      identity,
      std::vector<batch::Token>{200000, 11, 200092, 12, 12},
      llm::MuseGlimmerRGBImage{std::vector<uint8_t>(56 * 28 * 3, 1), 56, 28},
      llm::MuseGlimmerImageGrid{28, 56, 2},
      llm::MuseGlimmerImageSpan{2, 2});
  require(!malformed.compatible(*identity), "malformed patch layout accepted");
  for (auto second : {size_t{1}, size_t{3}}) {
    std::vector<llm::MuseGlimmerPlacedImage> images;
    for (const auto offset : {size_t{1}, second})
      images.push_back({{{7, 8, 9}, 1, 1}, {28, 28, 1}, {offset, 1}});
    llm::MuseGlimmerPreparedInput invalid_layout(
        identity, {200000, 200092, 200092}, std::move(images));
    require(
        !invalid_layout.compatible(*identity) &&
            !invalid_layout.prefix_identity(),
        "overlapping or out-of-bounds spans accepted");
  }
  int encodes = 0;
  auto encode = [&](const llm::MuseGlimmerRGBImage& image)
      -> Result<llm::PreparedMuseGlimmerImage> {
    require(!image.rgb.empty(), "RGB missing on retry");
    ++encodes;
    return llm::PreparedMuseGlimmerImage{{1, 2, 3, 4}, 2, 2, 0};
  };
  auto embed =
      [](const std::vector<int64_t>& tokens) -> Result<ext::TensorPtr> {
    return ext::zeros(
        {1, static_cast<int32_t>(tokens.size()), 2}, ScalarType::Half);
  };
  require(
      !materializer.materialize({{1, true, 4, 2, backing, 0}}, encode, embed)
           .ok(),
      "OOB slice accepted");
  require(
      !materializer.materialize({{1, true, 0, 5, backing, 0}}, encode, embed)
           .ok(),
      "physical width exceeded");
  require(
      !llm::MuseGlimmerMaterializer(spec())
           .materialize({{1, false, 0, 2, backing, 0}}, encode, embed)
           .ok(),
      "wrong executor materialized");
  auto bad_embed =
      [](const std::vector<int64_t>& tokens) -> Result<ext::TensorPtr> {
    return ext::zeros(
        {1, static_cast<int32_t>(tokens.size()), 2}, ScalarType::Float);
  };
  require(
      !materializer
           .materialize({{1, false, 0, 2, backing, 0}}, encode, bad_embed)
           .ok(),
      "wrong dtype accepted");
  uint16_t strided_data[4] = {};
  auto strided_embed =
      [&](const std::vector<int64_t>&) -> Result<ext::TensorPtr> {
    return ext::make_tensor_ptr(
        {1, 2, 2}, strided_data, {0, 2, 1}, {4, 1, 2}, ScalarType::Half);
  };
  require(
      !materializer
           .materialize({{1, false, 0, 2, backing, 0}}, encode, strided_embed)
           .ok(),
      "strided embedding output accepted as contiguous storage");
  auto bad_encode = [](const llm::MuseGlimmerRGBImage& image)
      -> Result<llm::PreparedMuseGlimmerImage> {
    require(!image.rgb.empty(), "RGB missing before failed encode");
    return llm::PreparedMuseGlimmerImage{{1, 2}, 1, 2, 0};
  };
  require(
      !materializer
           .materialize({{1, false, 2, 1, backing, 0}}, bad_encode, embed)
           .ok(),
      "wrong vision row count accepted");
  require(
      materializer
              .materialize(
                  {{1, false, 0, 1, backing->suffix(2), 0}}, encode, embed)
              .ok() &&
          encodes == 1,
      "vision retry failed");
  require(
      materializer.materialize({{1, false, 2, 1, backing, 0}}, encode, embed)
              .ok() &&
          encodes == 1,
      "vision replay failed or re-encoded");

  namespace vision = executorch::examples::muse_glimmer_vision;
  const int64_t elements = static_cast<int64_t>(vision::kPosGrid) *
      vision::kPosGrid * vision::kLatent;
  const int64_t bytes = elements * sizeof(float);
  PositionalTableFile file;
  for (int64_t size :
       {bytes - static_cast<int64_t>(sizeof(float)), bytes + 1}) {
    file.resize(size);
    bool rejected = false;
    try {
      (void)vision::load_pos_embed_table(file.path());
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected, "malformed positional-table byte length accepted");
  }
  file.resize(bytes);
  // Invalid dimensions must fail before executing this non-program file.
  ext::Module module(file.path());
  std::mutex execution_mutex;
  llm::MuseGlimmerVisionRuntimeConfig config;
  config.module = &module;
  config.execution_mutex = &execution_mutex;
  config.pos_embed_path = file.path();
  config.expected_hidden_dim = 2;
  config.max_image_dimension = 2;
  config.max_image_pixels = 2;
#ifdef EXECUTORCH_BUILD_CUDA
  bool rejected = false;
  try {
    (void)llm::MuseGlimmerVisionRuntime(config);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "invalid vision input ABI passed initialization");
#else
  llm::MuseGlimmerVisionRuntime runtime(config);
  require(
      runtime.prepare_decoded_image(nullptr, 1, 1).error() ==
          Error::InvalidArgument,
      "null decoded image accepted");
  const uint8_t rgb[12] = {};
  for (const auto& dimensions :
       std::vector<std::pair<int32_t, int32_t>>{{0, 1}, {3, 1}, {2, 2}}) {
    require(
        runtime.prepare_decoded_image(rgb, dimensions.first, dimensions.second)
                .error() == Error::InvalidArgument,
        "invalid decoded dimensions reached preprocessing");
  }
#endif
}
#ifdef MUSE_GLIMMER_VIDEO
#ifdef MUSE_GLIMMER_AVFOUNDATION
void native_video_empty_edits() {
  // Eight recorded frames at 4 fps. Sample ordinals 0, 2, 4, and 7.
  // Both clips begin with an empty edit followed by a recorded black frame.
  constexpr std::array<std::array<int, 3>, 4> colors{
      {{0, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0}}};
  constexpr int side = 56;
  for (const auto* name :
       {"video-empty-edit-short.mp4", "video-empty-edit-long.mp4"}) {
    const auto path =
        std::filesystem::path(__FILE__).parent_path() / "fixtures" / name;
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "could not open the empty-edit video fixture");
    const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input), {}};
    llm::MuseGlimmerImageLimits limits;
    limits.max_image_pixels = 4 * side * side;
    auto pairs = llm::decode_muse_glimmer_video(
        bytes, limits, 1, side * side, [] { return false; });
    require(
        pairs.ok() && pairs->size() == 2, "incorrect empty-edit frame count");
    require(limits.max_image_pixels == 0, "incorrect empty-edit pixel charge");
    size_t ordinal = 0;
    for (const auto& [frames, grid, timestamp] : *pairs) {
      require(
          frames.width == side && frames.height == side &&
              grid.soft_tokens == 1,
          "incorrect empty-edit frame geometry");
      require(timestamp == ordinal / 2, "incorrect empty-edit pair timestamp");
      for (const auto* frame : {&frames.rgb, &frames.second_frame}) {
        require(frame->size() == 3 * side * side, "incorrect RGB buffer size");
        const auto& color = colors[ordinal++];
        for (size_t channel = 0; channel < color.size(); ++channel) {
          const size_t center = 3 * (side / 2 * side + side / 2);
          require(
              std::abs(int((*frame)[center + channel]) - color[channel]) <= 12,
              "empty edit shifted the sampled frames");
        }
      }
    }
  }
}
#endif

#ifdef MUSE_GLIMMER_FFMPEG
void native_video_non_keyframe_trim() {
  // A two-second stream-copy trim at 4 fps keeps four preroll frames.
  // Of the eight visible frames, the sampler picks ordinals 0, 2, 4, and 7.
  const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures" /
      "video-non-keyframe-trim.mp4";
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "could not open the MP4 trim fixture");
  const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input), {}};
  llm::MuseGlimmerImageLimits limits;
  limits.max_image_pixels = 4 * 56 * 56;
  auto pairs = llm::decode_muse_glimmer_video(
      bytes, limits, 1, 64 * 64, [] { return false; });
  require(
      pairs.ok() && pairs->size() == 2,
      "MP4 trim must decode two visible pairs");
  require(limits.max_image_pixels == 0, "incorrect MP4 trim pixel charge");
  constexpr std::array<int, 4> expected{0, 62, 126, 190};
  size_t ordinal = 0;
  for (const auto& pair : *pairs) {
    require(pair.timestamp == ordinal / 2, "incorrect MP4 trim timestamp");
    for (const auto* frame : {&pair.frames.rgb, &pair.frames.second_frame}) {
      require(
          !frame->empty() &&
              std::abs(int(frame->front()) - expected[ordinal++]) <= 8,
          "MP4 trim sampled the wrong frame");
    }
  }
}
#endif

void native_video_preparation() {
  namespace vision = executorch::examples::muse_glimmer_vision;
  // Four synthetic H.264 frames at 2 fps. The encoded 128x128 frames are
  // declared as 56x56 display frames by the MP4 track header.
  const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures" /
      "video-padded-display.mp4";
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "could not open the padded-display video fixture");
  const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input), {}};
  llm::MuseGlimmerImageLimits limits;
  limits.max_image_pixels = 4 * 56 * 56;
  const auto never_cancelled = [] { return false; };
#ifdef MUSE_GLIMMER_FFMPEG
  // Clearing the self-contained flag must fail even with usable local samples.
  auto external = bytes;
  const std::string_view tag = "url ";
  auto url =
      std::search(external.begin(), external.end(), tag.begin(), tag.end());
  require(
      external.end() - url >= 8 && url[7] == 1, "missing local data reference");
  url[7] = 0;
  auto rejected = llm::decode_muse_glimmer_video(
      external, limits, 256, 128 * 128, never_cancelled);
  require(
      !rejected.ok() && limits.max_image_pixels == 4 * 56 * 56,
      "external video data reference accepted");
#endif
  auto oversized = llm::decode_muse_glimmer_video(
      bytes, limits, 1, 128 * 128 - 1, never_cancelled);
  require(
      oversized.error() == Error::OutOfResources &&
          limits.max_image_pixels == 4 * 56 * 56,
      "source pixel limit must apply before resize");
  Tokenizer tokenizer;
  const serving::PromptPreparationContext context{
      tokenizer, 100, never_cancelled};
  const auto image = llm::MultimodalInput(
      llm::Image(std::vector<uint8_t>(3 * 112 * 56, 0), 112, 56, 3));
  const auto video = llm::MultimodalInput(llm::RawVideo{bytes});
  const auto prepare_mixed =
      [&](bool video_first, int64_t cap, int64_t still_cap) {
        auto spec = std::make_shared<const llm::MuseGlimmerPreparationSpec>(
            llm::MuseGlimmerPreparationSpec{
                ScalarType::BFloat16,
                2,
                100,
                4,
                201000,
                true,
                16,
                {20 * 1024 * 1024, 32768, still_cap, cap},
                200000,
                200092,
                200080,
                200081,
                true});
        return llm::prepare_muse_glimmer_input(
            context,
            serving::PromptInput{
                video_first ? std::vector<llm::MultimodalInput>{video, image}
                            : std::vector<llm::MultimodalInput>{image, video}},
            std::move(spec));
      };
  for (bool video_first : {false, true}) {
    constexpr int64_t combined = 6 * 56 * 56;
    static_assert(combined > 128 * 128);
    require(
        std::holds_alternative<batch::PreparedInputPtr>(
            prepare_mixed(video_first, combined, 128 * 128)),
        "mixed video and image prompt rejected at exact media cap");
    const auto failure = std::get<serving::ServingError>(
        prepare_mixed(video_first, combined - 1, 128 * 128));
    require(
        failure.reason == "video_resized_pixels" &&
            failure.message.find(std::to_string(combined)) != std::string::npos,
        "mixed prompt did not report its resized pixel requirement");
    require(
        std::get<serving::ServingError>(
            prepare_mixed(video_first, combined, 128 * 128 - 1))
                .reason == "video_source_decode",
        "larger media cap bypassed the source frame limit");
    require(
        std::get<serving::ServingError>(
            prepare_mixed(video_first, combined, 56 * 56 - 1))
                .message == "invalid RGB image or prompt image limit exceeded",
        "larger media cap bypassed the still-image limit");
  }
  auto pairs = llm::decode_muse_glimmer_video(
      bytes, limits, 256, 128 * 128, never_cancelled);
  require(pairs.ok() && pairs->size() == 2, "padded frames were rejected");
  require(limits.max_image_pixels == 0, "incorrect resized video pixel charge");
  require(
      (*pairs)[0].timestamp == 0.0 && (*pairs)[1].timestamp == 1.0,
      "incorrect sampled frame-pair timestamps");
  const auto& pair = (*pairs)[0];
  require(
      pair.frames.width == 56 && pair.frames.height == 56 &&
          pair.grid.soft_tokens == 1,
      "incorrect displayed grid");
  std::vector<float> positions(
      vision::kPosGrid * vision::kPosGrid * vision::kLatent);
  auto patches = vision::preprocess_image(
      pair.frames.rgb.data(),
      56,
      56,
      positions,
      256,
      true,
      true,
      pair.frames.second_frame.data());
  const auto* values = patches.patches->const_data_ptr<float>();
  require(
      values[0] < values[588], "temporal patch order lost the second frame");
  const auto* plan = patches.pixel_perm->const_data_ptr<int64_t>();
  const std::vector<int64_t> expected{
      0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15};
  require(
      patches.pixel_perm->dim() == 3 && patches.pixel_perm->size(0) == 1 &&
          patches.pixel_perm->size(1) == 4 &&
          patches.pixel_perm->size(2) == 4 &&
          std::equal(expected.begin(), expected.end(), plan),
      "incorrect video pooling indices");

  auto spec = std::make_shared<const llm::MuseGlimmerPreparationSpec>(
      llm::MuseGlimmerPreparationSpec{
          ScalarType::BFloat16,
          2,
          100,
          4,
          201000,
          true,
          16,
          {},
          200000,
          200092,
          200080,
          200081,
          true});
  const auto identity = [&](llm::MuseGlimmerRGBImage frames) {
    return llm::MuseGlimmerPreparedInput(
               spec, {200000, 200091}, std::move(frames), pair.grid, {1, 1})
        .prefix_identity();
  };
  const auto original = identity(pair.frames);
  auto changed = pair.frames;
  changed.second_frame.front() ^= 1;
  const auto other = identity(changed);
  require(
      original && other && batch::common_prefix(*original, *other) == 1,
      "second frame must participate in the video cache key");
}
#endif

void video_orientation() {
  using llm::video::orient_rgb;
  using llm::video::PixelFormat;
  const uint8_t rgb[] = {1, 2, 3, 0, 4, 5, 6, 0};
  const uint8_t bgra[] = {3, 2, 1, 255, 6, 5, 4, 255};
  const std::vector<uint8_t> expected{1, 2, 3, 4, 5, 6};
  require(
      orient_rgb(PixelFormat::RGB24, rgb, 4, 1, 2, {1, 0, 0, 1}, 1, 2) ==
          expected,
      "RGB row padding must be ignored");
  const llm::video::Rotation rotate{0, -1, 1, 0};
  require(
      orient_rgb(PixelFormat::RGB24, rgb, 4, 1, 2, rotate, 2, 1) == expected &&
          orient_rgb(PixelFormat::BGRA, bgra, 4, 1, 2, rotate, 2, 1) ==
              expected,
      "RGB and BGRA rotation must agree");
}

void video_sampling() {
  llm::MuseGlimmerImageLimits limits{64, 128, 4 * 56 * 56};
  int frame = 0;
  auto sample = [&](int count, double duration) {
    return llm::video::sample_pairs(
        56,
        56,
        count,
        duration,
        1,
        12,
        limits,
        [] { return false; },
        [&](bool take, llm::MuseGlimmerRGBImage& image) {
          if (take) {
            image.width = image.height = 56;
            image.rgb.assign(56 * 56 * 3, frame);
          }
          ++frame;
          return Error::Ok;
        });
  };
  require(
      llm::video::source_frame_limit(3840, 2160) == 1035 &&
          sample(18001, 1).error() == Error::OutOfResources &&
          sample(9, 3).error() == Error::OutOfResources && frame == 0 &&
          limits.max_encoded_bytes == 64,
      "oversized video must fail before decode");
  auto pairs = sample(9, 2.25);
  require(
      pairs.ok() && pairs->size() == 2 &&
          pairs->front().frames.rgb.front() == 0 &&
          pairs->front().frames.second_frame.front() == 2 &&
          pairs->back().frames.rgb.front() == 5 &&
          pairs->back().frames.second_frame.front() == 8 &&
          pairs->back().timestamp == 1.25,
      "video frame order or timestamp mismatch");
  require(
      limits.max_image_pixels == 0 && limits.max_encoded_bytes == 52,
      "video budget mismatch");
  limits.max_image_pixels = 2 * 56 * 56;
  auto single = sample(1, 0.1);
  require(
      single.ok() && single->size() == 1 &&
          single->front().frames.rgb == single->front().frames.second_frame,
      "single frame must be repeated");
}
} // namespace

int main() {
  try {
    video_orientation();
    video_sampling();
    materialization();
    multi_image_slices();
    multi_image_row_matrix();
    preparation();
    mixed_identity();
    source_and_model_preparation();
    serving_reuse(false);
    serving_reuse(true);
    unsafe_inputs();
#ifdef MUSE_GLIMMER_VIDEO
    native_video_preparation();
#ifdef MUSE_GLIMMER_AVFOUNDATION
    native_video_empty_edits();
#elif defined(MUSE_GLIMMER_FFMPEG)
    native_video_non_keyframe_trim();
#endif
#endif
    std::cout
        << "Muse Glimmer batching preparation/materialization tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
