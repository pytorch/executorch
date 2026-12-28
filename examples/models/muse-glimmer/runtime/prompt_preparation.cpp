/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// This prompt preparer implements the ET_EXPERIMENTAL prepared-input API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/examples/models/muse-glimmer/runtime/prompt_preparation.h>

#include <executorch/extension/llm/serving/detail/prompt_preparer.h>
#include <nlohmann/json.hpp>
#include <pytorch/tokenizers/tokenizer.h>
#include <algorithm>
#include <array>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#ifdef MUSE_GLIMMER_VIDEO
#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_video.h>
#endif
#include <optional>
#include <string_view>
#include <utility>

// CommonCrypto where Apple provides it; the portable digest elsewhere.
#if defined(__APPLE__) && !defined(EXECUTORCH_BUILD_CUDA)
#define MUSE_GLIMMER_COMMON_CRYPTO
#include <CommonCrypto/CommonDigest.h>
#endif

namespace executorch::extension::llm {
namespace {
char prepared_kind;

serving::ServingError invalid(std::string message, std::string reason = {}) {
  return {
      serving::ErrorCode::InvalidArgument,
      std::move(message),
      std::nullopt,
      std::move(reason)};
}

bool valid_tokens(
    const std::vector<batching::Token>& tokens,
    const MuseGlimmerPreparationSpec& spec) {
  return std::all_of(tokens.begin(), tokens.end(), [&](auto token) {
    return token < static_cast<uint64_t>(spec.vocab_size);
  });
}

constexpr size_t kMaxImagesPerPrompt = 8;

bool consume_image_pixels(
    int32_t width,
    int32_t height,
    size_t bytes,
    MuseGlimmerImageLimits& remaining) {
  const int64_t pixels = static_cast<int64_t>(width) * height;
  if (width <= 0 || height <= 0 || width > remaining.max_image_dimension ||
      height > remaining.max_image_dimension ||
      pixels > remaining.max_image_pixels ||
      static_cast<uint64_t>(pixels) > std::numeric_limits<size_t>::max() / 3 ||
      bytes != static_cast<size_t>(pixels) * 3) {
    return false;
  }
  remaining.max_image_pixels -= pixels;
  return true;
}

#if !defined(MUSE_GLIMMER_COMMON_CRYPTO)
// FIPS 180-4 SHA-256 for builds without a platform crypto library.
class Sha256 {
 public:
  void update(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    length_ += size;
    while (size > 0) {
      const size_t take = std::min(size, block_.size() - buffered_);
      std::copy(bytes, bytes + take, block_.begin() + buffered_);
      buffered_ += take;
      bytes += take;
      size -= take;
      if (buffered_ == block_.size()) {
        compress();
        buffered_ = 0;
      }
    }
  }

  batching::ContentKey finish() {
    const uint64_t bits = length_ * 8;
    const uint8_t pad = 0x80;
    update(&pad, 1);
    const uint8_t zero = 0;
    while (buffered_ != 56) {
      update(&zero, 1);
    }
    uint8_t encoded[8];
    for (size_t i = 0; i < 8; ++i) {
      encoded[7 - i] = static_cast<uint8_t>(bits >> (i * 8));
    }
    update(encoded, sizeof(encoded));
    batching::ContentKey key;
    for (size_t i = 0; i < state_.size(); ++i) {
      for (size_t j = 0; j < 4; ++j) {
        key[i * 4 + j] = static_cast<uint8_t>(state_[i] >> (24 - 8 * j));
      }
    }
    return key;
  }

 private:
  static uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
  }

  void compress() {
    static constexpr std::array<uint32_t, 64> k = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::array<uint32_t, 64> w;
    for (size_t i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block_[4 * i]) << 24) |
          (uint32_t(block_[4 * i + 1]) << 16) |
          (uint32_t(block_[4 * i + 2]) << 8) | uint32_t(block_[4 * i + 3]);
    }
    for (size_t i = 16; i < 64; ++i) {
      const uint32_t s0 =
          rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 =
          rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto v = state_;
    for (size_t i = 0; i < 64; ++i) {
      const uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
      const uint32_t ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
      const uint32_t t1 = v[7] + s1 + ch + k[i] + w[i];
      const uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
      const uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
      v = {t1 + s0 + maj, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
    }
    for (size_t i = 0; i < state_.size(); ++i) {
      state_[i] += v[i];
    }
  }

  std::array<uint32_t, 8> state_ = {
      0x6a09e667,
      0xbb67ae85,
      0x3c6ef372,
      0xa54ff53a,
      0x510e527f,
      0x9b05688c,
      0x1f83d9ab,
      0x5be0cd19};
  std::array<uint8_t, 64> block_{};
  size_t buffered_ = 0;
  uint64_t length_ = 0;
};
#else
class Sha256 {
 public:
  Sha256() {
    CC_SHA256_Init(&context_);
  }

  void update(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    while (size > 0) {
      const auto chunk = static_cast<CC_LONG>(std::min(
          size, static_cast<size_t>(std::numeric_limits<CC_LONG>::max())));
      CC_SHA256_Update(&context_, bytes, chunk);
      bytes += chunk;
      size -= chunk;
    }
  }

  batching::ContentKey finish() {
    batching::ContentKey key;
    CC_SHA256_Final(key.data(), &context_);
    return key;
  }

 private:
  CC_SHA256_CTX context_;
};
#endif

batching::ContentKey image_key(
    const MuseGlimmerRGBImage& image,
    const MuseGlimmerImageGrid& grid,
    std::string_view domain) {
  Sha256 hash;
  const std::string_view version = image.second_frame.empty()
      ? "muse-glimmer-image-v1"
      : "muse-glimmer-video-pair-v1";
  hash.update(version.data(), version.size());
  if (!domain.empty()) {
    const uint64_t size = domain.size();
    uint8_t bytes[8];
    for (size_t i = 0; i < 8; ++i)
      bytes[7 - i] = static_cast<uint8_t>(size >> (i * 8));
    hash.update(bytes, sizeof(bytes));
    hash.update(domain.data(), domain.size());
  }
  // Five unsigned 64-bit big-endian fields, followed by canonical HWC bytes.
  for (uint64_t value :
       {uint64_t(image.width),
        uint64_t(image.height),
        uint64_t(grid.width),
        uint64_t(grid.height),
        uint64_t(grid.soft_tokens)}) {
    uint8_t bytes[8];
    for (size_t i = 0; i < 8; ++i)
      bytes[7 - i] = static_cast<uint8_t>(value >> (i * 8));
    hash.update(bytes, sizeof(bytes));
  }
  hash.update(image.rgb.data(), image.rgb.size());
  if (!image.second_frame.empty()) {
    hash.update(image.second_frame.data(), image.second_frame.size());
  }
  return hash.finish();
}
} // namespace

batching::ContentKey muse_glimmer_image_key(
    const MuseGlimmerRGBImage& image,
    const MuseGlimmerImageGrid& grid,
    std::string_view domain) {
  return image_key(image, grid, domain);
}

MuseGlimmerPreparedInput::MuseGlimmerPreparedInput(
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
    std::vector<batching::Token> tokens,
    MuseGlimmerRGBImage image,
    MuseGlimmerImageGrid grid,
    MuseGlimmerImageSpan image_span)
    : MuseGlimmerPreparedInput(std::move(spec), std::move(tokens), [&] {
        std::vector<MuseGlimmerPlacedImage> images;
        images.push_back({std::move(image), grid, image_span});
        return images;
      }()) {}

MuseGlimmerPreparedInput::MuseGlimmerPreparedInput(
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
    std::vector<batching::Token> tokens,
    std::vector<MuseGlimmerPlacedImage> images)
    : backing_(std::make_shared<Backing>(
          std::move(spec),
          std::move(tokens),
          std::move(images))) {}

MuseGlimmerPreparedInput::Backing::Backing(
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
    std::vector<batching::Token> tokens,
    std::vector<MuseGlimmerPlacedImage> images)
    : spec_(std::move(spec)),
      tokens_(std::make_shared<const std::vector<batching::Token>>(
          std::move(tokens))) {
  if (!spec_ || images.empty() ||
      std::count_if(images.begin(), images.end(), [](const auto& item) {
        return item.image.second_frame.empty();
      }) > kMaxImagesPerPrompt) {
    return;
  }
  images_.reserve(images.size());
  for (auto& item : images)
    images_.push_back({item.grid, item.span, {}, std::move(item.image)});
  valid_ = validate_structure();
  if (valid_) {
    for (auto& item : images_)
      item.key =
          image_key(std::get<MuseGlimmerRGBImage>(item.data), item.grid, {});
  }
}

const void* MuseGlimmerPreparedInput::kind_tag() {
  return &prepared_kind;
}
const void* MuseGlimmerPreparedInput::kind() const {
  return kind_tag();
}

bool MuseGlimmerPreparedInput::compatible(
    const MuseGlimmerPreparationSpec& spec) const {
  return backing_->spec_.get() == &spec && backing_->valid_;
}

batching::PreparedInputPtr MuseGlimmerPreparedInput::suffix(
    size_t start) const {
  return backing_->valid_ && start < size()
      ? batching::PreparedInputPtr(
            new MuseGlimmerPreparedInput(backing_, start_ + start))
      : nullptr;
}

batching::PrefixIdentityPtr MuseGlimmerPreparedInput::prefix_identity() const {
  if (!backing_->valid_)
    return nullptr;
  auto identity = std::make_shared<batching::PrefixIdentity>();
  const auto& b = *backing_;
  const auto append = [&](auto span, size_t begin) {
    const size_t skip =
        start_ > begin ? std::min(start_ - begin, span.size) : 0;
    span.offset += skip;
    span.size -= skip;
    if (span.size)
      identity->spans.emplace_back(std::move(span));
  };
  size_t end = 0;
  for (const auto& item : b.images_) {
    append(batching::TokenSpan{b.tokens_, end, item.span.offset - end}, end);
    append(batching::OpaqueSpan{item.key, 0, item.span.size}, item.span.offset);
    end = item.span.offset + item.span.size;
  }
  append(batching::TokenSpan{b.tokens_, end, b.tokens_->size() - end}, end);
  return identity;
}

bool MuseGlimmerPreparedInput::Backing::validate_structure() const {
  const auto& spec = *spec_;
  const auto& tokens = *tokens_;
  if (!spec.has_vision || spec.hidden_dim <= 0 || spec.vocab_size <= 0 ||
      spec.max_context_length <= 1 ||
      (spec.activation_dtype != aten::ScalarType::Half &&
       spec.activation_dtype != aten::ScalarType::BFloat16) ||
      tokens.empty() ||
      tokens.size() >= static_cast<size_t>(spec.max_context_length) ||
      !valid_tokens(tokens, spec)) {
    return false;
  }
  auto remaining_images = spec.image_limits;
  auto remaining_video = spec.image_limits;
  remaining_video.max_image_pixels = spec.image_limits.max_video_pixels;
  bool has_video = false;
  const auto is_media_token = [&](auto id) {
    return id == spec.patch_id ||
        (spec.has_video && id == kMuseGlimmerVideoPatchTokenId);
  };
  size_t end = 0;
  for (const auto& item : images_) {
    const auto& span = item.span;
    const auto& rgb = std::get<MuseGlimmerRGBImage>(item.data);
    const bool video = !rgb.second_frame.empty();
    auto& remaining = video ? remaining_video : remaining_images;
    if (span.offset < end || span.offset > tokens.size() || !span.size ||
        span.size > tokens.size() - span.offset ||
        !consume_image_pixels(rgb.width, rgb.height, rgb.rgb.size(), remaining))
      return false;
    if (video) {
      if (!spec.has_video ||
          !consume_image_pixels(
              rgb.width,
              rgb.height,
              rgb.second_frame.size(),
              remaining_video)) {
        return false;
      }
      has_video = true;
    }
    const auto grid = muse_glimmer_image_grid(
        rgb.width,
        rgb.height,
        video ? std::min<int64_t>(256, spec.max_soft_tokens / 4)
              : spec.max_soft_tokens,
        video);
    if (!grid.ok() || grid->height != item.grid.height ||
        grid->width != item.grid.width ||
        grid->soft_tokens != item.grid.soft_tokens ||
        grid->soft_tokens != static_cast<int64_t>(span.size))
      return false;
    const auto start = tokens.begin() + span.offset;
    const auto finish = start + span.size;
    const auto patch = video ? kMuseGlimmerVideoPatchTokenId : spec.patch_id;
    if (std::any_of(tokens.begin() + end, start, is_media_token) ||
        !std::all_of(start, finish, [&](auto id) { return id == patch; }))
      return false;
    end = span.offset + span.size;
  }
  const auto image_pixels =
      spec.image_limits.max_image_pixels - remaining_images.max_image_pixels;
  return (!has_video || image_pixels <= remaining_video.max_image_pixels) &&
      std::none_of(tokens.begin() + end, tokens.end(), is_media_token);
}

serving::PromptPreparationResult prepare_muse_glimmer_prompt(
    const nlohmann::json& request,
    const serving::PromptPreparationContext& context,
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec) {
  if (!spec || spec->max_context_length <= 1 || !request.is_object() ||
      request.contains("prompt") == request.contains("prompt_segments")) {
    return invalid(
        "supply exactly one of prompt or prompt_segments with a valid specification");
  }
  const auto cancelled = [&] {
    return context.cancelled && context.cancelled();
  };
  if (cancelled())
    return invalid("prompt preparation cancelled");
  serving::PromptInput prompt;
  size_t image_count = 0;
  auto remaining = spec->image_limits;
  const char* failure = "invalid prompt segment";
  const auto append_text = [&](const std::string& text) {
    prompt.segments.emplace_back(text);
    return !cancelled();
  };
  const auto append_ids = [&](const nlohmann::json& ids) {
    if (!ids.is_array()) {
      failure = "prompt IDs must be an array";
      return false;
    }
    std::vector<batching::Token> tokens;
    for (const auto& id : ids) {
      if (!id.is_number_integer() ||
          (!id.is_number_unsigned() && id.get<int64_t>() < 0)) {
        failure = "prompt IDs must be nonnegative integers";
        return false;
      }
      tokens.push_back(id.get<uint64_t>());
    }
    prompt.segments.emplace_back(std::move(tokens));
    return !cancelled();
  };
  const auto append_image = [&](const nlohmann::json& encoded) {
    const size_t image_limit =
        spec->prepare_native_image ? 1 : kMaxImagesPerPrompt;
    if (!spec->has_vision || image_count == image_limit) {
      failure = spec->prepare_native_image
          ? "Native vision accepts at most one image per prompt"
          : "a vision artifact and at most 8 images per prompt are required";
      return false;
    }
    if (!encoded.is_object() || encoded.size() != 3 ||
        !encoded.contains("encoding") || encoded["encoding"] != "base64" ||
        !encoded.contains("mime_type") ||
        (encoded["mime_type"] != "image/png" &&
         encoded["mime_type"] != "image/jpeg") ||
        !encoded.contains("data") || !encoded["data"].is_string()) {
      failure =
          "image must contain base64 encoding, PNG/JPEG mime_type, and data";
      return false;
    }
    auto bytes = decode_muse_glimmer_base64_strict(
        encoded["data"].get_ref<const std::string&>(),
        remaining.max_encoded_bytes);
    if (!bytes.ok() || bytes->empty() || cancelled()) {
      failure = "invalid, oversized, or cancelled image data";
      return false;
    }
    const bool png =
        bytes->size() >= 8 && (*bytes)[0] == 0x89 && (*bytes)[1] == 'P';
    if ((encoded["mime_type"] == "image/png") != png) {
      failure = "image signature does not match mime_type";
      return false;
    }
    auto decoded = decode_muse_glimmer_image(
        runtime::Span<const uint8_t>(bytes->data(), bytes->size()), remaining);
    if (!decoded.ok() || cancelled()) {
      failure = "invalid, oversized, or cancelled decoded image";
      return false;
    }
    auto computed = muse_glimmer_image_grid(
        decoded->width, decoded->height, spec->max_soft_tokens);
    if (!computed.ok()) {
      failure = "image grid exceeds vision patch limit";
      return false;
    }
    // The shared Image contract is CHW; the decoder returns interleaved HWC.
    const size_t pixels = decoded->rgb.size() / 3;
    std::vector<uint8_t> chw(decoded->rgb.size());
    for (size_t p = 0; p < pixels; ++p)
      for (size_t c = 0; c < 3; ++c)
        chw[c * pixels + p] = decoded->rgb[p * 3 + c];
    prompt.segments.emplace_back(
        Image(std::move(chw), decoded->width, decoded->height, 3));
    ++image_count;
    remaining.max_encoded_bytes -= bytes->size();
    remaining.max_image_pixels -= static_cast<int64_t>(pixels);
    return !cancelled();
  };

  size_t video_count = 0;
  const auto append_video = [&](const nlohmann::json& encoded) {
    if (!spec->has_video || video_count == kMaxImagesPerPrompt) {
      failure = "A video-capable artifact and at most 8 videos are required";
      return false;
    }
    if (!encoded.is_object() || encoded.size() != 3 ||
        !encoded.contains("encoding") || encoded["encoding"] != "base64" ||
        !encoded.contains("mime_type") || encoded["mime_type"] != "video/mp4" ||
        !encoded.contains("data") || !encoded["data"].is_string()) {
      failure =
          "video must contain base64 encoding, video/mp4 mime_type, and data";
      return false;
    }
    auto data = decode_muse_glimmer_base64_strict(
        encoded["data"].get_ref<const std::string&>(),
        remaining.max_encoded_bytes);
    if (!data.ok() || data->empty() || cancelled()) {
      failure = "invalid, oversized, or cancelled video data";
      return false;
    }
    remaining.max_encoded_bytes -= data->size();
    prompt.segments.emplace_back(RawVideo{std::move(*data)});
    ++video_count;
    return true;
  };

  if (request.contains("prompt")) {
    if (request.contains("video"))
      return invalid("video must be an ordered prompt segment");
    if (!request["prompt"].is_string())
      return invalid("prompt must be text");
    const auto& text = request["prompt"].get_ref<const std::string&>();
    // Direct solo input retains the legacy one-marker convenience format.
    if (request.contains("image") && !request["image"].is_null()) {
      const size_t marker = text.find("<img>");
      if (marker == std::string::npos ||
          text.find("<img>", marker + 5) != std::string::npos) {
        return invalid("one image requires exactly one <img> marker");
      }
      if (!append_text(text.substr(0, marker)) ||
          !append_image(request["image"]) ||
          !append_text(text.substr(marker + 5)))
        return invalid(failure);
    } else if (!append_text(text)) {
      return invalid(failure);
    }
  } else {
    if (request.contains("image") || request.contains("video"))
      return invalid("media must be an ordered prompt segment");
    const auto& segments = request["prompt_segments"];
    if (!segments.is_array() || segments.empty())
      return invalid("prompt_segments must be a nonempty array");
    for (const auto& segment : segments) {
      if (!segment.is_object() || segment.size() != 1)
        return invalid(
            "each segment needs exactly one text, ids, image, or video field");
      bool ok = false;
      if (segment.contains("text") && segment["text"].is_string()) {
        ok = append_text(segment["text"].get_ref<const std::string&>());
      } else if (segment.contains("ids")) {
        ok = append_ids(segment["ids"]);
      } else if (segment.contains("image")) {
        ok = append_image(segment["image"]);
      } else if (segment.contains("video")) {
        ok = append_video(segment["video"]);
      }
      if (!ok || cancelled())
        return invalid(failure);
    }
  }
  if (cancelled())
    return invalid("prompt preparation cancelled");
  return prompt;
}

serving::ModelPreparationResult prepare_muse_glimmer_input(
    const serving::PromptPreparationContext& context,
    serving::PromptInput input,
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
    std::mutex* encode_mutex) {
  if (!spec || spec->max_context_length <= 1 || spec->vocab_size <= 0 ||
      input.segments.empty())
    return invalid("invalid preparation specification or empty input");
  const auto cancelled = [&] {
    return context.cancelled && context.cancelled();
  };
  // Some tokenizer regex implementations reuse match buffers across calls.
  // Serialize only encode, leaving decode and resize free to overlap text.
  const auto encode = [&](const std::string& text) {
    std::unique_lock<std::mutex> lock;
    if (encode_mutex) {
      lock = std::unique_lock<std::mutex>(*encode_mutex);
    }
    return context.tokenizer.encode(text, 0, 0);
  };
  const size_t context_length = std::min(
      context.max_prompt_positions,
      static_cast<size_t>(spec->max_context_length));
  const size_t limit = context_length ? context_length - 1 : 0;
  size_t positions = 0;
  std::optional<batching::Token> first_token;
  std::vector<batching::Token> tokens;
  auto remaining_images = spec->image_limits;
  size_t image_count = 0;
  const size_t image_limit =
      spec->prepare_native_image ? 1 : kMaxImagesPerPrompt;
  // Reserve the full still-image share before decoding any video, regardless
  // of attachment order. Still images also keep their independent limit.
  for (const auto& segment : input.segments) {
    if (const auto* source = segment.try_get_image()) {
      if (!spec->has_vision || ++image_count > image_limit ||
          !source->is_uint8() || source->channels() != 3 ||
          !consume_image_pixels(
              source->width(),
              source->height(),
              source->get_uint8_data().size(),
              remaining_images)) {
        return invalid("invalid RGB image or prompt image limit exceeded");
      }
    }
  }
#ifdef MUSE_GLIMMER_VIDEO
  auto remaining_video = spec->image_limits;
  remaining_video.max_image_pixels = spec->image_limits.max_video_pixels -
      (spec->image_limits.max_image_pixels - remaining_images.max_image_pixels);
  size_t video_count = 0;
#endif
  std::vector<MuseGlimmerPlacedImage> images;
  for (const auto& segment : input.segments) {
    if (cancelled())
      return invalid("prompt preparation cancelled");
    std::vector<batching::Token> encoded;
    const auto* ids = segment.try_get_tokens();
    if (const auto* text = segment.try_get_text()) {
      auto result = encode(*text);
      if (!result.ok())
        return invalid("prompt tokenization failed");
      encoded = std::move(*result);
      ids = &encoded;
    }
    if (ids) {
      if (!valid_tokens(*ids, *spec) ||
          std::find(ids->begin(), ids->end(), spec->patch_id) != ids->end() ||
          (spec->has_video &&
           std::find(ids->begin(), ids->end(), kMuseGlimmerVideoPatchTokenId) !=
               ids->end()))
        return invalid("invalid or unbound patch token segment");
      if (!first_token && !ids->empty())
        first_token = ids->front();
      positions += ids->size();
      if (positions <= limit)
        tokens.insert(tokens.end(), ids->begin(), ids->end());
    } else if (const auto* source = segment.try_get_image()) {
      auto grid = muse_glimmer_image_grid(
          source->width(), source->height(), spec->max_soft_tokens);
      if (!grid.ok())
        return invalid("image grid exceeds vision patch limit");
      if (spec->prepare_native_image && grid->soft_tokens < 2)
        return invalid("Native vision requires at least two image rows");
      const MuseGlimmerImageSpan span{
          positions + 1, static_cast<size_t>(grid->soft_tokens)};
      if (!first_token)
        first_token = spec->image_start_id;
      positions += span.size + 2;
      if (positions <= limit) {
        const auto& chw = source->get_uint8_data();
        MuseGlimmerRGBImage image{
            std::vector<uint8_t>(chw.size()),
            source->width(),
            source->height()};
        const size_t pixels = chw.size() / 3;
        for (size_t p = 0; p < pixels; ++p)
          for (size_t c = 0; c < 3; ++c)
            image.rgb[p * 3 + c] = chw[c * pixels + p];
        images.push_back({std::move(image), *grid, span});
        tokens.push_back(spec->image_start_id);
        tokens.insert(tokens.end(), span.size, spec->patch_id);
        tokens.push_back(spec->image_end_id);
      }
#ifdef MUSE_GLIMMER_VIDEO
    } else if (const auto* source = segment.try_get_raw_video()) {
      if (!spec->has_video || ++video_count > kMaxImagesPerPrompt) {
        return invalid(
            "a video-capable artifact and at most 8 videos are required");
      }
      MuseGlimmerVideoPixelRequirement requirement;
      auto pairs = decode_muse_glimmer_video(
          source->data,
          remaining_video,
          std::min<int64_t>(256, spec->max_soft_tokens / 4),
          spec->image_limits.max_image_pixels,
          cancelled,
          &requirement);
      if (requirement.resized_pixels > 0) {
        const auto cap = spec->image_limits.max_video_pixels;
        std::string detail = "Resized media needs " +
            std::to_string(cap - remaining_video.max_image_pixels +
                           requirement.resized_pixels) +
            " pixels and exceeds the " + std::to_string(cap) +
            "-pixel request limit. Trim or split the clip, or lower vision detail.";
        if (remaining_video.max_image_pixels >= requirement.pixels_per_pair) {
          detail += " At the current detail, about " +
              std::to_string(
                        remaining_video.max_image_pixels /
                        requirement.pixels_per_pair) +
              " seconds of this clip fit in the remaining pixel budget.";
        }
        return invalid(std::move(detail), "video_resized_pixels");
      }
      if (pairs.error() == runtime::Error::OutOfResources) {
        return invalid(
            "Video exceeds the source-decode limit. Trim the clip or re-encode "
            "it at a lower resolution or frame rate.",
            "video_source_decode");
      }
      if (!pairs.ok() || pairs->empty()) {
        if (cancelled()) {
          return invalid("prompt preparation cancelled");
        }
        return invalid("Invalid or unsupported MP4.", "invalid_video");
      }
      if (!first_token) {
        first_token = kMuseGlimmerVideoStartTokenId;
      }
      ++positions;
      if (positions <= limit) {
        tokens.push_back(kMuseGlimmerVideoStartTokenId);
      }
      for (size_t i = 0; i < pairs->size(); ++i) {
        auto& pair = (*pairs)[i];
        std::ostringstream timestamp;
        timestamp.imbue(std::locale::classic());
        timestamp << "Time: " << std::fixed << std::setprecision(1)
                  << pair.timestamp << "s";
        auto stamp_ids = encode(timestamp.str());
        if (!stamp_ids.ok()) {
          return invalid("video timestamp tokenization failed");
        }
        if (i != 0 && ++positions <= limit) {
          tokens.push_back(kMuseGlimmerVideoFrameSepTokenId);
        }
        positions += stamp_ids->size();
        const MuseGlimmerImageSpan span{
            positions, static_cast<size_t>(pair.grid.soft_tokens)};
        positions += span.size;
        if (positions <= limit) {
          tokens.insert(tokens.end(), stamp_ids->begin(), stamp_ids->end());
          tokens.insert(tokens.end(), span.size, kMuseGlimmerVideoPatchTokenId);
          images.push_back({std::move(pair.frames), pair.grid, span});
        }
      }
      if (++positions <= limit) {
        tokens.push_back(kMuseGlimmerVideoEndTokenId);
      }
#endif
    } else {
      return invalid("unsupported prompt modality");
    }
  }
  const bool add_bos = !first_token || *first_token != spec->bos_id;
  positions += add_bos;
  if (positions > limit) {
    return serving::context_length_error(positions, context_length);
  }
  if (add_bos) {
    tokens.insert(tokens.begin(), spec->bos_id);
    for (auto& item : images)
      ++item.span.offset;
  }
  if (!valid_tokens(tokens, *spec) || cancelled()) {
    return invalid("prompt exceeds vocabulary or preparation cancelled");
  }
  if (images.empty()) {
    return batching::PreparedInputPtr(
        std::make_shared<serving::detail::TokenPreparedInput>(
            std::make_shared<const std::vector<batching::Token>>(
                std::move(tokens))));
  }
  if (spec->prepare_native_image) {
    auto backing = spec->prepare_native_image(
        std::move(tokens), std::move(images.front()));
    if (!backing)
      return invalid("invalid Native image token layout");
    return backing;
  }
  auto backing = std::make_shared<MuseGlimmerPreparedInput>(
      spec, std::move(tokens), std::move(images));
  if (!backing->compatible(*spec))
    return invalid("invalid media token layout");
  if (cancelled())
    return invalid("prompt preparation cancelled");
  return batching::PreparedInputPtr(std::move(backing));
}

} // namespace executorch::extension::llm
