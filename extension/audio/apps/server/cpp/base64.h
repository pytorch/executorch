/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace executorch::extension::audio {

inline std::string base64_encode(std::span<const uint8_t> data) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2) / 3) * 4);
  size_t i = 0;
  while (i + 3 <= data.size()) {
    const uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
        (static_cast<uint32_t>(data[i + 1]) << 8) |
        static_cast<uint32_t>(data[i + 2]);
    out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
    out.push_back(kAlphabet[(triple >> 6) & 0x3Fu]);
    out.push_back(kAlphabet[triple & 0x3Fu]);
    i += 3;
  }
  const size_t rem = data.size() - i;
  if (rem == 1) {
    const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
    out.append("==");
  } else if (rem == 2) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
        (static_cast<uint32_t>(data[i + 1]) << 8);
    out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
    out.push_back('=');
  }
  return out;
}

inline std::optional<std::vector<uint8_t>> base64_decode_strict(
    std::string_view encoded) {
  static constexpr std::array<int8_t, 256> kTable = []() {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    const char* alpha =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) {
      t[static_cast<unsigned char>(alpha[i])] = static_cast<int8_t>(i);
    }
    return t;
  }();

  if (encoded.empty()) {
    return std::vector<uint8_t>{};
  }
  if (encoded.size() % 4 != 0) {
    return std::nullopt;
  }

  std::vector<uint8_t> out;
  out.reserve((encoded.size() / 4) * 3);
  for (size_t i = 0; i < encoded.size(); i += 4) {
    const bool last_group = (i + 4 == encoded.size());
    const int8_t v0 = kTable[static_cast<unsigned char>(encoded[i])];
    const int8_t v1 = kTable[static_cast<unsigned char>(encoded[i + 1])];
    if (v0 < 0 || v1 < 0) {
      return std::nullopt;
    }
    if (encoded[i + 2] == '=') {
      if (!last_group || encoded[i + 3] != '=') {
        return std::nullopt;
      }
      const uint32_t v =
          (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12);
      out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
      break;
    }
    const int8_t v2 = kTable[static_cast<unsigned char>(encoded[i + 2])];
    if (v2 < 0) {
      return std::nullopt;
    }
    if (encoded[i + 3] == '=') {
      if (!last_group) {
        return std::nullopt;
      }
      const uint32_t v = (static_cast<uint32_t>(v0) << 18) |
          (static_cast<uint32_t>(v1) << 12) | (static_cast<uint32_t>(v2) << 6);
      out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
      out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
      break;
    }
    const int8_t v3 = kTable[static_cast<unsigned char>(encoded[i + 3])];
    if (v3 < 0) {
      return std::nullopt;
    }
    const uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
        (static_cast<uint32_t>(v1) << 12) | (static_cast<uint32_t>(v2) << 6) |
        static_cast<uint32_t>(v3);
    out.push_back(static_cast<uint8_t>((triple >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((triple >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(triple & 0xFFu));
  }
  return out;
}

} // namespace executorch::extension::audio
