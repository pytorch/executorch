/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "text_processor.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace supertonic {

class UnicodeTokenTable final : public UnicodeData {
 public:
  explicit UnicodeTokenTable(const std::string& path);

  std::u32string normalize(std::u32string_view text) const override;
  bool whitespace(char32_t point) const override;
  bool word(char32_t point) const override;
  int64_t token(char32_t point) const override;
  void validate_vocabulary(int64_t vocabulary_size) const override;

 private:
  struct Record {
    char32_t point;
    int32_t token;
    uint32_t offset;
    uint16_t count;
    uint8_t flags;
    uint8_t combining_class;
  };

  const Record* find(char32_t point) const;
  std::vector<Record> records_;
  std::vector<char32_t> decompositions_;
};

} // namespace supertonic
