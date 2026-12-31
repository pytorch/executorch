/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "unicode_token_table.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace supertonic {
namespace {

constexpr uint8_t kWhitespace = 1;
constexpr uint8_t kWord = 2;
constexpr uint32_t kCodepoints = 0x110000;
constexpr size_t kMaxTableBytes = 32 * 1024 * 1024;
constexpr size_t kRecordBytes = 12;
constexpr std::string_view kMagic = "STUTF001";

std::vector<uint8_t> read_table(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto length = file.tellg();
  if (length < 0 || length > static_cast<std::streamoff>(kMaxTableBytes)) {
    throw std::runtime_error(
        "cannot open Unicode token table or table exceeds 32 MiB: " + path);
  }
  std::vector<uint8_t> bytes(static_cast<size_t>(length));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    throw std::runtime_error("cannot read Unicode token table: " + path);
  }
  return bytes;
}

class Reader {
 public:
  explicit Reader(const std::vector<uint8_t>& bytes) : bytes_(bytes) {}

  size_t remaining() const {
    return bytes_.size() - pos_;
  }

  uint32_t integer(size_t size) {
    if (remaining() < size) {
      throw std::runtime_error("truncated Unicode token table");
    }
    uint32_t value = 0;
    for (size_t i = 0; i < size; ++i) {
      value |= static_cast<uint32_t>(bytes_[pos_++]) << (8 * i);
    }
    return value;
  }

  char32_t scalar() {
    const uint32_t value = integer(4);
    if (value >= kCodepoints || (value >= 0xd800 && value <= 0xdfff)) {
      throw std::runtime_error("invalid Unicode scalar in token table");
    }
    return static_cast<char32_t>(value);
  }

 private:
  const std::vector<uint8_t>& bytes_;
  size_t pos_ = 0;
};

} // namespace

UnicodeTokenTable::UnicodeTokenTable(const std::string& path) {
  const auto bytes = read_table(path);
  Reader reader(bytes);
  for (const char expected : kMagic) {
    if (reader.integer(1) != static_cast<uint8_t>(expected)) {
      throw std::runtime_error(
          "invalid Unicode token table magic (expected STUTF001)");
    }
  }
  const uint32_t count = reader.integer(4);
  if (count > kCodepoints || count > reader.remaining() / kRecordBytes) {
    throw std::runtime_error("invalid Unicode token table record count");
  }
  records_.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    const auto point = reader.scalar();
    const uint32_t id = reader.integer(4);
    const auto flags = static_cast<uint8_t>(reader.integer(1));
    const auto ccc = static_cast<uint8_t>(reader.integer(1));
    const auto length = static_cast<uint16_t>(reader.integer(2));
    if (!records_.empty() && point <= records_.back().point) {
      throw std::runtime_error(
          "Unicode token table records must be unique and sorted");
    }
    if ((flags & ~(kWhitespace | kWord)) != 0 ||
        (id > 0x7fffffffu && id != 0xffffffffu)) {
      throw std::runtime_error("invalid Unicode token table flags or token ID");
    }
    records_.push_back(
        {point,
         id == 0xffffffffu ? -1 : static_cast<int32_t>(id),
         static_cast<uint32_t>(decompositions_.size()),
         length,
         flags,
         ccc});
    for (uint16_t j = 0; j < length; ++j) {
      decompositions_.push_back(reader.scalar());
    }
  }
  if (reader.remaining() != 0) {
    throw std::runtime_error(
        "unexpected trailing bytes in Unicode token table");
  }
}

const UnicodeTokenTable::Record* UnicodeTokenTable::find(char32_t point) const {
  const auto it = std::lower_bound(
      records_.begin(),
      records_.end(),
      point,
      [](const Record& record, char32_t value) {
        return record.point < value;
      });
  return it != records_.end() && it->point == point ? &*it : nullptr;
}

std::u32string UnicodeTokenTable::normalize(std::u32string_view text) const {
  struct Mark {
    char32_t point;
    uint8_t combining_class;
  };
  std::u32string normalized;
  normalized.reserve(text.size());
  std::vector<Mark> marks;
  const auto flush = [&] {
    if (marks.empty()) {
      return;
    }
    std::stable_sort(
        marks.begin(), marks.end(), [](const Mark& a, const Mark& b) {
          return a.combining_class < b.combining_class;
        });
    for (const auto& mark : marks) {
      normalized.push_back(mark.point);
    }
    marks.clear();
  };
  const auto append = [&](char32_t point, const Record* record) {
    if (record != nullptr && record->combining_class != 0) {
      marks.push_back({point, record->combining_class});
    } else {
      flush();
      normalized.push_back(point);
    }
  };
  for (char32_t point : text) {
    const auto* record = find(point);
    if (record == nullptr || record->count == 0) {
      append(point, record);
      continue;
    }
    for (size_t i = record->offset; i < record->offset + record->count; ++i) {
      const auto value = decompositions_[i];
      append(value, find(value));
    }
  }
  flush();
  return normalized;
}

bool UnicodeTokenTable::whitespace(char32_t point) const {
  const auto* record = find(point);
  return record != nullptr && (record->flags & kWhitespace) != 0;
}

bool UnicodeTokenTable::word(char32_t point) const {
  const auto* record = find(point);
  return record != nullptr && (record->flags & kWord) != 0;
}

int64_t UnicodeTokenTable::token(char32_t point) const {
  const auto* record = find(point);
  return record == nullptr ? -1 : record->token;
}

void UnicodeTokenTable::validate_vocabulary(int64_t vocabulary_size) const {
  for (const auto& record : records_) {
    if (record.token >= vocabulary_size) {
      throw std::runtime_error(
          "Unicode token table contains a token outside the text vocabulary");
    }
  }
}

} // namespace supertonic
