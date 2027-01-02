/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace executorch::examples::llm_server {

// Align labels on committed byte pieces with independently chunked UTF-8 text.
// Single owner or external synchronization. Recorded views must refer to
// immutable bytes that outlive their consumption. No text is retained after
// it has been consumed. The limits bound unconsumed bytes and pieces.
template <class Label>
class LabeledText {
 public:
  struct Run {
    Label label;
    std::size_t bytes;
  };

  explicit LabeledText(
      std::size_t max_bytes = 1 << 20,
      std::size_t max_pieces = 16384)
      : max_bytes_(max_bytes), max_pieces_(max_pieces) {}

  LabeledText(const LabeledText&) = delete;
  LabeledText& operator=(const LabeledText&) = delete;

  bool record(Label label, std::string_view piece) {
    if (invalid_ || piece.empty() || piece.size() > max_bytes_ - bytes_ ||
        pieces_.size() >= max_pieces_) {
      invalidate();
      return false;
    }
    pieces_.push_back({label, piece});
    bytes_ += piece.size();
    ++records_;
    return true;
  }

  // Only replace out after verifying the entire frame. A code point may span
  // pieces with one label, but must not straddle a label change or frame end.
  bool consume(std::string_view text, std::vector<Run>& out) {
    return consume_impl(text, out, nullptr, nullptr);
  }

  // Same byte-exact authentication; optionally account for U+FFFD in permitted
  // labels. Replacement lengths describe display bytes, not source bytes.
  bool consume_for_display(
      std::string_view text,
      std::vector<Run>& out,
      bool (*may_replace)(Label),
      std::optional<std::string>& replacement) {
    return consume_impl(text, out, may_replace, &replacement);
  }

  bool invalid() const noexcept {
    return invalid_;
  }
  bool complete() const noexcept {
    return !invalid_ && pieces_.empty();
  }
  void invalidate() noexcept {
    invalid_ = true;
  }
  std::size_t records() const noexcept {
    return records_;
  }
  std::size_t frames() const noexcept {
    return frames_;
  }

 private:
  bool consume_impl(
      std::string_view text,
      std::vector<Run>& out,
      bool (*may_replace)(Label),
      std::optional<std::string>* replacement) {
    if (invalid_ || text.empty() || text.size() > bytes_) {
      invalidate();
      return false;
    }
    std::vector<Run> runs;
    std::size_t at = 0;
    for (const auto& piece : pieces_) {
      auto data = piece.bytes.substr(0, text.size() - at);
      if (text.compare(at, data.size(), data) != 0) {
        invalidate();
        return false;
      }
      if (!runs.empty() && runs.back().label == piece.label) {
        runs.back().bytes += data.size();
      } else {
        runs.push_back({piece.label, data.size()});
      }
      at += data.size();
      if (at == text.size())
        break;
    }
    at = 0;
    std::size_t copied = 0;
    std::optional<std::string> display;
    for (auto& run : runs) {
      const auto end = at + run.bytes;
      while (at < end) {
        const auto [length, valid] = utf8_unit(text.substr(at));
        if (length > end - at ||
            (!valid && (!may_replace || !may_replace(run.label)))) {
          invalidate();
          return false;
        }
        if (!valid) {
          if (!display)
            display.emplace();
          display->append(text.substr(copied, at - copied));
          display->append("\xef\xbf\xbd");
          copied = at + length;
          run.bytes += 3 - length;
        }
        at += length;
      }
    }
    if (display)
      display->append(text.substr(copied));
    for (std::size_t left = at; left != 0;) {
      auto& data = pieces_.front().bytes;
      const auto n = std::min(left, data.size());
      left -= n;
      data.remove_prefix(n);
      if (data.empty())
        pieces_.pop_front();
    }
    bytes_ -= at;
    ++frames_;
    out.swap(runs);
    if (replacement)
      replacement->swap(display);
    return true;
  }

  // A valid scalar, or one maximal subpart of an ill-formed sequence. A byte
  // rejected after an otherwise legal prefix belongs to the *next* unit.
  struct Unit {
    std::size_t length;
    bool valid;
  };
  static Unit utf8_unit(std::string_view s) {
    const std::uint8_t lead = s.front();
    if (lead < 0x80)
      return {1, true};
    if (lead < 0xc2 || lead > 0xf4)
      return {1, false};
    const std::size_t size = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    for (std::size_t i = 1; i < size; ++i) {
      if (i == s.size())
        return {i, false};
      const std::uint8_t next = s[i];
      if ((next & 0xc0) != 0x80 ||
          (i == 1 &&
           ((lead == 0xe0 && next < 0xa0) || (lead == 0xed && next >= 0xa0) ||
            (lead == 0xf0 && next < 0x90) || (lead == 0xf4 && next >= 0x90))))
        return {i, false};
    }
    return {size, true};
  }

  struct Piece {
    Label label;
    std::string_view bytes;
  };
  std::deque<Piece> pieces_;
  std::size_t max_bytes_, max_pieces_;
  std::size_t bytes_ = 0, records_ = 0, frames_ = 0;
  bool invalid_ = false;
};

} // namespace executorch::examples::llm_server
