/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once
// A framing event must be an actual token ID supplied
// by the caller: consume() alone can never return Boundary.
#include <unicode.h> // tokenizer's Unicode category tables
#include <cstdint>
#include <string_view>
#include <type_traits>
namespace executorch::extension::llm::muse_glimmer::atem {
enum class EomAction { Boundary, Literal, Reject };
class SelectiveScan {
  using U = uint32_t;
  static constexpr U MaxRun =
      65535; // wider fences are ambiguous, not an early close
  static bool ws(U c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 ||
        c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
        c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
  }
  static bool word(U c) {
    if (c >= 128) {
      const auto flags = unicode_cpt_flags(c);
      return flags.is_letter || flags.is_number;
    }
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_';
  }
  struct Fence {
    enum Phase : uint8_t { Indent, Run, Suffix, Other };
    Phase phase = Indent;
    U width = 0, run = 0;
    uint8_t indent = 0, open = 0, candidate = 0, marker_prefix = 0;
    bool invalid = false, saved_invalid = false;
    void finish() {
      if ((phase == Run || phase == Suffix) && run >= 3 && !invalid) {
        if (!open) {
          open = candidate;
          width = run;
        } else if (open == candidate && run >= width) {
          open = 0;
          width = 0;
        }
      }
      phase = Other;
      marker_prefix = 0;
    }
    bool step(U c) {
      if (c == '\n') {
        finish();
        phase = Indent;
        indent = 0;
        return true;
      }
      if (phase == Other)
        return true;
      if (phase == Indent) {
        if (c == ' ' || c == '\t') {
          indent = c == ' ' ? indent + 1 : 4;
          if (indent > 3)
            phase = Other;
          return true;
        }
        if (c != '`' && c != '~') {
          phase = Other;
          return true;
        }
        candidate = uint8_t(c);
        run = 1;
        invalid = false;
        marker_prefix = 0;
        phase = Run;
        return true;
      }
      if (phase == Run) {
        if (c == candidate) {
          if (run >= MaxRun)
            return false;
          ++run;
          return true;
        }
        phase = Suffix;
        if (run < 3) {
          phase = Other;
          return true;
        }
      }
      // Legacy fence information ends at the first textual EOM/EOT, even if
      // the spelling consisted of ordinary bytes. This is only a line cut;
      // it NEVER arms a header or emits a boundary event.
      constexpr std::string_view m = "<|eom|>";
      if (c == '<') {
        saved_invalid = invalid;
        marker_prefix = 1;
      } else if (marker_prefix) {
        unsigned i = marker_prefix;
        if (c == U(m[i]) || (i == 4 && c == 't')) {
          if (++marker_prefix == m.size()) {
            invalid = saved_invalid;
            finish();
            return true;
          }
        } else
          marker_prefix = 0;
      }
      if (!open) {
        if (candidate == '`' && c == '`')
          invalid = true;
      } else if (c != ' ' && c != '\t' && c != '\r')
        invalid = true;
      return true;
    }
  } fence_, fork_fence_;
  // Only the value of an invocation's parameter is hidden from fence/recipient
  // discovery. A candidate close is still data until its structural follower
  // is known. Track *two small fence states*, not pending bytes or lines.
  enum X : uint8_t {
    Text,
    Tag,
    InvokeBoundary,
    ParamWS,
    NamePrefix,
    Name,
    AfterName,
    Value,
    ClosePrefix,
    CloseSpace,
    Follower
  };
  X x_ = Text;
  uint8_t mask_ = 0, pos_ = 0;
  bool invoke_ = false, param_attr_ = false, failed_ = false;
  bool carry_invoke_ = false, left_protection_ = false;
  uint8_t utf_left_ = 0;
  U utf_ = 0, min_ = 0;
  static constexpr std::string_view tags_[4] = {
      "<atem:invoke",
      "<atem:parameter",
      "</atem:invoke>",
      "</atem:function_calls>"};
  static constexpr std::string_view close_ = "</atem:parameter>";
  bool raw() const {
    return x_ == Value || x_ == ClosePrefix || x_ == CloseSpace ||
        x_ == Follower;
  }
  void scan_start(U c) {
    x_ = Text;
    if (c == '<') {
      x_ = Tag;
      mask_ = 15;
      pos_ = 1;
    }
  }
  void val_start(U c, const Fence& before) {
    x_ = Value;
    if (c == '<') {
      x_ = ClosePrefix;
      pos_ = 1;
      fork_fence_ = before;
      fork_fence_.step(c);
    }
  }
  bool step(U c) {
    if (raw()) {
      const Fence before = fence_;
      if (!fence_.step(' '))
        return false; // `_masked_text` hides newlines too
      if (x_ == Value) {
        val_start(c, before);
        return true;
      }
      if (!fork_fence_.step(c))
        return false;
      if (x_ == ClosePrefix) {
        if (c == U(close_[pos_])) {
          if (++pos_ == close_.size())
            x_ = CloseSpace;
        } else
          val_start(c, before);
        return true;
      }
      if (x_ == CloseSpace) {
        if (ws(c))
          return true;
        if (c == '<') {
          x_ = Follower;
          pos_ = 1;
          mask_ = 7;
          return true;
        }
        val_start(c, before);
        return true;
      }
      constexpr std::string_view a = "<atem:parameter", b = "</atem:invoke>";
      if ((mask_ & 1) && c != U(a[pos_]))
        mask_ &= ~1;
      if ((mask_ & 2) && c != U(b[pos_]))
        mask_ &= ~2;
      if ((mask_ & 4) && c != U(close_[pos_]))
        mask_ &= ~4;
      ++pos_;
      if ((mask_ & 1) && pos_ == a.size()) {
        fence_ = fork_fence_;
        x_ = ParamWS;
      } else if ((mask_ & 2) && pos_ == b.size()) {
        fence_ = fork_fence_;
        invoke_ = false;
        x_ = Text;
      } else if ((mask_ & 4) && pos_ == close_.size()) {
        // Consecutive closes: the former close is now known to be data.
        fork_fence_ = follower_start_;
        for (char ch : close_)
          if (!fork_fence_.step(ch))
            return false;
        x_ = CloseSpace;
      } else if (!mask_)
        val_start(c, before);
      return true;
    }
    if (!fence_.step(c))
      return false;
    switch (x_) {
      case Text:
        scan_start(c);
        break;
      case Tag: {
        if (c == '<') {
          scan_start(c);
          break;
        }
        for (unsigned i = 0; i < 4; ++i)
          if ((mask_ & (1u << i)) && c != U(tags_[i][pos_]))
            mask_ &= ~(1u << i);
        ++pos_;
        if (!mask_) {
          x_ = Text;
          break;
        }
        for (unsigned i = 0; i < 4; ++i)
          if ((mask_ & (1u << i)) && pos_ == tags_[i].size()) {
            if (i == 0)
              x_ = InvokeBoundary;
            else if (i == 1 && invoke_)
              x_ = ParamWS;
            else {
              x_ = Text;
              if (i >= 2)
                invoke_ = false;
            }
            break;
          }
        break;
      }
      case InvokeBoundary:
        if (!word(c))
          invoke_ = true;
        if (ws(c)) {
          x_ = NamePrefix;
          pos_ = 0;
          param_attr_ = false;
        } else
          scan_start(c);
        break;
      case ParamWS:
        if (ws(c)) {
          x_ = NamePrefix;
          pos_ = 0;
          param_attr_ = true;
        } else
          scan_start(c);
        break;
      case NamePrefix: {
        constexpr std::string_view p = "name=\"";
        if (pos_ == 0 && ws(c))
          break;
        if (c == U(p[pos_])) {
          if (++pos_ == p.size())
            x_ = Name;
        } else
          scan_start(c);
        break;
      }
      case Name:
        // This is illustrative prose, not a tool-body attribute. Treat every
        // character inside the quotes literally, including ATEM-looking tags.
        if (c == '"')
          x_ = AfterName;
        break;
      case AfterName:
        if (c == '>')
          x_ = param_attr_ ? Value : Text;
        else if (!ws(c))
          scan_start(c);
        break;
      default:
        return false;
    }
    return true;
  }
  Fence follower_start_;
  bool scalar(U c) {
    if (x_ == CloseSpace && c == '<')
      follower_start_ = fence_;
    const bool was_protected = in_protection();
    const bool ok = step(c);
    left_protection_ |= was_protected && !in_protection();
    return ok;
  }
  bool byte(unsigned b) {
    if (!utf_left_) {
      if (b < 128)
        return scalar(b);
      if (b >= 0xc2 && b <= 0xdf) {
        utf_left_ = 1;
        utf_ = b & 31;
        min_ = 128;
      } else if (b >= 0xe0 && b <= 0xef) {
        utf_left_ = 2;
        utf_ = b & 15;
        min_ = 2048;
      } else if (b >= 0xf0 && b <= 0xf4) {
        utf_left_ = 3;
        utf_ = b & 7;
        min_ = 65536;
      } else {
        return scalar(0xfffd);
      }
      return true;
    }
    if ((b & 0xc0) != 0x80) {
      // This scanner only classifies syntax; presentation owns byte repair.
      // Process the non-continuation again (it might be an ASCII delimiter).
      utf_left_ = 0;
      return scalar(0xfffd) && byte(b);
    }
    utf_ = (utf_ << 6) | (b & 63);
    if (--utf_left_)
      return true;
    const bool valid =
        utf_ >= min_ && utf_ <= 0x10ffff && !(utf_ >= 0xd800 && utf_ <= 0xdfff);
    return scalar(valid ? utf_ : 0xfffd);
  }

 public:
  bool in_fence() const {
    return fence_.open != 0;
  }
  bool in_protection() const {
    return raw() || in_fence();
  }
  bool left_protection() const {
    return left_protection_;
  }
  bool unclosed_at_end() const {
    // A closing fence line or parameter close can end right at EOF.
    auto fence = fence_;
    fence.finish();
    return (raw() && x_ != CloseSpace) || fence.open;
  }
  bool in_parameter_value() const {
    return raw();
  }
  // A complete header can be quoted inside an example parameter. Its own
  // parameter close belongs to the quoted message, not to the outer example.
  // The optional scanner starts at the quoted header's MESSAGE token; it
  // never selects a channel or authorizes a tool.
  bool consume(
      std::string_view bytes,
      SelectiveScan* quoted_message = nullptr,
      bool presentation_control = false) {
    left_protection_ = false;
    if (failed_)
      return false;
    // Only genuine START/MESSAGE IDs can set this flag. Their nonblank ASCII
    // spelling normally moves the fence out of Indent without changing the
    // space count. Keep that count, but still lex every byte of the marker.
    const bool preserve_indent = presentation_control && !utf_left_ &&
        !in_protection() && fence_.phase == Fence::Indent;
    for (unsigned char b : bytes) {
      unsigned char syntax_byte = b;
      if (quoted_message && raw() && !left_protection_) {
        const bool inside_inner_value = quoted_message->raw();
        if (!quoted_message->byte(b)) {
          failed_ = true;
          return false;
        }
        if (inside_inner_value)
          syntax_byte = ' ';
      }
      if (!byte(syntax_byte)) {
        failed_ = true;
        return false;
      }
    }
    if (preserve_indent)
      fence_.phase = Fence::Indent;
    return true;
  }
  EomAction on_eom() {
    if (utf_left_) {
      utf_left_ = 0;
      if (!scalar(0xfffd))
        failed_ = true;
    }
    if (failed_) {
      return EomAction::Reject;
    }
    if (raw()) {
      if (!consume("<|eom|>"))
        return EomAction::Reject;
      return EomAction::Literal;
    }
    if (!consume("<|eom|>"))
      return EomAction::Reject;
    if (fence_.open)
      return EomAction::Literal;
    // Incomplete tag syntax is prose. Only an already opened parameter value
    // or fence protects the boundary; an unfinished attribute never opens it.
    // A mere illustrative invocation marker is not an owned parameter value.
    // Legacy _Syntax can still attach a later parameter to that invocation;
    // preserve that fact for a following reserved channel, not its raw text.
    carry_invoke_ = invoke_;
    return EomAction::Boundary;
  }
  // Call on a verified reserved recipient, after the actual message marker.
  // A known, bound tool body instead establishes its own invocation: reset().
  void begin_prose() {
    if (failed_ || utf_left_ || raw() || fence_.open) {
      failed_ = true;
      return;
    }
    const bool inherited = carry_invoke_;
    reset();
    invoke_ = inherited;
  }
  // Hard reset at a fresh request or entry to a trusted, bound tool body.
  void reset() {
    *this = SelectiveScan{};
  }
};
static_assert(std::is_trivially_copyable_v<SelectiveScan>);
} // namespace executorch::extension::llm::muse_glimmer::atem
