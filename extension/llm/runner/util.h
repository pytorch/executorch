/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once
#include <executorch/extension/llm/runner/constants.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/platform/compiler.h>
#include <stdio.h>
#include <time.h>
#include <algorithm>
#include <cctype>
#include <limits>
#include <string>
#include <vector>
#if defined(__linux__) || defined(__ANDROID__) || defined(__unix__)
#include <sys/resource.h>
#endif

#define ET_UNWRAP_TOKENIZER(result__)                       \
  ({                                                        \
    auto tk_result__ = (result__);                          \
    if (!tk_result__.ok()) {                                \
      ET_LOG(                                               \
          Error,                                            \
          "Tokenizers error code %d",                       \
          static_cast<int>(tk_result__.error()));           \
      return ::executorch::runtime::Error::InvalidArgument; \
    }                                                       \
    std::move(*tk_result__);                                \
  })

// Portable (MSVC-safe) statement form of ET_UNWRAP_TOKENIZER. Declares var__
// in the current scope and assigns the unwrapped value to it. The internal
// result variable is named et_assign_result_##var__ rather than a fixed name
// so that multiple calls in the same scope do not collide with each other.
#define ET_ASSIGN_OR_RETURN_TOKENIZER(var__, result__)       \
  auto et_assign_result_##var__ = (result__);                \
  if (!et_assign_result_##var__.ok()) {                      \
    ET_LOG(                                                  \
        Error,                                               \
        "Tokenizers error code %d",                          \
        static_cast<int>(et_assign_result_##var__.error())); \
    return ::executorch::runtime::Error::InvalidArgument;    \
  }                                                          \
  auto var__ = std::move(*et_assign_result_##var__)

#define ET_CHECK_TK_OK_OR_RETURN_ERROR(result__, ...)                        \
  do {                                                                       \
    auto tk_result__ = (result__);                                           \
    if (tk_result__ != ::tokenizers::Error::Ok) {                            \
      ET_LOG(                                                                \
          Error, "Tokenizer error: %d", static_cast<uint32_t>(tk_result__)); \
      ET_CHECK_OK_OR_RETURN_ERROR(                                           \
          ::executorch::runtime::Error::InvalidArgument, ##__VA_ARGS__);     \
    }                                                                        \
  } while (0)

namespace executorch {
namespace extension {
namespace llm {

ET_EXPERIMENTAL void inline safe_printf(const char* piece) {
  // piece might be a raw byte token, and we only want to print printable chars
  // or whitespace because some of the other bytes can be various control codes,
  // backspace, etc.
  if (piece == nullptr) {
    return;
  }
  if (piece[0] == '\0') {
    return;
  }
  if (piece[1] == '\0') {
    unsigned char byte_val = piece[0];
    if (!(isprint(byte_val) || isspace(byte_val))) {
      return; // bad byte, don't print it
    }
  }
  printf("%s", piece);
}

// Length of the longest prefix of `s` that does not end in the middle of a
// UTF-8 multi-byte sequence. A byte-level tokenizer can emit a token that is
// only part of a character (e.g. one byte of a 3-byte CJK codepoint or emoji),
// so a caller streaming text must hold the incomplete tail until it completes
// rather than decode the partial bytes.
//
// Malformed input is emitted rather than held, so a bad byte never stalls the
// stream: an invalid lead byte counts as length 1, and so does a valid lead
// whose continuation bytes are not 0x80-0xBF. Both reach the caller as single
// bytes it can replace, instead of being run together into a sequence that
// merely looks multi-byte. Only a *well-formed* truncated tail is held back.
ET_EXPERIMENTAL size_t inline utf8_complete_prefix_len(const std::string& s) {
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len;
    if (c < 0x80) {
      len = 1;
    } else if ((c >> 5) == 0x6) {
      len = 2;
    } else if ((c >> 4) == 0xE) {
      len = 3;
    } else if ((c >> 3) == 0x1E) {
      len = 4;
    } else {
      len = 1; // invalid lead byte; emit it and let the caller replace it
    }
    // A lead byte only promises a length; the bytes after it have to agree.
    // Checking the ones already present means a malformed sequence degrades to
    // the invalid-lead path above rather than being emitted whole, and a
    // truncated *valid* sequence is still held for the bytes that finish it.
    if (len > 1) {
      const size_t seen = (n - i) < len ? (n - i) : len;
      for (size_t k = 1; k < seen; ++k) {
        if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
          len = 1;
          break;
        }
      }
    }
    if (i + len > n) {
      break; // incomplete trailing sequence: hold it for more bytes
    }
    i += len;
  }
  return i;
}

ET_EXPERIMENTAL size_t inline utf8_safe_prefix_len(
    const std::string& s,
    size_t len) {
  len = std::min(len, s.size());
  if (len == 0) {
    return 0;
  }
  const auto* data = reinterpret_cast<const unsigned char*>(s.data());
  size_t i = len;
  while (i > 0 && (data[i - 1] & 0xC0) == 0x80) {
    --i;
  }
  if (i == 0) {
    return 0;
  }
  const size_t lead_pos = i - 1;
  const unsigned char lead = data[lead_pos];
  size_t need = 0;
  if (lead < 0x80) {
    need = 1;
  } else if ((lead & 0xE0) == 0xC0) {
    need = 2;
  } else if ((lead & 0xF0) == 0xE0) {
    need = 3;
  } else if ((lead & 0xF8) == 0xF0) {
    need = 4;
  } else {
    return lead_pos;
  }
  return len - lead_pos == need ? len : lead_pos;
}

// How many leading bytes of `text` a streaming consumer may safely emit given a
// set of `stops` strings, and whether a stop was hit (`stop_hit`).
//   * If any stop occurs, returns the byte offset of the EARLIEST occurrence
//   and
//     sets stop_hit=true — text before it is safe; the stop and everything
//     after are dropped (the stop is excluded from output).
//   * Otherwise holds only a suffix that could complete a stop in the next
//     piece, snapped down to a UTF-8 boundary; stop_hit=false.
// `text` is expected to be complete-UTF-8 (e.g. the assembled output of
// utf8_complete_prefix_len) and stops are expected to be real text, so a found
// stop offset cannot split a UTF-8 character. Empty `stops` => emit everything,
// no hold-back.
ET_EXPERIMENTAL size_t inline stop_safe_prefix_len(
    const std::string& text,
    const std::vector<std::string>& stops,
    bool& stop_hit,
    size_t* matched_stop_index = nullptr) {
  stop_hit = false;
  if (matched_stop_index) {
    *matched_stop_index = std::string::npos;
  }
  if (stops.empty()) {
    return text.size();
  }
  size_t earliest = std::string::npos;
  for (size_t index = 0; index < stops.size(); ++index) {
    const auto& s = stops[index];
    if (s.empty()) {
      continue;
    }
    const size_t p = text.find(s);
    if (p != std::string::npos &&
        (earliest == std::string::npos || p < earliest)) {
      earliest = p;
      if (matched_stop_index) {
        *matched_stop_index = index;
      }
    }
  }
  if (earliest != std::string::npos) {
    stop_hit = true;
    return earliest;
  }
  size_t safe = text.size();
  for (const auto& stop : stops) {
    if (stop.empty()) {
      continue;
    }
    size_t start =
        text.size() >= stop.size() ? text.size() - stop.size() + 1 : 0;
    while (start < safe) {
      start = text.find(stop.front(), start);
      if (start == std::string::npos || start >= safe) {
        break;
      }
      const size_t suffix_len = text.size() - start;
      if (text.compare(start, suffix_len, stop, 0, suffix_len) == 0) {
        safe = start;
        break;
      }
      ++start;
    }
  }
  return utf8_safe_prefix_len(text, safe);
}

// ----------------------------------------------------------------------------
// utilities: time

ET_EXPERIMENTAL long inline time_in_ms() {
  // return time in milliseconds, for benchmarking the model speed
  struct timespec time;
  // The `timespec_get` function is for windows time access. Some AOSP OS does
  // not have timespec_get support.
#if defined(__ANDROID_API__)
  clock_gettime(CLOCK_REALTIME, &time);
#else
  timespec_get(&time, TIME_UTC);
#endif
  return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// ----------------------------------------------------------------------------
// utilities: memory usage

// Returns the current RSS in bytes. Returns 0 if not supported.
// RSS: Resident Set Size, the amount of memory currently in the RAM for this
// process. These values are approximate, and are only used for logging
// purposes.
ET_EXPERIMENTAL size_t inline get_rss_bytes() {
#if defined(__linux__) || defined(__ANDROID__) || defined(__unix__)
  struct rusage r_usage;
  if (getrusage(RUSAGE_SELF, &r_usage) == 0) {
    return r_usage.ru_maxrss * 1024;
  }
#endif // __linux__ || __ANDROID__ || __unix__
  // Unsupported platform like Windows, or getrusage() failed.
  // __APPLE__ and __MACH__ are not supported because r_usage.ru_maxrss does not
  // consistently return kbytes on macOS. On older versions of macOS, it
  // returns bytes, but on newer versions it returns kbytes. Need to figure out
  // when this changed.
  return 0;
}

/** Read the scalar type of a method's first input tensor. */
inline runtime::Result<aten::ScalarType> get_first_input_scalar_type(
    Module* model,
    const char* method_name) {
  ET_CHECK_OR_RETURN_ERROR(
      model != nullptr, InvalidState, "Input metadata requires a module");
  auto metadata = model->method_meta(method_name);
  ET_CHECK_OK_OR_RETURN_ERROR(metadata.error());
  auto input = metadata->input_tensor_meta(0);
  ET_CHECK_OK_OR_RETURN_ERROR(input.error());
  return input->scalar_type();
}

/** Return the largest nonnegative token ID supported by storage and model. */
inline runtime::Result<uint64_t> max_token_value(
    aten::ScalarType storage_dtype,
    aten::ScalarType model_dtype) {
  ET_CHECK_OR_RETURN_ERROR(
      (storage_dtype == aten::ScalarType::Int ||
       storage_dtype == aten::ScalarType::Long) &&
          (model_dtype == aten::ScalarType::Int ||
           model_dtype == aten::ScalarType::Long),
      InvalidArgument,
      "Token inputs must use INT32 or INT64");
  return storage_dtype == aten::ScalarType::Int ||
          model_dtype == aten::ScalarType::Int
      ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
      : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
}

/**
 * Cast INT32/INT64 tensors, preserving storage for matching dtypes.
 * Narrowing to INT32 checks the full signed range.
 */
inline runtime::Result<TensorPtr> cast_tensor_int32_or_int64(
    const TensorPtr& tensor,
    aten::ScalarType dtype) {
  ET_CHECK_OR_RETURN_ERROR(
      (tensor->scalar_type() == aten::ScalarType::Int ||
       tensor->scalar_type() == aten::ScalarType::Long) &&
          (dtype == aten::ScalarType::Int || dtype == aten::ScalarType::Long),
      InvalidArgument,
      "Integer cast requires INT32 or INT64; expected %s, got %s",
      runtime::toString(dtype),
      runtime::toString(tensor->scalar_type()));
  if (tensor->scalar_type() == dtype) {
    return tensor;
  }
  std::vector<aten::SizesType> sizes(
      tensor->sizes().begin(), tensor->sizes().end());
  std::vector<aten::StridesType> strides(
      tensor->strides().begin(), tensor->strides().end());
  if (dtype == aten::ScalarType::Int) {
    const auto* data = tensor->const_data_ptr<int64_t>();
    std::vector<int32_t> values(tensor->numel());
    for (size_t i = 0; i < values.size(); ++i) {
      ET_CHECK_OR_RETURN_ERROR(
          data[i] >= std::numeric_limits<int32_t>::min() &&
              data[i] <= std::numeric_limits<int32_t>::max(),
          InvalidArgument,
          "Value cannot be represented as int32");
      values[i] = static_cast<int32_t>(data[i]);
    }
    return make_tensor_ptr(
        std::move(sizes), std::move(values), {}, std::move(strides));
  }
  const auto* data = tensor->const_data_ptr<int32_t>();
  std::vector<int64_t> values(data, data + tensor->numel());
  return make_tensor_ptr(
      std::move(sizes), std::move(values), {}, std::move(strides));
}

// Returns the cache position tensor, which can be either a single start_pos
// (when the method_name [`text_decoder` or `forward`] expects a tensor with
// size 1 because model will populate the cache position tensor underneath), or
// a populated tensor for cache position, for the given start_pos and seq_len.
// INT64 tensors borrow start_pos or cache_positions_vec. When provided,
// cache_positions_int32 supplies reusable INT32 storage; otherwise it is owned
// by the returned tensor. Borrowed storage must outlive execution.
inline runtime::Result<TensorPtr> populate_start_pos_or_cache_position(
    Module* module,
    int64_t& start_pos,
    std::vector<int64_t>& cache_positions_vec,
    int seq_len,
    const char* method_name = "forward",
    std::vector<int32_t>* cache_positions_int32 = nullptr) {
  // Get expected shape of cache position tensor, which should be the second
  // argument
  auto method_meta_result = module->method_meta(method_name);
  if (!method_meta_result.ok()) {
    return method_meta_result.error();
  }
  auto method_meta = std::move(*method_meta_result);
  auto second_input_info_result = method_meta.input_tensor_meta(1);
  if (!second_input_info_result.ok()) {
    return second_input_info_result.error();
  }
  auto second_input_info = std::move(*second_input_info_result);
  auto second_input_sizes = second_input_info.sizes();
  auto numel = second_input_sizes[0];

  if (second_input_info.scalar_type() == executorch::aten::ScalarType::Int) {
    const int count = numel > 1 ? seq_len : 1;
    ET_CHECK_OR_RETURN_ERROR(
        count > 0 && start_pos >= 0 &&
            start_pos <= std::numeric_limits<int32_t>::max() - (count - 1),
        InvalidArgument,
        "Cache positions cannot be represented as int32");
    std::vector<int32_t> owned_positions;
    auto& positions = cache_positions_int32 != nullptr ? *cache_positions_int32
                                                       : owned_positions;
    positions.resize(count);
    for (int i = 0; i < count; ++i) {
      positions[i] = static_cast<int32_t>(start_pos + i);
    }
    if (cache_positions_int32 != nullptr) {
      return ::executorch::extension::from_blob(
          positions.data(), {count}, aten::ScalarType::Int);
    }
    return ::executorch::extension::make_tensor_ptr(
        {count}, std::move(owned_positions));
  }

  TensorPtr start_pos_tensor;
  if (numel > 1) {
    // `cache_position` goes from start_pos to start_pos +
    // encoder_output.size(1). e.g. if start_pos = 2 and encoder_output.size(1)
    // = 5, cache_position_tensor should be [2, 3, 4, 5, 6].
    cache_positions_vec.resize(seq_len);
    for (int64_t i = 0; i < seq_len; ++i) {
      cache_positions_vec[i] = start_pos + i;
    }
    return ::executorch::extension::from_blob(
        cache_positions_vec.data(),
        {static_cast<int>(seq_len)},
        executorch::aten::ScalarType::Long);
  } else {
    // Cache position is size 1.
    return ::executorch::extension::from_blob(
        &start_pos, {1}, executorch::aten::ScalarType::Long);
  }
}

/**
 * Helper function to convert a float tensor to bfloat16.
 * Creates a new tensor with bfloat16 dtype and copies/converts the data.
 */
inline ::executorch::runtime::Result<::executorch::extension::TensorPtr>
convert_to_bfloat16(const ::executorch::extension::TensorPtr& src_tensor) {
  ET_CHECK_OR_RETURN_ERROR(
      src_tensor->scalar_type() == ::executorch::aten::ScalarType::Float,
      InvalidArgument,
      "BFloat16 conversion only supported from Float source data");

  const auto num_elements = static_cast<size_t>(src_tensor->numel());
  const float* float_data = src_tensor->const_data_ptr<float>();

  auto bf16_tensor = ::executorch::extension::empty_like(
      src_tensor, ::executorch::aten::ScalarType::BFloat16);
  auto* bf16_data =
      bf16_tensor->mutable_data_ptr<::executorch::aten::BFloat16>();
  for (size_t i = 0; i < num_elements; ++i) {
    bf16_data[i] = ::executorch::aten::BFloat16(float_data[i]);
  }

  return bf16_tensor;
}

} // namespace llm
} // namespace extension
} // namespace executorch

namespace torch {
namespace executor {
namespace util {
// TODO(T197294990): Remove these deprecated aliases once all users have moved
// to the new `::executorch` namespaces.
using ::executorch::extension::llm::get_rss_bytes;
using ::executorch::extension::llm::safe_printf;
using ::executorch::extension::llm::time_in_ms;
} // namespace util
} // namespace executor
} // namespace torch
