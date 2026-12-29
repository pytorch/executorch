// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <executorch/extension/llm/batching/types.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <variant>

// Included only in scratch copies of the worker's translation units. No model
// inputs, selected rows, sampling decisions or scheduler queues are changed.
namespace scheduling_test {
inline std::mutex mutex;
inline std::condition_variable changed;
inline bool cancel_returned = false;
inline int forward = 0;
inline FILE* file(const char* name, const char* mode) {
  auto* f = std::fopen(name, mode);
  if (!f)
    throw std::runtime_error("cannot open scheduling observation");
  return f;
}
inline FILE* trace() {
  static FILE* f = file("trace.jsonl", "w");
  return f;
}

template <class Sessions>
bool waiting_for_group(const Sessions& sessions) {
  static int remaining = std::atoi(std::getenv("SCHEDULING_GROUP"));
  if (!remaining)
    return false;
  int live = 0;
  for (const auto& entry : sessions)
    live += entry.second.active_generation.has_value();
  if (live < remaining)
    return true;
  remaining = 0;
  return false;
}

template <class Slices, class Owners>
void physical(const Slices& slices, const Owners& owners) {
  std::fprintf(trace(), "{\"forward\":%d,\"slices\":[", ++forward);
  size_t row = 0;
  for (const auto& s : slices) {
    const auto owner = owners.at(row);
    for (size_t j = 0; j < s.size; ++j) {
      if (owners.at(row + j) != owner)
        throw std::logic_error("split owner");
    }
    // [session, cache sequence, first logical position, row count, selected]
    std::fprintf(
        trace(),
        "%s[%llu,%d,%zu,%zu,%d]",
        row ? "," : "",
        (unsigned long long)s.sid,
        int(owner),
        s.position + s.offset,
        s.size,
        int(s.produce_output));
    row += s.size;
  }
  if (row != owners.size())
    throw std::logic_error("missing rows");
  std::fprintf(trace(), "]}\n");
  std::fflush(trace());
}
inline void
logits(const float* data, int vocab, int row, unsigned long long sid, int pos) {
  static FILE* out = file("logits.f32", "wb");
  if (std::fwrite(data + size_t(row) * vocab, sizeof(float), vocab, out) !=
      size_t(vocab))
    throw std::runtime_error("short logits write");
  std::fprintf(
      trace(),
      "{\"sample\":%d,\"sid\":%llu,\"pos\":%d,\"row\":%d,\"vocab\":%d}\n",
      forward,
      sid,
      pos,
      row,
      vocab);
}
inline void encoded_image(const uint8_t* rgb, int w, int h, int64_t rows) {
  std::fprintf(
      trace(),
      "{\"image_rgb\":[%u,%u,%u],\"width\":%d,\"height\":%d,\"rows\":%lld}\n",
      unsigned(rgb[0]),
      unsigned(rgb[1]),
      unsigned(rgb[2]),
      w,
      h,
      static_cast<long long>(rows));
  std::fflush(trace());
}

inline void closed(unsigned long long sid, size_t remaining) {
  std::fprintf(
      trace(), "{\"closed\":%llu,\"remaining\":%zu}\n", sid, remaining);
  std::fflush(trace());
}
inline void signal_cancel_returned() {
  std::lock_guard<std::mutex> lock(mutex);
  cancel_returned = true;
  changed.notify_all();
}

template <class Input, class Sessions>
void after_commit(const Input& input, int position, const Sessions& sessions) {
  static bool armed = std::atoi(std::getenv("SCHEDULING_CANCEL")) != 0;
  if (!armed || position != 512 || input.produce_output)
    return;
  using namespace executorch::extension::llm::batching;
  // The runner drops the batch's payloads right after execute, but the staged
  // rest of the prompt still holds the same input.
  const auto& staged =
      sessions.at(input.sid).active_generation->prefill_segments;
  const auto* prepared = staged.empty()
      ? nullptr
      : std::get_if<PreparedInputPtr>(&staged.back().front().input.payload);
  if (!prepared)
    throw std::logic_error("512 boundary is not prepared image input");
  auto identity = (*prepared)->prefix_identity();
  size_t begin = 0, end = 0;
  for (const auto& span : identity->spans) {
    end = begin + std::visit([](const auto& s) { return s.size; }, span);
    if (std::holds_alternative<OpaqueSpan>(span) && begin < 512 && 512 < end)
      break;
    begin = end;
  }
  if (!(begin < 512 && 512 < end))
    throw std::logic_error("boundary misses image");
  int active_peers = 0;
  for (const auto& entry : sessions)
    active_peers +=
        entry.first != input.sid && entry.second.active_generation.has_value();
  std::fprintf(
      trace(),
      "{\"committed\":%d,\"sid\":%llu,\"image\":[%zu,%zu],\"active_peers\":%d}\n",
      position,
      (unsigned long long)input.sid,
      begin,
      end,
      active_peers);
  std::fflush(trace());
  armed = false;
  std::fputs("SCHEDULING_COMMIT_GATE\n", stderr);
  std::fflush(stderr);
  std::unique_lock<std::mutex> lock(mutex);
  if (!changed.wait_for(
          lock, std::chrono::seconds(60), [] { return cancel_returned; }))
    throw std::runtime_error("cancel did not return at commit gate");
}
} // namespace scheduling_test
