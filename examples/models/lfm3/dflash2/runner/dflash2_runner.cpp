/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "dflash2_runner.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/backend/backend_options_map.h>

namespace example::lfm3_dflash2 {

using executorch::aten::SizesType;
using executorch::extension::make_tensor_ptr;
using executorch::extension::Module;
using executorch::runtime::Error;

namespace {

double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

template <typename T>
T unwrap(executorch::runtime::Result<T>&& result, const char* what) {
  if (!result.ok()) {
    throw std::runtime_error(
        std::string(what) + " failed with error " +
        std::to_string(static_cast<int>(result.error())));
  }
  return std::move(result.get());
}

} // namespace

Runner::Runner(const std::string& model_path)
    : module_(std::make_unique<Module>(model_path, Module::LoadMode::Mmap)) {
  // MLX keeps freed buffers for reuse, and every new prompt length adds sizes
  // to that cache, so without this memory grows with each prompt.
  executorch::runtime::BackendOptions<1> mlx_options;
  executorch::runtime::LoadBackendOptionsMap options;
  if (mlx_options.set_option("clear_cache_interval", 32) != Error::Ok ||
      options.set_options("MLXBackend", mlx_options.view()) != Error::Ok ||
      module_->load(options) != Error::Ok) {
    throw std::runtime_error("cannot load " + model_path);
  }
  // Each method gets its own planned memory, so the draft method cannot
  // overwrite the target's caches.
  if (module_->load_method("target") != Error::Ok ||
      module_->load_method("draft") != Error::Ok) {
    throw std::runtime_error("cannot load the target and draft methods");
  }
  auto constant = [this](const char* name) {
    return unwrap(module_->execute(name), name)[0].toInt();
  };
  max_seq_len_ = constant("get_max_seq_len");
  max_context_len_ = constant("get_max_context_len");
  block_size_ = constant("get_block_size");
  for (const auto& id :
       unwrap(module_->execute("get_eos_ids"), "get_eos_ids")) {
    eos_ids_.push_back(id.toInt());
  }
  auto meta = unwrap(module_->method_meta("target"), "method_meta");
  auto taps = unwrap(meta.output_tensor_meta(1), "taps meta");
  taps_dtype_ = taps.scalar_type();
  taps_width_ = taps.sizes()[2];
  taps_row_bytes_ = taps.nbytes() / (taps.sizes()[0] * taps.sizes()[1]);
}

bool Runner::is_eos(int64_t token) const {
  return std::find(eos_ids_.begin(), eos_ids_.end(), token) != eos_ids_.end();
}

void Runner::check_fits(size_t prompt_len, int max_new_tokens, int64_t rows)
    const {
  if (prompt_len == 0) {
    throw std::runtime_error("empty prompt");
  }
  const int64_t needed = prompt_len + max_new_tokens + rows - 1;
  if (needed > max_context_len_) {
    throw std::runtime_error(
        std::to_string(prompt_len) + " prompt tokens + " +
        std::to_string(max_new_tokens) + " new tokens need " +
        std::to_string(needed) + " cache positions; the program has " +
        std::to_string(max_context_len_));
  }
}

std::vector<int64_t> Runner::target(
    const std::vector<int64_t>& tokens,
    int64_t start_pos,
    std::vector<uint8_t>* taps) {
  auto input = make_tensor_ptr(
      {1, static_cast<SizesType>(tokens.size())}, std::vector<int64_t>(tokens));
  auto pos = make_tensor_ptr({1}, std::vector<int64_t>{start_pos});
  auto outputs = unwrap(module_->execute("target", {input, pos}), "target");
  const int64_t* greedy = outputs[0].toTensor().const_data_ptr<int64_t>();
  if (taps != nullptr) {
    const auto* src =
        static_cast<const uint8_t*>(outputs[1].toTensor().const_data_ptr());
    taps->insert(taps->end(), src, src + tokens.size() * taps_row_bytes_);
  }
  return std::vector<int64_t>(greedy, greedy + tokens.size());
}

std::vector<int64_t> Runner::draft(
    int64_t anchor,
    std::vector<uint8_t>& new_taps,
    int64_t start_pos) {
  auto token = make_tensor_ptr({1}, std::vector<int64_t>{anchor});
  auto taps = make_tensor_ptr(
      {1,
       static_cast<SizesType>(new_taps.size() / taps_row_bytes_),
       static_cast<SizesType>(taps_width_)},
      new_taps.data(),
      taps_dtype_);
  auto pos = make_tensor_ptr({1}, std::vector<int64_t>{start_pos});
  auto outputs = unwrap(module_->execute("draft", {token, taps, pos}), "draft");
  const auto& proposal = outputs[0].toTensor();
  const int64_t* ids = proposal.const_data_ptr<int64_t>();
  return std::vector<int64_t>(ids, ids + proposal.numel());
}

int64_t Runner::prefill(
    const std::vector<int64_t>& prompt,
    std::vector<uint8_t>* taps) {
  int64_t next = 0;
  for (size_t start = 0; start < prompt.size(); start += max_seq_len_) {
    const size_t end =
        std::min(prompt.size(), start + static_cast<size_t>(max_seq_len_));
    std::vector<int64_t> chunk(prompt.begin() + start, prompt.begin() + end);
    next = target(chunk, static_cast<int64_t>(start), taps).back();
  }
  return next;
}

Generation Runner::plain(
    const std::vector<int64_t>& prompt,
    int max_new_tokens) {
  check_fits(prompt.size(), max_new_tokens, 1);
  Generation out;
  out.tokens.push_back(prefill(prompt, nullptr));
  const double start = now();
  while (static_cast<int>(out.tokens.size()) < max_new_tokens &&
         !is_eos(out.tokens.back())) {
    const int64_t pos = prompt.size() + out.tokens.size() - 1;
    out.tokens.push_back(target({out.tokens.back()}, pos, nullptr).back());
  }
  out.decode_seconds = now() - start;
  return out;
}

Generation Runner::speculative(
    const std::vector<int64_t>& prompt,
    int max_new_tokens) {
  check_fits(prompt.size(), max_new_tokens, block_size_);
  Generation out;
  // Taps of the committed positions the drafter has not seen yet.
  std::vector<uint8_t> new_taps;
  out.tokens.push_back(prefill(prompt, &new_taps));
  int64_t draft_pos = 0;
  bool done = is_eos(out.tokens.back());
  const double start = now();
  while (!done && static_cast<int>(out.tokens.size()) < max_new_tokens) {
    const int64_t anchor_pos = prompt.size() + out.tokens.size() - 1;
    const int64_t anchor = out.tokens.back();
    std::vector<int64_t> proposal = draft(anchor, new_taps, draft_pos);
    draft_pos = anchor_pos;

    std::vector<int64_t> block{anchor};
    block.insert(block.end(), proposal.begin(), proposal.end());
    std::vector<uint8_t> taps;
    std::vector<int64_t> greedy = target(block, anchor_pos, &taps);
    size_t accepted = 0;
    while (accepted < proposal.size() &&
           proposal[accepted] == greedy[accepted]) {
      ++accepted;
    }
    for (size_t i = 0; i <= accepted && !done; ++i) {
      out.tokens.push_back(i < accepted ? proposal[i] : greedy[accepted]);
      done = is_eos(out.tokens.back());
    }
    // The next target call starts at the new anchor and overwrites the cache
    // rows of the rejected tokens.
    taps.resize((accepted + 1) * taps_row_bytes_);
    new_taps.swap(taps);
    ++out.cycles;
  }
  out.decode_seconds = now() - start;
  if (static_cast<int>(out.tokens.size()) > max_new_tokens) {
    out.tokens.resize(max_new_tokens);
  }
  return out;
}

} // namespace example::lfm3_dflash2
