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
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>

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
  auto names = unwrap(module_->method_names(), "method_names");
  if (names.count("get_tree_nodes")) {
    tree_nodes_ = constant("get_tree_nodes");
    conv_width_ = constant("get_conv_width");
    keep_.resize(block_size_);
    std::iota(keep_.begin(), keep_.end(), 0);
  }
}

Runner::Layout Runner::chain_layout(size_t n) const {
  Layout layout;
  const int64_t h = conv_width_ - 1;
  for (size_t i = 0; i < n; ++i) {
    layout.depth.push_back(i);
    for (size_t j = 0; j < n; ++j) {
      layout.mask.push_back(j <= i ? 0.0f : -INFINITY);
    }
    for (int64_t j = 0; j < h; ++j) {
      layout.conv_prev.push_back(i + j);
    }
  }
  return layout;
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
    std::vector<uint8_t>* taps,
    const Layout* layout) {
  const auto n = static_cast<SizesType>(tokens.size());
  auto input = make_tensor_ptr({1, n}, std::vector<int64_t>(tokens));
  auto pos = make_tensor_ptr({1}, std::vector<int64_t>{start_pos});
  // The tensors own their data; the EValues only point at them.
  std::vector<executorch::extension::TensorPtr> tensors{input, pos};
  if (tree_nodes_ > 0) {
    Layout chain;
    if (layout == nullptr) {
      chain = chain_layout(tokens.size());
      layout = &chain;
    }
    const auto h = static_cast<SizesType>(conv_width_ - 1);
    tensors.push_back(
        make_tensor_ptr({n}, std::vector<int64_t>(layout->depth)));
    tensors.push_back(
        make_tensor_ptr({n, n}, std::vector<float>(layout->mask)));
    tensors.push_back(
        make_tensor_ptr({n, h}, std::vector<int64_t>(layout->conv_prev)));
    tensors.push_back(make_tensor_ptr(
        {static_cast<SizesType>(keep_.size())}, std::vector<int64_t>(keep_)));
    tensors.push_back(make_tensor_ptr({1}, std::vector<int64_t>{keep_start_}));
    // The rows move once; later calls keep them where they are.
    std::iota(keep_.begin(), keep_.end(), 0);
    keep_start_ = 0;
  }
  std::vector<executorch::runtime::EValue> inputs(
      tensors.begin(), tensors.end());
  auto outputs = unwrap(module_->execute("target", inputs), "target");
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
  if (tree_nodes_ > 0) {
    return speculative_tree(prompt, max_new_tokens);
  }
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

Generation Runner::speculative_tree(
    const std::vector<int64_t>& prompt,
    int max_new_tokens) {
  // A call writes the anchor and the nodes, and moves block_size_ rows.
  check_fits(
      prompt.size(), max_new_tokens, std::max(tree_nodes_ + 1, block_size_));
  Generation out;
  std::vector<uint8_t> new_taps;
  out.tokens.push_back(prefill(prompt, &new_taps));
  int64_t draft_pos = 0;
  bool done = is_eos(out.tokens.back());
  const double start = now();
  while (!done && static_cast<int>(out.tokens.size()) < max_new_tokens) {
    const int64_t anchor_pos = prompt.size() + out.tokens.size() - 1;
    const int64_t anchor = out.tokens.back();

    // The selector's lattice: candidates [steps, k] and log P(candidate |
    // previous candidate) [steps, k, k].
    auto token = make_tensor_ptr({1}, std::vector<int64_t>{anchor});
    auto taps_in = make_tensor_ptr(
        {1,
         static_cast<SizesType>(new_taps.size() / taps_row_bytes_),
         static_cast<SizesType>(taps_width_)},
        new_taps.data(),
        taps_dtype_);
    auto pos = make_tensor_ptr({1}, std::vector<int64_t>{draft_pos});
    auto lattice =
        unwrap(module_->execute("draft", {token, taps_in, pos}), "draft");
    draft_pos = anchor_pos;
    const auto& cand_t = lattice[0].toTensor();
    const int64_t steps = cand_t.size(0), k = cand_t.size(1);
    const int64_t* cand = cand_t.const_data_ptr<int64_t>();
    const float* logp = lattice[1].toTensor().const_data_ptr<float>();

    // Best-first tree of the likeliest paths. Row 0 is the anchor.
    std::vector<int64_t> tokens{anchor}, parent{-1}, depth{0};
    using Entry =
        std::tuple<float, int64_t, int64_t, int64_t>; // score, step, c, parent
    std::priority_queue<Entry> heap;
    for (int64_t c = 0; c < k; ++c) {
      heap.emplace(logp[c], 0, c, 0);
    }
    while (!heap.empty() &&
           static_cast<int64_t>(tokens.size()) <= tree_nodes_) {
      auto [score, step, c, p] = heap.top();
      heap.pop();
      tokens.push_back(cand[step * k + c]);
      parent.push_back(p);
      depth.push_back(step + 1);
      const int64_t row = tokens.size() - 1;
      if (step + 1 < steps) {
        for (int64_t c2 = 0; c2 < k; ++c2) {
          heap.emplace(
              score + logp[((step + 1) * k + c) * k + c2], step + 1, c2, row);
        }
      }
    }

    const size_t n = tokens.size();
    const int64_t h = conv_width_ - 1;
    Layout layout;
    layout.depth = depth;
    layout.mask.assign(n * n, -INFINITY);
    for (size_t r = 0; r < n; ++r) {
      for (int64_t a = r; a >= 0; a = parent[a]) {
        layout.mask[r * n + a] = 0.0f;
      }
      // The h nearest ancestors, oldest first; rows before the anchor are
      // -1, -2, ..., and row a is at index h + a.
      std::vector<int64_t> ancestors;
      for (int64_t j = 0, a = r; j < h; ++j) {
        a = a >= 0 ? parent[a] : a - 1;
        ancestors.push_back(h + a);
      }
      layout.conv_prev.insert(
          layout.conv_prev.end(), ancestors.rbegin(), ancestors.rend());
    }

    std::vector<uint8_t> taps;
    std::vector<int64_t> greedy = target(tokens, anchor_pos, &taps, &layout);

    // Follow the target's greedy token down the tree.
    std::vector<int64_t> path{0};
    while (true) {
      int64_t next = -1;
      for (size_t r = 1; r < n && next < 0; ++r) {
        if (parent[r] == path.back() && tokens[r] == greedy[path.back()]) {
          next = r;
        }
      }
      if (next < 0) {
        break;
      }
      path.push_back(next);
    }
    for (size_t i = 1; i <= path.size() && !done; ++i) {
      out.tokens.push_back(
          i < path.size() ? tokens[path[i]] : greedy[path.back()]);
      done = is_eos(out.tokens.back());
    }

    new_taps.clear();
    for (int64_t r : path) {
      new_taps.insert(
          new_taps.end(),
          taps.begin() + r * taps_row_bytes_,
          taps.begin() + (r + 1) * taps_row_bytes_);
    }
    // The next target call moves the accepted rows to anchor_pos + i.
    std::iota(keep_.begin(), keep_.end(), 0);
    std::copy(path.begin(), path.end(), keep_.begin());
    keep_start_ = anchor_pos;
    ++out.cycles;
  }
  out.decode_seconds = now() - start;
  if (static_cast<int>(out.tokens.size()) > max_new_tokens) {
    out.tokens.resize(max_new_tokens);
  }
  return out;
}

} // namespace example::lfm3_dflash2
