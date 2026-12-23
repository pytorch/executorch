/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <executorch/extension/module/module.h>

namespace example::lfm3_dflash2 {

struct Generation {
  std::vector<int64_t> tokens;
  double decode_seconds = 0;
  // Target verifications; tokens.size() / cycles is the acceptance.
  int cycles = 0;
};

// Greedy plain and DFlash2 speculative decoding over the target and draft
// methods exported by export_mlx.py. Programs exported with --tree-nodes verify
// a draft tree (tree.py) instead of a chain.
class Runner {
 public:
  explicit Runner(const std::string& model_path);

  int64_t max_seq_len() const {
    return max_seq_len_;
  }
  int64_t max_context_len() const {
    return max_context_len_;
  }
  const std::vector<int64_t>& eos_ids() const {
    return eos_ids_;
  }

  // Both start from an empty cache: one conversation per call. They throw if
  // the prompt is empty or the generation does not fit the caches.
  Generation plain(const std::vector<int64_t>& prompt, int max_new_tokens);
  Generation speculative(
      const std::vector<int64_t>& prompt,
      int max_new_tokens);

 private:
  // Extra target inputs of a tree program for one call (tree.py, TreeTarget).
  struct Layout {
    std::vector<int64_t> depth;
    std::vector<float> mask;
    std::vector<int64_t> conv_prev;
  };
  Layout chain_layout(size_t n) const;
  Generation speculative_tree(
      const std::vector<int64_t>& prompt,
      int max_new_tokens);

  bool is_eos(int64_t token) const;
  // Writes past the end of a cache are not reported on the device, so check
  // before generating: the last call writes `rows` rows at the last position.
  void check_fits(size_t prompt_len, int max_new_tokens, int64_t rows) const;
  // Greedy token after every row; the taps of every row are appended to taps
  // when it is not null.
  std::vector<int64_t> target(
      const std::vector<int64_t>& tokens,
      int64_t start_pos,
      std::vector<uint8_t>* taps,
      const Layout* layout = nullptr);
  std::vector<int64_t>
  draft(int64_t anchor, std::vector<uint8_t>& new_taps, int64_t start_pos);
  int64_t prefill(
      const std::vector<int64_t>& prompt,
      std::vector<uint8_t>* taps);

  std::unique_ptr<executorch::extension::Module> module_;
  int64_t max_seq_len_ = 0;
  int64_t max_context_len_ = 0;
  int64_t block_size_ = 0;
  // Taps are copied as raw bytes in the dtype the program declares.
  executorch::aten::ScalarType taps_dtype_ =
      executorch::aten::ScalarType::BFloat16;
  size_t taps_row_bytes_ = 0;
  int64_t taps_width_ = 0;
  std::vector<int64_t> eos_ids_;
  // Tree programs only: the cache rows the next target call moves into place.
  int64_t tree_nodes_ = 0;
  int64_t conv_width_ = 0;
  std::vector<int64_t> keep_;
  int64_t keep_start_ = 0;
};

} // namespace example::lfm3_dflash2
