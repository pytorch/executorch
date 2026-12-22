/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Greedy LFM3 generation with DFlash2 speculative decoding.
//
//   lfm3_dflash2_runner --model_path=lfm3_dflash2_mlx.pte \
//     --tokenizer_path=tokenizer.json --prompt="Explain how a fridge works."
//
// --compare also runs plain greedy decoding and reports the speedup.

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include <gflags/gflags.h>

#include <executorch/examples/models/lfm3/dflash2/runner/dflash2_runner.h>
#include <executorch/extension/llm/runner/llm_runner_helper.h>

DEFINE_string(model_path, "", "Program from export_mlx.py.");
DEFINE_string(tokenizer_path, "", "LFM3 tokenizer.json.");
DEFINE_string(prompt, "", "User message; the LFM3 chat template is applied.");
DEFINE_int32(max_new_tokens, 256, "Tokens to generate.");
DEFINE_bool(compare, false, "Also run plain greedy decoding and compare.");

namespace {

using example::lfm3_dflash2::Generation;

// The template of LFM3-1.7B's tokenizer_config.json with one user turn and
// add_generation_prompt=True.
std::string chat_prompt(const std::string& user) {
  return "<|startoftext|><|im_start|>user\n" + user +
      "<|im_end|>\n<|im_start|>assistant\n<think>";
}

double tokens_per_second(const Generation& g) {
  return g.decode_seconds > 0 ? g.tokens.size() / g.decode_seconds : 0;
}

} // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  if (FLAGS_model_path.empty() || FLAGS_tokenizer_path.empty() ||
      FLAGS_prompt.empty()) {
    std::fprintf(
        stderr, "--model_path, --tokenizer_path and --prompt are required\n");
    return 1;
  }
  try {
    auto tokenizer =
        executorch::extension::llm::load_tokenizer(FLAGS_tokenizer_path);
    if (!tokenizer) {
      std::fprintf(stderr, "cannot load %s\n", FLAGS_tokenizer_path.c_str());
      return 1;
    }
    auto encoded = tokenizer->encode(chat_prompt(FLAGS_prompt), 0, 0);
    if (!encoded.ok()) {
      std::fprintf(stderr, "cannot tokenize the prompt\n");
      return 1;
    }
    std::vector<int64_t> prompt(encoded->begin(), encoded->end());

    example::lfm3_dflash2::Runner runner(FLAGS_model_path);
    runner.speculative(prompt, 8); // warm-up
    Generation spec = runner.speculative(prompt, FLAGS_max_new_tokens);

    uint64_t prev = prompt.back();
    for (int64_t token : spec.tokens) {
      auto piece = tokenizer->decode(prev, token);
      if (piece.ok()) {
        std::printf("%s", piece->c_str());
      }
      prev = token;
    }
    std::printf(
        "\n\nprompt %zu tokens\nspeculative: %zu tokens, %.1f tok/s, "
        "%.2f tokens per cycle\n",
        prompt.size(),
        spec.tokens.size(),
        tokens_per_second(spec),
        spec.cycles ? static_cast<double>(spec.tokens.size()) / spec.cycles
                    : 0);

    if (FLAGS_compare) {
      Generation plain = runner.plain(prompt, FLAGS_max_new_tokens);
      std::printf(
          "plain:       %zu tokens, %.1f tok/s\nspeedup %.2fx, identical: %s\n",
          plain.tokens.size(),
          tokens_per_second(plain),
          tokens_per_second(spec) / tokens_per_second(plain),
          plain.tokens == spec.tokens ? "true" : "false");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
