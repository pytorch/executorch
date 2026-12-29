/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/audio_chat_template.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/model_version.h>
#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/vision_chat_template.h>
#include <executorch/extension/llm/runner/multimodal_input.h>
#include <executorch/runtime/platform/assert.h>
#include <string>
#include <utility>
#include <vector>

namespace example {

using executorch::extension::llm::MultimodalInput;

struct ModalityFile {
  Modality modality;
  std::string path;
};

struct Message {
  std::string text;
  std::vector<ModalityFile> files;
};

inline std::vector<Message> prepare_messages(
    std::vector<std::string> prompts,
    const std::vector<std::string>& image_paths,
    const std::vector<std::string>& audio_paths) {
  auto count_tokens = [&](const std::string& token) {
    size_t count = 0;
    for (const auto& prompt : prompts) {
      for (size_t pos = prompt.find(token); pos != std::string::npos;
           pos = prompt.find(token, pos + token.size())) {
        ++count;
      }
    }
    return count;
  };
  auto prepare_tokens = [&](const std::string& token, size_t paths) {
    const size_t count = count_tokens(token);
    if (count == 0 && paths > 0) {
      ET_CHECK_MSG(!prompts.empty(), "At least one prompt is required");
      std::string prefix;
      prefix.reserve(paths * token.size());
      for (size_t i = 0; i < paths; ++i) {
        prefix += token;
      }
      prompts.front().insert(0, prefix);
    } else {
      ET_CHECK_MSG(
          count == paths,
          "Number of %s tokens (%zu) does not match number of paths (%zu)",
          token.c_str(),
          count,
          paths);
    }
  };
  prepare_tokens(IMG_TOKEN, image_paths.size());
  prepare_tokens(AUDIO_TOKEN, audio_paths.size());

  std::vector<Message> messages;
  size_t image_idx = 0;
  size_t audio_idx = 0;
  for (auto& prompt : prompts) {
    Message message{std::move(prompt), {}};
    size_t image_pos = message.text.find(IMG_TOKEN);
    size_t audio_pos = message.text.find(AUDIO_TOKEN);
    while (image_pos != std::string::npos || audio_pos != std::string::npos) {
      if (image_pos < audio_pos) {
        message.files.push_back({Modality::kVision, image_paths[image_idx++]});
        image_pos = message.text.find(IMG_TOKEN, image_pos + IMG_TOKEN.size());
      } else {
        message.files.push_back({Modality::kAudio, audio_paths[audio_idx++]});
        audio_pos =
            message.text.find(AUDIO_TOKEN, audio_pos + AUDIO_TOKEN.size());
      }
    }
    messages.push_back(std::move(message));
  }
  return messages;
}

inline std::string apply_chat_template(
    const std::string& prompt,
    const std::string& system_prompt,
    ModelVersion model_version) {
  if (model_version == ModelVersion::kGraniteSpeech) {
    return apply_granite_chat_template(system_prompt, prompt);
  }
  if (!is_lfm3(model_version)) {
    return ::apply_chat_template(system_prompt, prompt, model_version);
  }

  std::string expanded = prompt;
  auto wrap = [&](const std::string& token) {
    const std::string wrapped = "<|vision_start|>" + token + "<|vision_end|>";
    for (size_t pos = expanded.find(token); pos != std::string::npos;
         pos = expanded.find(token, pos + wrapped.size())) {
      expanded.replace(pos, token.size(), wrapped);
    }
  };
  if (accepts_vision(model_version)) {
    wrap(IMG_TOKEN);
  }
  if (accepts_audio(model_version)) {
    wrap(AUDIO_TOKEN);
  }

  // The multimodal runner does not add BOS during tokenization.
  std::string formatted = "<|startoftext|>";
  if (!system_prompt.empty()) {
    formatted += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
  }
  return formatted + "<|im_start|>user\n" + expanded +
      "<|im_end|>\n<|im_start|>assistant\n<think></think>";
}

inline std::vector<MultimodalInput> dispatch_inputs(
    std::vector<MultimodalInput> inputs,
    const std::string& formatted_prompt) {
  std::vector<MultimodalInput> result;
  size_t pos = 0;
  for (auto& input : inputs) {
    ET_CHECK_MSG(
        input.is_image() || input.is_audio(), "Expected a modality input");
    const auto& token = input.is_image() ? IMG_TOKEN : AUDIO_TOKEN;
    const size_t next = formatted_prompt.find(token, pos);
    ET_CHECK_MSG(
        next != std::string::npos,
        "No %s placeholder for input",
        token.c_str());
    if (next > pos) {
      result.emplace_back(formatted_prompt.substr(pos, next - pos));
    }
    result.push_back(std::move(input));
    pos = next + token.size();
  }
  if (pos < formatted_prompt.size()) {
    result.emplace_back(formatted_prompt.substr(pos));
  }
  return result;
}

} // namespace example
