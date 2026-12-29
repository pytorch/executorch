/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string>

inline const std::string AUDIO_TOKEN = "<audio>";

/**
 * Format prompt based on model version with multimodal token expansion
 */
inline std::string apply_granite_chat_template(
    const std::string& system_prompt,
    const std::string& prompt) {
  std::string formatted_prompt = "<|start_of_role|>system<|end_of_role|>";
  formatted_prompt.append(
      system_prompt.empty()
          ? "You are Granite, developed by IBM. You are a helpful AI assistant."
          : system_prompt);
  formatted_prompt.append("<|end_of_text|>\n");
  formatted_prompt.append("<|start_of_role|>user<|end_of_role|>");
  formatted_prompt.append(prompt);
  formatted_prompt.append(
      "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>");
  return formatted_prompt;
}
