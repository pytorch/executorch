/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/chat_template.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using example::Modality;
using example::ModelVersion;
using executorch::extension::llm::Audio;
using executorch::extension::llm::Image;
using executorch::extension::llm::MultimodalInput;

TEST(QnnMultimodalPromptTest, EvaluatesModelCapabilities) {
  auto omni = example::parse_model_version("lfm3_omni");
  ASSERT_TRUE(omni);
  EXPECT_TRUE(example::accepts_audio(*omni));
  EXPECT_TRUE(example::accepts_vision(*omni));

  auto vl = example::parse_model_version("lfm3");
  ASSERT_TRUE(vl);
  EXPECT_FALSE(example::accepts_audio(*vl));
  EXPECT_TRUE(example::accepts_vision(*vl));

  auto granite = example::parse_model_version("granite_speech");
  ASSERT_TRUE(granite);
  EXPECT_TRUE(example::accepts_audio(*granite));
  EXPECT_FALSE(example::accepts_vision(*granite));
  EXPECT_FALSE(example::parse_model_version("unknown"));
}

TEST(QnnMultimodalPromptTest, PreservesInterleavedFilesAndText) {
  const auto messages = example::prepare_messages(
      {"Listen to <audio>, look at <image>, then compare with <audio>."},
      {"image.raw"},
      {"first.raw", "second.raw"});
  ASSERT_EQ(messages.size(), 1);
  const auto& message = messages.front();
  std::vector<Modality> modalities;
  std::vector<std::string> paths;
  std::vector<MultimodalInput> inputs;
  for (const auto& file : message.files) {
    modalities.push_back(file.modality);
    paths.push_back(file.path);
    if (file.modality == Modality::kAudio) {
      inputs.emplace_back(Audio{});
    } else {
      inputs.emplace_back(Image{});
    }
  }
  EXPECT_EQ(
      modalities,
      (std::vector<Modality>{
          Modality::kAudio, Modality::kVision, Modality::kAudio}));
  EXPECT_EQ(
      paths,
      (std::vector<std::string>{"first.raw", "image.raw", "second.raw"}));

  auto formatted = example::apply_chat_template(
      message.text, "Be concise.", ModelVersion::kLfm3Omni);
  auto dispatched = example::dispatch_inputs(std::move(inputs), formatted);
  std::vector<std::string> sequence;
  for (const auto& input : dispatched) {
    sequence.push_back(input.is_text() ? input.get_text() : input.type_name());
  }
  EXPECT_EQ(
      sequence,
      (std::vector<std::string>{
          "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n"
          "<|im_start|>user\nListen to <|vision_start|>",
          "audio",
          "<|vision_end|>, look at <|vision_start|>",
          "image",
          "<|vision_end|>, then compare with <|vision_start|>",
          "audio",
          "<|vision_end|>.<|im_end|>\n<|im_start|>assistant\n<think></think>"}));
}

TEST(QnnMultimodalPromptTest, PrependsOnlyTheProvidedModality) {
  const auto image =
      example::prepare_messages({"Describe it."}, {"image.raw"}, {});
  ASSERT_EQ(image.size(), 1);
  EXPECT_EQ(image.front().text, "<image>Describe it.");
  ASSERT_EQ(image.front().files.size(), 1);
  EXPECT_EQ(image.front().files.front().modality, Modality::kVision);
  EXPECT_EQ(image.front().files.front().path, "image.raw");

  const auto audio =
      example::prepare_messages({"Transcribe it."}, {}, {"audio.raw"});
  ASSERT_EQ(audio.size(), 1);
  EXPECT_EQ(audio.front().text, "<audio>Transcribe it.");
  ASSERT_EQ(audio.front().files.size(), 1);
  EXPECT_EQ(audio.front().files.front().modality, Modality::kAudio);
  EXPECT_EQ(audio.front().files.front().path, "audio.raw");
}

TEST(QnnMultimodalPromptTest, TextOnlyDispatchesOneTextInput) {
  const auto messages = example::prepare_messages({"Hello."}, {}, {});
  ASSERT_EQ(messages.size(), 1);
  EXPECT_TRUE(messages.front().files.empty());
  auto prompt = example::apply_chat_template(
      messages.front().text, "", ModelVersion::kLfm3Omni);
  const auto inputs = example::dispatch_inputs({}, prompt);
  ASSERT_EQ(inputs.size(), 1);
  ASSERT_TRUE(inputs.front().is_text());
  EXPECT_EQ(inputs.front().get_text(), prompt);
}

TEST(QnnMultimodalPromptTest, PreservesLegacyLfm3VlTemplate) {
  EXPECT_EQ(
      example::apply_chat_template(
          "<image>Describe it.", "", ModelVersion::kLfm3Vl),
      "<|startoftext|><|im_start|>user\n<|vision_start|><image><|vision_end|>"
      "Describe it.<|im_end|>\n<|im_start|>assistant\n<think></think>");
}

} // namespace
