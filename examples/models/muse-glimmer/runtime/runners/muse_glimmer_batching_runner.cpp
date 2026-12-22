/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <string_view>

DEFINE_string(
    prompt,
    "The meaning of life is",
    "Prompt text; use <img> for an image and <video> for a video");
DEFINE_string(image_path, "", "Optional local JPEG/PNG image");
DEFINE_string(video_path, "", "Optional local MP4 video");
DEFINE_int32(max_new_tokens, 128, "Maximum generated tokens");
DEFINE_double(temperature, 0, "Sampling temperature");
DEFINE_double(top_p, 1, "Nucleus sampling probability");
DEFINE_int32(top_k, 0, "Top-k sampling; zero disables");

namespace {
std::string base64(const std::vector<uint8_t>& bytes) {
  constexpr char alphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  for (size_t i = 0; i < bytes.size(); i += 3) {
    const uint32_t value = (static_cast<uint32_t>(bytes[i]) << 16) |
        (i + 1 < bytes.size() ? static_cast<uint32_t>(bytes[i + 1]) << 8 : 0) |
        (i + 2 < bytes.size() ? bytes[i + 2] : 0);
    out.push_back(alphabet[(value >> 18) & 63]);
    out.push_back(alphabet[(value >> 12) & 63]);
    out.push_back(i + 1 < bytes.size() ? alphabet[(value >> 6) & 63] : '=');
    out.push_back(i + 2 < bytes.size() ? alphabet[value & 63] : '=');
  }
  return out;
}

nlohmann::json make_prompt_request(size_t remaining) {
  if (FLAGS_image_path.empty() && FLAGS_video_path.empty()) {
    return {{"prompt", FLAGS_prompt}};
  }

  struct Attachment {
    const std::string* path;
    std::string_view marker;
    const char* kind;
  };
  std::array attachments{
      Attachment{&FLAGS_image_path, "<img>", "image"},
      Attachment{&FLAGS_video_path, "<video>", "video"},
  };
  std::sort(
      attachments.begin(), attachments.end(), [](const auto& a, const auto& b) {
        return FLAGS_prompt.find(a.marker) < FLAGS_prompt.find(b.marker);
      });

  auto segments = nlohmann::json::array();
  size_t cursor = 0;
  for (const auto& attachment : attachments) {
    if (attachment.path->empty()) {
      continue;
    }
    const std::string kind = attachment.kind;
    const auto start = FLAGS_prompt.find(attachment.marker);
    if (start == std::string::npos ||
        FLAGS_prompt.find(
            attachment.marker, start + attachment.marker.size()) !=
            std::string::npos) {
      throw std::runtime_error(
          "--" + kind + "_path requires exactly one " +
          std::string(attachment.marker) + " marker");
    }
    std::ifstream file(*attachment.path, std::ios::binary | std::ios::ate);
    const auto count = file.tellg();
    if (!file || count <= 0 || static_cast<uint64_t>(count) > remaining) {
      throw std::runtime_error(kind + " file missing, empty, or oversized");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(count));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), count)) {
      throw std::runtime_error("could not read " + kind + " file");
    }
    remaining -= bytes.size();

    const char* mime_type = kind == "video"
        ? "video/mp4"
        : (bytes.front() == 0x89 ? "image/png" : "image/jpeg");
    segments.push_back({{"text", FLAGS_prompt.substr(cursor, start - cursor)}});
    segments.push_back(
        {{kind,
          {{"encoding", "base64"},
           {"mime_type", mime_type},
           {"data", base64(bytes)}}}});
    cursor = start + attachment.marker.size();
  }
  segments.push_back({{"text", FLAGS_prompt.substr(cursor)}});
  return {{"prompt_segments", std::move(segments)}};
}
} // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  try {
    namespace llm = executorch::extension::llm;
    auto batching_runtime = llm::create_muse_glimmer_batching_runtime();
    auto request = make_prompt_request(
        batching_runtime->backend.preparation->image_limits.max_encoded_bytes);
    llm::serving::GenerationOptions options;
    options.max_new_tokens = FLAGS_max_new_tokens;
    options.sampling = {
        static_cast<float>(FLAGS_temperature),
        static_cast<float>(FLAGS_top_p),
        FLAGS_top_k};
    // Opening waits for executor initialization without running model methods.
    if (auto error =
            batching_runtime->runtime->open_session_async("solo").get()) {
      throw std::runtime_error(error->message);
    }
    llm::serving::PromptPreparation prepare =
        [request = std::move(request),
         spec = batching_runtime->backend.preparation](
            const llm::serving::PromptPreparationContext& context) {
          return llm::prepare_muse_glimmer_prompt(request, context, spec);
        };
    auto generated = batching_runtime->runtime->generate(
        "solo",
        std::move(prepare),
        options,
        [](llm::serving::GenerationEvent event) {
          if (auto* text = std::get_if<llm::serving::TextEvent>(&event))
            std::cout << text->text << std::flush;
        });
    if (const auto* error =
            std::get_if<llm::serving::ServingError>(&generated)) {
      throw std::runtime_error(error->message);
    }
    auto& handle = std::get<llm::serving::RequestHandle>(generated);
    handle.wait();
    if (auto error = handle.error())
      throw std::runtime_error(error->message);
    std::cout << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "batching runner failed: " << error.what() << '\n';
    return 1;
  }
}
