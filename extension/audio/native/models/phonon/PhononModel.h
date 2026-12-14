// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <executorch/extension/audio/native/tts/TtsModel.h>

// Gradium's Phonon, with the text rules of the official Phonon runtime,
// xn-ptts.
namespace executorch::extension::audio::phonon {

// Loads the Phonon model directory produced by export_audio. Throws
// std::runtime_error if the package is incompatible.
std::unique_ptr<TtsModel> create_model(const AudioModelDir& model_dir);

// Loads the Phonon .pte, tokenizer and voice written by export_audio.
// Sessions come from create_program_session. Throws
// std::runtime_error if the program is incompatible.
std::unique_ptr<TtsModel> create_program_model(
    const AudioModelFiles& files,
    const Program& program);

// Collapses whitespace, capitalizes the first letter and ends the text with a
// period if it ends with a letter or digit. Returns the text and the number of
// frames to generate after the end-of-speech logit fires: 3 for texts of up to
// 4 words, else 1.
std::pair<std::string, int> prepare_text(const std::string& text);

// Packs whole sentences into chunks of at most max_tokens tokens; a longer
// sentence is split at word boundaries.
std::vector<std::string> split_sentences(
    const std::string& text,
    const std::function<size_t(const std::string&)>& count_tokens,
    size_t max_tokens);

} // namespace executorch::extension::audio::phonon
