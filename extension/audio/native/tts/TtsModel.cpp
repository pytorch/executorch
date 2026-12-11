// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/tts/TtsModel.h>

#include <stdexcept>

namespace executorch::extension::audio {

void check_input(const TtsInput& input, const TtsCapabilities& capabilities) {
  const bool text = std::holds_alternative<std::string>(input.text);
  if (text != (capabilities.input == TtsCapabilities::Input::kText)) {
    throw std::invalid_argument(
        text ? "This model takes pronunciation chunks, not raw text"
             : "This model takes raw text, not pronunciation chunks");
  }
  if (input.temperature && !capabilities.temperature) {
    throw std::invalid_argument("This model has no temperature control");
  }
}

std::unique_ptr<TtsSession> TtsModel::create_program_session(Program&) const {
  throw std::invalid_argument("This model has no .pte pathway");
}

} // namespace executorch::extension::audio
