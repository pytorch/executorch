/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include <executorch/extension/audio/runtime/common/ModelIo.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>

namespace executorch::extension::audio {

template <typename T>
struct Voices {
  using Loader = std::function<T(const std::filesystem::path&)>;

  VoiceCatalog catalog;
  T default_voice;
  Loader load;

  Voices(VoiceCatalog voice_catalog, Loader loader)
      : catalog(std::move(voice_catalog)),
        default_voice(loader(catalog.path(catalog.resolve(std::nullopt)))),
        load(std::move(loader)) {}

  Voices(const AudioModelFiles& files, Loader loader)
      : Voices(load_voice_catalog(files), std::move(loader)) {}

  TtsCapabilities capabilities(TtsCapabilities base) const {
    base.voices = catalog.voices;
    base.missing_voices = catalog.missing_voices;
    base.languages = catalog.languages;
    return base;
  }

  struct Cache {
    std::optional<std::pair<std::string, T>> last;
    std::optional<std::string> active;

    const T& select(
        const Voices& voices,
        const std::optional<std::string>& requested) {
      const auto& name = voices.catalog.resolve(requested);
      if (name == voices.catalog.voices.front()) {
        return voices.default_voice;
      }
      if (!last || last->first != name) {
        T loaded = voices.load(voices.catalog.path(name));
        last.emplace(name, std::move(loaded));
      }
      return last->second;
    }

    template <typename Load>
    const T& apply(
        const Voices& voices,
        const std::optional<std::string>& requested,
        Load&& on_change) {
      const auto& name = voices.catalog.resolve(requested);
      const T& voice = select(voices, name);
      if (active != name) {
        active.reset();
        on_change(voice);
        active = name;
      }
      return voice;
    }
  };
};

} // namespace executorch::extension::audio
