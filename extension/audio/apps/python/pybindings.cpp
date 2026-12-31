/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp/audio_ggml_host.h>
#include <executorch/extension/audio/apps/server/frontend/log_mel.h>
#include <executorch/extension/audio/runtime/AudioPackage.h>
#include <executorch/extension/audio/runtime/asr/AsrModel.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>
#include <executorch/runtime/platform/runtime.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace py = pybind11;

namespace executorch::extension::audio {
namespace {

using FloatArray =
    py::array_t<float, py::array::c_style | py::array::forcecast>;

class InferenceGuard {
 public:
  explicit InferenceGuard(std::atomic_flag& active) : active_(active) {
    if (active_.test_and_set(std::memory_order_acquire)) {
      throw std::runtime_error("This audio model is already running");
    }
  }
  InferenceGuard(const InferenceGuard&) = delete;
  InferenceGuard& operator=(const InferenceGuard&) = delete;
  ~InferenceGuard() {
    active_.clear(std::memory_order_release);
  }

 private:
  std::atomic_flag& active_;
};

using TextFunction = std::function<
    std::string(const std::string& text, const std::string& language)>;

class RequestNormalizer final : public TextNormalizer {
 public:
  std::string normalize(const std::string& text, const std::string& language)
      const override {
    if (function == nullptr) {
      return audio::normalize(model, text, language);
    }
    try {
      return (*function)(text, language);
    } catch (const py::cast_error&) {
      throw py::type_error("normalize_text must return a str");
    }
  }

  const TextNormalizer* model = nullptr;
  const TextFunction* function = nullptr;
};

class PackageHandle {
 public:
  PackageHandle(const std::filesystem::path& path, std::optional<int> threads)
      : package_(std::filesystem::absolute(path).string()),
        task_(package_.task()),
        threads_(threads) {
    if (threads_ && *threads_ < 1) {
      throw std::invalid_argument("threads must be positive");
    }
#ifndef ET_AUDIO_ISOLATED_RUNTIME
    if (threads_ && files().format == AudioModelFiles::Format::kPte) {
      throw std::invalid_argument(
          "The host program controls the shared .pte thread pool; omit threads");
    }
#endif
  }

  void load(AudioTask expected) {
    if (expected != task_) {
      throw std::invalid_argument(
          expected == AudioTask::kTts ? "Expected a TTS package"
                                      : "Expected an ASR package");
    }
    std::call_once(loaded_, [this] {
      if (task_ == AudioTask::kTts) {
        auto model = create_tts_model(files(), package_.program());
        const auto capabilities = model->capabilities();
        normalizer_.model = model->text_normalizer();
        tts_session_ = model->create_session(
            start(),
            capabilities.input == TtsCapabilities::Input::kText ? &normalizer_
                                                                : nullptr);
        tts_model_ = std::move(model);
      } else {
        auto model = create_asr_model(files(), package_.program());
        asr_session_ = model->create_session(start());
        asr_model_ = std::move(model);
      }
    });
  }

  const AudioModelFiles& files() const {
    return package_.files();
  }

  const char* task() const {
    return task_ == AudioTask::kTts ? "tts" : "asr";
  }

  int64_t sample_rate() const {
    return files().contract.sample_rate;
  }

  TtsCapabilities tts_capabilities() const {
    return tts_model_->capabilities();
  }

  const TextNormalizer* text_normalizer() const {
    return tts_model_->text_normalizer();
  }

  AsrCapabilities asr_capabilities() const {
    return asr_model_->capabilities();
  }

  TtsStatus synthesize(
      TtsInput input,
      const std::variant<bool, TextFunction>& normalize_text,
      const AudioCallback& callback) {
    InferenceGuard guard(active_);
    normalizer_.function = std::get_if<TextFunction>(&normalize_text);
    if (normalizer_.function == nullptr) {
      input.normalize_text = std::get<bool>(normalize_text);
    } else if (tts_capabilities().input != TtsCapabilities::Input::kText) {
      throw std::invalid_argument(
          "This model takes phonemes, so it can't use normalize_text");
    }
    return tts_session_->synthesize(input, callback);
  }

  AsrResult transcribe_features(const AsrInput& input) {
    InferenceGuard guard(active_);
    return asr_session_->transcribe(input);
  }

  AsrResult transcribe_audio(
      AsrInput input,
      std::span<const float> waveform,
      int64_t waveform_rate) {
    InferenceGuard guard(active_);
    if (waveform_rate != sample_rate()) {
      throw std::invalid_argument(
          "Expected a waveform at " + std::to_string(sample_rate()) +
          " Hz, got " + std::to_string(waveform_rate) + " Hz");
    }
    if (std::ranges::any_of(waveform, [](float sample) {
          return !std::isfinite(sample) || std::abs(sample) > 2.0f;
        })) {
      throw std::invalid_argument(
          "Waveform samples must be finite and normalized to [-1, 1]");
    }
    const auto features = extractor().extract(waveform);
    input.mel = features.data;
    return asr_session_->transcribe(input);
  }

  AsrResult transcribe_wav(AsrInput input, const std::filesystem::path& wav) {
    InferenceGuard guard(active_);
    const auto size = std::filesystem::file_size(wav);
    if (size > 64 * 1024 * 1024) {
      throw std::invalid_argument("WAV file exceeds 64 MiB");
    }
    std::ifstream file(wav, std::ios::binary);
    std::vector<uint8_t> bytes(size);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
      throw std::runtime_error("Cannot read WAV file " + wav.string());
    }
    const auto features = extractor().extract_wav(bytes);
    input.mel = features.data;
    return asr_session_->transcribe(input);
  }

 private:
  const server::LogMelExtractor& extractor() {
    if (!extractor_) {
      const auto mel_path = files().asset("mel_config.json");
      if (!mel_path) {
        throw std::runtime_error(
            "Missing mel_config.json in " + files().dir.string());
      }
      const auto caps = asr_capabilities();
      extractor_.emplace(server::load_mel_config(
          *mel_path,
          caps.min_frames,
          caps.max_frames,
          sample_rate(),
          caps.mel_bins));
    }
    return *extractor_;
  }

  RunnerRef start() {
#ifdef ET_AUDIO_ISOLATED_RUNTIME
    if (files().format == AudioModelFiles::Format::kPte) {
      static std::mutex mutex;
      static std::optional<int> pool_size;
      std::lock_guard<std::mutex> lock(mutex);
      if (pool_size) {
        if (threads_ && threads_ != pool_size) {
          throw std::invalid_argument(
              "The .pte thread pool is shared and already uses " +
              std::to_string(*pool_size) +
              " threads; pass that value or omit threads");
        }
        return package_.start({.threads = *pool_size});
      }
      const int initial = threads_.value_or(4);
      auto runner =
          package_.start({.threads = initial, .reset_threadpool = true});
      pool_size = initial;
      return runner;
    }
#endif
    return package_.start({.threads = threads_.value_or(4)}, [this] {
      return make_ggml_audio_host(threads_.value_or(4), {});
    });
  }

  AudioPackage package_;
  AudioTask task_;
  std::optional<int> threads_;
  std::once_flag loaded_;
  std::atomic_flag active_{};
  std::unique_ptr<TtsModel> tts_model_;
  RequestNormalizer normalizer_;
  std::unique_ptr<TtsSession> tts_session_;
  std::unique_ptr<AsrModel> asr_model_;
  std::unique_ptr<AsrSession> asr_session_;
  std::optional<server::LogMelExtractor> extractor_;
};

py::array_t<float> pcm_array(std::span<const float> pcm) {
  py::array_t<float> result(pcm.size());
  if (!pcm.empty()) {
    std::memcpy(result.mutable_data(), pcm.data(), pcm.size_bytes());
  }
  return result;
}

class TtsModelHandle {
 public:
  explicit TtsModelHandle(std::shared_ptr<PackageHandle> package)
      : package_(std::move(package)) {
    package_->load(AudioTask::kTts);
  }

  const PackageHandle& package() const {
    return *package_;
  }

  py::array_t<float> synthesize(
      decltype(TtsInput::text) text,
      std::optional<std::string> voice,
      std::optional<std::string> language,
      std::optional<float> speed,
      std::optional<float> temperature,
      uint64_t seed,
      const std::variant<bool, TextFunction>& normalize_text) {
    TtsInput input{
        .text = std::move(text),
        .temperature = temperature,
        .seed = seed,
        .voice = std::move(voice),
        .language = std::move(language),
        .speed = speed};
    std::vector<float> pcm;
    const auto status = run(
        std::move(input), normalize_text, [&pcm](std::span<const float> chunk) {
          pcm.insert(pcm.end(), chunk.begin(), chunk.end());
          return true;
        });
    if (status == TtsStatus::kTruncated &&
        PyErr_WarnEx(
            PyExc_RuntimeWarning, "A model limit truncated speech", 1) < 0) {
      throw py::error_already_set();
    }
    return pcm_array(pcm);
  }

  TtsStatus stream(
      decltype(TtsInput::text) text,
      const py::function& on_chunk,
      std::optional<std::string> voice,
      std::optional<std::string> language,
      std::optional<float> speed,
      std::optional<float> temperature,
      uint64_t seed,
      const std::variant<bool, TextFunction>& normalize_text) {
    TtsInput input{
        .text = std::move(text),
        .temperature = temperature,
        .seed = seed,
        .voice = std::move(voice),
        .language = std::move(language),
        .speed = speed};
    return run(
        std::move(input),
        normalize_text,
        [&on_chunk](std::span<const float> chunk) {
          const py::object keep_going = on_chunk(pcm_array(chunk));
          return keep_going.is_none() || keep_going.cast<bool>();
        });
  }

  std::string normalize_text(
      const std::string& text,
      const std::optional<std::string>& language) const {
    const auto capabilities = package_->tts_capabilities();
    const auto& languages = capabilities.languages;
    return normalize(
        package_->text_normalizer(),
        text,
        language.value_or(languages.empty() ? "" : languages.front()));
  }

 private:
  TtsStatus run(
      TtsInput input,
      const std::variant<bool, TextFunction>& normalize_text,
      const AudioCallback& callback) {
    std::exception_ptr callback_error;
    TtsStatus status;
    {
      py::gil_scoped_release release;
      status = package_->synthesize(
          std::move(input), normalize_text, [&](std::span<const float> chunk) {
            if (callback_error) {
              return false;
            }
            py::gil_scoped_acquire acquire;
            try {
              if (PyErr_CheckSignals() < 0) {
                throw py::error_already_set();
              }
              return chunk.empty() || callback(chunk);
            } catch (...) {
              callback_error = std::current_exception();
              return false;
            }
          });
    }
    if (callback_error) {
      std::rethrow_exception(callback_error);
    }
    return status;
  }

  std::shared_ptr<PackageHandle> package_;
};

class AsrModelHandle {
 public:
  explicit AsrModelHandle(std::shared_ptr<PackageHandle> package)
      : package_(std::move(package)) {
    package_->load(AudioTask::kAsr);
  }

  const PackageHandle& package() const {
    return *package_;
  }

  AsrResult transcribe_features(
      const FloatArray& features,
      std::optional<std::string> language,
      const std::vector<int64_t>& decoder_prefix,
      std::optional<size_t> max_new_tokens) {
    const auto caps = package_->asr_capabilities();
    if (features.ndim() != 2 || features.shape(0) != caps.mel_bins ||
        features.shape(1) < caps.min_frames ||
        features.shape(1) > caps.max_frames) {
      throw std::invalid_argument(
          "Expected log-mel features with shape (" +
          std::to_string(caps.mel_bins) + ", frames), with " +
          std::to_string(caps.min_frames) + " to " +
          std::to_string(caps.max_frames) + " frames");
    }
    const auto samples = copy_samples(features);
    py::gil_scoped_release release;
    return package_->transcribe_features(
        {.mel = samples,
         .language = std::move(language),
         .decoder_prefix = decoder_prefix,
         .max_new_tokens = max_new_tokens});
  }

  AsrResult transcribe(
      const std::variant<std::filesystem::path, py::object>& audio,
      std::optional<int64_t> sample_rate,
      std::optional<std::string> language,
      const std::vector<int64_t>& decoder_prefix,
      std::optional<size_t> max_new_tokens) {
    AsrInput input{
        .mel = {},
        .language = std::move(language),
        .decoder_prefix = decoder_prefix,
        .max_new_tokens = max_new_tokens};
    if (const auto* wav = std::get_if<std::filesystem::path>(&audio)) {
      if (sample_rate) {
        throw std::invalid_argument("Omit sample_rate for a WAV path");
      }
      py::gil_scoped_release release;
      return package_->transcribe_wav(std::move(input), *wav);
    }
    if (!sample_rate) {
      throw std::invalid_argument("Pass sample_rate with waveform samples");
    }
    const auto array = py::array::ensure(std::get<py::object>(audio));
    if (!array || array.dtype().kind() != 'f') {
      throw py::type_error(
          "Expected floating-point PCM in [-1, 1]; convert int16 PCM to float and divide by 32768");
    }
    if (array.ndim() != 1 || array.size() == 0) {
      throw std::invalid_argument("Expected a nonempty mono waveform");
    }
    const auto floats = FloatArray::ensure(array);
    if (!floats) {
      throw py::type_error("Waveform cannot be converted to float32");
    }
    const auto samples = copy_samples(floats);
    py::gil_scoped_release release;
    return package_->transcribe_audio(std::move(input), samples, *sample_rate);
  }

 private:
  static std::vector<float> copy_samples(const FloatArray& data) {
    std::vector<float> samples(data.size());
    if (!samples.empty()) {
      std::memcpy(samples.data(), data.data(), data.nbytes());
    }
    return samples;
  }

  std::shared_ptr<PackageHandle> package_;
};

} // namespace

PYBIND11_MODULE(_audio, m) {
  executorch::runtime::runtime_init();

  py::enum_<TtsStatus>(m, "TtsStatus", py::module_local())
      .value("COMPLETE", TtsStatus::kComplete)
      .value("STOPPED", TtsStatus::kStopped)
      .value("TRUNCATED", TtsStatus::kTruncated);
  py::enum_<AsrStatus>(m, "AsrStatus", py::module_local())
      .value("COMPLETE", AsrStatus::kComplete)
      .value("TRUNCATED", AsrStatus::kTruncated);
  py::class_<AsrResult>(m, "AsrResult", py::module_local())
      .def_readonly("text", &AsrResult::text)
      .def_readonly("token_ids", &AsrResult::token_ids)
      .def_readonly("status", &AsrResult::status);

  auto package_class =
      py::class_<PackageHandle, std::shared_ptr<PackageHandle>>(
          m, "AudioPackage", py::module_local());
  package_class
      .def(
          py::init<const std::filesystem::path&, std::optional<int>>(),
          py::arg("path"),
          py::kw_only(),
          py::arg("threads") = py::none(),
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "model",
          [](const PackageHandle& self) { return self.files().contract.model; })
      .def_property_readonly(
          "format",
          [](const PackageHandle& self) {
            return self.files().format == AudioModelFiles::Format::kPte ? "pte"
                                                                        : "ptn";
          })
      .def_property_readonly("task", &PackageHandle::task)
      .def_property_readonly("sample_rate", &PackageHandle::sample_rate);

  py::class_<TtsModelHandle>(m, "TtsModel", py::module_local())
      .def(
          py::init([](const std::filesystem::path& path,
                      std::optional<int> threads) {
            return TtsModelHandle(
                std::make_shared<PackageHandle>(path, threads));
          }),
          py::arg("path"),
          py::kw_only(),
          py::arg("threads") = py::none(),
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "sample_rate",
          [](const TtsModelHandle& self) {
            return self.package().sample_rate();
          })
      .def_property_readonly(
          "voices",
          [](const TtsModelHandle& self) {
            return self.package().tts_capabilities().voices;
          })
      .def_property_readonly(
          "languages",
          [](const TtsModelHandle& self) {
            return self.package().tts_capabilities().languages;
          })
      .def_property_readonly(
          "supports_speed",
          [](const TtsModelHandle& self) {
            return self.package().tts_capabilities().speed;
          })
      .def_property_readonly(
          "supports_temperature",
          [](const TtsModelHandle& self) {
            return self.package().tts_capabilities().temperature;
          })
      .def_property_readonly(
          "accepts_text",
          [](const TtsModelHandle& self) {
            return self.package().tts_capabilities().input ==
                TtsCapabilities::Input::kText;
          })
      .def_property_readonly(
          "normalizes_text",
          [](const TtsModelHandle& self) {
            return self.package().text_normalizer() != nullptr;
          })
      .def(
          "normalize_text",
          &TtsModelHandle::normalize_text,
          py::arg("text"),
          py::arg("language") = py::none(),
          "Clean up text the way the model does. Return it unchanged if "
          "normalizes_text is False.")
      .def(
          "synthesize",
          &TtsModelHandle::synthesize,
          py::arg("text"),
          py::kw_only(),
          py::arg("voice") = py::none(),
          py::arg("language") = py::none(),
          py::arg("speed") = py::none(),
          py::arg("temperature") = py::none(),
          py::arg("seed") = 0,
          py::arg("normalize_text").noconvert() = true,
          "Return mono float32 PCM. Pass phoneme chunks as a sequence for "
          "models that do not accept text. Warn if a model limit truncates "
          "audio. A model may call a normalize_text function on the whole text, "
          "its pieces, or both, so cleaning text twice must give the same "
          "result as cleaning it once.")
      .def(
          "stream",
          &TtsModelHandle::stream,
          py::arg("text"),
          py::arg("on_chunk"),
          py::kw_only(),
          py::arg("voice") = py::none(),
          py::arg("language") = py::none(),
          py::arg("speed") = py::none(),
          py::arg("temperature") = py::none(),
          py::arg("seed") = 0,
          py::arg("normalize_text").noconvert() = true,
          "Call on_chunk with independent mono float32 arrays. Return False "
          "from the callback to stop. The other arguments work as in "
          "synthesize.");

  py::class_<AsrModelHandle>(m, "AsrModel", py::module_local())
      .def(
          py::init([](const std::filesystem::path& path,
                      std::optional<int> threads) {
            return AsrModelHandle(
                std::make_shared<PackageHandle>(path, threads));
          }),
          py::arg("path"),
          py::kw_only(),
          py::arg("threads") = py::none(),
          py::call_guard<py::gil_scoped_release>())
      .def_property_readonly(
          "sample_rate",
          [](const AsrModelHandle& self) {
            return self.package().sample_rate();
          })
      .def_property_readonly(
          "languages",
          [](const AsrModelHandle& self) {
            return self.package().asr_capabilities().languages;
          })
      .def_property_readonly(
          "mel_bins",
          [](const AsrModelHandle& self) {
            return self.package().asr_capabilities().mel_bins;
          })
      .def_property_readonly(
          "min_frames",
          [](const AsrModelHandle& self) {
            return self.package().asr_capabilities().min_frames;
          })
      .def_property_readonly(
          "max_frames",
          [](const AsrModelHandle& self) {
            return self.package().asr_capabilities().max_frames;
          })
      .def_property_readonly(
          "supports_decoder_prefix",
          [](const AsrModelHandle& self) {
            return self.package().asr_capabilities().decoder_prefix;
          })
      .def_property_readonly(
          "detects_language",
          [](const AsrModelHandle& self) {
            return self.package().asr_capabilities().detects_language;
          })
      .def(
          "transcribe_features",
          &AsrModelHandle::transcribe_features,
          py::arg("features"),
          py::kw_only(),
          py::arg("language") = py::none(),
          py::arg("decoder_prefix") = std::vector<int64_t>{},
          py::arg("max_new_tokens") = py::none(),
          "Transcribe log-mel features in [mel_bins, frames] order.")
      .def(
          "transcribe",
          &AsrModelHandle::transcribe,
          py::arg("audio"),
          py::arg("sample_rate") = py::none(),
          py::kw_only(),
          py::arg("language") = py::none(),
          py::arg("decoder_prefix") = std::vector<int64_t>{},
          py::arg("max_new_tokens") = py::none(),
          "Transcribe a WAV path or mono float PCM with sample_rate. Audio must "
          "match the model's rate; no resampling is performed.");

  package_class
      .def(
          "tts",
          [](const std::shared_ptr<PackageHandle>& self) {
            return TtsModelHandle(self);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "asr",
          [](const std::shared_ptr<PackageHandle>& self) {
            return AsrModelHandle(self);
          },
          py::call_guard<py::gil_scoped_release>());

  m.def("registered_tts_models", &registered_tts_models);
  m.def("registered_asr_models", &registered_asr_models);
}

} // namespace executorch::extension::audio
