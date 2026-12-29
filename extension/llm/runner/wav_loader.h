/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A simple WAV file loader.

#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/assert.h>
#include <executorch/runtime/platform/log.h>

namespace executorch::extension::llm {
// See https://www.mmsp.ece.mcgill.ca/Documents/AudioFormats/WAVE/WAVE.html
constexpr uint16_t kWavFormatPcm = 0x0001;
constexpr uint16_t kWavFormatIeeeFloat = 0x0003;
constexpr uint16_t kWavFormatExtensible = 0xFFFE;

constexpr float kOneOverIntMax = 1 / static_cast<float>(INT32_MAX);
constexpr float kOneOverShortMax = 1 / static_cast<float>(INT16_MAX);
constexpr float kOneOverInt24Max = 1 / 8388607.0f;
constexpr float kOneOverInt8Max = 1 / static_cast<float>(INT8_MAX);

struct WavHeader {
  /* RIFF Chunk Descriptor */
  uint8_t RIFF[4];
  uint32_t ChunkSize;
  uint8_t WAVE[4];
  /* "fmt" sub-chunk */
  uint8_t fmt[4];
  uint32_t Subchunk1Size;
  uint16_t AudioFormat; // the sub-format for WAVE_FORMAT_EXTENSIBLE
  uint16_t NumOfChan;
  uint32_t SamplesPerSec;
  uint32_t bytesPerSec;
  uint16_t blockAlign;
  uint16_t bitsPerSample;
  /* "data" sub-chunk */
  uint32_t dataOffset;
  uint32_t Subchunk2Size;
};

/// Decoded samples, interleaved by channel and normalized to about [-1, 1].
struct WavAudio {
  std::vector<float> samples;
  uint16_t num_channels = 0;
  uint32_t sample_rate = 0;
};

namespace detail {

// Safe little-endian reads via memcpy (no strict aliasing violation,
// no alignment requirement). WAV files are always little-endian; these
// helpers assume the host is also little-endian (x86, ARM).
inline uint16_t read_le16(const char* p) {
  uint16_t val;
  std::memcpy(&val, p, sizeof(val));
  return val;
}

inline uint32_t read_le32(const char* p) {
  uint32_t val;
  std::memcpy(&val, p, sizeof(val));
  return val;
}

/// Read the entire file into a byte buffer. Returns an empty vector on failure.
inline std::vector<char> read_file(const std::string& fp) {
  std::ifstream file(fp, std::ios::binary);
  if (!file.is_open()) {
    return {};
  }
  file.seekg(0, std::ios::end);
  auto pos = file.tellg();
  if (pos < 0 || !file.good()) {
    return {};
  }
  size_t file_size = static_cast<size_t>(pos);
  file.seekg(0, std::ios::beg);

  std::vector<char> buffer(file_size);
  file.read(buffer.data(), file_size);
  if (static_cast<size_t>(file.gcount()) != file_size) {
    return {};
  }
  return buffer;
}

} // namespace detail

/// Parse a WAV header from a raw byte buffer.
/// Returns nullptr if the buffer does not contain a valid WAV file.
inline std::unique_ptr<WavHeader> load_wav_header(
    const char* data,
    size_t data_size) {
  if (data_size < 12 || std::memcmp(data, "RIFF", 4) != 0 ||
      std::memcmp(data + 8, "WAVE", 4) != 0) {
    return nullptr;
  }

  auto header = std::make_unique<WavHeader>();
  std::memcpy(header->RIFF, data, 4);
  header->ChunkSize = detail::read_le32(data + 4);
  std::memcpy(header->WAVE, data + 8, 4);

  // Walk the chunks: fmt need not come first, and other chunks (LIST, JUNK,
  // ...) may sit anywhere. Never step past the end of the buffer.
  bool has_fmt = false;
  size_t at = 12;
  while (at + 8 <= data_size) {
    const char* id = data + at;
    const size_t size = detail::read_le32(data + at + 4);
    const size_t remaining = data_size - at - 8;
    const char* body = data + at + 8;
    if (std::memcmp(id, "fmt ", 4) == 0) {
      if (size < 16 || size > remaining) {
        ET_LOG(Error, "WAV fmt chunk is truncated (%zu bytes)", size);
        return nullptr;
      }
      std::memcpy(header->fmt, id, 4);
      header->Subchunk1Size = static_cast<uint32_t>(size);
      header->AudioFormat = detail::read_le16(body);
      header->NumOfChan = detail::read_le16(body + 2);
      header->SamplesPerSec = detail::read_le32(body + 4);
      header->bytesPerSec = detail::read_le32(body + 8);
      header->blockAlign = detail::read_le16(body + 12);
      header->bitsPerSample = detail::read_le16(body + 14);
      if (header->AudioFormat == kWavFormatExtensible && size >= 26) {
        // The sub-format GUID starts with the format code.
        header->AudioFormat = detail::read_le16(body + 24);
      }
      has_fmt = true;
    } else if (std::memcmp(id, "data", 4) == 0) {
      if (!has_fmt) {
        ET_LOG(Error, "WAV data chunk comes before the fmt chunk.");
        return nullptr;
      }
      // The claimed size is checked against the buffer by the loader.
      header->Subchunk2Size = static_cast<uint32_t>(size);
      header->dataOffset = static_cast<uint32_t>(at + 8);
      ET_LOG(Info, "WAV header detected, getting raw audio data.");
      ET_LOG(
          Info,
          "RIFF Header: %c%c%c%c",
          header->RIFF[0],
          header->RIFF[1],
          header->RIFF[2],
          header->RIFF[3]);
      ET_LOG(Info, "Chunk Size: %d", header->ChunkSize);
      ET_LOG(
          Info,
          "WAVE Header: %c%c%c%c",
          header->WAVE[0],
          header->WAVE[1],
          header->WAVE[2],
          header->WAVE[3]);
      ET_LOG(
          Info,
          "Format Header: %c%c%c%c",
          header->fmt[0],
          header->fmt[1],
          header->fmt[2],
          header->fmt[3]);
      ET_LOG(Info, "Format Chunk Size: %d", header->Subchunk1Size);
      ET_LOG(Info, "Audio Format: %d", header->AudioFormat);
      ET_LOG(Info, "Number of Channels: %d", header->NumOfChan);
      ET_LOG(Info, "Sample Rate: %d", header->SamplesPerSec);
      ET_LOG(Info, "Byte Rate: %d", header->bytesPerSec);
      ET_LOG(Info, "Block Align: %d", header->blockAlign);
      ET_LOG(Info, "Bits per Sample: %d", header->bitsPerSample);
      ET_LOG(Info, "Subchunk2Size: %d", header->Subchunk2Size);
      return header;
    }
    if (size >= remaining) {
      break; // the chunk runs past the end of the buffer
    }
    at += 8 + size + (size & 1);
  }

  ET_LOG(
      Error,
      "WAV file structure is invalid, missing %s chunk.",
      has_fmt ? "Subchunk2ID 'data'" : "'fmt '");
  return nullptr;
}

/// Parse a WAV header from a file path.
inline std::unique_ptr<WavHeader> load_wav_header(const std::string& fp) {
  std::vector<char> buffer = detail::read_file(fp);
  if (buffer.empty()) {
    ET_CHECK_MSG(false, "Failed to open WAV file: %s", fp.c_str());
  }
  return load_wav_header(buffer.data(), buffer.size());
}

/// Decode a WAV file held in memory: PCM (8, 16, 24 or 32 bit) or 32-bit
/// float, plain or WAVE_FORMAT_EXTENSIBLE. Returns an error instead of
/// aborting on malformed or unsupported input.
inline ::executorch::runtime::Result<WavAudio> load_wav_audio(
    const char* data,
    size_t buffer_size) {
  using ::executorch::runtime::Error;
  auto header = load_wav_header(data, buffer_size);
  if (header == nullptr) {
    ET_LOG(Error, "WAV header not detected.");
    return Error::InvalidArgument;
  }

  const size_t data_offset = header->dataOffset;
  const size_t data_size = header->Subchunk2Size;
  const int bits_per_sample = header->bitsPerSample;
  const int audio_format = header->AudioFormat;

  // Validate that the claimed data size does not exceed the buffer bounds.
  if (data_offset > buffer_size) {
    ET_LOG(
        Error,
        "Invalid WAV file: data offset (%zu) exceeds file size (%zu)",
        data_offset,
        buffer_size);
    return Error::InvalidArgument;
  }
  if (data_size > buffer_size - data_offset) {
    ET_LOG(
        Error,
        "Invalid WAV file: claimed data size (%zu) exceeds available data (%zu bytes from offset %zu)",
        data_size,
        buffer_size - data_offset,
        data_offset);
    return Error::InvalidArgument;
  }
  if (audio_format != kWavFormatPcm && audio_format != kWavFormatIeeeFloat) {
    ET_LOG(
        Error,
        "Unsupported audio format: 0x%04X. Only PCM (0x%04X) and IEEE Float (0x%04X) are supported.",
        audio_format,
        kWavFormatPcm,
        kWavFormatIeeeFloat);
    return Error::NotSupported;
  }
  const bool supported_bits = audio_format == kWavFormatIeeeFloat
      ? bits_per_sample == 32
      : (bits_per_sample == 8 || bits_per_sample == 16 ||
         bits_per_sample == 24 || bits_per_sample == 32);
  if (!supported_bits) {
    ET_LOG(
        Error,
        "Unsupported bits per sample: %d. Only 8, 16, 24 and 32 bit PCM and 32 bit float are supported.",
        bits_per_sample);
    return Error::NotSupported;
  }
  if (header->NumOfChan == 0) {
    ET_LOG(Error, "Invalid WAV file: zero channels.");
    return Error::InvalidArgument;
  }

  const size_t width = static_cast<size_t>(bits_per_sample / 8);
  const size_t num_samples = data_size / width;
  const char* samples = data + data_offset;
  WavAudio audio;
  audio.num_channels = header->NumOfChan;
  audio.sample_rate = header->SamplesPerSec;
  audio.samples.resize(num_samples);

  if (audio_format == kWavFormatIeeeFloat) {
    // memcpy avoids strict aliasing / alignment issues
    std::memcpy(audio.samples.data(), samples, num_samples * sizeof(float));
  } else if (bits_per_sample == 32) {
    for (size_t i = 0; i < num_samples; ++i) {
      int32_t sample;
      std::memcpy(&sample, samples + i * 4, 4);
      audio.samples[i] =
          static_cast<float>(static_cast<double>(sample) * kOneOverIntMax);
    }
  } else if (bits_per_sample == 24) {
    for (size_t i = 0; i < num_samples; ++i) {
      const auto* p = reinterpret_cast<const uint8_t*>(samples + i * 3);
      int32_t sample = p[0] | (p[1] << 8) | (p[2] << 16);
      if (sample & 0x800000) {
        sample |= ~0xFFFFFF; // sign-extend
      }
      audio.samples[i] = static_cast<float>(sample) * kOneOverInt24Max;
    }
  } else if (bits_per_sample == 16) {
    for (size_t i = 0; i < num_samples; ++i) {
      int16_t sample;
      std::memcpy(&sample, samples + i * 2, 2);
      audio.samples[i] =
          static_cast<float>(static_cast<double>(sample) * kOneOverShortMax);
    }
  } else {
    // 8-bit PCM is unsigned, centered on 128.
    for (size_t i = 0; i < num_samples; ++i) {
      const int sample = static_cast<uint8_t>(samples[i]) - 128;
      audio.samples[i] = static_cast<float>(sample) * kOneOverInt8Max;
    }
  }
  return audio;
}

/// Load and decode a WAV file. Returns an error instead of aborting.
inline ::executorch::runtime::Result<WavAudio> load_wav_audio(
    const std::string& fp) {
  std::vector<char> buffer = detail::read_file(fp);
  if (buffer.empty()) {
    ET_LOG(Error, "Failed to open WAV file: %s", fp.c_str());
    return ::executorch::runtime::Error::AccessFailed;
  }
  return load_wav_audio(buffer.data(), buffer.size());
}

/// Load and decode audio samples from a WAV file, returning normalized floats.
/// Aborts on failure; use load_wav_audio() to handle errors instead.
inline std::vector<float> load_wav_audio_data(const std::string& fp) {
  auto audio = load_wav_audio(fp);
  ET_CHECK_MSG(
      audio.ok(),
      "Failed to load WAV file %s: error 0x%x",
      fp.c_str(),
      static_cast<unsigned int>(audio.error()));
  ET_LOG(
      Info,
      "Loaded %zu audio samples from WAV file: %s",
      audio->samples.size(),
      fp.c_str());
  return std::move(audio->samples);
}

} // namespace executorch::extension::llm
