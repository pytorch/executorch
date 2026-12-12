// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <array>
#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>

namespace ptn {

namespace ggml_report_json_detail {

// The length of the well-formed multi-byte UTF-8 sequence that starts at
// text[i], or 0, also for an ASCII byte.
inline size_t utf8_length(std::string_view text, size_t i) {
  const auto byte = [&text](size_t k) {
    return static_cast<unsigned char>(text[k]);
  };
  const unsigned char lead = byte(i);
  size_t length = 0;
  unsigned char low = 0x80;
  unsigned char high = 0xbf;
  if (lead >= 0xc2 && lead <= 0xdf) {
    length = 2;
  } else if (lead >= 0xe0 && lead <= 0xef) {
    length = 3;
    low = lead == 0xe0 ? 0xa0 : low;
    high = lead == 0xed ? 0x9f : high;
  } else if (lead >= 0xf0 && lead <= 0xf4) {
    length = 4;
    low = lead == 0xf0 ? 0x90 : low;
    high = lead == 0xf4 ? 0x8f : high;
  }
  if (length == 0 || i + length > text.size() || byte(i + 1) < low ||
      byte(i + 1) > high) {
    return 0;
  }
  for (size_t k = i + 2; k < i + length; ++k) {
    if ((byte(k) & 0xc0) != 0x80) {
      return 0;
    }
  }
  return length;
}

// A JSON string of `text`, each byte that is not part of well-formed UTF-8
// written as U+FFFD, such as those of a path in another encoding.
inline void append_string(std::string& out, std::string_view text) {
  out += '"';
  for (size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (static_cast<unsigned char>(c) >= 0x80) {
      const size_t length = utf8_length(text, i);
      if (length == 0) {
        out += "\\ufffd";
      } else {
        out.append(text, i, length);
        i += length - 1;
      }
      continue;
    }
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          std::array<char, 7> escaped{};
          std::snprintf(
              escaped.data(),
              escaped.size(),
              "\\u%04x",
              static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += escaped.data();
        } else {
          out += c;
        }
    }
  }
  out += '"';
}

inline const char* type_name(GgmlDeviceType type) {
  switch (type) {
    case GgmlDeviceType::Cpu:
      return "cpu";
    case GgmlDeviceType::Gpu:
      return "gpu";
    case GgmlDeviceType::IntegratedGpu:
      return "igpu";
    case GgmlDeviceType::Accelerator:
      return "accel";
  }
  return "unknown";
}

} // namespace ggml_report_json_detail

// The report as one line of JSON for tools to print: {"schema":1,...} with
// GgmlBackendReport's fields, device types "cpu", "gpu", "igpu" and "accel",
// memory in bytes, and each device's id and device_id last.
inline std::string ggml_backend_report_json(const GgmlBackendReport& report) {
  using ggml_report_json_detail::append_string;
  std::string out = "{\"schema\":1,\"dynamic\":";
  out += report.dynamic ? "true" : "false";
  out += ",\"backend_dir\":";
  append_string(out, report.backend_dir);
  out += ",\"devices\":[";
  for (size_t i = 0; i < report.devices.size(); ++i) {
    const GgmlDeviceInfo& device = report.devices[i];
    out += i == 0 ? "{\"name\":" : ",{\"name\":";
    append_string(out, device.name);
    out += ",\"description\":";
    append_string(out, device.description);
    out += ",\"backend\":";
    append_string(out, device.backend);
    out += ",\"type\":\"";
    out += ggml_report_json_detail::type_name(device.type);
    out += "\",\"gpu_index\":" + std::to_string(device.gpu_index);
    out += ",\"memory_free\":" + std::to_string(device.memory_free) +
        ",\"memory_total\":" + std::to_string(device.memory_total) + ",\"id\":";
    append_string(out, device.id);
    out += ",\"device_id\":";
    append_string(out, device.device_id);
    out += "}";
  }
  out += "],\"issues\":[";
  for (size_t i = 0; i < report.issues.size(); ++i) {
    out += i == 0 ? "{\"module\":" : ",{\"module\":";
    append_string(out, report.issues[i].module);
    out += ",\"reason\":";
    append_string(out, report.issues[i].reason);
    out += "}";
  }
  out += "],\"log\":";
  append_string(out, report.log);
  out += "}";
  return out;
}

} // namespace ptn
