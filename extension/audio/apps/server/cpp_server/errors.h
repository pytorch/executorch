/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace executorch::extension::audio::server {

class ApiError : public std::runtime_error {
 public:
  ApiError(
      int status,
      std::string message,
      std::string err_type,
      std::optional<std::string> code = std::nullopt)
      : std::runtime_error(message),
        status_(status),
        message_(std::move(message)),
        err_type_(std::move(err_type)),
        code_(std::move(code)) {}

  int status() const noexcept {
    return status_;
  }

  const std::string& message() const noexcept {
    return message_;
  }

  const std::string& err_type() const noexcept {
    return err_type_;
  }

  const std::optional<std::string>& code() const noexcept {
    return code_;
  }

  nlohmann::json body() const {
    return nlohmann::json{
        {"error",
         {
             {"message", message_},
             {"type", err_type_},
             {"code", code_ ? nlohmann::json(*code_) : nlohmann::json(nullptr)},
         }}};
  }

 private:
  int status_;
  std::string message_;
  std::string err_type_;
  std::optional<std::string> code_;
};

inline ApiError make_model_not_found(
    std::string_view requested,
    std::string_view served) {
  return ApiError(
      404,
      "Model '" + std::string(requested) + "' not found. This server serves '" +
          std::string(served) + "'.",
      "invalid_request_error",
      "model_not_found");
}

inline ApiError make_unsupported_parameter(std::string message) {
  return ApiError(
      400,
      std::move(message),
      "invalid_request_error",
      "unsupported_parameter");
}

inline ApiError make_invalid_value(
    std::string message,
    std::string code = "invalid_value") {
  return ApiError(
      400, std::move(message), "invalid_request_error", std::move(code));
}

inline ApiError make_validation_error(
    std::string_view location,
    std::string_view detail) {
  return ApiError(
      422,
      std::string(location) + ": " + std::string(detail),
      "invalid_request_error",
      "invalid_value");
}

inline ApiError make_synthesis_error(
    std::string_view detail,
    std::optional<std::string> code = std::nullopt) {
  return ApiError(
      500,
      "Synthesis failed: " + std::string(detail),
      "server_error",
      std::move(code));
}

inline ApiError make_transcription_error(
    std::string_view detail,
    std::optional<std::string> code = std::nullopt) {
  return ApiError(
      500,
      "Transcription failed: " + std::string(detail),
      "server_error",
      std::move(code));
}

} // namespace executorch::extension::audio::server
