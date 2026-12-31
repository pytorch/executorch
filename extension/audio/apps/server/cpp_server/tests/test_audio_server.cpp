/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp_server/errors.h>
#include <executorch/extension/audio/apps/server/cpp_server/protocol.h>
#include <executorch/extension/audio/apps/server/cpp_server/server.h>
#include <executorch/extension/audio/apps/server/cpp_server/worker_client.h>
#ifdef EXECUTORCH_AUDIO_SERVER_TEST_WORKER_LOOP
#include <executorch/extension/audio/apps/server/cpp/audio_worker_loop.h>
#endif

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace executorch::extension::audio::server {
namespace {

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
std::vector<std::string> mock_worker_cmd(
    std::initializer_list<std::string> extra_args = {}) {
  const char* env_bin = std::getenv("MOCK_AUDIO_WORKER");
  if (env_bin == nullptr || *env_bin == '\0') {
    throw std::runtime_error("MOCK_AUDIO_WORKER environment variable not set");
  }
  std::vector<std::string> cmd{env_bin};
  cmd.insert(cmd.end(), extra_args.begin(), extra_args.end());
  return cmd;
}
#endif

bool wait_until(
    const std::function<bool()>& predicate,
    std::chrono::milliseconds timeout = std::chrono::milliseconds(10000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

int connect_loopback(int port, int recv_buffer_bytes = 0) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error("socket failed");
  }
  timeval tv{};
  tv.tv_sec = 10;
  tv.tv_usec = 0;
  (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  if (recv_buffer_bytes > 0) {
    (void)::setsockopt(
        fd,
        SOL_SOCKET,
        SO_RCVBUF,
        &recv_buffer_bytes,
        sizeof(recv_buffer_bytes));
  }

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    throw std::runtime_error("connect failed");
  }
  return fd;
}

void send_all_or_throw(int fd, std::string_view data) {
  size_t off = 0;
  while (off < data.size()) {
    const ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
    if (n <= 0) {
      throw std::runtime_error("send failed");
    }
    off += static_cast<size_t>(n);
  }
}

struct ClientResponse {
  int status = 0;
  std::unordered_map<std::string, std::string> headers;
  std::vector<uint8_t> body;
  bool chunked_complete = true;

  nlohmann::json json() const {
    return nlohmann::json::parse(body.begin(), body.end());
  }
};

std::string lower_ascii(std::string_view sv) {
  std::string out(sv.size(), '\0');
  for (size_t i = 0; i < sv.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
  }
  return out;
}

ClientResponse read_http_response(int fd) {
  std::string raw;
  std::array<char, 4096> buf{};
  while (true) {
    const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n <= 0) {
      break;
    }
    raw.append(buf.data(), static_cast<size_t>(n));
  }

  ClientResponse resp;
  const size_t split = raw.find("\r\n\r\n");
  EXPECT_NE(split, std::string::npos) << "Malformed HTTP response: " << raw;
  if (split == std::string::npos) {
    return resp;
  }

  const std::string_view head(raw.data(), split);
  const size_t first_crlf = head.find("\r\n");
  const std::string_view status_line =
      first_crlf == std::string_view::npos ? head : head.substr(0, first_crlf);
  const size_t sp1 = status_line.find(' ');
  EXPECT_NE(sp1, std::string_view::npos);
  if (sp1 != std::string_view::npos) {
    resp.status =
        std::atoi(std::string(status_line.substr(sp1 + 1, 3)).c_str());
  }

  if (first_crlf != std::string_view::npos) {
    size_t pos = first_crlf + 2;
    while (pos < head.size()) {
      const size_t next = head.find("\r\n", pos);
      const std::string_view line = next == std::string_view::npos
          ? head.substr(pos)
          : head.substr(pos, next - pos);
      const size_t colon = line.find(':');
      if (colon != std::string_view::npos) {
        std::string key = lower_ascii(line.substr(0, colon));
        std::string_view val = line.substr(colon + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
          val.remove_prefix(1);
        }
        resp.headers[std::move(key)] = std::string(val);
      }
      if (next == std::string_view::npos) {
        break;
      }
      pos = next + 2;
    }
  }

  const std::string_view wire_body = std::string_view(raw).substr(split + 4);
  const auto te_it = resp.headers.find("transfer-encoding");
  if (te_it != resp.headers.end() &&
      lower_ascii(te_it->second).find("chunked") != std::string::npos) {
    resp.chunked_complete = false;
    size_t pos = 0;
    while (pos < wire_body.size()) {
      const size_t crlf = wire_body.find("\r\n", pos);
      if (crlf == std::string_view::npos) {
        break;
      }
      const std::string size_hex(wire_body.substr(pos, crlf - pos));
      const size_t chunk_len = std::stoul(size_hex, nullptr, 16);
      pos = crlf + 2;
      if (chunk_len == 0) {
        if (pos + 2 <= wire_body.size() && wire_body[pos] == '\r' &&
            wire_body[pos + 1] == '\n') {
          resp.chunked_complete = true;
        }
        break;
      }
      if (pos + chunk_len + 2 > wire_body.size()) {
        break;
      }
      const auto* ptr =
          reinterpret_cast<const uint8_t*>(wire_body.data() + pos);
      resp.body.insert(resp.body.end(), ptr, ptr + chunk_len);
      pos += chunk_len + 2;
    }
  } else {
    const auto* ptr = reinterpret_cast<const uint8_t*>(wire_body.data());
    resp.body.assign(ptr, ptr + wire_body.size());
  }
  return resp;
}

ClientResponse http_request(
    int port,
    std::string_view method,
    std::string_view path,
    std::string_view body = "",
    std::string_view content_type = "application/json") {
  const int fd = connect_loopback(port);
  std::string req = std::string(method) + " " + std::string(path) +
      " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n";
  if (!body.empty() || method == "POST") {
    req += "Content-Type: " + std::string(content_type) + "\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "Connection: close\r\n\r\n";
  req.append(body.data(), body.size());
  send_all_or_throw(fd, req);
  ClientResponse resp = read_http_response(fd);
  ::close(fd);
  return resp;
}

ClientResponse http_get(int port, std::string_view path) {
  return http_request(port, "GET", path);
}

ClientResponse
http_post_json(int port, std::string_view path, const nlohmann::json& payload) {
  return http_request(port, "POST", path, payload.dump());
}

int open_pcm_stream(
    int port,
    std::string_view input,
    int recv_buffer_bytes = 0) {
  const std::string body =
      nlohmann::json{
          {"model", "phonon-test"},
          {"input", input},
          {"voice", "default"},
          {"response_format", "pcm"},
      }
          .dump();
  const int fd = connect_loopback(port, recv_buffer_bytes);
  send_all_or_throw(
      fd,
      "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Content-Type: application/json\r\nContent-Length: " +
          std::to_string(body.size()) + "\r\n\r\n" + body);
  char first_byte = 0;
  EXPECT_EQ(::recv(fd, &first_byte, 1, 0), 1);
  return fd;
}

std::vector<int16_t> unpack_s16le(std::span<const uint8_t> bytes) {
  EXPECT_EQ(bytes.size() % 2, 0u);
  std::vector<int16_t> samples(bytes.size() / 2);
  for (size_t i = 0; i < samples.size(); ++i) {
    const uint16_t lo = bytes[2 * i];
    const uint16_t hi = bytes[2 * i + 1];
    samples[i] = static_cast<int16_t>(lo | (hi << 8));
  }
  return samples;
}

uint16_t read_u16_le(std::span<const uint8_t> data, size_t offset) {
  return static_cast<uint16_t>(data[offset]) |
      static_cast<uint16_t>(static_cast<uint16_t>(data[offset + 1]) << 8);
}

uint32_t read_u32_le(std::span<const uint8_t> data, size_t offset) {
  return static_cast<uint32_t>(data[offset]) |
      (static_cast<uint32_t>(data[offset + 1]) << 8) |
      (static_cast<uint32_t>(data[offset + 2]) << 16) |
      (static_cast<uint32_t>(data[offset + 3]) << 24);
}

struct RunningServer {
  std::unique_ptr<AudioWorkerClient> worker;
  std::unique_ptr<AudioServer> server;
  int port = 0;

  RunningServer() = default;
  RunningServer(RunningServer&&) = default;
  RunningServer& operator=(RunningServer&&) = default;

  ~RunningServer() {
    if (server) {
      server->stop();
    }
    if (worker) {
      worker->close();
    }
  }
};

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
RunningServer start_test_server(
    bool supports_temperature = true,
    bool allow_openai_voice_aliases = false,
    size_t max_input_chars = 4096,
    double cancel_grace_s = 5.0,
    std::vector<std::string> extra_worker_args = {}) {
  std::vector<std::string> cmd = mock_worker_cmd();
  if (supports_temperature) {
    cmd.push_back("--supports-temperature");
  }
  cmd.insert(cmd.end(), extra_worker_args.begin(), extra_worker_args.end());

  RunningServer rs;
  rs.worker = spawn_audio_worker(cmd, cancel_grace_s);
  AudioServerConfig cfg{
      .model_id = "phonon-test",
      .max_input_chars = max_input_chars,
      .allow_openai_voice_aliases = allow_openai_voice_aliases,
      .host = "127.0.0.1",
      .port = 0,
  };
  rs.server = std::make_unique<AudioServer>(*rs.worker, std::move(cfg));
  rs.server->start_background();
  rs.port = rs.server->bound_port();
  return rs;
}
#endif

TEST(ProtocolUnitTest, BuildWavHeaderAndPayload) {
  const std::vector<uint8_t> pcm = {0x00, 0x00, 0xFF, 0x7F};
  const std::vector<uint8_t> wav = build_wav(16000, pcm);
  ASSERT_EQ(wav.size(), 48u);
  EXPECT_EQ(std::string(wav.begin(), wav.begin() + 4), "RIFF");
  EXPECT_EQ(read_u32_le(wav, 4), 40u);
  EXPECT_EQ(std::string(wav.begin() + 8, wav.begin() + 16), "WAVEfmt ");
  EXPECT_EQ(read_u32_le(wav, 16), 16u);
  EXPECT_EQ(read_u16_le(wav, 20), 1u);
  EXPECT_EQ(read_u16_le(wav, 22), 1u);
  EXPECT_EQ(read_u32_le(wav, 24), 16000u);
  EXPECT_EQ(read_u32_le(wav, 28), 32000u);
  EXPECT_EQ(read_u16_le(wav, 32), 2u);
  EXPECT_EQ(read_u16_le(wav, 34), 16u);
  EXPECT_EQ(std::string(wav.begin() + 36, wav.begin() + 40), "data");
  EXPECT_EQ(read_u32_le(wav, 40), 4u);
  EXPECT_EQ(std::vector<uint8_t>(wav.begin() + 44, wav.end()), pcm);
}

TEST(ProtocolUnitTest, NonFiniteSpeedAndTemperatureRejected) {
  const WorkerCapabilities caps{
      .task = "tts",
      .model = "mock",
      .sample_rate = 24000,
      .voices = {"default"},
      .input_kind = "text",
      .supports_temperature = true,
      .supports_speed = true,
      .supports_cancel = true,
  };

  SpeechRequest req;
  req.model = "m";
  req.input = "hi";
  req.voice = "default";
  req.speed = std::numeric_limits<double>::quiet_NaN();
  try {
    (void)validate_speech_request(req, "m", caps, 100, false);
    FAIL() << "Expected ApiError";
  } catch (const ApiError& err) {
    EXPECT_EQ(err.status(), 400);
    EXPECT_EQ(err.code(), "invalid_value");
  }

  req.speed = 0.0;
  try {
    (void)validate_speech_request(req, "m", caps, 100, false);
    FAIL() << "Expected ApiError";
  } catch (const ApiError& err) {
    EXPECT_EQ(err.status(), 400);
    EXPECT_EQ(err.code(), "invalid_value");
  }

  req.speed = std::nullopt;
  req.temperature = std::numeric_limits<double>::infinity();
  try {
    (void)validate_speech_request(req, "m", caps, 100, false);
    FAIL() << "Expected ApiError";
  } catch (const ApiError& err) {
    EXPECT_EQ(err.status(), 400);
    EXPECT_EQ(err.code(), "invalid_value");
  }
}

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
TEST(AudioServerContractTest, HealthAndModels) {
  auto rs = start_test_server();

  const auto health = http_get(rs.port, "/health");
  EXPECT_EQ(health.status, 200);
  EXPECT_EQ(health.json(), (nlohmann::json{{"status", "ok"}}));

  const auto models = http_get(rs.port, "/v1/models");
  EXPECT_EQ(models.status, 200);
  const auto body = models.json();
  EXPECT_EQ(body.at("object"), "list");
  ASSERT_EQ(body.at("data").size(), 1u);
  const auto& card = body.at("data").at(0);
  EXPECT_EQ(card.at("id"), "phonon-test");
  EXPECT_EQ(card.at("object"), "model");
  EXPECT_EQ(card.at("owned_by"), "executorch");
  EXPECT_TRUE(card.at("created").is_number_integer());
  EXPECT_EQ(card.at("task"), "tts");
  EXPECT_EQ(card.at("sample_rate"), 24000);
  EXPECT_EQ(card.at("voices"), nlohmann::json::array());
  EXPECT_EQ(card.at("languages"), nlohmann::json::array());
  EXPECT_TRUE(card.at("supports_temperature").get<bool>());
  EXPECT_FALSE(card.at("supports_speed").get<bool>());
  EXPECT_FALSE(card.at("normalizes_text").get<bool>());

  rs.worker->close();
  const auto down = http_get(rs.port, "/health");
  EXPECT_EQ(down.status, 503);
  EXPECT_EQ(down.json(), (nlohmann::json{{"status", "unavailable"}}));
}

TEST(AudioServerContractTest, WavDefaultAndExactSamplesAndTruncatedStatus) {
  auto rs = start_test_server();

  const auto resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "Hello."},
          {"voice", "default"},
          {"user", "tester"},
          {"metadata", {{"trace", "1"}}},
      });
  ASSERT_EQ(resp.status, 200);
  EXPECT_EQ(resp.headers.at("content-type"), "audio/wav");
  EXPECT_EQ(resp.headers.at("x-sample-rate"), "24000");
  EXPECT_EQ(resp.headers.at("x-executorch-tts-status"), "complete");

  ASSERT_GT(resp.body.size(), 44u);
  EXPECT_EQ(std::string(resp.body.begin(), resp.body.begin() + 4), "RIFF");
  EXPECT_EQ(
      std::string(resp.body.begin() + 8, resp.body.begin() + 16), "WAVEfmt ");
  EXPECT_EQ(read_u16_le(resp.body, 22), 1u);
  EXPECT_EQ(read_u16_le(resp.body, 34), 16u);
  EXPECT_EQ(read_u32_le(resp.body, 24), 24000u);
  const uint32_t data_bytes = read_u32_le(resp.body, 40);
  ASSERT_EQ(resp.body.size() - data_bytes, 44u);

  const std::vector<int16_t> expected = {0, 16384, 32767, -32767, -16384};
  EXPECT_EQ(
      unpack_s16le(std::span<const uint8_t>(resp.body).subspan(44)), expected);

  const auto trunc = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "TRUNCATE"},
          {"voice", "default"},
          {"response_format", "wav"},
      });
  EXPECT_EQ(trunc.status, 200);
  EXPECT_EQ(trunc.headers.at("x-executorch-tts-status"), "truncated");
}

TEST(AudioServerContractTest, PcmStreamingAndEarlyError) {
  auto rs = start_test_server();

  const auto resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "Stream me."},
          {"voice", "default"},
          {"response_format", "pcm"},
          {"temperature", 0.25},
          {"seed", 7},
      });
  ASSERT_EQ(resp.status, 200);
  EXPECT_TRUE(resp.chunked_complete);
  EXPECT_EQ(resp.headers.at("content-type"), "audio/pcm");
  EXPECT_EQ(resp.headers.at("x-sample-rate"), "24000");
  const std::vector<int16_t> expected = {0, 16384, 32767, -32767, -16384};
  EXPECT_EQ(unpack_s16le(resp.body), expected);

  const auto err = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "EARLY_ERROR"},
          {"voice", "default"},
          {"response_format", "pcm"},
      });
  EXPECT_EQ(err.status, 500);
  EXPECT_EQ(err.json().at("error").at("type"), "server_error");
  EXPECT_EQ(err.json().at("error").at("code"), "non_finite_output");

  const auto invalid_arg = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "INVALID_ARG_ERROR"},
          {"voice", "default"},
          {"response_format", "pcm"},
      });
  EXPECT_EQ(invalid_arg.status, 400);
  EXPECT_EQ(invalid_arg.json().at("error").at("type"), "invalid_request_error");
  EXPECT_EQ(invalid_arg.json().at("error").at("code"), "invalid_value");

  const auto empty = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "EMPTY_DONE"},
          {"voice", "default"},
          {"response_format", "pcm"},
      });
  EXPECT_EQ(empty.status, 200);
  EXPECT_TRUE(empty.chunked_complete);
  EXPECT_TRUE(empty.body.empty());

  EXPECT_EQ(http_get(rs.port, "/health").status, 200);
}

TEST(AudioServerContractTest, MidStreamErrorAbortsChunkedStream) {
  auto rs = start_test_server();

  const auto resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "MID_STREAM_ERROR"},
          {"voice", "default"},
          {"response_format", "pcm"},
      });
  EXPECT_EQ(resp.status, 200);
  EXPECT_FALSE(resp.chunked_complete);
  EXPECT_EQ(unpack_s16le(resp.body), (std::vector<int16_t>{1000, -1000}));

  EXPECT_EQ(http_get(rs.port, "/health").status, 200);
}

TEST(AudioServerContractTest, StrictValidation422And404And400) {
  auto rs = start_test_server(
      /*supports_temperature=*/false,
      /*allow_openai_voice_aliases=*/false,
      /*max_input_chars=*/16);
  EXPECT_FALSE(http_get(rs.port, "/v1/models")
                   .json()
                   .at("data")
                   .at(0)
                   .at("supports_temperature")
                   .get<bool>());

  const std::vector<nlohmann::json> bad_422 = {
      {{"model", "phonon-test"}, {"input", ""}, {"voice", "default"}},
      {{"model", "phonon-test"},
       {"input", "hi"},
       {"voice", "default"},
       {"seed", 1.5}},
      {{"model", "phonon-test"},
       {"input", "hi"},
       {"voice", "default"},
       {"seed", true}},
      {{"model", "phonon-test"},
       {"input", "hi"},
       {"voice", "default"},
       {"temperature", true}},
      {{"model", "phonon-test"},
       {"input", "hi"},
       {"voice", "default"},
       {"unknown_field", 1}},
      {{"model", "phonon-test"},
       {"input", "hi"},
       {"voice", "default"},
       {"language", 123}},
      {{"model", "phonon-test"},
       {"input", "hi"},
       {"voice", "default"},
       {"normalize_text", "no"}},
      {{"model", 123}, {"input", "hi"}, {"voice", "default"}},
      {{"model", "phonon-test"}, {"input", "hi"}},
      nlohmann::json::array({1, 2, 3}),
  };
  for (const auto& payload : bad_422) {
    const auto resp = http_post_json(rs.port, "/v1/audio/speech", payload);
    EXPECT_EQ(resp.status, 422) << payload.dump();
    const auto err = resp.json().at("error");
    EXPECT_EQ(err.at("type"), "invalid_request_error") << payload.dump();
    EXPECT_EQ(err.at("code"), "invalid_value") << payload.dump();
  }

  const auto bad_json =
      http_request(rs.port, "POST", "/v1/audio/speech", "{not json");
  EXPECT_EQ(bad_json.status, 422);
  EXPECT_EQ(bad_json.json().at("error").at("code"), "invalid_value");

  const auto ok_defaults = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "hi"},
          {"voice", "default"},
          {"speed", 1.0},
          {"language", nullptr},
          {"normalize_text", nullptr},
          {"response_format", nullptr},
          {"stream_format", nullptr},
          {"instructions", nullptr},
          {"temperature", nullptr},
          {"seed", nullptr},
      });
  EXPECT_EQ(ok_defaults.status, 200);
  EXPECT_EQ(ok_defaults.headers.at("content-type"), "audio/wav");

  const auto missing = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "other"}, {"input", "hi"}, {"voice", "default"}});
  EXPECT_EQ(missing.status, 404);
  EXPECT_EQ(missing.json().at("error").at("code"), "model_not_found");

  const auto too_long = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"},
       {"input", std::string(17, 'x')},
       {"voice", "default"}});
  EXPECT_EQ(too_long.status, 400);
  EXPECT_EQ(too_long.json().at("error").at("code"), "input_too_long");

  const std::vector<nlohmann::json> unsupported = {
      {{"response_format", "mp3"}},
      {{"response_format", "opus"}},
      {{"response_format", "aac"}},
      {{"response_format", "flac"}},
      {{"stream_format", "sse"}},
      {{"speed", 1.25}},
      {{"language", "en"}},
      {{"instructions", "speak softly"}},
      {{"temperature", 0.5}},
  };
  for (const auto& extra : unsupported) {
    nlohmann::json payload = {
        {"model", "phonon-test"},
        {"input", "hi"},
        {"voice", "default"},
    };
    payload.update(extra);
    const auto resp = http_post_json(rs.port, "/v1/audio/speech", payload);
    EXPECT_EQ(resp.status, 400) << extra.dump();
    EXPECT_EQ(resp.json().at("error").at("code"), "unsupported_parameter")
        << extra.dump();
  }

  const std::vector<nlohmann::json> invalid_400 = {
      {{"voice", "alloy"}},
      {{"response_format", "ogg"}},
      {{"stream_format", "binary"}},
      {{"seed", -1}},
      {{"speed", 0}},
  };
  for (const auto& extra : invalid_400) {
    nlohmann::json payload = {
        {"model", "phonon-test"},
        {"input", "hi"},
        {"voice", "default"},
    };
    payload.update(extra);
    const auto resp = http_post_json(rs.port, "/v1/audio/speech", payload);
    EXPECT_EQ(resp.status, 400) << extra.dump();
    EXPECT_EQ(resp.json().at("error").at("code"), "invalid_value")
        << extra.dump();
  }
}

TEST(AudioServerContractTest, VoiceAliasesOptInAndNegativeTemperature) {
  auto rs = start_test_server(
      /*supports_temperature=*/true,
      /*allow_openai_voice_aliases=*/true);

  const auto ok = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "hi"}, {"voice", "alloy"}});
  EXPECT_EQ(ok.status, 200);

  const auto neg_temp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "hi"},
          {"voice", "default"},
          {"temperature", -0.1},
      });
  EXPECT_EQ(neg_temp.status, 400);
  EXPECT_EQ(neg_temp.json().at("error").at("code"), "invalid_value");
}

TEST(AudioServerContractTest, ReportsAndForwardsModelOptions) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() /
      ("et_cpp_audio_srv_test_" + std::to_string(::getpid()) + "_caps");
  fs::create_directories(tmp_dir);
  const fs::path recorded = tmp_dir / "req.json";

  auto read_recorded = [&]() {
    std::ifstream ifs(recorded);
    return nlohmann::json::parse(ifs);
  };

  auto rs = start_test_server(
      /*supports_temperature=*/true,
      /*allow_openai_voice_aliases=*/true,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/5.0,
      {"--voices=alba,marius",
       R"(--missing-voices={"anna":"voice-anna.safetensors"})",
       "--languages=en,fr",
       "--supports-speed",
       "--normalizes-text",
       "--record-request=" + recorded.string()});

  const auto card = http_get(rs.port, "/v1/models").json().at("data").at(0);
  EXPECT_EQ(card.at("voices"), nlohmann::json::array({"alba", "marius"}));
  EXPECT_EQ(card.at("languages"), nlohmann::json::array({"en", "fr"}));
  EXPECT_TRUE(card.at("supports_speed").get<bool>());
  EXPECT_TRUE(card.at("normalizes_text").get<bool>());

  const auto def_resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "Hello."}, {"voice", "default"}});
  ASSERT_EQ(def_resp.status, 200);
  const auto def_req = read_recorded();
  EXPECT_TRUE(def_req.at("voice").is_null());
  EXPECT_TRUE(def_req.at("language").is_null());
  EXPECT_TRUE(def_req.at("speed").is_null());
  EXPECT_TRUE(def_req.at("normalize_text").get<bool>());

  const auto unit_speed_resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "Normal speed."},
          {"voice", "alba"},
          {"speed", 1.0},
      });
  ASSERT_EQ(unit_speed_resp.status, 200);
  const auto unit_speed_req = read_recorded();
  EXPECT_EQ(unit_speed_req.at("voice"), "alba");
  EXPECT_DOUBLE_EQ(unit_speed_req.at("speed").get<double>(), 1.0);

  const auto explicit_resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "Bonjour."},
          {"voice", "marius"},
          {"language", "fr"},
          {"speed", 1.25},
          {"normalize_text", false},
      });
  ASSERT_EQ(explicit_resp.status, 200);
  const auto explicit_req = read_recorded();
  EXPECT_EQ(explicit_req.at("voice"), "marius");
  EXPECT_EQ(explicit_req.at("language"), "fr");
  EXPECT_DOUBLE_EQ(explicit_req.at("speed").get<double>(), 1.25);
  EXPECT_FALSE(explicit_req.at("normalize_text").get<bool>());

  const auto alias_resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "Alias."}, {"voice", "alloy"}});
  ASSERT_EQ(alias_resp.status, 200);
  EXPECT_TRUE(read_recorded().at("voice").is_null());

  const auto bad_voice = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "Unknown."}, {"voice", "javert"}});
  EXPECT_EQ(bad_voice.status, 400);
  EXPECT_EQ(bad_voice.json().at("error").at("code"), "invalid_value");

  const auto missing_voice = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "Missing."}, {"voice", "anna"}});
  EXPECT_EQ(missing_voice.status, 400);
  EXPECT_EQ(missing_voice.json().at("error").at("code"), "invalid_value");
  EXPECT_EQ(
      missing_voice.json().at("error").at("message"),
      "Voice 'anna' isn't installed. Add voice-anna.safetensors to the model "
      "directory.");

  const auto bad_lang = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "Hallo."},
          {"voice", "alba"},
          {"language", "de"},
      });
  EXPECT_EQ(bad_lang.status, 400);
  EXPECT_EQ(bad_lang.json().at("error").at("code"), "invalid_value");

  for (const double speed : {0.25, 4.0}) {
    const auto resp = http_post_json(
        rs.port,
        "/v1/audio/speech",
        {
            {"model", "phonon-test"},
            {"input", "Slowest and fastest."},
            {"voice", "alba"},
            {"speed", speed},
        });
    ASSERT_EQ(resp.status, 200);
    EXPECT_EQ(read_recorded().at("speed").get<double>(), speed);
  }
  EXPECT_EQ(http_get(rs.port, "/health").status, 200);

  fs::remove_all(tmp_dir);
}

TEST(AudioServerContractTest, OpenAiAliasMatchesLiteralDefaultVoice) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() /
      ("et_cpp_audio_srv_test_" + std::to_string(::getpid()) + "_litdef");
  fs::create_directories(tmp_dir);
  const fs::path recorded = tmp_dir / "req.json";

  auto rs = start_test_server(
      /*supports_temperature=*/true,
      /*allow_openai_voice_aliases=*/true,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/5.0,
      {"--voices=alba,default", "--record-request=" + recorded.string()});

  const auto resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "Alias."}, {"voice", "alloy"}});
  ASSERT_EQ(resp.status, 200);
  std::ifstream ifs(recorded);
  EXPECT_EQ(nlohmann::json::parse(ifs).at("voice"), "default");

  fs::remove_all(tmp_dir);
}

TEST(
    AudioServerContractTest,
    NoChoiceModelForwardsNullVoiceAndOmitsDefaultSpeed) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() /
      ("et_cpp_audio_srv_test_" + std::to_string(::getpid()) + "_nochoice");
  fs::create_directories(tmp_dir);
  const fs::path recorded = tmp_dir / "req.json";

  auto rs = start_test_server(
      /*supports_temperature=*/true,
      /*allow_openai_voice_aliases=*/false,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/5.0,
      {"--record-request=" + recorded.string()});

  const auto resp = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "Hello."},
          {"voice", "default"},
          {"speed", 1.0},
      });
  ASSERT_EQ(resp.status, 200);
  std::ifstream ifs(recorded);
  const auto req = nlohmann::json::parse(ifs);
  EXPECT_TRUE(req.at("voice").is_null());
  EXPECT_TRUE(req.at("language").is_null());
  EXPECT_TRUE(req.at("speed").is_null());

  fs::remove_all(tmp_dir);
}

TEST(AudioServerContractTest, PhonemeChunksAndNonTtsFailStartupPreflight) {
  auto phoneme_worker =
      spawn_audio_worker(mock_worker_cmd({"--input-kind=phoneme_chunks"}));
  try {
    AudioServerConfig cfg{.model_id = "kokoro-test", .port = 0};
    AudioServer server(*phoneme_worker, cfg);
    FAIL() << "Expected preflight RuntimeError for phoneme_chunks";
  } catch (const std::runtime_error& err) {
    EXPECT_NE(std::string(err.what()).find("phoneme_chunks"), std::string::npos)
        << err.what();
  }
  phoneme_worker->close();

  auto bad_worker = spawn_audio_worker(mock_worker_cmd({"--task=embeddings"}));
  try {
    AudioServerConfig cfg{.model_id = "embed-test", .port = 0};
    AudioServer server(*bad_worker, cfg);
    FAIL() << "Expected preflight RuntimeError for task=embeddings";
  } catch (const std::runtime_error& err) {
    EXPECT_NE(std::string(err.what()).find("embeddings"), std::string::npos)
        << err.what();
  }
  bad_worker->close();
}

TEST(AudioServerContractTest, KeepAliveExpectContinueChunkedRequestAndRouting) {
  auto rs = start_test_server();

  const int fd = connect_loopback(rs.port);
  const std::string req1 =
      "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n";
  const std::string req2 =
      "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  send_all_or_throw(fd, req1);
  send_all_or_throw(fd, req2);

  std::string raw;
  std::array<char, 4096> buf{};
  while (true) {
    const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n <= 0) {
      break;
    }
    raw.append(buf.data(), static_cast<size_t>(n));
  }
  ::close(fd);
  EXPECT_NE(raw.find("{\"status\":\"ok\"}"), std::string::npos);
  EXPECT_NE(raw.find("\"phonon-test\""), std::string::npos);

  const int cfd = connect_loopback(rs.port);
  const std::string body =
      nlohmann::json{
          {"model", "phonon-test"},
          {"input", "Hello."},
          {"voice", "default"},
          {"response_format", "pcm"},
      }
          .dump();
  char hex_len[32];
  std::snprintf(hex_len, sizeof(hex_len), "%zx", body.size());
  const std::string expect_head =
      "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n"
      "Expect: 100-continue\r\nConnection: close\r\n\r\n";
  send_all_or_throw(cfd, expect_head);

  std::string cont;
  while (cont.find("\r\n\r\n") == std::string::npos) {
    const ssize_t n = ::recv(cfd, buf.data(), buf.size(), 0);
    ASSERT_GT(n, 0);
    cont.append(buf.data(), static_cast<size_t>(n));
  }
  EXPECT_NE(cont.find("100 Continue"), std::string::npos);
  send_all_or_throw(
      cfd, std::string(hex_len) + "\r\n" + body + "\r\n0\r\n\r\n");
  const ClientResponse cresp = read_http_response(cfd);
  ::close(cfd);
  EXPECT_EQ(cresp.status, 200);
  EXPECT_EQ(cresp.body.size(), 10u);

  EXPECT_EQ(http_get(rs.port, "/unknown").status, 404);
  EXPECT_EQ(http_request(rs.port, "POST", "/health").status, 405);
  EXPECT_TRUE(http_request(rs.port, "HEAD", "/health").body.empty());
  EXPECT_EQ(http_get(rs.port, "/v1/audio/speech").status, 405);
}

TEST(AudioServerContractTest, WorkerProtocolErrorsMarkUnhealthy) {
  for (const char* trigger : {"BAD_BASE64", "BAD_JSON", "CRASH_MID_REQUEST"}) {
    auto rs = start_test_server();
    const auto resp = http_post_json(
        rs.port,
        "/v1/audio/speech",
        {
            {"model", "phonon-test"},
            {"input", trigger},
            {"voice", "default"},
            {"response_format", "pcm"},
        });
    EXPECT_EQ(resp.status, 500) << trigger;
    EXPECT_EQ(http_get(rs.port, "/health").status, 503) << trigger;
  }
}

TEST(
    AudioStreamDisconnectTest,
    TcpDisconnectTriggersPosixFifoCancelAndStaysHealthy) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() /
      ("et_cpp_audio_srv_test_" + std::to_string(::getpid()) + "_pcm");
  fs::create_directories(tmp_dir);
  const fs::path marker = tmp_dir / "cancel.json";
  fs::remove(marker);

  auto rs = start_test_server(
      /*supports_temperature=*/false,
      /*allow_openai_voice_aliases=*/false,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/2.0,
      {"--marker=" + marker.string()});

  const std::string body =
      nlohmann::json{
          {"model", "phonon-test"},
          {"input", "WAIT_CANCEL"},
          {"voice", "default"},
          {"response_format", "pcm"},
      }
          .dump();
  const std::string raw_req =
      "POST /v1/audio/speech HTTP/1.1\r\n"
      "Host: 127.0.0.1:" +
      std::to_string(rs.port) +
      "\r\nContent-Type: application/json\r\n"
      "Content-Length: " +
      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;

  const int sock = connect_loopback(rs.port);
  send_all_or_throw(sock, raw_req);

  std::string received;
  std::array<char, 4096> buf{};
  while (true) {
    const size_t sep = received.find("\r\n\r\n");
    if (sep != std::string::npos && received.size() - (sep + 4) >= 4) {
      break;
    }
    const ssize_t n = ::recv(sock, buf.data(), buf.size(), 0);
    ASSERT_GT(n, 0) << "stream closed before first PCM chunk";
    received.append(buf.data(), static_cast<size_t>(n));
  }
  ::shutdown(sock, SHUT_RDWR);
  ::close(sock);

  nlohmann::json observed;
  const bool got_marker = wait_until([&]() -> bool {
    if (!fs::exists(marker)) {
      return false;
    }
    std::ifstream ifs(marker);
    std::string text(
        (std::istreambuf_iterator<char>(ifs)),
        std::istreambuf_iterator<char>());
    const auto parsed = nlohmann::json::parse(text, nullptr, false);
    if (parsed.is_discarded() || !parsed.contains("cancel_id") ||
        parsed.at("cancel_id").is_null()) {
      return false;
    }
    observed = parsed;
    return true;
  });
  ASSERT_TRUE(got_marker) << "worker did not receive cancel ID";
  EXPECT_EQ(observed.at("cancel_id"), observed.at("request_id"));
  EXPECT_GT(observed.at("request_id").get<uint64_t>(), 0u);

  const auto health = http_get(rs.port, "/health");
  EXPECT_EQ(health.status, 200);

  const auto follow_up = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "After cancel."},
          {"voice", "default"},
          {"response_format", "pcm"},
      });
  EXPECT_EQ(follow_up.status, 200);
  EXPECT_EQ(follow_up.body.size(), 10u);

  fs::remove_all(tmp_dir);
}

TEST(
    AudioStreamDisconnectTest,
    BufferedWavDisconnectTriggersPosixFifoCancelAndStaysHealthy) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() /
      ("et_cpp_audio_srv_test_" + std::to_string(::getpid()) + "_wav");
  fs::create_directories(tmp_dir);
  const fs::path marker = tmp_dir / "cancel.json";
  fs::remove(marker);

  auto rs = start_test_server(
      /*supports_temperature=*/false,
      /*allow_openai_voice_aliases=*/false,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/2.0,
      {"--marker=" + marker.string()});

  const std::string body =
      nlohmann::json{
          {"model", "phonon-test"},
          {"input", "WAIT_CANCEL"},
          {"voice", "default"},
          {"response_format", "wav"},
      }
          .dump();
  const std::string raw_req =
      "POST /v1/audio/speech HTTP/1.1\r\n"
      "Host: 127.0.0.1:" +
      std::to_string(rs.port) +
      "\r\nContent-Type: application/json\r\n"
      "Content-Length: " +
      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;

  const int sock = connect_loopback(rs.port);
  send_all_or_throw(sock, raw_req);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  ::shutdown(sock, SHUT_RDWR);
  ::close(sock);

  nlohmann::json observed;
  const bool got_marker = wait_until([&]() -> bool {
    if (!fs::exists(marker)) {
      return false;
    }
    std::ifstream ifs(marker);
    std::string text(
        (std::istreambuf_iterator<char>(ifs)),
        std::istreambuf_iterator<char>());
    const auto parsed = nlohmann::json::parse(text, nullptr, false);
    if (parsed.is_discarded() || !parsed.contains("cancel_id") ||
        parsed.at("cancel_id").is_null()) {
      return false;
    }
    observed = parsed;
    return true;
  });
  ASSERT_TRUE(got_marker) << "worker did not receive cancel ID for WAV";
  EXPECT_EQ(observed.at("cancel_id"), observed.at("request_id"));

  EXPECT_EQ(http_get(rs.port, "/health").status, 200);
  const auto follow_up = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {
          {"model", "phonon-test"},
          {"input", "After wav cancel."},
          {"voice", "default"},
          {"response_format", "wav"},
      });
  EXPECT_EQ(follow_up.status, 200);
  EXPECT_EQ(follow_up.body.size(), 54u);

  fs::remove_all(tmp_dir);
}

TEST(AudioStreamDisconnectTest, StalledClientDoesNotBlockOtherRequests) {
  auto rs = start_test_server();
  const int stalled =
      open_pcm_stream(rs.port, "LARGE_AUDIO", /*recv_buffer_bytes=*/4096);

  const auto other = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "Hi."}, {"voice", "default"}});
  EXPECT_EQ(other.status, 200);
  ::close(stalled);
  EXPECT_EQ(http_get(rs.port, "/health").status, 200);
}

TEST(AudioStreamDisconnectTest, WorkerWithoutCancelFinishesAfterDisconnect) {
  auto rs = start_test_server(
      /*supports_temperature=*/false,
      /*allow_openai_voice_aliases=*/false,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/0.1,
      {"--no-cancel"});
  ::close(open_pcm_stream(rs.port, "SLOW"));

  const auto follow_up = http_post_json(
      rs.port,
      "/v1/audio/speech",
      {{"model", "phonon-test"}, {"input", "Hi."}, {"voice", "default"}});
  EXPECT_EQ(follow_up.status, 200);
  EXPECT_EQ(http_get(rs.port, "/health").status, 200);
}

TEST(AudioStreamDisconnectTest, StopDoesNotWaitForStalledClientOrStuckWorker) {
  for (const char* input : {"LARGE_AUDIO", "IGNORE_CANCEL"}) {
    auto rs = start_test_server(
        /*supports_temperature=*/false,
        /*allow_openai_voice_aliases=*/false,
        /*max_input_chars=*/4096,
        /*cancel_grace_s=*/0.2);
    const int client =
        open_pcm_stream(rs.port, input, /*recv_buffer_bytes=*/4096);

    auto stopped = std::async(std::launch::async, [&]() { rs.server->stop(); });
    EXPECT_EQ(
        stopped.wait_for(std::chrono::seconds(10)), std::future_status::ready)
        << input;
    ::close(client);
  }
}

TEST(AudioStreamDisconnectTest, StopTerminatesBusyWorkerWithoutCancel) {
  auto rs = start_test_server(
      /*supports_temperature=*/false,
      /*allow_openai_voice_aliases=*/false,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/0.2,
      {"--no-cancel"});
  const int sock = open_pcm_stream(rs.port, "IGNORE_CANCEL");

  const auto start = std::chrono::steady_clock::now();
  rs.server->stop();
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
  EXPECT_FALSE(rs.worker->healthy());
  ::close(sock);
}

TEST(AudioStreamDisconnectTest, CloseDoesNotWaitForStuckWorker) {
  for (const auto& extra_args :
       std::vector<std::vector<std::string>>{{}, {"--no-cancel"}}) {
    auto rs = start_test_server(
        /*supports_temperature=*/false,
        /*allow_openai_voice_aliases=*/false,
        /*max_input_chars=*/4096,
        /*cancel_grace_s=*/0.2,
        extra_args);
    const int client = open_pcm_stream(rs.port, "IGNORE_CANCEL");

    const auto start = std::chrono::steady_clock::now();
    rs.worker->close();
    EXPECT_LT(
        std::chrono::steady_clock::now() - start, std::chrono::seconds(10));
    ::close(client);
  }
}

TEST(AudioStreamDisconnectTest, UnresponsiveWorkerTerminatedAfterCancelGrace) {
  auto rs = start_test_server(
      /*supports_temperature=*/false,
      /*allow_openai_voice_aliases=*/false,
      /*max_input_chars=*/4096,
      /*cancel_grace_s=*/0.2);

  const std::string body =
      nlohmann::json{
          {"model", "phonon-test"},
          {"input", "IGNORE_CANCEL"},
          {"voice", "default"},
          {"response_format", "pcm"},
      }
          .dump();
  const std::string raw_req =
      "POST /v1/audio/speech HTTP/1.1\r\n"
      "Host: 127.0.0.1:" +
      std::to_string(rs.port) +
      "\r\nContent-Type: application/json\r\n"
      "Content-Length: " +
      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;

  const int sock = connect_loopback(rs.port);
  send_all_or_throw(sock, raw_req);

  std::string received;
  std::array<char, 4096> buf{};
  while (true) {
    const size_t sep = received.find("\r\n\r\n");
    if (sep != std::string::npos && received.size() - (sep + 4) >= 4) {
      break;
    }
    const ssize_t n = ::recv(sock, buf.data(), buf.size(), 0);
    ASSERT_GT(n, 0);
    received.append(buf.data(), static_cast<size_t>(n));
  }
  ::shutdown(sock, SHUT_RDWR);
  ::close(sock);

  ASSERT_TRUE(wait_until(
      [&]() { return !rs.worker->healthy(); }, std::chrono::milliseconds(5000)))
      << "unresponsive worker was not terminated";

  const auto health = http_get(rs.port, "/health");
  EXPECT_EQ(health.status, 503);
}
#endif

#ifdef EXECUTORCH_AUDIO_SERVER_TEST_WORKER_LOOP
struct InProcessFakeSession final : TtsSession {
  using Fn = std::function<TtsStatus(const TtsInput&, const AudioCallback&)>;
  explicit InProcessFakeSession(Fn f) : fn(std::move(f)) {}
  TtsStatus synthesize(const TtsInput& in, const AudioCallback& cb) override {
    return fn(in, cb);
  }
  Fn fn;
};

std::unique_ptr<AudioWorkerClient> start_fake_thread_worker(
    InProcessFakeSession::Fn handler,
    std::shared_ptr<std::atomic<bool>> exited = nullptr,
    double cancel_grace_s = 2.0) {
  return start_in_process_audio_worker(
      [handler = std::move(handler), exited = std::move(exited)](
          std::istream& in, std::ostream& out, int control_read_fd) mutable {
        AudioCancellationController controller(control_read_fd);
        InProcessFakeSession session(std::move(handler));
        run_audio_worker_stdio_loop(
            {"inproc-tts", 16000},
            {.input = TtsCapabilities::Input::kText, .voices = {"alba"}},
            session,
            /*normalizes_text=*/false,
            in,
            out,
            &controller);
        if (exited != nullptr) {
          exited->store(true, std::memory_order_release);
        }
      },
      cancel_grace_s);
}

TEST(InProcessThreadWorkerTest, NormalRequestAndCleanClose) {
  auto exited = std::make_shared<std::atomic<bool>>(false);
  auto worker = start_fake_thread_worker(
      [](const TtsInput&, const AudioCallback& on_audio) {
        const std::array<float, 3> chunk{0.0f, 0.5f, -0.5f};
        return on_audio(chunk) ? TtsStatus::kComplete : TtsStatus::kStopped;
      },
      exited);
  AudioServer server(
      *worker, {.model_id = "ios-tts", .host = "127.0.0.1", .port = 0});
  server.start_background();
  const int port = server.bound_port();
  const std::vector<int16_t> expected = {0, 16384, -16384};

  EXPECT_EQ(http_get(port, "/health").status, 200);
  const auto wav = http_post_json(
      port,
      "/v1/audio/speech",
      {{"model", "ios-tts"}, {"input", "Hi."}, {"voice", "alba"}});
  ASSERT_EQ(wav.status, 200);
  EXPECT_EQ(
      unpack_s16le(std::span<const uint8_t>(wav.body).subspan(44)), expected);
  const auto pcm = http_post_json(
      port,
      "/v1/audio/speech",
      {{"model", "ios-tts"},
       {"input", "Hi."},
       {"voice", "default"},
       {"response_format", "pcm"}});
  ASSERT_EQ(pcm.status, 200);
  EXPECT_EQ(unpack_s16le(pcm.body), expected);

  server.stop();
  worker->close();
  EXPECT_TRUE(exited->load(std::memory_order_acquire));
}

TEST(InProcessThreadWorkerTest, CancelKeepsWorkerHealthy) {
  auto saw_stop = std::make_shared<std::atomic<bool>>(false);
  auto worker = start_fake_thread_worker(
      [saw_stop](const TtsInput& in, const AudioCallback& on_audio) {
        const std::array<float, 2> chunk{0.25f, -0.25f};
        if (std::get<std::string>(in.text) != "WAIT") {
          return on_audio(chunk) ? TtsStatus::kComplete : TtsStatus::kStopped;
        }
        (void)on_audio(chunk);
        const auto end =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < end) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          if (!on_audio({})) {
            saw_stop->store(true, std::memory_order_release);
            return TtsStatus::kStopped;
          }
        }
        return TtsStatus::kComplete;
      });
  const auto res = worker->synthesize(
      {.response_format = "pcm", .text = "WAIT"},
      [](std::span<const uint8_t>) { return false; });
  EXPECT_EQ(res.outcome, StreamOutcome::kDisconnected);
  EXPECT_TRUE(saw_stop->load(std::memory_order_acquire));
  EXPECT_TRUE(worker->healthy());
  const auto ok = worker->synthesize(
      {.response_format = "pcm", .text = "ok"},
      [](std::span<const uint8_t>) { return true; });
  EXPECT_EQ(ok.outcome, StreamOutcome::kCompleted);
  worker->close();
}

TEST(InProcessThreadWorkerTest, FailedStartThrowsAndJoinsThread) {
  struct Guard {
    explicit Guard(std::shared_ptr<std::atomic<bool>> flag)
        : destroyed(std::move(flag)) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      destroyed->store(true, std::memory_order_release);
    }
    std::shared_ptr<std::atomic<bool>> destroyed;
  };
  auto destroyed = std::make_shared<std::atomic<bool>>(false);
  auto guard = std::make_shared<Guard>(destroyed);
  ASSERT_FALSE(destroyed->load(std::memory_order_acquire));
  EXPECT_THROW(
      (void)start_in_process_audio_worker(
          [guard = std::move(guard)](std::istream&, std::ostream&, int fd) {
            ::close(fd);
            throw std::runtime_error("load failed");
          }),
      WorkerError);
  EXPECT_TRUE(destroyed->load(std::memory_order_acquire));
}

TEST(InProcessThreadWorkerTest, AbandonedThreadMarksUnhealthyAndUnwinds) {
  auto release = std::make_shared<std::promise<void>>();
  auto release_future = release->get_future().share();
  auto exited = std::make_shared<std::atomic<bool>>(false);
  auto worker = start_fake_thread_worker(
      [release_future](const TtsInput&, const AudioCallback& on_audio) {
        const std::array<float, 2> chunk{0.25f, -0.25f};
        (void)on_audio(chunk);
        release_future.wait();
        (void)on_audio(chunk);
        return TtsStatus::kComplete;
      },
      exited,
      /*cancel_grace_s=*/0.2);

  const auto res = worker->synthesize(
      {.response_format = "pcm", .text = "IGNORE"},
      [](std::span<const uint8_t>) { return false; });
  EXPECT_EQ(res.outcome, StreamOutcome::kDisconnected);
  EXPECT_FALSE(worker->healthy());
  EXPECT_FALSE(exited->load(std::memory_order_acquire));
  AudioServer server(
      *worker, {.model_id = "ios-tts", .host = "127.0.0.1", .port = 0});
  server.start_background();
  const int port = server.bound_port();
  EXPECT_EQ(http_get(port, "/health").status, 503);
  EXPECT_EQ(
      http_post_json(
          port,
          "/v1/audio/speech",
          {{"model", "ios-tts"}, {"input", "fail"}, {"voice", "default"}})
          .status,
      500);
  server.stop();
  worker->close();
  release->set_value();
  ASSERT_TRUE(
      wait_until([&]() { return exited->load(std::memory_order_acquire); }));
}

TEST(InProcessThreadWorkerTest, CloseStopsRunningRequest) {
  for (const bool ignores_cancel : {false, true}) {
    SCOPED_TRACE(ignores_cancel);
    auto started = std::make_shared<std::atomic<bool>>(false);
    auto release = std::make_shared<std::atomic<bool>>(!ignores_cancel);
    auto exited = std::make_shared<std::atomic<bool>>(false);
    auto worker = start_fake_thread_worker(
        [started, release](const TtsInput&, const AudioCallback& on_audio) {
          *started = true;
          while (on_audio({}) || !*release) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
          }
          return TtsStatus::kStopped;
        },
        exited,
        /*cancel_grace_s=*/1.0);
    auto request = std::async(std::launch::async, [&]() {
      return worker->synthesize(
          {.response_format = "pcm", .text = "WAIT"},
          [](std::span<const uint8_t>) { return true; });
    });
    ASSERT_TRUE(wait_until([&]() { return started->load(); }));

    worker->close();
    EXPECT_EQ(*exited, !ignores_cancel);
    EXPECT_EQ(request.get().outcome, StreamOutcome::kDisconnected);
    *release = true;
    EXPECT_TRUE(wait_until([&]() { return exited->load(); }));
  }
}

TEST(
    InProcessThreadWorkerTest,
    StopUnblocksInFlightThreadWorkerAndKeepsItHealthy) {
  auto worker = start_fake_thread_worker(
      [](const TtsInput& in, const AudioCallback& on_audio) {
        const std::array<float, 2> chunk{0.25f, -0.25f};
        (void)on_audio(chunk);
        if (std::get<std::string>(in.text) != "WAIT") {
          return TtsStatus::kComplete;
        }
        const auto end =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < end) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          if (!on_audio({})) {
            return TtsStatus::kStopped;
          }
        }
        return TtsStatus::kComplete;
      });
  AudioServer server(
      *worker, {.model_id = "phonon-test", .host = "127.0.0.1", .port = 0});
  server.start_background();
  const int client = open_pcm_stream(server.bound_port(), "WAIT");

  const auto start = std::chrono::steady_clock::now();
  server.stop();
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
  EXPECT_TRUE(worker->healthy());
  ::close(client);

  AudioServer restarted(
      *worker, {.model_id = "ios-tts", .host = "127.0.0.1", .port = 0});
  restarted.start_background();
  const auto after_restart = http_post_json(
      restarted.bound_port(),
      "/v1/audio/speech",
      {{"model", "ios-tts"}, {"input", "ok"}, {"voice", "alba"}});
  EXPECT_EQ(after_restart.status, 200);
  restarted.stop();
  worker->close();
}

struct InProcessFakeAsrSession final : AsrSession {
  using Fn = std::function<AsrResult(const AsrInput&)>;
  explicit InProcessFakeAsrSession(Fn f) : fn(std::move(f)) {}
  AsrResult transcribe(const AsrInput& in) override {
    return fn(in);
  }
  Fn fn;
};

std::string make_small_pcm_wav_16k(size_t num_samples) {
  std::vector<uint8_t> pcm(num_samples * 2, 0);
  const auto wav = build_wav(16000, pcm);
  return std::string(wav.begin(), wav.end());
}

TEST(InProcessThreadWorkerTest, AsrTranscribeRestartAndStopDuringDecode) {
  auto block_decode = std::make_shared<std::atomic<bool>>(false);
  auto started = std::make_shared<std::promise<void>>();
  auto started_fut = started->get_future();
  auto release = std::make_shared<std::promise<void>>();
  auto release_fut = release->get_future().share();
  auto exited = std::make_shared<std::atomic<bool>>(false);

  auto worker = start_in_process_audio_worker(
      [=](std::istream& in, std::ostream& out, int control_read_fd) {
        AudioCancellationController controller(control_read_fd);
        LogMelConfig mel_cfg;
        mel_cfg.pad_to_samples = 16 * 160;
        mel_cfg.max_samples = 16 * 160;
        const LogMelExtractor extractor(mel_cfg);
        InProcessFakeAsrSession session([=](const AsrInput&) {
          if (block_decode->load(std::memory_order_acquire)) {
            started->set_value();
            release_fut.wait();
          }
          return AsrResult{
              .text = "ios transcript",
              .token_ids = {},
              .status = AsrStatus::kComplete};
        });
        run_asr_worker_stdio_loop(
            {"inproc-asr", 16000},
            {.mel_bins = 80, .min_frames = 16, .max_frames = 16},
            extractor,
            session,
            in,
            out,
            &controller);
        exited->store(true, std::memory_order_release);
      },
      /*cancel_grace_s=*/0.2);

  const std::string wav = make_small_pcm_wav_16k(1600);
  auto send_asr = [&](int port) {
    const std::string body =
        "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
        "ios-asr\r\n--B\r\nContent-Disposition: form-data; name=\"file\""
        "\r\n\r\n" +
        wav + "\r\n--B--\r\n";
    const int fd = connect_loopback(port);
    send_all_or_throw(
        fd,
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
            std::to_string(port) +
            "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
            "Content-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" +
            body);
    auto res = read_http_response(fd);
    ::close(fd);
    return res;
  };

  AudioServer server1(
      *worker, {.model_id = "ios-asr", .host = "127.0.0.1", .port = 0});
  server1.start_background();
  const auto r1 = send_asr(server1.bound_port());
  ASSERT_EQ(r1.status, 200);
  EXPECT_EQ(r1.json().at("text"), "ios transcript");
  server1.stop();

  AudioServer server2(
      *worker, {.model_id = "ios-asr", .host = "127.0.0.1", .port = 0});
  server2.start_background();
  const auto r2 = send_asr(server2.bound_port());
  ASSERT_EQ(r2.status, 200);
  EXPECT_EQ(r2.json().at("text"), "ios transcript");

  block_decode->store(true, std::memory_order_release);
  const std::string body =
      "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
      "ios-asr\r\n--B\r\nContent-Disposition: form-data; name=\"file\""
      "\r\n\r\n" +
      wav + "\r\n--B--\r\n";
  const int blocked_fd = connect_loopback(server2.bound_port());
  send_all_or_throw(
      blocked_fd,
      "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
          std::to_string(server2.bound_port()) +
          "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
          "Content-Length: " +
          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
  ASSERT_EQ(
      started_fut.wait_for(std::chrono::seconds(3)), std::future_status::ready);
  const auto t0 = std::chrono::steady_clock::now();
  server2.stop();
  EXPECT_LT(
      std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(2000));
  EXPECT_FALSE(worker->healthy());
  ::close(blocked_fd);
  worker->close();
  release->set_value();
  ASSERT_TRUE(
      wait_until([&]() { return exited->load(std::memory_order_acquire); }));
}

TEST(InProcessThreadWorkerTest, CloseDoesNotWaitForDecode) {
  auto started = std::make_shared<std::promise<void>>();
  auto started_fut = started->get_future();
  auto release = std::make_shared<std::promise<void>>();
  auto release_fut = release->get_future().share();
  auto exited = std::make_shared<std::atomic<bool>>(false);
  auto worker = start_in_process_audio_worker(
      [=](std::istream& in, std::ostream& out, int control_read_fd) {
        AudioCancellationController controller(control_read_fd);
        LogMelConfig mel_cfg;
        mel_cfg.pad_to_samples = 16 * 160;
        mel_cfg.max_samples = 16 * 160;
        const LogMelExtractor extractor(mel_cfg);
        InProcessFakeAsrSession session([=](const AsrInput&) {
          started->set_value();
          release_fut.wait();
          return AsrResult{};
        });
        run_asr_worker_stdio_loop(
            {"inproc-asr", 16000},
            {.mel_bins = 80, .min_frames = 16, .max_frames = 16},
            extractor,
            session,
            in,
            out,
            &controller);
        exited->store(true, std::memory_order_release);
      },
      /*cancel_grace_s=*/0.2);
  const std::string wav = make_small_pcm_wav_16k(1600);
  auto request = std::async(std::launch::async, [&] {
    return worker->transcribe({.wav_bytes = {wav.begin(), wav.end()}});
  });
  ASSERT_EQ(
      started_fut.wait_for(std::chrono::seconds(3)), std::future_status::ready);

  const auto start = std::chrono::steady_clock::now();
  worker->close();
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2));
  EXPECT_EQ(request.get().outcome, StreamOutcome::kDisconnected);
  release->set_value();
  ASSERT_TRUE(
      wait_until([&]() { return exited->load(std::memory_order_acquire); }));
}

TEST(InProcessThreadWorkerTest, StopUnblocksStalledLargePipeWrite) {
  auto writing = std::make_shared<std::promise<void>>();
  auto writing_fut = writing->get_future();
  auto release = std::make_shared<std::promise<void>>();
  auto release_fut = release->get_future().share();
  auto exited = std::make_shared<std::atomic<bool>>(false);

  auto worker = start_in_process_audio_worker(
      [=](std::istream& in, std::ostream& out, int) {
        out << nlohmann::json{
                   {"ready", true},
                   {"task", "asr"},
                   {"model", "stall-asr"},
                   {"sample_rate", 16000},
                   {"mel_bins", 80},
                   {"min_frames", 16},
                   {"max_frames", 3000},
                   {"hop_length", 160},
                   {"supports_cancel", true},
               }
                   .dump()
            << "\n"
            << std::flush;
        (void)in.get();
        writing->set_value();
        release_fut.wait();
        exited->store(true, std::memory_order_release);
      },
      /*cancel_grace_s=*/0.2);

  AudioServer server(
      *worker, {.model_id = "stall-asr", .host = "127.0.0.1", .port = 0});
  server.start_background();
  const std::string body =
      "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
      "stall-asr\r\n--B\r\nContent-Disposition: form-data; name=\"file\""
      "\r\n\r\n" +
      std::string(512 * 1024, 'Z') + "\r\n--B--\r\n";
  const int fd = connect_loopback(server.bound_port());
  send_all_or_throw(
      fd,
      "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
          std::to_string(server.bound_port()) +
          "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
          "Content-Length: " +
          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
  ASSERT_EQ(
      writing_fut.wait_for(std::chrono::seconds(10)),
      std::future_status::ready);
  const auto t0 = std::chrono::steady_clock::now();
  server.stop();
  EXPECT_LT(
      std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(1500));
  EXPECT_FALSE(worker->healthy());
  ::close(fd);
  worker->close();
  release->set_value();
  ASSERT_TRUE(
      wait_until([&]() { return exited->load(std::memory_order_acquire); }));
}
#endif

ClientResponse
send_raw_asr(int port, std::string_view ct, const std::string& body) {
  const int fd = connect_loopback(port);
  const std::string req =
      "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
      std::to_string(port) + "\r\nContent-Type: " + std::string(ct) +
      "\r\nContent-Length: " + std::to_string(body.size()) +
      "\r\nConnection: close\r\n\r\n" + body;
  send_all_or_throw(fd, req);
  auto res = read_http_response(fd);
  ::close(fd);
  return res;
}

ClientResponse post_asr(
    int port,
    std::string_view ct,
    std::string_view b,
    std::initializer_list<std::pair<std::string_view, std::string_view>> f) {
  std::string body;
  for (const auto& [k, v] : f) {
    body += "--" + std::string(b) +
        "\r\nContent-Disposition: form-data; name=\"" + std::string(k) +
        "\"\r\n\r\n" + std::string(v) + "\r\n";
  }
  body += "--" + std::string(b) + "--\r\n";
  return send_raw_asr(port, ct, body);
}

TEST(AudioServerContractTest, AsrModelsAndEndpointContract) {
  auto tts = start_test_server();
  EXPECT_EQ(
      post_asr(
          tts.port,
          "multipart/form-data; boundary=B",
          "B",
          {{"model", "phonon-test"}, {"file", "WAV"}})
          .status,
      400);

  auto rs = start_test_server(
      false,
      false,
      4096,
      5.0,
      {"--task=asr",
       "--sample-rate=16000",
       "--max-frames=16",
       "--detects-language",
       "--languages=en,fr"});

  const auto models = http_get(rs.port, "/v1/models");
  ASSERT_EQ(models.status, 200);
  const auto card = models.json().at("data").at(0);
  EXPECT_EQ(card.at("task"), "asr");
  EXPECT_EQ(card.at("mel_bins"), 80);
  EXPECT_EQ(card.at("max_frames"), 16);
  EXPECT_EQ(card.at("hop_length"), 160);
  EXPECT_TRUE(card.at("detects_language").get<bool>());
  EXPECT_EQ(card.at("languages"), nlohmann::json({"en", "fr"}));

  EXPECT_EQ(
      http_post_json(
          rs.port,
          "/v1/audio/speech",
          {{"model", "phonon-test"}, {"input", "hi"}, {"voice", "default"}})
          .status,
      400);

  const auto ok_json = post_asr(
      rs.port,
      "multipart/form-data; boundary=\"Q-1\"",
      "Q-1",
      {{"model", "phonon-test"},
       {"file", "WAVDATA"},
       {"language", "fr"},
       {"temperature", "0"},
       {"stream", "false"}});
  ASSERT_EQ(ok_json.status, 200);
  EXPECT_EQ(ok_json.json().at("text"), "ok:fr:12");

  const auto ok_text = post_asr(
      rs.port,
      "multipart/form-data; boundary=B",
      "B",
      {{"model", "phonon-test"},
       {"file", "WAVDATA"},
       {"response_format", "text"}});
  ASSERT_EQ(ok_text.status, 200);
  EXPECT_EQ(
      std::string(ok_text.body.begin(), ok_text.body.end()), "ok:auto:12");

  EXPECT_EQ(
      post_asr(
          rs.port,
          "multipart/form-data; boundary=B",
          "B",
          {{"model", "other"}, {"file", "x"}})
          .status,
      404);
  for (const auto& extra :
       std::vector<std::pair<std::string_view, std::string_view>>{
           {"prompt", "ctx"},
           {"temperature", "0.4"},
           {"stream", "true"},
           {"timestamp_granularities[]", "word"},
           {"response_format", "srt"},
           {"language", "de"}}) {
    EXPECT_EQ(
        post_asr(
            rs.port,
            "multipart/form-data; boundary=B",
            "B",
            {{"model", "phonon-test"}, {"file", "x"}, extra})
            .status,
        400)
        << extra.first;
  }
  const std::string over_wav(16 * 160 * 8 + 70000, 'A');
  EXPECT_EQ(
      post_asr(
          rs.port,
          "multipart/form-data; boundary=B",
          "B",
          {{"model", "phonon-test"}, {"file", over_wav}})
          .status,
      400);
  {
    const int fd = connect_loopback(rs.port);
    const std::string big_body(256 * 1024, 'X');
    const std::string req =
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
        std::to_string(rs.port) +
        "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
        "Content-Length: " +
        std::to_string(big_body.size()) + "\r\nConnection: close\r\n\r\n" +
        big_body;
    size_t sent = 0;
    while (sent < req.size()) {
      const size_t step = std::min<size_t>(32 * 1024, req.size() - sent);
      const ssize_t n = ::send(fd, req.data() + sent, step, 0);
      if (n <= 0) {
        break;
      }
      sent += static_cast<size_t>(n);
      if (sent < req.size()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(35));
      }
    }
    EXPECT_EQ(sent, req.size());
    const auto resp_413 = read_http_response(fd);
    EXPECT_EQ(resp_413.status, 413);
    const auto err_413 = resp_413.json().at("error");
    const size_t expected_cap =
        *max_wav_bytes_for_model(rs.worker->capabilities()) +
        kMultipartOverheadBytes;
    EXPECT_EQ(err_413.at("type"), "invalid_request_error");
    EXPECT_EQ(err_413.at("code"), "payload_too_large");
    EXPECT_NE(
        err_413.at("message").get<std::string>().find(
            std::to_string(expected_cap) + " bytes"),
        std::string::npos);
    ::close(fd);
  }
  const auto bad_sr = post_asr(
      rs.port,
      "multipart/form-data; boundary=B",
      "B",
      {{"model", "phonon-test"}, {"file", "BAD_SR"}});
  EXPECT_EQ(bad_sr.status, 400);
  EXPECT_NE(
      std::string(bad_sr.body.begin(), bad_sr.body.end()).find("44100"),
      std::string::npos);
  EXPECT_EQ(
      post_asr(
          rs.port,
          "multipart/form-data; boundary=B",
          "B",
          {{"model", "phonon-test"}, {"file", "RUNTIME"}})
          .status,
      500);
}

TEST(AudioServerContractTest, AsrMultipartParserEdgeCases) {
  auto rs = start_test_server(
      false,
      false,
      4096,
      5.0,
      {"--task=asr", "--sample-rate=16000", "--max-frames=16"});

  const std::string curl_body =
      "\r\n--B  \r\n"
      "Content-Disposition: form-data; name=\"model\"\r\n\r\nphonon-test\r\n"
      "--B\r\n"
      "Content-Disposition: form-data; name=\"language\"\r\n\r\n"
      "--B\r\n"
      "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
      "Content-Type: audio/wav\r\n\r\nTRUNC\r\n--B--\r\n";
  const auto trunc =
      send_raw_asr(rs.port, "multipart/form-data; boundary=B", curl_body);
  ASSERT_EQ(trunc.status, 200);
  EXPECT_EQ(trunc.json().at("text"), "cut");
  EXPECT_EQ(trunc.headers.at("x-executorch-asr-status"), "truncated");

  const std::string bad_hdr =
      "--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\nno-blank-line"
      "\r\n--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
      "phonon-test\r\n--B\r\nContent-Disposition: form-data; name=\"file\""
      "\r\n\r\nWAV\r\n--B--\r\n";
  EXPECT_EQ(
      send_raw_asr(rs.port, "multipart/form-data; boundary=B", bad_hdr).status,
      400);
  EXPECT_EQ(
      send_raw_asr(rs.port, "multipart/form-data; boundary=B", "--B\r\n")
          .status,
      400);
}

TEST(AudioServerContractTest, AsrDisconnectOverloadCrashAndBoundedShutdown) {
  {
    auto rs = start_test_server(
        false,
        false,
        4096,
        0.1,
        {"--task=asr", "--sample-rate=16000", "--max-frames=3000"});
    const std::string slow_body =
        "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
        "phonon-test\r\n--B\r\nContent-Disposition: form-data; name=\"file\""
        "\r\n\r\nSLOW\r\n--B--\r\n";
    const int sock = connect_loopback(rs.port);
    send_all_or_throw(
        sock,
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
            std::to_string(rs.port) +
            "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
            "Content-Length: " +
            std::to_string(slow_body.size()) + "\r\nConnection: close\r\n\r\n" +
            slow_body);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    ::shutdown(sock, SHUT_RDWR);
    ::close(sock);

    const auto next = post_asr(
        rs.port,
        "multipart/form-data; boundary=B",
        "B",
        {{"model", "phonon-test"}, {"file", "WAVDATA"}});
    ASSERT_EQ(next.status, 200);
    EXPECT_EQ(http_get(rs.port, "/health").status, 200);

    std::vector<int> held;
    ASSERT_TRUE(wait_until([&]() {
      const int fd = connect_loopback(rs.port);
      send_all_or_throw(
          fd,
          "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
              std::to_string(rs.port) +
              "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
              "Content-Length: 1000\r\nExpect: 100-continue\r\n"
              "Connection: close\r\n\r\n");
      std::string reply(25, '\0');
      (void)::recv(fd, reply.data(), reply.size(), MSG_WAITALL);
      if (reply == "HTTP/1.1 100 Continue\r\n\r\n") {
        held.push_back(fd);
      } else {
        ::close(fd);
      }
      return held.size() == 4;
    }));
    EXPECT_EQ(http_get(rs.port, "/health").status, 200);
    {
      const int fifth = connect_loopback(rs.port);
      const std::string body_503(1024 * 1024, 'Y');
      const std::string req =
          "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
          std::to_string(rs.port) +
          "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
          "Content-Length: " +
          std::to_string(body_503.size()) + "\r\nConnection: close\r\n\r\n" +
          body_503;
      size_t sent = 0;
      while (sent < req.size()) {
        const ssize_t n =
            ::send(fifth, req.data() + sent, req.size() - sent, 0);
        if (n <= 0) {
          break;
        }
        sent += static_cast<size_t>(n);
      }
      EXPECT_EQ(read_http_response(fifth).status, 503);
      ::close(fifth);
    }
    for (int fd : held) {
      ::close(fd);
    }

    EXPECT_TRUE(wait_until([&]() {
      return post_asr(
                 rs.port,
                 "multipart/form-data; boundary=B",
                 "B",
                 {{"model", "phonon-test"}, {"file", "CRASH"}})
                 .status == 500;
    }));
    EXPECT_EQ(http_get(rs.port, "/health").status, 503);
  }

  {
    auto rs = start_test_server(
        false,
        false,
        4096,
        0.2,
        {"--task=asr", "--sample-rate=16000", "--max-frames=16"});
    const std::string hang_body =
        "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
        "phonon-test\r\n--B\r\nContent-Disposition: form-data; name=\"file\""
        "\r\n\r\nHANG\r\n--B--\r\n";
    std::vector<int> socks;
    for (int i = 0; i < 2; ++i) {
      const int fd = connect_loopback(rs.port);
      send_all_or_throw(
          fd,
          "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1:" +
              std::to_string(rs.port) +
              "\r\nContent-Type: multipart/form-data; boundary=B\r\n"
              "Content-Length: " +
              std::to_string(hang_body.size()) +
              "\r\nConnection: close\r\n\r\n" + hang_body);
      socks.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    const auto t0 = std::chrono::steady_clock::now();
    rs.server->stop();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    EXPECT_LT(elapsed_ms, 3000);
    for (int fd : socks) {
      ::close(fd);
    }
  }
}

} // namespace
} // namespace executorch::extension::audio::server
