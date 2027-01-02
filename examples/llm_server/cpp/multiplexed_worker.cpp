/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/llm_server/cpp/multiplexed_worker.h>
#include <executorch/examples/llm_server/cpp/multiplexed_worker_test.h>
#include <executorch/runtime/platform/log.h>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace executorch::examples::llm_server {
namespace {
namespace serving = extension::llm::serving;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Id = std::uint64_t;
using testing::Checkpoint;

const char* error_code(serving::ErrorCode code) {
  switch (code) {
    case serving::ErrorCode::InvalidArgument:
      return "invalid_argument";
    case serving::ErrorCode::NotReady:
      return "not_ready";
    case serving::ErrorCode::SessionNotFound:
      return "session_not_found";
    case serving::ErrorCode::SessionBusy:
      return "session_busy";
    case serving::ErrorCode::CapacityExceeded:
      return "capacity_exhausted";
    case serving::ErrorCode::SessionCapacityExceeded:
      return "session_capacity_exhausted";
    case serving::ErrorCode::Internal:
      return "internal";
    case serving::ErrorCode::ContextLengthExceeded:
      return "context_length_exceeded";
    case serving::ErrorCode::DeviceMemoryExhausted:
      return "device_memory_exhausted";
  }
  return "internal";
}

Json failure(const char* code, const std::string& message) {
  return {{"error", message}, {"code", code}};
}

Json failure(const serving::ServingError& error) {
  auto out = failure(error_code(error.code), error.message);
  if (!error.reason.empty()) {
    out["reason"] = error.reason;
  }
  if (error.context_overflow) {
    const auto& counts = *error.context_overflow;
    out["context_overflow"] = {
        {"prompt_tokens", counts.prompt_tokens},
        {"context_length", counts.context_length},
        {"completion_tokens", counts.completion_tokens}};
  }
  return out;
}

Id unsigned_integer(const Json& value, bool positive = false) {
  if (!(value.is_number_unsigned() ||
        (value.is_number_integer() && value.get<std::int64_t>() >= 0))) {
    throw std::invalid_argument("expected unsigned integer");
  }
  auto result = value.get<Id>();
  if (positive && result == 0) {
    throw std::invalid_argument("request IDs must be positive");
  }
  return result;
}

using FieldList = std::initializer_list<const char*>;
const FieldList kGenerateFields = {
    "op",
    "request_id",
    "prompt",
    "prompt_segments",
    "session_id",
    "max_new_tokens",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "stop",
    "ignore_eos",
    "max_new_tokens_is_default"};

bool has_field(FieldList names, const std::string& key) {
  return std::find(names.begin(), names.end(), key) != names.end();
}

void fields(
    const Json& object,
    FieldList allowed,
    const std::string* extra = nullptr) {
  if (!object.is_object()) {
    throw std::invalid_argument("expected object");
  }
  for (auto it = object.begin(); it != object.end(); ++it) {
    if (!has_field(allowed, it.key()) && (!extra || it.key() != *extra)) {
      throw std::invalid_argument("unsupported field: " + it.key());
    }
  }
}

std::string session_key(const Json& request) {
  const auto& key = request.at("session_id");
  if (!key.is_string() || key.get_ref<const std::string&>().empty() ||
      key.get_ref<const std::string&>().size() > 1024) {
    throw std::invalid_argument(
        "session_id must be a nonempty string of at most 1024 bytes");
  }
  return key.get<std::string>();
}

serving::PromptInput prompt_input(const Json& request) {
  if (request.contains("prompt") == request.contains("prompt_segments")) {
    throw std::invalid_argument(
        "supply exactly one of prompt and prompt_segments");
  }
  serving::PromptInput prompt;
  if (request.contains("prompt")) {
    prompt.segments.emplace_back(request.at("prompt").get<std::string>());
    return prompt;
  }
  const auto& segments = request.at("prompt_segments");
  if (!segments.is_array()) {
    throw std::invalid_argument("prompt_segments must be an array");
  }
  for (const auto& segment : segments) {
    fields(segment, {"text", "ids"});
    if (segment.contains("text") == segment.contains("ids")) {
      throw std::invalid_argument(
          "prompt segment requires exactly one of text and ids");
    }
    if (segment.contains("text")) {
      prompt.segments.emplace_back(segment.at("text").get<std::string>());
    } else {
      const auto& ids = segment.at("ids");
      if (!ids.is_array()) {
        throw std::invalid_argument("ids must be an array");
      }
      std::vector<std::uint64_t> tokens(ids.size());
      std::transform(
          ids.begin(), ids.end(), tokens.begin(), [](const Json& id) {
            return unsigned_integer(id);
          });
      prompt.segments.emplace_back(std::move(tokens));
    }
  }
  return prompt;
}

serving::GenerationOptions generation_options(const Json& request) {
  serving::GenerationOptions options;
  if (request.contains("ignore_eos")) {
    const auto& value = request.at("ignore_eos");
    if (!value.is_boolean()) {
      throw std::invalid_argument("ignore_eos must be a boolean");
    }
    options.ignore_eos = value.get<bool>();
  }
  if (request.contains("max_new_tokens_is_default")) {
    const auto& value = request.at("max_new_tokens_is_default");
    if (!value.is_boolean()) {
      throw std::invalid_argument(
          "max_new_tokens_is_default must be a boolean");
    }
    options.max_new_tokens_is_default = value.get<bool>();
  }
  if (request.contains("max_new_tokens")) {
    const auto& value = request.at("max_new_tokens");
    const bool in_range = value.is_number_unsigned()
        ? value.get<std::uint64_t>() <=
            static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())
        : value.is_number_integer() && value.get<std::int64_t>() >= -1 &&
            value.get<std::int64_t>() <=
                std::numeric_limits<std::int32_t>::max();
    if (!in_range) {
      throw std::invalid_argument(
          "max_new_tokens must be an integer in [-1, INT32_MAX]");
    }
    const auto count = value.get<std::int32_t>();
    if (count != -1) {
      options.max_new_tokens = count;
    }
  }
  auto number =
      [&](const char* name, double fallback, double low, double high) {
        if (!request.contains(name))
          return fallback;
        const auto& value = request.at(name);
        if (!value.is_number())
          throw std::invalid_argument("expected numeric sampling field");
        const auto result = value.get<double>();
        if (!std::isfinite(result) || result < low || result > high) {
          throw std::invalid_argument("sampling field out of range");
        }
        return result;
      };
  options.sampling.temperature =
      number("temperature", 0, 0, std::numeric_limits<float>::max());
  options.sampling.top_p =
      number("top_p", 1, std::numeric_limits<float>::min(), 1);
  if (request.contains("top_k")) {
    auto value = unsigned_integer(request.at("top_k"));
    if (value > std::numeric_limits<std::int32_t>::max()) {
      throw std::invalid_argument("top_k exceeds INT32_MAX");
    }
    options.sampling.top_k = value;
  }
  if (request.contains("seed")) {
    const auto seed = unsigned_integer(request.at("seed"));
    if (seed != 0)
      options.seed = seed;
  }
  if (request.contains("stop")) {
    const auto& stops = request.at("stop");
    if (!stops.is_array())
      throw std::invalid_argument("stop must be an array");
    for (const auto& stop : stops)
      options.stop_strings.push_back(stop.get<std::string>());
  }
  return options;
}

// A provider may add data, but cannot change a frame's kind, routing, replay
// state or standard metadata, even for fields absent from this particular
// frame.
void add_metadata(Json& frame, Json extra) {
  static const FieldList reserved = {
      "request_id",
      "session_id",
      "target_request_id",
      "op",
      "token",
      "done",
      "error",
      "code",
      "reason",
      "context_overflow",
      "ready",
      "multiplexed",
      "opened",
      "closed",
      "reset",
      "existed",
      "admitted",
      "cancelled",
      "finish_reason",
      "matched_stop",
      "generated_token_ids",
      "supports_image",
      "supports_video",
      "supports_ignore_eos",
      "max_named_sessions",
      "max_inflight_requests",
      "default_stop_strings",
      "prompt_tokens",
      "completion_tokens",
      "reused_prompt_tokens",
      "prefilled_prompt_tokens",
      "prefill_ms",
      "decode_ms",
      "total_ms",
      "prefill_tok_s",
      "decode_tok_s",
      "session_reset_reason"};
  if (!extra.is_object()) {
    throw std::invalid_argument("expected extension metadata object");
  }
  for (auto& [key, value] : extra.items()) {
    if (key.empty() || has_field(reserved, key) || frame.contains(key)) {
      throw std::invalid_argument("invalid extension metadata field");
    }
    frame[key] = std::move(value);
  }
}

Json terminal_json(const serving::TerminalEvent& event, bool discard = false) {
  if (event.error)
    return failure(*event.error);
  if (event.finish_reason == serving::FinishReason::Failed) {
    return failure("internal", "generation failed");
  }
  const auto& s = event.stats;
  Json out = {
      {"done", true},
      {"finish_reason",
       !discard && event.finish_reason == serving::FinishReason::Length
           ? "length"
           : "stop"},
      {"cancelled",
       discard || event.finish_reason == serving::FinishReason::Cancelled},
      {"prompt_tokens", s.prompt_tokens},
      {"completion_tokens", s.completion_tokens},
      {"reused_prompt_tokens", s.reused_prompt_tokens},
      {"prefilled_prompt_tokens", s.prefilled_prompt_tokens},
      {"prefill_ms", s.prefill_ms},
      {"decode_ms", s.decode_ms},
      {"total_ms", s.total_ms},
      {"prefill_tok_s",
       s.prefill_ms > 0 ? s.prefilled_prompt_tokens * 1000.0 / s.prefill_ms
                        : 0},
      {"decode_tok_s",
       s.decode_ms > 0 ? s.completion_tokens * 1000.0 / s.decode_ms : 0},
      {"session_reset_reason", s.session_reset_reason}};
  out["matched_stop"] = !discard && s.matched_stop
      ? nlohmann::json(*s.matched_stop)
      : nlohmann::json(nullptr);
  if (!discard && s.generated_token_ids)
    out["generated_token_ids"] = *s.generated_token_ids;
  return out;
}

struct Operation {
  bool requires_proof = false;
  bool proof_failed = false;
  // A cold compile binds this on the preparation thread before generation.
  std::shared_ptr<GenerationOutputProof> proof;
  Id id;
  bool control = false;
  // A session close or reset: it frees capacity, so it has its own budget.
  bool session_control = false;
  bool terminal = false;
  bool cancelled = false;
  bool overflow = false;
  std::size_t frames = 0;
  std::size_t bytes = 0;
  serving::RequestHandle handle;
};

struct Frame {
  std::shared_ptr<Operation> operation;
  std::string bytes;
  bool terminal;
};

class Worker {
 public:
  Worker(
      serving::ServingRuntime& runtime,
      int input,
      int output,
      MultiplexedWorkerConfig config,
      testing::WorkerTestHooks hooks)
      : runtime_(runtime),
        input_(input),
        output_(output),
        config_(config),
        hooks_(std::move(hooks)) {}

  int run() {
    const auto deadline = Clock::now() + config_.startup_timeout;
    serving::ServingInfo startup = runtime_.info();
    while (!startup.ready && !startup.failed && Clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      startup = runtime_.info();
    }
    if (!startup.ready) {
      if (startup.failed) {
        ET_LOG(Error, "multiplexed worker: the runtime failed to initialize");
      } else {
        ET_LOG(
            Error,
            "multiplexed worker: the runtime was not ready within %lld ms",
            static_cast<long long>(config_.startup_timeout.count()));
      }
      runtime_.shutdown();
      return 1;
    }
    const int flags = fcntl(output_, F_GETFL);
    if (flags < 0 || fcntl(output_, F_SETFL, flags | O_NONBLOCK) < 0) {
      runtime_.shutdown();
      return 1;
    }
    try {
      // Readiness uses the ET_EXPERIMENTAL serving types.
      // @lint-ignore CLANGTIDY facebook-hte-Deprecated
      const auto info = runtime_.info();
      const auto stops = runtime_.default_stop_strings();
      Json ready(
          {{"ready", true},
           {"supports_ignore_eos", true},
           {"supports_video", config_.supports_video},
           {"default_stop_strings", stops ? Json(*stops) : Json(nullptr)},
           {"multiplexed", true},
           // @lint-ignore CLANGTIDY facebook-hte-Deprecated
           {"max_named_sessions", info.max_sessions},
           // @lint-ignore CLANGTIDY facebook-hte-Deprecated
           {"max_inflight_requests", config_.max_inflight_requests}});
      // @lint-ignore CLANGTIDY facebook-hte-Deprecated
      if (const auto& provider = config_.constraint_provider) {
        if (!provider->compile || provider->request_field.empty() ||
            has_field(kGenerateFields, provider->request_field)) {
          throw std::invalid_argument("invalid generation constraint provider");
        }
        add_metadata(ready, provider->capabilities);
      }
      if (config_.supports_image.has_value()) {
        // @lint-ignore CLANGTIDY facebook-hte-Deprecated
        ready["supports_image"] = *config_.supports_image;
      }
      auto hello = ready.dump() + "\n";
      if (hello.size() > config_.max_frame_bytes) {
        throw std::invalid_argument("ready frame exceeds limit");
      }
      queue_.push_back({nullptr, std::move(hello), false});
      writer_ = std::thread([this] { write_loop(); });
      read_loop();
    } catch (...) {
      failed_ = true;
    }
    // shutdown waits for every admitted callback; none wait for pipe I/O.
    runtime_.shutdown();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      drained_ = true;
    }
    changed_.notify_all();
    if (writer_.joinable())
      writer_.join();
    fcntl(output_, F_SETFL, flags);
    return failed_ ? 1 : 0;
  }

 private:
  void checkpoint(Checkpoint point, Id id) {
    if (hooks_.checkpoint)
      hooks_.checkpoint(point, id);
  }

  // mutex_ held. A frame already handed to the single writer precedes any
  // subsequent cancel acknowledgement. Drop only this operation's unsent text.
  void discard_text(const std::shared_ptr<Operation>& op) {
    queue_.erase(
        std::remove_if(
            queue_.begin(),
            queue_.end(),
            [&](const Frame& f) { return f.operation == op && !f.terminal; }),
        queue_.end());
    op->bytes = op->frames = 0;
  }

  void complete(const std::shared_ptr<Operation>& op, Json message) {
    // mutex_ held; one terminal slot of max_frame_bytes reserved per operation.
    if (op->terminal)
      return;
    op->terminal = true;
    if (op->proof_failed)
      message = failure("internal", "generation output metadata invalid");
    else if (op->overflow)
      message = failure("slow_consumer", "worker output backlog exceeded");
    message["request_id"] = op->id;
    std::string bytes;
    try {
      bytes = message.dump(
                  -1,
                  ' ',
                  false,
                  op->requires_proof ? Json::error_handler_t::strict
                                     : Json::error_handler_t::replace) +
          "\n";
    } catch (const Json::exception&) {
      bytes = Json({{"request_id", op->id},
                    {"error", "invalid terminal metadata"},
                    {"code", "internal"}})
                  .dump() +
          "\n";
    }
    if (bytes.size() > config_.max_frame_bytes) {
      bytes = Json({{"request_id", op->id},
                    {"error", "terminal frame exceeds limit"},
                    {"code", "frame_too_large"}})
                  .dump() +
          "\n";
    }
    queue_.push_back({op, std::move(bytes), true});
    changed_.notify_all();
  }

  void event(
      const std::shared_ptr<Operation>& op,
      const serving::GenerationEvent& event) {
    serving::RequestHandle cancel;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (failed_ || op->terminal)
        return;
      if (const auto* terminal = std::get_if<serving::TerminalEvent>(&event)) {
        // Cancellation may beat delivery of an already settled natural stop.
        // With unsent proof-bearing frames discarded, no replay is valid.
        const bool discard = op->requires_proof &&
            (op->cancelled ||
             terminal->finish_reason == serving::FinishReason::Cancelled);
        auto message = terminal_json(*terminal, discard);
        if (op->requires_proof && !discard && message.value("done", false)) {
          try {
            const auto proof = std::atomic_load(&op->proof);
            const auto& ids = terminal->stats.generated_token_ids;
            Json extra = Json::object();
            if (proof && ids && proof->finish(*ids, extra) && !extra.empty()) {
              add_metadata(message, std::move(extra));
            } else {
              op->proof_failed = true;
            }
          } catch (...) {
            op->proof_failed = true;
          }
        }
        complete(op, std::move(message));
        return;
      }
      if (op->overflow || (op->requires_proof && op->cancelled))
        return;
      const auto& text = std::get<serving::TextEvent>(event).text;
      Json frame = {{"request_id", op->id}, {"token", text}};
      std::string bytes;
      if (op->requires_proof) {
        try {
          const auto proof = std::atomic_load(&op->proof);
          Json extra = Json::object();
          std::optional<std::string> replacement;
          if (proof && proof->annotate_for_wire(text, extra, replacement) &&
              !extra.empty()) {
            if (replacement) {
              // A provider may account for the wire's normal Unicode repair,
              // never rewrite text or request replacement for its metadata.
              if (Json(*replacement).dump() !=
                  frame.at("token").dump(
                      -1, ' ', false, Json::error_handler_t::replace)) {
                throw std::invalid_argument("inconsistent rendered text");
              }
              frame["token"] = std::move(*replacement);
            }
            add_metadata(frame, std::move(extra));
            bytes = frame.dump() + "\n";
          } else {
            op->proof_failed = true;
          }
        } catch (...) {
          op->proof_failed = true;
        }
      } else {
        bytes =
            frame.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n";
      }
      if (op->proof_failed || bytes.size() > config_.max_frame_bytes ||
          op->frames >= config_.token_frames_per_request ||
          bytes.size() > config_.token_bytes_per_request - op->bytes) {
        op->overflow = op->cancelled = true;
        cancel = op->handle;
        discard_text(op);
      } else {
        ++op->frames;
        op->bytes += bytes.size();
        queue_.push_back({op, std::move(bytes), false});
        changed_.notify_all();
        return;
      }
    }
    checkpoint(Checkpoint::OverflowLatched, op->id);
    cancel.cancel();
  }

  void request(const std::string& line) {
    auto message = Json::parse(line);
    const Id id = unsigned_integer(message.at("request_id"), true);
    auto op = std::make_shared<Operation>();
    op->id = id;
    std::string name;
    try {
      name = message.at("op").get<std::string>();
    } catch (...) {
    }
    op->control = name == "cancel";
    op->session_control = name == "close" || name == "reset";
    {
      std::lock_guard<std::mutex> lock(mutex_);
      // Duplicate identity cannot safely receive a second terminal on this
      // wire.
      if (operations_.count(id))
        throw std::invalid_argument("duplicate in-flight request_id");
      if (!op->control && budget(*op) >= config_.max_inflight_requests) {
        op->control = true;
        op->session_control = false;
        name = "overloaded";
      }
      if (op->control && controls_ >= config_.max_inflight_requests) {
        throw std::invalid_argument("control response budget exhausted");
      }
      operations_.emplace(id, op);
      ++budget(*op);
    }
    checkpoint(Checkpoint::Admitted, id);
    try {
      if (name == "overloaded") {
        std::lock_guard<std::mutex> lock(mutex_);
        auto response = failure(
            "capacity_exhausted", "worker operation capacity exhausted");
        response["admitted"] = false;
        complete(op, std::move(response));
      } else if (name == "generate") {
        const auto& provider = config_.constraint_provider;
        fields(
            message,
            kGenerateFields,
            provider ? &provider->request_field : nullptr);
        std::optional<std::string> key;
        if (message.contains("session_id"))
          key = session_key(message);
        auto options = generation_options(message);
        if (provider && message.contains(provider->request_field)) {
          auto& spec = message.at(provider->request_field);
          if (!spec.is_string() || spec.get_ref<const std::string&>().empty() ||
              spec.get_ref<const std::string&>().size() > 65536 ||
              options.ignore_eos) {
            throw std::invalid_argument(
                "invalid generation constraint options");
          }
          op->requires_proof = provider->requires_output_proof;
          auto bind = [op](PreparedGenerationConstraint prepared) {
            if (!prepared.constraint ||
                op->requires_proof != bool(prepared.proof)) {
              throw std::invalid_argument("incomplete generation constraint");
            }
            std::atomic_store(&op->proof, std::move(prepared.proof));
            return std::move(prepared.constraint);
          };
          auto& descriptor = spec.get_ref<std::string&>();
          if (provider->lookup) {
            try {
              auto hit = provider->lookup(descriptor);
              if (hit.constraint || hit.proof) {
                options.sampling.constraint = bind(std::move(hit));
              }
            } catch (...) {
              throw std::invalid_argument("constraint cache lookup failed");
            }
          }
          if (!options.sampling.constraint) {
            options.prepare_constraint = [bind,
                                          compile = provider->compile,
                                          spec = std::move(descriptor)] {
              return bind(compile(spec));
            };
          }
        }
        // Register first. This serial reader retains op through handle binding,
        // even if a callback publishes its terminal and the writer retires it.
        auto sink = [this, weak = std::weak_ptr<Operation>(op)](
                        const serving::GenerationEvent& update) {
          try {
            if (auto active = weak.lock()) {
              event(active, update);
              if (std::holds_alternative<serving::TerminalEvent>(update))
                checkpoint(Checkpoint::TerminalEnqueued, active->id);
            }
          } catch (...) {
            failed_ = true;
            changed_.notify_all();
          }
        };
        serving::GenerateResult result;
        if (config_.prompt_preparer) {
          if (message.contains("prompt") ==
              message.contains("prompt_segments")) {
            throw std::invalid_argument(
                "supply exactly one of prompt and prompt_segments");
          }
          const char* field =
              message.contains("prompt") ? "prompt" : "prompt_segments";
          Json prompt = {{field, std::move(message.at(field))}};
          result = runtime_.generate(
              std::move(key),
              serving::PromptPreparation{
                  [prompt = std::move(prompt),
                   adapter = config_.prompt_preparer](
                      const serving::PromptPreparationContext& context) {
                    return adapter(prompt, context);
                  }},
              std::move(options),
              std::move(sink));
        } else {
          result = runtime_.generate(
              std::move(key),
              prompt_input(message),
              std::move(options),
              std::move(sink));
        }
        checkpoint(Checkpoint::BeforeBind, id);
        serving::RequestHandle cancel;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (const auto* error = std::get_if<serving::ServingError>(&result)) {
            auto response = failure(*error);
            response["admitted"] = false;
            complete(op, std::move(response));
          } else {
            op->handle = std::get<serving::RequestHandle>(std::move(result));
            if (op->cancelled)
              cancel = op->handle;
          }
        }
        if (hooks_.handle_bound && op->handle.id() != 0)
          hooks_.handle_bound(id, op->handle);
        checkpoint(Checkpoint::Bound, id);
        cancel.cancel();
      } else if (name == "cancel") {
        fields(message, {"op", "request_id", "target_request_id"});
        const auto target =
            unsigned_integer(message.at("target_request_id"), true);
        serving::RequestHandle cancel;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          const auto it = operations_.find(target);
          if (it != operations_.end() && !it->second->terminal) {
            it->second->cancelled = true;
            if (it->second->requires_proof) {
              discard_text(it->second);
            }
            cancel = it->second->handle;
          }
          complete(op, {{"cancelled", true}});
        }
        cancel.cancel();
      } else if (name == "open" || name == "close" || name == "reset") {
        fields(message, {"op", "request_id", "session_id"});
        auto key = session_key(message);
        const char* ack = name == "open" ? "opened"
            : name == "close"            ? "closed"
                                         : "reset";
        auto completion = [this, weak = std::weak_ptr<Operation>(op), ack](
                              serving::LifecycleResult error,
                              std::optional<bool> existed) {
          try {
            if (auto active = weak.lock()) {
              {
                std::lock_guard<std::mutex> lock(mutex_);
                if (failed_)
                  return;
                auto response = error ? failure(*error) : Json{{ack, true}};
                if (!error && existed.has_value())
                  response["existed"] = *existed;
                complete(active, std::move(response));
              }
              checkpoint(Checkpoint::TerminalEnqueued, active->id);
            }
          } catch (...) {
            failed_ = true;
            changed_.notify_all();
          }
        };
        if (name == "close") {
          runtime_.close_session_with_result_async(
              std::move(key),
              [completion =
                   std::move(completion)](serving::CloseResult result) {
                completion(std::move(result.error), result.existed);
              });
        } else {
          auto lifecycle = [completion = std::move(completion)](
                               serving::LifecycleResult error) {
            completion(std::move(error), std::nullopt);
          };
          if (name == "open")
            runtime_.open_session_async(std::move(key), std::move(lifecycle));
          else
            runtime_.reset_session_async(std::move(key), std::move(lifecycle));
        }
      } else {
        throw std::invalid_argument("unsupported or missing op");
      }
    } catch (const std::exception& error) {
      std::lock_guard<std::mutex> lock(mutex_);
      complete(op, failure("invalid_argument", error.what()));
    }
  }

  void read_loop() {
    std::string line;
    char buffer[4096];
    while (!failed_) {
      pollfd descriptor{input_, POLLIN, 0};
      const auto ready = poll(&descriptor, 1, 20);
      if (ready < 0 && errno == EINTR)
        continue;
      if (ready < 0)
        throw std::runtime_error("input poll failed");
      if (ready == 0)
        continue;
      const auto count = read(input_, buffer, sizeof(buffer));
      if (count < 0 && (errno == EINTR || errno == EAGAIN))
        continue;
      if (count < 0)
        throw std::runtime_error("input read failed");
      if (count == 0) {
        if (!line.empty())
          throw std::runtime_error("incomplete input frame");
        return;
      }
      for (ssize_t i = 0; i < count && !failed_; ++i) {
        if (line.size() + 1 > config_.max_input_frame_bytes)
          throw std::runtime_error("input frame exceeds limit");
        if (buffer[i] == '\n') {
          request(line);
          line.clear();
        } else
          line += buffer[i];
      }
    }
  }

  void write_loop() {
    try {
      while (!failed_) {
        Frame frame;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          changed_.wait(
              lock, [this] { return failed_ || drained_ || !queue_.empty(); });
          if (failed_ || queue_.empty())
            return;
          frame = std::move(queue_.front());
          queue_.pop_front();
          if (frame.operation && !frame.terminal) {
            --frame.operation->frames;
            frame.operation->bytes -= frame.bytes.size();
          }
        }
        const auto deadline = Clock::now() + config_.write_timeout;
        std::size_t offset = 0;
        const auto payload_size = frame.bytes.size() - (frame.terminal ? 1 : 0);
        while (offset < frame.bytes.size() && !failed_) {
          if (Clock::now() >= deadline)
            throw std::runtime_error("output deadline exceeded");
          pollfd descriptor{output_, POLLOUT, 0};
          auto ready = poll(&descriptor, 1, 20);
          if (ready < 0 && errno == EINTR)
            continue;
          if (ready < 0)
            throw std::runtime_error("output poll failed");
          if (ready == 0)
            continue;
          ssize_t count;
          if (frame.terminal && offset == payload_size) {
            // Publish the JSONL delimiter and release admission atomically
            // with respect to the reader. Only this nonblocking byte write
            // runs locked; polling and payload writes always run unlocked.
            const auto error = hooks_.terminal_write_error
                ? hooks_.terminal_write_error(frame.operation->id)
                : 0;
            if (error) {
              errno = error;
              count = -1;
            } else {
              std::lock_guard<std::mutex> lock(mutex_);
              count = write(output_, frame.bytes.data() + offset, 1);
              if (count == 1) {
                const auto& op = frame.operation;
                operations_.erase(op->id);
                --budget(*op);
              }
            }
          } else {
            count = write(
                output_, frame.bytes.data() + offset, payload_size - offset);
          }
          if (count < 0 && (errno == EINTR || errno == EAGAIN))
            continue;
          if (count <= 0)
            throw std::runtime_error("output write failed");
          offset += count;
        }
        if (offset == frame.bytes.size() && frame.operation && frame.terminal) {
          checkpoint(Checkpoint::TerminalPublished, frame.operation->id);
        }
      }
    } catch (...) {
      failed_ = true;
      changed_.notify_all();
    }
  }

  serving::ServingRuntime& runtime_;
  int input_, output_;
  MultiplexedWorkerConfig config_;
  testing::WorkerTestHooks hooks_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::unordered_map<Id, std::shared_ptr<Operation>> operations_;
  std::deque<Frame> queue_;
  std::size_t requests_ = 0, session_controls_ = 0, controls_ = 0;

  // mutex_ held.
  std::size_t& budget(const Operation& op) {
    return op.control        ? controls_
        : op.session_control ? session_controls_
                             : requests_;
  }
  std::atomic<bool> failed_{false};
  bool drained_ = false;
  std::thread writer_;
};
} // namespace

int run_multiplexed_worker(
    serving::ServingRuntime& runtime,
    int input_fd,
    int output_fd,
    MultiplexedWorkerConfig config) {
  return testing::run_multiplexed_worker(
      runtime, input_fd, output_fd, config, {});
}

int testing::run_multiplexed_worker(
    serving::ServingRuntime& runtime,
    int input_fd,
    int output_fd,
    MultiplexedWorkerConfig config,
    WorkerTestHooks hooks) {
  if (config.max_inflight_requests == 0 || config.max_frame_bytes < 1024 ||
      config.token_frames_per_request == 0 ||
      config.token_bytes_per_request == 0 ||
      config.write_timeout.count() <= 0 ||
      config.startup_timeout.count() <= 0) {
    runtime.shutdown();
    return 1;
  }
  if (config.max_input_frame_bytes == 0) {
    config.max_input_frame_bytes = config.max_frame_bytes;
  }
  return Worker(runtime, input_fd, output_fd, config, std::move(hooks)).run();
}
} // namespace executorch::examples::llm_server
