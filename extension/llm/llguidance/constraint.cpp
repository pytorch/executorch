/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/extension/llm/llguidance/constraint.h>

#include <llguidance.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <utility>

namespace executorch::extension::llm::llguidance {
namespace {

using NativeTokenizer =
    std::unique_ptr<LlgTokenizer, decltype(&llg_free_tokenizer)>;
using NativeMatcher = std::unique_ptr<LlgMatcher, decltype(&llg_free_matcher)>;

// The C ABI requires NUL-terminated UTF-8, not arbitrary byte strings. Token
// bytes delivered *by* the C ABI are length-delimited and are not subject to
// this check (in particular, an encoded U+0000 is valid there).
bool valid_c_text(std::string_view s) {
  for (size_t i = 0; i < s.size();) {
    const uint8_t lead = s[i++];
    if (lead == 0)
      return false;
    if (lead < 0x80)
      continue;
    if (lead < 0xc2 || lead > 0xf4)
      return false;
    const size_t count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    if (s.size() - i < count)
      return false;
    const uint8_t second = s[i];
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
        (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) {
      return false;
    }
    for (size_t j = 0; j < count; ++j) {
      if ((static_cast<uint8_t>(s[i++]) & 0xc0) != 0x80)
        return false;
    }
  }
  return true;
}

const char* native_kind(GrammarKind kind) {
  switch (kind) {
    case GrammarKind::Lark:
      return "lark";
    case GrammarKind::JsonSchema:
      return "json_schema";
    case GrammarKind::Regex:
      return "regex";
  }
  return nullptr;
}

} // namespace

struct Tokenizer::Impl {
  explicit Impl(TokenizerConfig& config)
      : vocab(config.vocab_size),
        stops(config.additional_stop_tokens),
        encode(std::move(config.encode)) {
    stops.push_back(config.eos_token);
    std::sort(stops.begin(), stops.end());
  }

  static size_t tokenize(
      const void* user,
      const uint8_t* bytes,
      size_t len,
      uint32_t* out,
      size_t capacity) noexcept {
    auto& self = *static_cast<const Impl*>(user);
#if ET_HAS_EXCEPTIONS
    try {
#endif
      std::lock_guard<std::mutex> lock(self.encode_mutex);
      if (self.callback_failed)
        return 0;
      std::vector<batching::Token> ids;
      if ((!bytes && len) || (!out && capacity) ||
          !self.encode(
              std::string_view(
                  len ? reinterpret_cast<const char*>(bytes) : "", len),
              ids) ||
          std::any_of(ids.begin(), ids.end(), [&](auto id) {
            return id >= self.vocab;
          })) {
        self.callback_failed = true;
        return 0;
      }
      for (size_t i = 0; i < std::min(capacity, ids.size()); ++i) {
        out[i] = static_cast<uint32_t>(ids[i]);
      }
      return ids.size(); // Report the required capacity even on a sizing call.
#if ET_HAS_EXCEPTIONS
    } catch (...) {
      self.callback_failed = true;
      return 0; // Never unwind from C++ into Rust.
    }
#endif
  }

  size_t words() const {
    return (static_cast<size_t>(vocab) + 31) / 32;
  }
  bool is_stop(uint32_t id) const {
    return std::binary_search(stops.begin(), stops.end(), id);
  }
  const uint32_t vocab;
  std::vector<uint32_t> stops;
  decltype(TokenizerConfig::encode) encode;
  mutable std::atomic<bool> callback_failed{false};
  mutable std::mutex encode_mutex;
  // Direct operations on the shared C tokenizer handle run one at a time;
  // independent matcher handles can still advance on separate threads.
  std::mutex native_mutex;
  NativeTokenizer native{
      nullptr,
      llg_free_tokenizer}; // Destroy before callback state.
};

struct Matcher::Impl {
  std::shared_ptr<Tokenizer::Impl> tokenizer;
  NativeMatcher native;
  bool consumed_stop = false;
};

Tokenizer::Tokenizer(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

std::shared_ptr<Tokenizer> Tokenizer::create(
    TokenizerConfig config,
    std::string& error) {
  error.clear();
  if (!config.encode || config.vocab_size == 0 ||
      config.eos_token >= config.vocab_size ||
      config.additional_stop_tokens.size() >= config.vocab_size ||
      config.tokenizer_json.empty() || !valid_c_text(config.tokenizer_json)) {
    error = "invalid LLGuidance tokenizer configuration";
    return nullptr;
  }
  auto impl = std::make_shared<Impl>(config);
  if (impl->stops.back() >= config.vocab_size ||
      std::adjacent_find(impl->stops.begin(), impl->stops.end()) !=
          impl->stops.end()) {
    error = "stop IDs must be distinct and inside the model vocabulary";
    return nullptr;
  }
  std::vector<const char*> slices;
  for (const auto& slice : config.slices) {
    if (slice.empty() || !valid_c_text(slice)) {
      error = "invalid tokenizer slice";
      return nullptr;
    }
    slices.push_back(slice.c_str());
  }
  slices.push_back(nullptr);
  LlgTokenizerInitV2 init{};
  init.struct_size = sizeof(init);
  init.vocab_size = config.vocab_size;
  init.tok_eos = config.eos_token;
  init.tok_eos_extra = config.additional_stop_tokens.data();
  init.tok_eos_extra_count =
      static_cast<uint32_t>(config.additional_stop_tokens.size());
  init.tokenizer_json = config.tokenizer_json.c_str();
  init.tokenize_fn = Impl::tokenize;
  init.tokenize_user_data = impl.get();
  init.tokenize_assumes_string = config.tokenize_assumes_string;
  init.use_approximate_greedy_tokenize_fn = false;
  init.slices = config.slices.empty() ? nullptr : slices.data();
  char message[1024]{};
  impl->native.reset(llg_new_tokenizer_v2(&init, message, sizeof(message)));
  if (!impl->native || impl->callback_failed) {
    error = message[0] ? message : "native tokenizer initialization failed";
    return nullptr;
  }
  return std::shared_ptr<Tokenizer>(new Tokenizer(std::move(impl)));
}

uint32_t Tokenizer::vocab_size() const {
  return impl_->vocab;
}

bool Tokenizer::tokenize(
    std::string_view bytes,
    std::vector<batching::Token>& ids) const {
  ids.clear();
  std::lock_guard<std::mutex> lock(impl_->native_mutex);
  if (impl_->callback_failed)
    return false;
  const auto* input =
      reinterpret_cast<const uint8_t*>(bytes.empty() ? "" : bytes.data());
  const auto n =
      llg_tokenize_bytes(impl_->native.get(), input, bytes.size(), nullptr, 0);
  if (impl_->callback_failed)
    return false;
  if (!n)
    return true;
  std::vector<uint32_t> out(n);
  if (llg_tokenize_bytes(
          impl_->native.get(), input, bytes.size(), out.data(), n) != n ||
      impl_->callback_failed ||
      std::any_of(
          out.begin(), out.end(), [&](auto id) { return id >= impl_->vocab; }))
    return false;
  ids.assign(out.begin(), out.end());
  return true;
}

std::unique_ptr<Matcher> Tokenizer::compile(
    GrammarKind kind,
    const std::string& grammar,
    std::string& error) const {
  error.clear();
  const char* format = native_kind(kind);
  if (!format || !valid_c_text(grammar)) {
    error = "invalid grammar kind or grammar text";
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(impl_->native_mutex);
  if (impl_->callback_failed) {
    error = "tokenizer callback failed";
    return nullptr;
  }
  LlgConstraintInit init{};
  llg_constraint_init_set_defaults(&init, impl_->native.get());
  init.log_buffer_level = init.log_stderr_level = 0;
  init.ff_tokens_ok = init.backtrack_ok = false;
  NativeMatcher matcher(
      llg_new_matcher(&init, format, grammar.c_str()), llg_free_matcher);
  if (!matcher) {
    error = "native matcher creation failed";
    return nullptr;
  }
  if (const char* message = llg_matcher_get_error(matcher.get())) {
    error = message;
    return nullptr;
  }
  if (impl_->callback_failed ||
      llg_matcher_get_mask_byte_size(matcher.get()) !=
          impl_->words() * sizeof(uint32_t)) {
    error = "invalid native tokenizer callback or mask width";
    return nullptr;
  }
  return std::unique_ptr<Matcher>(new Matcher(
      std::make_unique<Matcher::Impl>(
          Matcher::Impl{impl_, std::move(matcher)})));
}

Matcher::Matcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Matcher::~Matcher() = default;

bool Matcher::failed() const {
  return impl_->tokenizer->callback_failed ||
      llg_matcher_is_error(impl_->native.get()) ||
      llg_matcher_is_cancelled(impl_->native.get());
}

std::unique_ptr<Matcher> Matcher::clone() const {
  if (failed())
    return nullptr;
  NativeMatcher copy(llg_clone_matcher(impl_->native.get()), llg_free_matcher);
  if (!copy || llg_matcher_is_error(copy.get()) ||
      llg_matcher_is_cancelled(copy.get()) || impl_->tokenizer->callback_failed)
    return nullptr;
  return std::unique_ptr<Matcher>(new Matcher(
      std::make_unique<Impl>(
          Impl{impl_->tokenizer, std::move(copy), impl_->consumed_stop})));
}

std::unique_ptr<batching::TokenConstraint> Matcher::fork() const {
  return clone();
}
bool Matcher::accepting() const {
  return !failed() && llg_matcher_is_accepting(impl_->native.get()) &&
      !failed();
}
bool Matcher::terminated() const {
  return impl_->consumed_stop;
}

bool Matcher::accept(batching::Token token) {
  if (terminated() || token >= impl_->tokenizer->vocab || failed())
    return false;
  const auto id = static_cast<uint32_t>(token);
  const bool stop = impl_->tokenizer->is_stop(id);
  if (stop && !accepting())
    return false;
  auto* native = impl_->native.get();
  // At some complete productions the SDK stops the parser before the model
  // actually samples EOS. In that state only an explicit model stop is legal.
  if (llg_matcher_is_stopped(native)) {
    if (!stop)
      return false;
  } else if (llg_matcher_consume_token(native, id) != 0 || failed()) {
    return false;
  }
  impl_->consumed_stop = stop;
  return true;
}

bool Matcher::fill_mask(int32_t* words, size_t num_words) const {
  if (!words || num_words != impl_->tokenizer->words() || terminated() ||
      failed())
    return false;
  auto* native = impl_->native.get();
  auto* bits = reinterpret_cast<uint32_t*>(words);
  const bool can_stop = accepting();
  if (llg_matcher_is_stopped(native)) {
    std::fill_n(bits, num_words, 0u);
    if (!can_stop)
      return false;
  } else if (
      llg_matcher_compute_mask_into(native, bits, num_words * sizeof(*bits)) !=
          0 ||
      failed()) {
    return false;
  }
  for (auto stop : impl_->tokenizer->stops) {
    const uint32_t bit = uint32_t{1} << (stop % 32);
    if (can_stop)
      bits[stop / 32] |= bit;
    else
      bits[stop / 32] &= ~bit;
  }
  if (const auto tail = impl_->tokenizer->vocab % 32)
    bits[num_words - 1] &= (uint32_t{1} << tail) - 1;
  return !failed() &&
      std::any_of(bits, bits + num_words, [](auto word) { return word != 0; });
}

} // namespace executorch::extension::llm::llguidance
