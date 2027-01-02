/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include "atem_provider.h"
#include <executorch/examples/llm_server/cpp/labeled_text.h>
#include <algorithm>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include "header_plan.h"
#include "prose_scanner.h"

namespace executorch::extension::llm::muse_glimmer::atem {
namespace wire = executorch::examples::llm_server;
namespace {
using Token = batching::Token;
enum class Role : uint8_t { Control, Self, User, Commentary, ToolBody };
constexpr std::string_view wire_name(Role role) {
  constexpr std::string_view names[] = {
      "hidden", "self", "user", "commentary", "hidden"};
  return names[static_cast<size_t>(role)];
}
struct TaggedId {
  uint32_t id;
  Role role;
};
struct BodySpan {
  uint64_t begin, end;
  std::string recipient;
};
using Header = std::pair<uint64_t, std::string>;
// Snapshots share their immutable prefix. Draft forks never copy all earlier
// calls, nor can a rejected draft append to the owner's list.
template <class T>
struct History {
  struct Link {
    T value;
    std::shared_ptr<const Link> previous;
  };
  std::shared_ptr<const Link> tail;
  void add(T value) {
    tail = std::make_shared<Link>(Link{std::move(value), tail});
  }
  std::vector<T> snapshot() const {
    std::vector<T> result;
    for (auto* p = tail.get(); p; p = p->previous.get())
      result.push_back(p->value);
    std::reverse(result.begin(), result.end());
    return result;
  }
};
class OutputReceipt final : public wire::GenerationOutputProof {
 public:
  explicit OutputReceipt(std::shared_ptr<const ModelTokenizer> owner)
      : model(std::move(owner)) {}
  bool annotate(const std::string& text, nlohmann::json& extra) override {
    return annotate_impl(text, extra, nullptr);
  }
  bool annotate_for_wire(
      const std::string& text,
      nlohmann::json& extra,
      std::optional<std::string>& replacement) override {
    return annotate_impl(text, extra, &replacement);
  }
  bool annotate_impl(
      const std::string& text,
      nlohmann::json& extra,
      std::optional<std::string>* replacement) {
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<wire::LabeledText<Role>::Run> runs;
    const bool verified = replacement
        ? projection.consume_for_display(
              text,
              runs,
              [](Role role) { return role != Role::Control; },
              *replacement)
        : projection.consume(text, runs);
    if (!verified)
      return false;
    nlohmann::json parts = nlohmann::json::array();
    // Control and body bytes have distinct proof labels. Coalesce them only
    // after source and scalar boundaries have been checked: both are hidden.
    for (size_t i = 0; i < runs.size();) {
      const auto name = wire_name(runs[i].label);
      size_t bytes = 0;
      do {
        bytes += runs[i++].bytes;
      } while (i < runs.size() && wire_name(runs[i].label) == name);
      parts.push_back({name, bytes});
    }
    extra["atem_stream"] = {
        {"seq", projection.frames() - 1}, {"parts", std::move(parts)}};
    return true;
  }
  bool finish(const std::vector<uint64_t>& ids, nlohmann::json& extra)
      override {
    std::lock_guard<std::mutex> lock(mutex);
    if (!sealed || !projection.complete() || projection.records() != ids.size())
      return false;
    nlohmann::json body = nlohmann::json::array(),
                   channels = nlohmann::json::array();
    uint64_t previous = 0;
    for (const auto& span : spans) {
      if (span.begin < previous || span.end <= span.begin ||
          span.end > ids.size())
        return false;
      body.push_back({span.begin, span.end, span.recipient});
      previous = span.end;
    }
    for (const auto& [off, recipient] : headers) {
      if (off >= ids.size() || ids[off] != kMessage)
        return false;
      channels.push_back({off, recipient});
    }
    extra = {
        {"atem_stream_frames", projection.frames()},
        {"atem_body_spans", std::move(body)},
        {"atem_channel_headers", std::move(channels)}};
    if (tool_set_from_self.has_value())
      extra["atem_unresolved_self_transition"] = {
          {"tool_set_from_self", *tool_set_from_self}};
    else if (unresolved_self_transition)
      extra["atem_unresolved_self_transition"] = true;
    return true;
  }
  // Keeps the FIFO's byte views valid after the cursor is released. The
  // per-generation mutex protects model output from the transport callbacks.
  const std::shared_ptr<const ModelTokenizer> model;
  std::mutex mutex;
  wire::LabeledText<Role> projection;
  bool sealed = false;
  bool unresolved_self_transition = false;
  std::optional<size_t> tool_set_from_self;
  std::vector<BodySpan> spans;
  std::vector<Header> headers;
};
enum class Phase { Header, AwaitStart, Body, Prose, Terminal };
enum class Ownership { Root, Generation, Speculative };
enum class QuotedCandidate : uint8_t { None, InProtection, FencedReply };
class Cursor final : public batching::TokenConstraint {
 public:
  Cursor(
      std::shared_ptr<const HeaderPlan> plan,
      std::shared_ptr<OutputReceipt> receipt)
      : plan_(std::move(plan)), receipt_(std::move(receipt)) {
    if (!plan_->prefilled_recipient.empty())
      open(plan_->prefilled_recipient);
  }
  std::unique_ptr<batching::TokenConstraint> fork() const override {
    auto body = body_ ? body_->clone() : nullptr;
    if (body_ && !body)
      return nullptr;
    return std::unique_ptr<Cursor>(new Cursor(*this, std::move(body)));
  }
  bool supports_background_preparation() const override {
    return true;
  }
  bool unrestricted_next() const noexcept override {
    return phase_ == Phase::Prose && !failed_;
  }
  bool terminated() const override {
    return phase_ == Phase::Terminal;
  }
  bool fill_mask(int32_t* out, size_t n) const override {
    if (!out || n != kMaskWords || failed_ || terminated())
      return false;
    auto allow = [out](uint32_t id) {
      reinterpret_cast<uint32_t*>(out)[id / 32] |= uint32_t{1} << (id % 32);
    };
    switch (phase_) {
      case Phase::Prose:
        std::fill_n(out, n, -1);
        return true;
      case Phase::Body: {
        if (!body_->fill_mask(out, n))
          return false;
        auto bits = reinterpret_cast<uint32_t*>(out);
        auto allows = [bits](uint32_t id) {
          return bits[id / 32] & (uint32_t{1} << (id % 32));
        };
        if (allows(kEndOfText) && allows(kEndOfTurn))
          allow(kEndOfMessage);
        return true;
      }
      case Phase::AwaitStart:
        std::fill_n(out, n, 0);
        allow(kStart);
        return true;
      case Phase::Header: {
        std::fill_n(out, n, 0);
        auto& node = plan_->nodes[header_node_];
        for (auto edge : node.tokens)
          allow(edge.first);
        if (!node.recipient.empty())
          allow(kMessage);
        return true;
      }
      case Phase::Terminal:
        return false;
    }
    return false;
  }
  bool accept(Token token) override {
    try {
      auto before = phase_;
      if (!advance(token)) {
        failed_ = true;
        return false;
      }
      if (owner_ == Ownership::Generation) {
        if (staged_.size() >= 256) {
          failed_ = true;
          return false;
        }
        Role role = Role::Control;
        if (before == Phase::Prose && phase_ == Phase::Prose)
          role = prose_role_;
        else if (before == Phase::Body && phase_ == Phase::Body)
          role = Role::ToolBody;
        staged_.push_back({static_cast<uint32_t>(token), role});
      }
      return true;
    } catch (...) {
      failed_ = true;
      return false;
    }
  }
  bool on_retained(const std::vector<Token>& ids, bool terminal) noexcept
      override {
    try {
      if (owner_ != Ownership::Generation)
        return false;
      std::lock_guard<std::mutex> lock(receipt_->mutex);
      auto& output = receipt_->projection;
      if (failed_ || ambiguous_ || receipt_->sealed || output.invalid() ||
          ids.size() != staged_.size()) {
        output.invalidate();
        return false;
      }
      for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] != staged_[i].id) {
          output.invalidate();
          return false;
        }
      for (auto item : staged_)
        if (item.id != kEndOfTurn && item.id != kEndOfText &&
            !output.record(item.role, plan_->model->bytes[item.id]))
          return false;
      staged_.clear();
      if (terminal) {
        receipt_->spans = spans_.snapshot();
        receipt_->headers = headers_.snapshot();
        receipt_->unresolved_self_transition =
            quoted_candidate_ == QuotedCandidate::FencedReply ||
            (quoted_candidate_ == QuotedCandidate::InProtection &&
             scanner_.unclosed_at_end());
        // An unresolved tool candidate can invalidate a real call before it
        // as well as one after it. A span proves a body, not a complete set.
        if (phase_ == Phase::Body || !receipt_->spans.empty())
          receipt_->tool_set_from_self = first_fenced_tool_self_;
        receipt_->sealed = true;
      }
      return true;
    } catch (...) {
      failed_ = true;
      return false;
    }
  }

 private:
  Cursor(const Cursor& parent, std::unique_ptr<llguidance::Matcher> body)
      : plan_(parent.plan_),
        receipt_(parent.receipt_),
        owner_(
            parent.owner_ == Ownership::Root ? Ownership::Generation
                                             : Ownership::Speculative),
        phase_(parent.phase_),
        header_node_(parent.header_node_),
        body_(std::move(body)),
        scanner_(parent.scanner_),
        quoted_message_(parent.quoted_message_),
        quoted_header_(parent.quoted_header_),
        quoted_eom_(parent.quoted_eom_),
        quoted_candidate_(parent.quoted_candidate_),
        channel_count_(parent.channel_count_),
        first_fenced_tool_self_(parent.first_fenced_tool_self_),
        position_(parent.position_),
        body_begin_(parent.body_begin_),
        active_recipient_(parent.active_recipient_),
        headers_(parent.headers_),
        spans_(parent.spans_),
        ambiguous_(parent.ambiguous_),
        failed_(parent.failed_),
        prose_role_(parent.prose_role_) {}
  void open(const std::string& name) {
    ++channel_count_; // Includes an authenticated prefilled channel.
    if (name != "self")
      quoted_candidate_ = QuotedCandidate::None;
    if (is_reserved(name)) {
      phase_ = Phase::Prose;
      prose_role_ = name == "self" ? Role::Self
          : name == "user"         ? Role::User
                                   : Role::Commentary;
      scanner_.begin_prose();
      return;
    }
    scanner_.reset();
    body_ = plan_->model->open_body(name);
    if (!body_)
      throw std::runtime_error("could not initialize ATEM body");
    phase_ = Phase::Body;
    active_recipient_ = &name;
    body_begin_ = position_;
  }
  // Recognize messages quoted in prose without entering Body or changing the
  // live channel. Only an unresolved private message gets a terminal warning.
  void observe_protected_header(Token id, bool literal_eom) {
    if (scanner_.left_protection() || !scanner_.in_protection()) {
      quoted_message_.reset();
      quoted_header_.reset();
      quoted_eom_ = false;
      if (quoted_candidate_ == QuotedCandidate::InProtection)
        quoted_candidate_ = QuotedCandidate::None;
    }
    if (!scanner_.in_protection())
      return;
    if (literal_eom) {
      quoted_header_.reset();
      quoted_eom_ = true;
      return;
    }
    if (quoted_eom_) {
      quoted_eom_ = false;
      if (id == kStart)
        quoted_header_ = HeaderPlan::kSubsequent;
      return;
    }
    if (!quoted_header_)
      return;
    const auto& node = plan_->nodes[*quoted_header_];
    quoted_header_.reset();
    if (id == kMessage) {
      if (!node.recipient.empty()) {
        if (prose_role_ == Role::Self) {
          // A Markdown fence in the quoted answer is indistinguishable from
          // the end of the original example. It cannot settle a lost reply;
          // only an authenticated non-self header can do that (see open()).
          if (scanner_.in_fence() && node.recipient != "self") {
            quoted_candidate_ = QuotedCandidate::FencedReply;
            if (!is_reserved(node.recipient) && !first_fenced_tool_self_)
              first_fenced_tool_self_ = channel_count_ - 1;
          } else if (quoted_candidate_ == QuotedCandidate::None) {
            quoted_candidate_ = QuotedCandidate::InProtection;
          }
        }
        if (scanner_.in_parameter_value() && !is_reserved(node.recipient))
          quoted_message_.emplace();
      }
    } else {
      for (const auto& [token, next] : node.tokens) {
        if (token == id) {
          quoted_header_ = next;
          break;
        }
      }
    }
  }
  bool advance(Token id) {
    if (failed_ || terminated() || id >= kVocabularySize)
      return false;
    switch (phase_) {
      case Phase::Header: {
        const auto& node = plan_->nodes[header_node_];
        if (id == kMessage) {
          if (node.recipient.empty())
            return false;
          headers_.add({position_++, node.recipient});
          open(node.recipient);
          return true;
        }
        for (auto [token, next] : node.tokens)
          if (id == token) {
            header_node_ = next;
            ++position_;
            return true;
          }
        return false;
      }
      case Phase::AwaitStart:
        if (id != kStart)
          return false;
        ++position_;
        header_node_ = HeaderPlan::kSubsequent;
        phase_ = Phase::Header;
        return true;
      case Phase::Prose:
        if (id == kEndOfText || id == kEndOfTurn)
          phase_ = Phase::Terminal;
        else if (!ambiguous_) {
          bool literal_eom = false;
          if (id == kEndOfMessage) {
            auto action = scanner_.on_eom();
            if (action == EomAction::Boundary)
              phase_ = Phase::AwaitStart;
            else if (action == EomAction::Reject)
              ambiguous_ = true;
            else
              literal_eom = true;
          } else {
            // An undecidable lexical prefix is still prose in its current
            // role. Only an actual EOM can ask us to choose a new role.
            scanner_.consume(
                plan_->model->bytes[id],
                quoted_message_ ? &*quoted_message_ : nullptr,
                id == kStart || id == kMessage);
          }
          observe_protected_header(id, literal_eom);
        }
        ++position_;
        return true;
      case Phase::Body: {
        const bool handoff = id == kEndOfMessage && body_->accepting();
        if (body_->failed() || (!handoff && !body_->accept(id)))
          return false;
        if (handoff || id == kEndOfText || id == kEndOfTurn) {
          if (!handoff && !body_->terminated())
            return false;
          spans_.add({body_begin_, position_, *active_recipient_});
          body_.reset();
          phase_ = handoff ? Phase::AwaitStart : Phase::Terminal;
        }
        ++position_;
        return true;
      }
      case Phase::Terminal:
        return false;
    }
    return false;
  }
  std::shared_ptr<const HeaderPlan> plan_;
  std::shared_ptr<OutputReceipt> receipt_;
  Ownership owner_ = Ownership::Root;
  Phase phase_ = Phase::Header;
  size_t header_node_ = HeaderPlan::kFirst;
  std::unique_ptr<llguidance::Matcher> body_;
  SelectiveScan scanner_;
  std::optional<SelectiveScan> quoted_message_;
  std::optional<size_t> quoted_header_;
  bool quoted_eom_ = false;
  QuotedCandidate quoted_candidate_ = QuotedCandidate::None;
  size_t channel_count_ = 0;
  std::optional<size_t> first_fenced_tool_self_;
  uint64_t position_ = 0, body_begin_ = 0;
  // Points into the immutable plan, including its optional prefilled recipient.
  const std::string* active_recipient_ = nullptr;
  History<Header> headers_;
  History<BodySpan> spans_;
  bool ambiguous_ = false, failed_ = false;
  Role prose_role_ = Role::Control;
  std::vector<TaggedId> staged_;
};
} // namespace
wire::GenerationConstraintProvider make_provider(
    const std::string& path,
    int vocab_size,
    const std::vector<uint64_t>& stops) {
  if (vocab_size != int(kVocabularySize) ||
      std::set<uint64_t>(stops.begin(), stops.end()) !=
          std::set<uint64_t>{kEndOfText, kEndOfTurn})
    throw std::invalid_argument(
        "selective ATEM requires Glimmer 1.5 vocabulary and stop tokens");
  auto model = std::make_shared<ModelTokenizer>(path);
  wire::GenerationConstraintProvider provider;
  provider.request_field = "atem_grammar";
  provider.capabilities = {
      {"supports_atem_grammar", true},
      {"supports_atem_selective_v1", true},
      {"supports_atem_atomic_tool_sets", true},
      {"supports_atem_stream_v1", true}};
  provider.requires_output_proof = true;
  provider.compile = [model](const std::string& spec) {
    auto plan = std::make_shared<HeaderPlan>(model, spec);
    auto receipt = std::make_shared<OutputReceipt>(model);
    return wire::PreparedGenerationConstraint{
        std::make_shared<Cursor>(std::move(plan), receipt), receipt};
  };
  return provider;
}
} // namespace executorch::extension::llm::muse_glimmer::atem
