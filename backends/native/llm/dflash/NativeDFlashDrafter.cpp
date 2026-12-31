// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/llm/dflash/NativeDFlashDrafter.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <executorch/backends/native/llm/batching/native_executor.h>
#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/runtime/platform/log.h>

namespace ptn {

namespace batching = executorch::extension::llm::batching;
namespace spec = batching::speculative;

namespace {

// A request the drafter refuses before it writes anything.
struct Refused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Consecutive context rows of one owner: lease rows, or its held row.
struct Rows {
  const NativeTapRows* lease = nullptr;
  int64_t first = 0;
  int64_t count = 0;
};

// Takes the first `n` rows off `rows`.
std::vector<Rows> take(std::vector<Rows>& rows, int64_t n) {
  std::vector<Rows> taken;
  while (n > 0) {
    if (rows.empty()) {
      throw std::logic_error("NativeDFlashDrafter: took past an owner's rows");
    }
    Rows& front = rows.front();
    const int64_t count = std::min(n, front.count);
    taken.push_back({front.lease, front.first, count});
    front.first += count;
    front.count -= count;
    n -= count;
    if (front.count == 0) {
      rows.erase(rows.begin());
    }
  }
  return taken;
}

} // namespace

struct NativeDFlashDrafter::State {
  struct Handle {
    int32_t seq = 0;
    // Its row of the held rows.
    int slot = 0;
    // Whether its newest committed row is held rather than in the cache.
    bool held = false;
  };

  // An owner's context rows still to read, and the anchor its block follows.
  struct Work {
    Handle* handle = nullptr;
    std::vector<Rows> rows;
    int64_t count = 0;
    uint64_t anchor = 0;
  };

  EngineHost* host = nullptr;
  std::unique_ptr<DFlashDraft> draft;
  int max_sessions = 0;
  int64_t width = 0;
  int64_t max_context = 0;
  int64_t block = 0;
  bool on_host = false;
  // Rows [0, max_context) stage a call; row max_context + slot is a held row.
  std::shared_ptr<RowsBuffer> rows;
  std::vector<float> host_staging;
  std::vector<float> host_held;
  std::vector<int> free_slots;
  std::unordered_map<uint64_t, Handle> handles;
  uint64_t epoch = 0;
  uint64_t next_id = 1;
  size_t calls = 0;
  std::function<void()> before_draft_call;
  std::function<void()> before_publish;

  Handle* find(spec::DraftHandle wanted) {
    if (wanted.epoch != epoch) {
      return nullptr;
    }
    const auto it = handles.find(wanted.id);
    return it == handles.end() ? nullptr : &it->second;
  }

  // A handle's position is the rows its sequence caches plus the row it holds
  // back, if any: position() == draft->pos(seq) + held_rows(). Every count of
  // a handle's rows goes through these two.
  static int64_t held_rows(const Handle& handle) {
    return handle.held ? 1 : 0;
  }
  int64_t position(const Handle& handle) const {
    return draft->pos(handle.seq) + held_rows(handle);
  }

  int64_t slot_row(int slot) const {
    return max_context + slot;
  }

  // The rows `context` leases, checked against this drafter.
  const NativeTapRows* lease(const spec::ContextRows& context, size_t count) {
    if (count == 0) {
      return nullptr;
    }
    if (!context.taps || context.rows != count) {
      throw Refused("a span's tap rows do not match its tokens");
    }
    // The factory pairs this drafter only with a NativeExecutor.
    const auto* taps = static_cast<const NativeTapRows*>(context.taps.get());
    if (context.first > taps->rows() || count > taps->rows() - context.first ||
        static_cast<int64_t>(taps->row_elements()) != width) {
      throw Refused("tap rows outside the lease or of another width");
    }
    if (on_host ? taps->host_rows().size() < taps->rows() * width
                : !taps->buffer() || taps->buffer()->host() != rows->host()) {
      throw Refused("tap rows in other memory than the drafter reads");
    }
    return taps;
  }

  // Copies the rows of `from` to `out`: its lease's, or else the row held
  // back in `slot`.
  void copy_host(const Rows& from, int slot, float* out) const {
    const float* source = from.lease
        ? from.lease->host_rows().data() + from.first * width
        : host_held.data() + static_cast<int64_t>(slot) * width;
    std::copy_n(source, from.count * width, out);
  }

  // Stages each part of `from`, the rows `handle` reads, in call order from
  // row `first`.
  void
  stage(const Handle& handle, const std::vector<Rows>& from, int64_t first) {
    for (const Rows& part : from) {
      if (on_host) {
        copy_host(part, handle.slot, host_staging.data() + first * width);
      } else if (part.lease) {
        host->copy_rows(
            *part.lease->buffer(), {part.first, part.count}, *rows, first);
      } else {
        host->copy_rows(*rows, {slot_row(handle.slot), 1}, *rows, first);
      }
      first += part.count;
    }
  }

  // One draft call over `owners`, each reading its staged rows, proposing
  // `proposals` rows.
  std::vector<DFlashDraft::Proposal> run(
      const std::vector<Work>& owners,
      int proposals) {
    std::vector<DFlashDraft::Owner> call;
    int64_t first = 0;
    for (const Work& owner : owners) {
      call.push_back(
          {.seq = owner.handle->seq,
           .context = nullptr,
           .context_count = owner.count,
           .anchor = owner.anchor,
           .context_row = first});
      first += owner.count;
    }
    if (!draft->can_draft(call, proposals)) {
      throw Refused("the draft cache cannot take the call");
    }
    first = 0;
    for (size_t i = 0; i < owners.size(); ++i) {
      stage(*owners[i].handle, owners[i].rows, first);
      if (on_host) {
        call[i].context = host_staging.data() + first * width;
      }
      first += owners[i].count;
    }
    ++calls;
    if (before_draft_call) {
      before_draft_call();
    }
    std::vector<DFlashDraft::Proposal> out =
        draft->step(call, proposals, on_host ? nullptr : rows);
    for (const Work& owner : owners) {
      for (const Rows& part : owner.rows) {
        if (!part.lease) {
          owner.handle->held = false;
        }
      }
    }
    return out;
  }

  // Reads every owner's rows into its sequence, in context-only calls of up
  // to max_context rows and max_owners() owners; an owner's rows may span
  // calls.
  void absorb(std::vector<Work>& work) {
    const auto owners = static_cast<size_t>(draft->max_owners());
    size_t next = 0;
    while (true) {
      std::vector<Work> call;
      int64_t count = 0;
      while (next < work.size() && call.size() < owners &&
             count < max_context) {
        Work& owner = work[next];
        if (owner.count == 0) {
          ++next;
          continue;
        }
        const int64_t n = std::min(owner.count, max_context - count);
        call.push_back(
            {owner.handle, take(owner.rows, n), n, draft->mask_token()});
        owner.count -= n;
        count += n;
        if (owner.count == 0) {
          ++next;
        }
      }
      if (call.empty()) {
        return;
      }
      run(call, 1);
    }
  }

  // Bumps the epoch and frees every sequence: their state is unknown.
  void reset() {
    try {
      draft->clear();
    } catch (const std::exception& error) {
      ET_LOG(Error, "NativeDFlashDrafter: reset failed: %s", error.what());
    }
    handles.clear();
    free_slots.clear();
    for (int slot = max_sessions - 1; slot >= 0; --slot) {
      free_slots.push_back(slot);
    }
    ++epoch;
  }

  // Runs a mutating method: a refusal before any draft call changes nothing,
  // and anything after one resets.
  template <class F>
  bool guarded(const char* what, F&& f) {
    const size_t before = calls;
    try {
      return f();
    } catch (const Refused& error) {
      ET_LOG(Info, "NativeDFlashDrafter: %s refused: %s", what, error.what());
      // cppcheck-suppress knownConditionTrueFalse ; f() counts its draft calls
      if (calls != before) {
        reset();
      }
    } catch (const std::exception& error) {
      ET_LOG(Error, "NativeDFlashDrafter: %s failed: %s", what, error.what());
      reset();
    }
    return false;
  }

  // Records `seq` under a new handle and slot; on failure, the slot stays
  // free and the sequence is released.
  std::optional<spec::DraftHandle> publish(int32_t seq) {
    const uint64_t id = next_id;
    try {
      if (free_slots.empty()) {
        throw std::logic_error("NativeDFlashDrafter: no free held-row slot");
      }
      if (before_publish) {
        before_publish();
      }
      handles.emplace(id, Handle{seq, free_slots.back(), false});
    } catch (...) {
      draft->seq_rm(seq);
      throw;
    }
    free_slots.pop_back();
    ++next_id;
    return spec::DraftHandle{id, epoch};
  }
};

NativeDFlashDrafter::NativeDFlashDrafter(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

NativeDFlashDrafter::~NativeDFlashDrafter() = default;

std::unique_ptr<NativeDFlashDrafter> NativeDFlashDrafter::create(
    EngineHost& host,
    NativeDFlashDrafterConfig config) {
  if (config.max_sessions <= 0 || config.max_session_tokens <= 0) {
    throw std::invalid_argument(
        "NativeDFlashDrafter: sessions and their tokens must be positive");
  }
  // Every session may hold its whole context, and each owner of a call its
  // block beside it.
  const int64_t block =
      read_dflash_metadata(Package::load(config.draft_path)).block_size;
  constexpr int64_t kMaxCells = std::numeric_limits<int>::max();
  if (block < 2 || block > kMaxCells - config.max_session_tokens ||
      config.max_session_tokens + block > kMaxCells / config.max_sessions) {
    throw std::invalid_argument(
        "NativeDFlashDrafter: the draft has no block, or its cells exceed int "
        "range");
  }
  const int64_t cells = static_cast<int64_t>(config.max_sessions) *
      (config.max_session_tokens + block);
  auto state = std::make_unique<State>();
  state->host = &host;
  state->max_sessions = config.max_sessions;
  state->on_host = config.context_on_host;
  state->before_draft_call = std::move(config.before_draft_call_for_testing);
  state->before_publish = std::move(config.before_publish_for_testing);
  std::optional<int> draft_initial = config.initial_capacity;
  if (draft_initial && *draft_initial >= config.max_session_tokens) {
    draft_initial = static_cast<int>(cells);
  }
  state->draft = DFlashDraft::load(
      host,
      config.draft_path,
      config.cache_backend_id.c_str(),
      static_cast<int>(cells),
      config.half,
      config.import_base,
      std::move(config.shared_constants),
      config.execution_policy,
      config.max_sessions,
      config.kv_storage,
      draft_initial);
  state->width = state->draft->context_width();
  state->max_context = state->draft->max_context();
  state->block = state->draft->block_size();
  if (!state->on_host) {
    state->rows = host.create_rows_buffer(
        ScalarType::Float,
        state->max_context + config.max_sessions,
        state->width);
  }
  if (state->on_host) {
    state->host_staging.resize(
        static_cast<size_t>(state->max_context * state->width));
    state->host_held.resize(
        static_cast<size_t>(config.max_sessions * state->width));
  }
  for (int slot = config.max_sessions - 1; slot >= 0; --slot) {
    state->free_slots.push_back(slot);
  }
  return std::unique_ptr<NativeDFlashDrafter>(
      new NativeDFlashDrafter(std::move(state)));
}

spec::DrafterRequirements NativeDFlashDrafter::requirements() const {
  return {.taps = state_->draft->target_taps(), .committed_tokens = false};
}

std::optional<spec::DraftHandle> NativeDFlashDrafter::open() {
  State& s = *state_;
  if (s.free_slots.empty() ||
      s.draft->max_seqs() <= static_cast<int>(s.handles.size())) {
    return std::nullopt;
  }
  try {
    return s.publish(s.draft->seq_new());
  } catch (const std::exception& error) {
    ET_LOG(Info, "NativeDFlashDrafter: open refused: %s", error.what());
    return std::nullopt;
  }
}

void NativeDFlashDrafter::close(spec::DraftHandle draft) {
  State& s = *state_;
  const State::Handle* handle = s.find(draft);
  if (handle == nullptr) {
    return;
  }
  s.draft->seq_rm(handle->seq);
  s.free_slots.push_back(handle->slot);
  s.handles.erase(draft.id);
}

std::optional<spec::DraftHandle> NativeDFlashDrafter::clone(
    spec::DraftHandle draft,
    batching::Position upto) {
  State& s = *state_;
  const State::Handle* source = s.find(draft);
  if (source == nullptr || s.free_slots.empty() || upto < 0 ||
      upto > s.position(*source)) {
    return std::nullopt;
  }
  const bool held = source->held && upto == s.position(*source);
  const auto cached =
      static_cast<int>(held ? upto - State::held_rows(*source) : upto);
  std::optional<int32_t> seq;
  try {
    seq = cached == 0 ? s.draft->seq_new()
                      : s.draft->seq_clone(source->seq, cached);
  } catch (const std::exception& error) {
    ET_LOG(Info, "NativeDFlashDrafter: clone refused: %s", error.what());
  }
  if (!seq) {
    return std::nullopt;
  }
  const int from = source->slot;
  const std::optional<spec::DraftHandle> clone = s.publish(*seq);
  State::Handle& copy = s.handles.at(clone->id);
  if (held) {
    if (s.on_host) {
      std::copy_n(
          s.host_held.data() + static_cast<int64_t>(from) * s.width,
          s.width,
          s.host_held.data() + static_cast<int64_t>(copy.slot) * s.width);
    } else {
      try {
        s.host->copy_rows(
            *s.rows, {s.slot_row(from), 1}, *s.rows, s.slot_row(copy.slot));
      } catch (...) {
        close(*clone);
        throw;
      }
    }
    copy.held = true;
  }
  return clone;
}

bool NativeDFlashDrafter::rewind(
    spec::DraftHandle draft,
    batching::Position position) {
  State& s = *state_;
  State::Handle* handle = s.find(draft);
  if (handle == nullptr || position < 0 || position > s.position(*handle)) {
    return false;
  }
  if (position == s.position(*handle)) {
    return true;
  }
  // The held row goes only once the cache holds `position`.
  if (position != s.position(*handle) - State::held_rows(*handle) &&
      !s.draft->rewind(handle->seq, position)) {
    return false;
  }
  handle->held = false;
  return true;
}

std::optional<batching::Position> NativeDFlashDrafter::pos(
    spec::DraftHandle draft) const {
  const State::Handle* handle = state_->find(draft);
  if (handle == nullptr) {
    return std::nullopt;
  }
  return static_cast<batching::Position>(state_->position(*handle));
}

uint64_t NativeDFlashDrafter::epoch() const {
  return state_->epoch;
}

bool NativeDFlashDrafter::observe(
    const std::vector<spec::CommittedSpan>& spans) {
  State& s = *state_;
  return s.guarded("observe", [&] {
    // Each span's rows but its last, after the row its handle holds; the
    // last becomes the held row.
    std::vector<State::Work> work;
    std::vector<std::pair<State::Handle*, Rows>> keep;
    std::unordered_set<uint64_t> seen;
    for (const spec::CommittedSpan& span : spans) {
      State::Handle* handle = s.find(span.draft);
      if (handle == nullptr || !seen.insert(span.draft.id).second ||
          span.start != s.position(*handle)) {
        throw Refused("a span of an unknown handle, or off its position");
      }
      const auto count = static_cast<int64_t>(span.tokens.size());
      const NativeTapRows* lease = s.lease(span.taps, span.tokens.size());
      if (count == 0) {
        continue;
      }
      const auto first = static_cast<int64_t>(span.taps.first);
      State::Work owner{.handle = handle};
      if (handle->held) {
        owner.rows.push_back({nullptr, 0, 1});
      }
      if (count > 1) {
        owner.rows.push_back({lease, first, count - 1});
      }
      owner.count = State::held_rows(*handle) + count - 1;
      work.push_back(std::move(owner));
      keep.emplace_back(handle, Rows{lease, first + count - 1, 1});
    }
    s.absorb(work);
    for (const auto& [handle, row] : keep) {
      if (s.on_host) {
        s.copy_host(
            row,
            handle->slot,
            s.host_held.data() + static_cast<int64_t>(handle->slot) * s.width);
      } else {
        s.host->copy_rows(
            *row.lease->buffer(),
            {row.first, 1},
            *s.rows,
            s.slot_row(handle->slot));
      }
      handle->held = true;
    }
    return true;
  });
}

bool NativeDFlashDrafter::propose(
    const std::vector<spec::ProposeRequest>& requests,
    std::vector<spec::Proposal>& out) {
  State& s = *state_;
  out.assign(requests.size(), {});
  return s.guarded("propose", [&] {
    // Each request's held row and span. An owner with no row to read gets no
    // proposals; one with more than a call takes reads the excess first.
    std::vector<State::Work> work(requests.size());
    std::vector<State::Work> excess;
    std::unordered_set<uint64_t> seen;
    for (size_t i = 0; i < requests.size(); ++i) {
      const spec::CommittedSpan& span = requests[i].context;
      State::Handle* handle = s.find(span.draft);
      if (handle == nullptr || !seen.insert(span.draft.id).second ||
          span.start != s.position(*handle)) {
        throw Refused("a request of an unknown handle, or off its position");
      }
      const NativeTapRows* lease = s.lease(span.taps, span.tokens.size());
      State::Work& owner = work[i];
      owner.handle = handle;
      owner.anchor = requests[i].anchor;
      if (handle->held) {
        owner.rows.push_back({nullptr, 0, 1});
      }
      if (!span.tokens.empty()) {
        owner.rows.push_back(
            {lease,
             static_cast<int64_t>(span.taps.first),
             static_cast<int64_t>(span.tokens.size())});
      }
      owner.count =
          State::held_rows(*handle) + static_cast<int64_t>(span.tokens.size());
      if (requests[i].max_n < 1) {
        excess.push_back(std::move(owner));
        owner = {};
      } else if (owner.count > s.max_context) {
        const int64_t n = owner.count - s.max_context;
        excess.push_back({handle, take(owner.rows, n), n, 0});
        owner.count -= n;
      }
    }
    const auto owners = static_cast<size_t>(s.draft->max_owners());
    std::vector<size_t> group;
    int64_t rows = 0;
    int proposals = 0;
    const auto flush = [&] {
      if (group.empty()) {
        return;
      }
      std::vector<State::Work> call;
      call.reserve(group.size());
      for (const size_t i : group) {
        call.push_back(std::move(work[i]));
      }
      const std::vector<DFlashDraft::Proposal> drafted = s.run(call, proposals);
      for (size_t j = 0; j < group.size(); ++j) {
        for (const int64_t token : drafted.at(j).greedy_path()) {
          out[group[j]].tokens.push_back(static_cast<batching::Token>(token));
        }
      }
      group.clear();
      rows = 0;
    };
    s.absorb(excess);
    for (size_t i = 0; i < requests.size(); ++i) {
      const int n = std::min(requests[i].max_n, static_cast<int>(s.block) - 1);
      if (n < 1 || work[i].count == 0) {
        continue;
      }
      if (!group.empty() &&
          (n != proposals || group.size() == owners ||
           rows + work[i].count > s.max_context)) {
        flush();
      }
      proposals = n;
      group.push_back(i);
      rows += work[i].count;
    }
    flush();
    return true;
  });
}

int NativeDFlashDrafter::max_draft() const {
  return static_cast<int>(state_->block) - 1;
}

int NativeDFlashDrafter::max_owners() const {
  return state_->draft->max_owners();
}

const DFlashDraft& NativeDFlashDrafter::draft() const {
  return *state_->draft;
}

bool NativeDFlashDrafter::on_device() const {
  return !state_->on_host;
}

size_t NativeDFlashDrafter::draft_calls() const {
  return state_->calls;
}

} // namespace ptn
