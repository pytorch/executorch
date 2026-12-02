/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/models/muse-glimmer/runtime/native_executor.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/examples/models/muse-glimmer/runtime/embedding_materializer.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_vision_runtime.h>
#include <executorch/extension/llm/batching/util/session_table.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/runner/constants.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/platform/log.h>

namespace executorch::extension::llm {

using runtime::Error;
using runtime::Result;

namespace {

// get_logits_to_keep_mode's value for selected logits.
constexpr int64_t kSelectedLogits = 2;

bool has_method(const ptn::Program& program, const std::string& name) {
  const auto names = program.method_names();
  return std::find(names.begin(), names.end(), name) != names.end();
}

// The sizes of the method's user outputs, in the engine's output order.
std::vector<std::vector<int64_t>> user_output_sizes(const ptn::Method& method) {
  std::vector<std::vector<int64_t>> sizes;
  for (size_t i = 0; i < method.output_specs.size(); ++i) {
    if (method.output_specs[i].kind == ptn::OutputKind::UserOutput) {
      sizes.push_back(
          method.graph.value(method.graph.output_ids[i]).tensor_meta().sizes);
    }
  }
  return sizes;
}

const std::vector<int64_t>& input_sizes(const ptn::Method& method, size_t i) {
  return method.graph.value(method.graph.input_ids.at(i)).tensor_meta().sizes;
}

// The cache and the context of one package, bound by the cache's key.
std::unique_ptr<ptn::EngineContext> bind_context(
    ptn::EngineHost& host,
    const std::shared_ptr<const ptn::Program>& program,
    const std::shared_ptr<const ptn::Package>& package,
    cache::InstallGuard& guard) {
  runtime::BackendOptions<1> options;
  const char* key = nullptr;
  if (guard.set_option(options) != Error::Ok ||
      options.get_option(cache::kCacheKeyOption, key) != Error::Ok) {
    throw std::runtime_error("cache key unavailable");
  }
  return host.create_context_with_options(
      program, package, {{cache::kCacheKeyOption, key}});
}

ptn::ScalarType native_type(aten::ScalarType type) {
  switch (type) {
    case aten::ScalarType::Float:
      return ptn::ScalarType::Float;
    case aten::ScalarType::Long:
      return ptn::ScalarType::Long;
    case aten::ScalarType::Bool:
      return ptn::ScalarType::Bool;
    default:
      throw std::invalid_argument("unsupported vision input dtype");
  }
}

TensorPtr to_half(const std::vector<float>& values, int64_t rows, int64_t dim) {
  std::vector<aten::Half> half(values.begin(), values.end());
  return make_tensor_ptr(
      {1,
       static_cast<aten::SizesType>(rows),
       static_cast<aten::SizesType>(dim)},
      std::move(half));
}

// The inputs covering tokens [offset, offset + length) of the batch, in the
// order SessionTable::pack lays them out.
std::vector<batching::Input> slice_inputs(
    const std::vector<batching::Input>& inputs,
    size_t offset,
    size_t length) {
  std::vector<batching::Input> out;
  size_t at = 0;
  for (const auto& input : inputs) {
    const size_t begin = std::max(at, offset);
    const size_t end = std::min(at + input.size, offset + length);
    if (begin < end) {
      batching::Input part = input;
      part.offset = input.offset + (begin - at);
      part.size = end - begin;
      out.push_back(std::move(part));
    }
    at += input.size;
  }
  return out;
}

// Rows of one DFlash verification pass. ggml-metal multiplies quantized
// weights by up to 8 activation rows in one pass over them: a 30B target's
// forward costs ~75 ms for 3-8 rows on an M4 Max, ~120 ms for 9-16 and
// ~240 ms for 17-32, against ~40 ms for one.
constexpr int kMaxVerifyRows = 8;

int argmax(const float* row, int32_t vocab) {
  return static_cast<int>(std::max_element(row, row + vocab) - row);
}

} // namespace

struct MuseGlimmerNativeExecutor::State {
  struct Session {
    // The session's draft sequence.
    int32_t draft = -1;
    // Tapped target rows for [draft frontier, target length), row-major.
    std::vector<float> hidden;
  };

  // Rows of one forward: the selected logits, the inputs they belong to, and
  // with DFlash every token's tapped hidden states.
  struct ForwardRows {
    std::vector<float> logits;
    std::vector<size_t> inputs;
    std::vector<float> taps;
  };

  MuseGlimmerNativeConfig config;
  std::shared_ptr<const ptn::Package> package;
  std::shared_ptr<const ptn::Program> program;
  std::shared_ptr<const ptn::Package> draft_package;
  std::shared_ptr<const ptn::Program> draft_program;
  std::shared_ptr<const ptn::Package> vision_package;
  std::shared_ptr<const ptn::Program> vision_program;
  std::unique_ptr<ptn::EngineHost> host;
  std::shared_ptr<cache::Cache> cache;
  std::unique_ptr<cache::InstallGuard> guard;
  cache::BatchControl* control = nullptr;
  std::shared_ptr<cache::Cache> draft_cache;
  std::unique_ptr<cache::InstallGuard> draft_guard;
  cache::BatchControl* draft_control = nullptr;
  std::unique_ptr<batching::util::SessionTable> sessions;
  std::unordered_map<batching::SessionId, Session> states;
  // Declared after the host and caches, so they outlive these.
  std::unique_ptr<ptn::EngineContext> context;
  std::unique_ptr<ptn::EngineContext> draft_context;
  // The vision encoder's own context, which takes no cache: its compute
  // buffers add to the model's rather than sharing them.
  std::unique_ptr<ptn::EngineContext> vision_context;
  std::unique_ptr<ptn::EngineExecutable> forward;
  std::unique_ptr<ptn::EngineExecutable> from_embeddings;
  std::unique_ptr<ptn::EngineExecutable> embed_text;
  std::unique_ptr<ptn::EngineExecutable> vision_encoder;
  std::unique_ptr<ptn::EngineExecutable> embed_raw;
  std::unique_ptr<ptn::EngineExecutable> lm_head;
  std::unique_ptr<ptn::EngineExecutable> draft_forward;

  std::shared_ptr<const MuseGlimmerPreparationSpec> spec;
  std::unique_ptr<MuseGlimmerMaterializer> materializer;
  std::mutex vision_mutex;
  std::unique_ptr<MuseGlimmerVisionRuntime> vision;
  std::string pos_embed_path;

  int max_step_tokens = 0;
  int max_session_tokens = 0;
  int32_t vocab = 0;
  int64_t hidden = 0;
  bool has_vision = false;
  // DFlash: the verified block, the draft's mask token, the tapped width, the
  // most context rows one draft call takes, and the mask block's embeddings.
  int block = 0;
  int64_t mask_token = 0;
  int64_t tap_width = 0;
  int max_draft_context = 0;
  std::vector<float> mask_embeddings;
  // Verified blocks and the proposals they verified and accepted, logged
  // periodically.
  int64_t verified_blocks = 0;
  int64_t accepted_tokens = 0;
  int64_t proposed_tokens = 0;

  int32_t seq(batching::SessionId sid) const {
    return *sessions->seq_id(sid);
  }

  // Runs `exe` on embedding-free token rows and returns output `index`.
  std::vector<float> run_tokens(
      ptn::EngineExecutable& exe,
      const std::vector<int64_t>& tokens) {
    const auto n = static_cast<int64_t>(tokens.size());
    exe.resize_input(0, {1, n});
    exe.set_input(0, tokens.data(), tokens.size(), ptn::ScalarType::Long);
    exe.execute();
    std::vector<float> out(static_cast<size_t>(n * hidden));
    exe.get_output(0, out.data(), out.size(), ptn::ScalarType::Float);
    return out;
  }

  // The target's forwards over a packed step, in slices of the method's
  // width. Prepared steps decode materialized embeddings.
  bool run_step(
      const batching::BatchInput& batch,
      const batching::util::PackedStep& step,
      ForwardRows& rows) {
    const int total = static_cast<int>(step.tokens.size());
    for (int off = 0; off < total; off += max_step_tokens) {
      const int n = std::min(max_step_tokens, total - off);
      std::vector<float> embeddings;
      if (step.prepared) {
        auto materialized = materializer->materialize(
            slice_inputs(batch.inputs, off, n),
            [&](const MuseGlimmerRGBImage& image)
                -> Result<PreparedMuseGlimmerImage> {
              return vision->prepare_decoded_image(
                  image.rgb.data(), image.width, image.height);
            },
            [&](const std::vector<int64_t>& tokens) -> Result<TensorPtr> {
              return to_half(
                  run_tokens(*embed_text, tokens),
                  static_cast<int64_t>(tokens.size()),
                  hidden);
            });
        if (!materialized.ok()) {
          ET_LOG(
              Error, "Muse Glimmer native: embedding materialization failed");
          return false;
        }
        const auto* half = (*materialized)->const_data_ptr<aten::Half>();
        embeddings.assign(half, half + static_cast<size_t>(n) * hidden);
      }
      if (!control->declare_step(std::vector<int32_t>(
              step.seq_ids.begin() + off, step.seq_ids.begin() + off + n))) {
        ET_LOG(Error, "Muse Glimmer native: the cache refused %d tokens", n);
        return false;
      }
      const auto slice = batching::util::select_rows(step, off, n);
      const auto k = static_cast<int64_t>(slice.selector.size());
      ptn::EngineExecutable& exe = step.prepared ? *from_embeddings : *forward;
      if (step.prepared) {
        exe.resize_input(0, {1, n, hidden});
        exe.set_input(
            0, embeddings.data(), embeddings.size(), ptn::ScalarType::Float);
      } else {
        exe.resize_input(0, {1, n});
        exe.set_input(0, step.tokens.data() + off, n, ptn::ScalarType::Long);
      }
      exe.resize_input(1, {n});
      exe.set_input(1, step.positions.data() + off, n, ptn::ScalarType::Long);
      // A slice without outputs still selects a row: the method's selector
      // takes at least one.
      const std::vector<int64_t> selector =
          k ? slice.selector : std::vector<int64_t>{n - 1};
      exe.resize_input(2, {static_cast<int64_t>(selector.size())});
      exe.set_input(2, selector.data(), selector.size(), ptn::ScalarType::Long);
      exe.execute();
      if (k) {
        const size_t at = rows.logits.size();
        rows.logits.resize(at + static_cast<size_t>(k) * vocab);
        exe.get_output(
            0,
            rows.logits.data() + at,
            static_cast<size_t>(k) * vocab,
            ptn::ScalarType::Float);
        rows.inputs.insert(
            rows.inputs.end(), slice.inputs.begin(), slice.inputs.end());
      }
      if (tap_width) {
        const size_t at = rows.taps.size();
        rows.taps.resize(at + static_cast<size_t>(n) * tap_width);
        exe.get_output(
            1,
            rows.taps.data() + at,
            static_cast<size_t>(n) * tap_width,
            ptn::ScalarType::Float);
      }
    }
    return true;
  }

  std::optional<batching::Token> sample(
      batching::SessionId sid,
      std::vector<float>& logits,
      size_t rows,
      size_t row) {
    auto tensor = make_tensor_ptr(
        {static_cast<aten::SizesType>(rows), vocab}, logits.data());
    return sessions->sample(sid, *tensor, static_cast<int>(row));
  }

  // Packs and runs inputs without speculation; each producing input samples
  // one token. With DFlash, appends every token's taps to its session.
  bool run_plain(
      const batching::BatchInput& batch,
      batching::BatchOutput& out) {
    out.outputs.assign(batch.inputs.size(), std::nullopt);
    const auto step = sessions->pack(batch);
    if (!step.ok()) {
      return false;
    }
    ForwardRows rows;
    if (!run_step(batch, *step, rows)) {
      return false;
    }
    const size_t count = rows.inputs.size();
    for (size_t row = 0; row < count; ++row) {
      const size_t input = rows.inputs[row];
      const auto sid = batch.inputs[input].sid;
      const auto token = sample(sid, rows.logits, count, row);
      if (!token) {
        return false;
      }
      out.outputs[input] = batching::Output{sid, {*token}};
    }
    if (!tap_width) {
      return true;
    }
    size_t at = 0;
    std::unordered_set<batching::SessionId> touched;
    for (const auto& input : batch.inputs) {
      auto& hidden_rows = states.at(input.sid).hidden;
      const float* begin = rows.taps.data() + at * tap_width;
      hidden_rows.insert(
          hidden_rows.end(), begin, begin + input.size * tap_width);
      at += input.size;
      touched.insert(input.sid);
    }
    for (const auto sid : touched) {
      if (!drain(sid, max_draft_context)) {
        return false;
      }
    }
    return true;
  }

  size_t hidden_rows(const Session& session) const {
    return session.hidden.size() / static_cast<size_t>(tap_width);
  }

  // One draft call over several owners: feeds each owner's first counts[i]
  // hidden rows to its draft sequence, with its block of `block_embeddings`
  // [owners * block, hidden] after them, and returns the blocks' draft hidden
  // states. The blocks' cells are discarded.
  std::optional<std::vector<float>> draft(
      const std::vector<Session*>& owners,
      const std::vector<size_t>& counts,
      const std::vector<float>& block_embeddings) {
    const size_t n = owners.size();
    size_t context = 0;
    for (const size_t count : counts) {
      context += count;
    }
    const size_t rows = context + n * block;
    // Inputs hold every owner's context rows, then their blocks; the step
    // runs each owner's context rows then its block.
    std::vector<float> hidden_rows_in;
    hidden_rows_in.reserve(context * tap_width);
    std::vector<int64_t> positions(rows);
    std::vector<int64_t> order;
    std::vector<int64_t> step_positions;
    std::vector<int32_t> seq_ids;
    std::vector<int> starts;
    order.reserve(rows);
    step_positions.reserve(rows);
    seq_ids.reserve(rows);
    for (size_t i = 0, at = 0; i < n; at += counts[i], ++i) {
      Session& session = *owners[i];
      const int start = draft_control->pos(session.draft);
      if (start < 0 ||
          start + static_cast<int>(counts[i]) + block > max_session_tokens) {
        ET_LOG(Error, "Muse Glimmer native: a draft sequence is full");
        return std::nullopt;
      }
      starts.push_back(start);
      for (size_t r = 0; r < counts[i]; ++r) {
        positions[at + r] = start + static_cast<int64_t>(r);
        order.push_back(static_cast<int64_t>(at + r));
        step_positions.push_back(positions[at + r]);
      }
      for (int j = 0; j < block; ++j) {
        const size_t row = context + i * block + j;
        positions[row] = start + static_cast<int64_t>(counts[i]) + j;
        order.push_back(static_cast<int64_t>(row));
        step_positions.push_back(positions[row]);
      }
      seq_ids.insert(seq_ids.end(), counts[i] + block, session.draft);
      hidden_rows_in.insert(
          hidden_rows_in.end(),
          session.hidden.begin(),
          session.hidden.begin() + counts[i] * tap_width);
    }
    if (!draft_control->declare_step(seq_ids)) {
      ET_LOG(Error, "Muse Glimmer native: the draft cache refused a step");
      return std::nullopt;
    }
    ptn::EngineExecutable& exe = *draft_forward;
    const auto blocks = static_cast<int64_t>(n) * block;
    exe.resize_input(0, {1, blocks, hidden});
    exe.set_input(
        0,
        block_embeddings.data(),
        block_embeddings.size(),
        ptn::ScalarType::Float);
    exe.resize_input(1, {1, static_cast<int64_t>(context), tap_width});
    exe.set_input(
        1,
        hidden_rows_in.data(),
        hidden_rows_in.size(),
        ptn::ScalarType::Float);
    exe.resize_input(2, {static_cast<int64_t>(rows)});
    exe.set_input(2, positions.data(), rows, ptn::ScalarType::Long);
    exe.resize_input(3, {static_cast<int64_t>(rows)});
    exe.set_input(3, order.data(), rows, ptn::ScalarType::Long);
    exe.resize_input(4, {static_cast<int64_t>(rows)});
    exe.set_input(4, step_positions.data(), rows, ptn::ScalarType::Long);
    exe.execute();
    std::vector<float> out(static_cast<size_t>(blocks * hidden));
    exe.get_output(0, out.data(), out.size(), ptn::ScalarType::Float);
    for (size_t i = 0; i < n; ++i) {
      Session& session = *owners[i];
      if (!draft_control->rewind(
              session.draft, starts[i] + static_cast<int>(counts[i]))) {
        return std::nullopt;
      }
      session.hidden.erase(
          session.hidden.begin(),
          session.hidden.begin() + counts[i] * tap_width);
    }
    return out;
  }

  // Feeds hidden rows to the draft until at most `keep` remain.
  bool drain(batching::SessionId sid, size_t keep) {
    Session& session = states.at(sid);
    while (hidden_rows(session) > keep) {
      const size_t count =
          std::min(hidden_rows(session) - keep, size_t(max_draft_context));
      if (!draft({&session}, {count}, mask_embeddings)) {
        return false;
      }
    }
    return true;
  }

  bool rewind(batching::SessionId sid, int position) {
    if (!control->rewind(seq(sid), position)) {
      return false;
    }
    if (!tap_width) {
      return true;
    }
    Session& session = states.at(sid);
    const int frontier = draft_control->pos(session.draft);
    const size_t keep =
        static_cast<size_t>(std::max(0, position - frontier)) * tap_width;
    if (keep > session.hidden.size() ||
        (position < frontier &&
         !draft_control->rewind(session.draft, position))) {
      return false;
    }
    session.hidden.resize(keep);
    return true;
  }

  // One draft block per owner, verified by one target pass over all of them.
  // The pass verifies each owner's anchor and first proposals, as many as
  // keep the pass within kMaxVerifyRows.
  bool speculate(
      const batching::BatchInput& batch,
      const std::vector<size_t>& owners,
      batching::BatchOutput& out) {
    const size_t count = owners.size();
    const int length = std::clamp(
        kMaxVerifyRows / static_cast<int>(count), std::min(2, block), block);
    std::vector<int64_t> block_tokens;
    for (const size_t input : owners) {
      const auto& tokens =
          *std::get<batching::TokenInputPtr>(batch.inputs[input].payload);
      block_tokens.push_back(
          static_cast<int64_t>(tokens[batch.inputs[input].offset]));
      block_tokens.insert(block_tokens.end(), block - 1, mask_token);
    }
    const std::vector<float> embedded = run_tokens(*embed_raw, block_tokens);
    // One draft call over all owners, each within its share of the draft's
    // context rows.
    std::vector<Session*> drafting;
    std::vector<size_t> counts;
    for (const size_t input : owners) {
      const auto sid = batch.inputs[input].sid;
      if (!drain(sid, static_cast<size_t>(max_draft_context) / count)) {
        return false;
      }
      drafting.push_back(&states.at(sid));
      counts.push_back(hidden_rows(*drafting.back()));
    }
    const auto drafted = draft(drafting, counts, embedded);
    if (!drafted) {
      return false;
    }
    // The draft's hidden states for every verified proposal row.
    std::vector<float> proposal_rows;
    for (size_t i = 0; i < count; ++i) {
      const auto first = drafted->begin() + i * block * hidden;
      proposal_rows.insert(
          proposal_rows.end(), first + hidden, first + length * hidden);
    }
    // Greedy proposals from the target's head.
    const auto rows = static_cast<int64_t>(count) * (length - 1);
    lm_head->resize_input(0, {1, rows, hidden});
    lm_head->set_input(
        0, proposal_rows.data(), proposal_rows.size(), ptn::ScalarType::Float);
    lm_head->execute();
    std::vector<float> draft_logits(static_cast<size_t>(rows) * vocab);
    lm_head->get_output(
        0, draft_logits.data(), draft_logits.size(), ptn::ScalarType::Float);

    batching::BatchInput verify;
    std::vector<std::shared_ptr<std::vector<batching::Token>>> blocks;
    for (size_t i = 0; i < count; ++i) {
      const auto& input = batch.inputs[owners[i]];
      auto tokens = std::make_shared<std::vector<batching::Token>>();
      tokens->push_back(static_cast<batching::Token>(block_tokens[i * block]));
      for (int j = 0; j + 1 < length; ++j) {
        tokens->push_back(static_cast<batching::Token>(argmax(
            draft_logits.data() + (i * (length - 1) + j) * vocab, vocab)));
      }
      blocks.push_back(tokens);
      const batching::Position start =
          input.position + static_cast<batching::Position>(input.offset);
      for (int j = 0; j < length; ++j) {
        verify.inputs.push_back(
            {input.sid,
             true,
             static_cast<size_t>(j),
             1,
             batching::TokenInputPtr(tokens),
             start});
      }
    }
    const auto step = sessions->pack(verify);
    if (!step.ok()) {
      return false;
    }
    ForwardRows verified;
    if (!run_step(verify, *step, verified)) {
      return false;
    }
    const size_t verified_rows = verified.inputs.size();
    for (size_t i = 0; i < count; ++i) {
      const auto& input = batch.inputs[owners[i]];
      const auto& tokens = *blocks[i];
      std::vector<batching::Token> emitted;
      int accepted = 0;
      for (int j = 0; j < length; ++j) {
        const auto token =
            sample(input.sid, verified.logits, verified_rows, i * length + j);
        if (!token) {
          return false;
        }
        emitted.push_back(*token);
        if (j + 1 == length || *token != tokens[j + 1]) {
          break;
        }
        ++accepted;
      }
      const int start = static_cast<int>(input.position + input.offset);
      if (!control->rewind(seq(input.sid), start + accepted + 1)) {
        return false;
      }
      Session& session = states.at(input.sid);
      const float* taps =
          verified.taps.data() + i * static_cast<size_t>(length) * tap_width;
      session.hidden.insert(
          session.hidden.end(), taps, taps + (accepted + 1) * tap_width);
      out.outputs[owners[i]] = batching::Output{input.sid, std::move(emitted)};
      accepted_tokens += accepted;
      proposed_tokens += length - 1;
      if (++verified_blocks % 256 == 0) {
        ET_LOG(
            Info,
            "Muse Glimmer native DFlash: %lld blocks accepted %.2f of %.2f "
            "proposals on average",
            static_cast<long long>(verified_blocks),
            static_cast<double>(accepted_tokens) / verified_blocks,
            static_cast<double>(proposed_tokens) / verified_blocks);
      }
    }
    return true;
  }

  bool execute_dflash(
      const batching::BatchInput& batch,
      batching::BatchOutput& out) {
    out.outputs.assign(batch.inputs.size(), std::nullopt);
    std::unordered_map<batching::SessionId, int> appearances;
    for (const auto& input : batch.inputs) {
      ++appearances[input.sid];
    }
    // Rewinds first: a speculating input must start at its session's end.
    std::unordered_set<batching::SessionId> seen;
    for (const auto& input : batch.inputs) {
      if (!seen.insert(input.sid).second || !sessions->seq_id(input.sid)) {
        continue;
      }
      const int start = static_cast<int>(input.position + input.offset);
      if (start > 0 && start < control->pos(seq(input.sid)) &&
          !rewind(input.sid, start)) {
        return false;
      }
    }
    std::vector<size_t> owners;
    for (size_t i = 0; i < batch.inputs.size(); ++i) {
      const auto& input = batch.inputs[i];
      const auto it = states.find(input.sid);
      const int start = static_cast<int>(input.position + input.offset);
      const bool eligible = it != states.end() && input.size == 1 &&
          input.produce_output && appearances[input.sid] == 1 &&
          std::holds_alternative<batching::TokenInputPtr>(input.payload) &&
          start == control->pos(seq(input.sid)) &&
          hidden_rows(it->second) > 0 &&
          hidden_rows(it->second) <= static_cast<size_t>(max_draft_context) &&
          start + block <= max_session_tokens &&
          (owners.size() + 1) * block <= static_cast<size_t>(max_step_tokens);
      if (eligible) {
        owners.push_back(i);
      }
    }
    // Past this many owners, their drafts cost more than the extra tokens
    // they verify earn.
    if (owners.size() * 2 > static_cast<size_t>(kMaxVerifyRows)) {
      owners.clear();
    }
    batching::BatchInput plain;
    std::vector<size_t> plain_index;
    for (size_t i = 0, o = 0; i < batch.inputs.size(); ++i) {
      if (o < owners.size() && owners[o] == i) {
        ++o;
        continue;
      }
      plain.inputs.push_back(batch.inputs[i]);
      plain_index.push_back(i);
    }
    if (!plain.inputs.empty()) {
      batching::BatchOutput plain_out;
      if (!run_plain(plain, plain_out)) {
        return false;
      }
      for (size_t i = 0; i < plain_index.size(); ++i) {
        out.outputs[plain_index[i]] = std::move(plain_out.outputs[i]);
      }
    }
    return owners.empty() || speculate(batch, owners, out);
  }

  // vision_encoder on the engine: bfloat16 position embeddings widen to the
  // package's float32, and the output narrows to the spec's float16.
  Result<TensorPtr> encode(const std::vector<runtime::EValue>& inputs) {
    ptn::EngineExecutable& exe = *vision_encoder;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& tensor = inputs[i].toTensor();
      const std::vector<int64_t> sizes(
          tensor.sizes().begin(), tensor.sizes().end());
      exe.resize_input(i, sizes);
      if (tensor.scalar_type() == aten::ScalarType::BFloat16) {
        const auto* source = tensor.const_data_ptr<aten::BFloat16>();
        const std::vector<float> widened(source, source + tensor.numel());
        exe.set_input(
            i, widened.data(), widened.size(), ptn::ScalarType::Float);
      } else {
        exe.set_input(
            i,
            tensor.const_data_ptr(),
            tensor.numel(),
            native_type(tensor.scalar_type()));
      }
    }
    exe.execute();
    const auto sizes = exe.output_sizes(0);
    if (sizes.size() != 3) {
      return Error::InvalidProgram;
    }
    std::vector<float> out(static_cast<size_t>(sizes[1] * sizes[2]));
    exe.get_output(0, out.data(), out.size(), ptn::ScalarType::Float);
    return to_half(out, sizes[1], sizes[2]);
  }
};

MuseGlimmerNativeExecutor::MuseGlimmerNativeExecutor(
    std::unique_ptr<State> state)
    : state_(std::move(state)) {}

MuseGlimmerNativeExecutor::~MuseGlimmerNativeExecutor() = default;

Result<std::unique_ptr<MuseGlimmerNativeExecutor>>
MuseGlimmerNativeExecutor::create(const MuseGlimmerNativeConfig& config) {
  if (config.max_sessions <= 0 || config.max_session_tokens < 0 ||
      config.dflash_n_draft < 0) {
    return Error::InvalidArgument;
  }
  try {
    auto state = std::make_unique<State>();
    State& s = *state;
    s.config = config;
    s.package = std::make_shared<const ptn::Package>(
        ptn::Package::load(config.model_path));
    const ptn::ByteSpan bytes = s.package->program_bytes();
    s.program = std::make_shared<const ptn::Program>(
        ptn::Program::load(bytes.data(), bytes.size()));
    const ptn::Method& forward = s.program->get_method("forward");
    const auto geometry = ptn::offgraph_cache_geometry(forward, *s.package);
    const auto outputs = user_output_sizes(forward);
    if (!geometry || forward.graph.input_ids.size() != 3 || outputs.empty() ||
        outputs[0].empty() ||
        s.package->metadata_int(kLogitsToKeepMode) != kSelectedLogits) {
      ET_LOG(
          Error,
          "Muse Glimmer native: %s is not an export_native.py package",
          config.model_path.c_str());
      return Error::InvalidProgram;
    }
    s.vocab = static_cast<int32_t>(outputs[0].back());
    const auto context = s.package->metadata_int(kMaxContextLen);
    if (!context || *context <= 0 ||
        *context > std::numeric_limits<int32_t>::max() ||
        config.max_session_tokens > *context) {
      ET_LOG(
          Error, "Muse Glimmer native: the session limit must fit the context");
      return Error::InvalidArgument;
    }
    s.max_session_tokens = config.max_session_tokens
        ? config.max_session_tokens
        : static_cast<int>(*context);
    if (config.max_sessions >
        std::numeric_limits<int>::max() / s.max_session_tokens) {
      return Error::InvalidArgument;
    }
    s.max_step_tokens = ptn::max_step_tokens(forward);
    s.has_vision = !config.vision_path.empty();
    if (s.has_vision) {
      if (!has_method(*s.program, "embed_text") ||
          !has_method(*s.program, "forward_from_embeddings")) {
        ET_LOG(Error, "Muse Glimmer native: the model does not take images");
        return Error::InvalidProgram;
      }
      s.hidden =
          input_sizes(s.program->get_method("forward_from_embeddings"), 0)[2];
      s.vision_package = std::make_shared<const ptn::Package>(
          ptn::Package::load(config.vision_path));
      const ptn::ByteSpan vision_bytes = s.vision_package->program_bytes();
      s.vision_program = std::make_shared<const ptn::Program>(
          ptn::Program::load(vision_bytes.data(), vision_bytes.size()));
      const auto outputs =
          user_output_sizes(s.vision_program->get_method("vision_encoder"));
      if (outputs.size() != 1 || outputs[0].back() != s.hidden) {
        ET_LOG(Error, "Muse Glimmer native: the vision encoder does not fit");
        return Error::InvalidProgram;
      }
    }

    ptn::register_ggml_cache_builders();
    const cache::CacheConfig cache_config{
        .capacity = config.max_sessions * s.max_session_tokens,
        .kv_dtype = static_cast<int>(
            config.fp16_kv ? ptn::ScalarType::Half : ptn::ScalarType::Float)};
    auto built = cache::CacheFactory::global().build(
        ptn::kGgmlCacheBackendId,
        cache::kind::kBatched,
        *geometry,
        cache_config);
    if (!built.ok()) {
      return built.error();
    }
    s.cache = built.get();
    s.control = s.cache->as<cache::BatchControl>();
    if (s.control == nullptr ||
        (s.control->max_seqs() &&
         config.max_sessions > *s.control->max_seqs())) {
      return Error::InvalidArgument;
    }
    s.sessions = std::make_unique<batching::util::SessionTable>(
        *s.control, config.max_sessions, s.max_session_tokens, s.vocab);
    s.guard = std::make_unique<cache::InstallGuard>(s.cache);

    if (!config.draft_path.empty()) {
      if (!has_method(*s.program, "embed_raw") ||
          !has_method(*s.program, "lm_head") || outputs.size() != 2) {
        ET_LOG(
            Error,
            "Muse Glimmer native: DFlash needs a package exported with "
            "--draft-gguf");
        return Error::InvalidProgram;
      }
      s.tap_width = outputs[1].back();
      s.hidden = input_sizes(s.program->get_method("lm_head"), 0)[2];
      s.draft_package = std::make_shared<const ptn::Package>(
          ptn::Package::load(config.draft_path));
      const ptn::ByteSpan draft_bytes = s.draft_package->program_bytes();
      s.draft_program = std::make_shared<const ptn::Program>(
          ptn::Program::load(draft_bytes.data(), draft_bytes.size()));
      const ptn::Method& draft = s.draft_program->get_method("draft_forward");
      auto draft_geometry =
          ptn::offgraph_cache_geometry(draft, *s.draft_package);
      const auto trained = s.draft_package->metadata_int("get_block_size");
      const auto mask = s.draft_package->metadata_int("get_mask_token_id");
      if (!draft_geometry || !trained || !mask ||
          draft.graph.input_ids.size() != 5 ||
          input_sizes(draft, 1).back() != s.tap_width ||
          input_sizes(draft, 0).back() != s.hidden) {
        ET_LOG(Error, "Muse Glimmer native: the draft does not fit the model");
        return Error::InvalidProgram;
      }
      s.block = config.dflash_n_draft ? config.dflash_n_draft + 1
                                      : static_cast<int>(*trained);
      if (s.block < 2 || s.block > *trained) {
        ET_LOG(
            Error,
            "Muse Glimmer native: --dflash_n_draft must be in [1, %lld]",
            static_cast<long long>(*trained - 1));
        return Error::InvalidArgument;
      }
      // A step speculates for at most kMaxVerifyRows / 2 owners.
      if (input_sizes(draft, 0)[1] < kMaxVerifyRows / 2 * s.block) {
        ET_LOG(Error, "Muse Glimmer native: the draft takes too few blocks");
        return Error::InvalidProgram;
      }
      s.mask_token = *mask;
      s.max_draft_context = static_cast<int>(input_sizes(draft, 1)[1]);
      // Each step's last `block` rows attend bidirectionally.
      draft_geometry->dflash_block_size = s.block;
      auto draft_built = cache::CacheFactory::global().build(
          ptn::kGgmlCacheBackendId,
          cache::kind::kBatched,
          *draft_geometry,
          cache_config);
      if (!draft_built.ok()) {
        return draft_built.error();
      }
      s.draft_cache = draft_built.get();
      s.draft_control = s.draft_cache->as<cache::BatchControl>();
      if (s.draft_control == nullptr) {
        return Error::InvalidType;
      }
      s.draft_guard = std::make_unique<cache::InstallGuard>(s.draft_cache);
    }

    // Prefill, decode, image and DFlash steps each take their own shapes;
    // caching their graphs skips relowering whenever the mix changes.
    s.host = ptn::GgmlEngineHost::create(
        {.device = config.gpu ? ptn::GgmlDevice::Gpu : ptn::GgmlDevice::Cpu,
         .max_cached_graphs = 16});
    s.context = bind_context(*s.host, s.program, s.package, *s.guard);
    if (s.draft_guard) {
      s.draft_context = bind_context(
          *s.host, s.draft_program, s.draft_package, *s.draft_guard);
    }
    if (s.has_vision) {
      s.vision_context =
          s.host->create_context(s.vision_program, s.vision_package);
    }

    int64_t soft_tokens = 0;
    if (s.has_vision) {
      const auto published =
          s.vision_package->metadata_int("get_max_vision_patches");
      if (!published || *published < 4) {
        return Error::InvalidProgram;
      }
      soft_tokens =
          std::min<int64_t>(*published, config.max_vision_patches) / 4;
      s.pos_embed_path = config.pos_embed_path;
      if (s.pos_embed_path.empty()) {
        const auto slash = config.vision_path.find_last_of('/');
        s.pos_embed_path =
            (slash == std::string::npos ? std::string(".")
                                        : config.vision_path.substr(0, slash)) +
            "/pos_embed.bin";
      }
    }
    s.spec = std::make_shared<const MuseGlimmerPreparationSpec>(
        MuseGlimmerPreparationSpec{
            s.has_vision ? aten::ScalarType::Half : aten::ScalarType::Float,
            s.has_vision ? static_cast<int32_t>(s.hidden) : 0,
            s.max_session_tokens,
            s.max_step_tokens,
            s.vocab,
            s.has_vision,
            soft_tokens,
            config.image_limits,
            config.bos_id});
    s.materializer = std::make_unique<MuseGlimmerMaterializer>(s.spec);
    return std::unique_ptr<MuseGlimmerNativeExecutor>(
        new MuseGlimmerNativeExecutor(std::move(state)));
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer native: creation failed: %s", error.what());
    return Error::InvalidProgram;
  }
}

std::shared_ptr<const MuseGlimmerPreparationSpec>
MuseGlimmerNativeExecutor::preparation() const {
  return state_->spec;
}

int32_t MuseGlimmerNativeExecutor::vocab_size() const {
  return state_->vocab;
}

int MuseGlimmerNativeExecutor::max_session_tokens() const {
  return state_->max_session_tokens;
}

bool MuseGlimmerNativeExecutor::initialize() {
  State& s = *state_;
  try {
    s.forward = s.context->compile("forward");
    if (s.has_vision) {
      s.embed_text = s.context->compile("embed_text");
      s.from_embeddings = s.context->compile("forward_from_embeddings");
      s.vision_encoder = s.vision_context->compile("vision_encoder");
      MuseGlimmerVisionRuntimeConfig vision;
      vision.execution_mutex = &s.vision_mutex;
      vision.pos_embed_path = s.pos_embed_path;
      vision.activation_dtype = aten::ScalarType::Half;
      vision.expected_hidden_dim = s.hidden;
      vision.max_image_tokens = s.spec->max_soft_tokens;
      vision.max_encoded_bytes = s.config.image_limits.max_encoded_bytes;
      vision.max_image_dimension = s.config.image_limits.max_image_dimension;
      vision.max_image_pixels = s.config.image_limits.max_image_pixels;
      vision.encoder = [&s](const std::vector<runtime::EValue>& inputs) {
        return s.encode(inputs);
      };
      s.vision = std::make_unique<MuseGlimmerVisionRuntime>(std::move(vision));
    }
    if (s.draft_context) {
      s.embed_raw = s.context->compile("embed_raw");
      s.lm_head = s.context->compile("lm_head");
      s.draft_forward = s.draft_context->compile("draft_forward");
      s.mask_embeddings = s.run_tokens(
          *s.embed_raw, std::vector<int64_t>(s.block, s.mask_token));
    }
    return true;
  } catch (const std::exception& error) {
    ET_LOG(
        Error, "Muse Glimmer native: initialization failed: %s", error.what());
    return false;
  }
}

size_t MuseGlimmerNativeExecutor::preferred_batch_tokens() const {
  return static_cast<size_t>(state_->max_step_tokens);
}

std::optional<batching::SessionId> MuseGlimmerNativeExecutor::open_session() {
  State& s = *state_;
  const auto sid = s.sessions->open();
  if (!sid || !s.draft_control) {
    return sid;
  }
  const auto draft = s.draft_control->seq_new();
  if (!draft) {
    s.sessions->close(*sid);
    return std::nullopt;
  }
  s.states[*sid] = State::Session{*draft, {}};
  return sid;
}

void MuseGlimmerNativeExecutor::close_session(batching::SessionId session) {
  State& s = *state_;
  s.sessions->close(session);
  const auto it = s.states.find(session);
  if (it != s.states.end()) {
    s.draft_control->seq_rm(it->second.draft);
    s.states.erase(it);
  }
}

std::optional<batching::SessionId> MuseGlimmerNativeExecutor::clone(
    batching::SessionId source,
    batching::Position upto) {
  State& s = *state_;
  const auto sid = s.sessions->clone(source, upto);
  if (!sid || !s.draft_control) {
    return sid;
  }
  const State::Session& from = s.states.at(source);
  const int frontier = s.draft_control->pos(from.draft);
  const auto draft = s.draft_control->seq_clone(
      from.draft, upto < frontier ? std::optional<int>(upto) : std::nullopt);
  if (!draft) {
    s.sessions->close(*sid);
    return std::nullopt;
  }
  const size_t rows = static_cast<size_t>(std::max(0, upto - frontier));
  s.states[*sid] = State::Session{
      *draft,
      std::vector<float>(
          from.hidden.begin(), from.hidden.begin() + rows * s.tap_width)};
  return sid;
}

void MuseGlimmerNativeExecutor::set_sampling(
    batching::SessionId session,
    const batching::SamplingParams& params,
    std::optional<uint64_t> seed) {
  state_->sessions->set_sampling(session, params, seed);
}

bool MuseGlimmerNativeExecutor::accepts(
    const batching::PreparedInput& input) const {
  return state_->has_vision && state_->materializer->accepts(input);
}

bool MuseGlimmerNativeExecutor::execute(
    const batching::BatchInput& batch,
    batching::BatchOutput& out) {
  try {
    return state_->draft_forward ? state_->execute_dflash(batch, out)
                                 : state_->run_plain(batch, out);
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer native: execution failed: %s", error.what());
    return false;
  }
}

} // namespace executorch::extension::llm
