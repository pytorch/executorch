// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// The batching API is ET_EXPERIMENTAL (deprecated-as-experimental); this
// file implements it.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/backends/native/llm/batching/native_executor.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/Annotations.h>
#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/extension/llm/batching/util/session_table.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/runner/constants.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/platform/log.h>

namespace ptn {

namespace batching = executorch::extension::llm::batching;
namespace cache = executorch::extension::llm::cache;
namespace spec = batching::speculative;
namespace llm = executorch::extension::llm;
using executorch::runtime::Error;
using executorch::runtime::Result;

namespace {
// get_logits_to_keep_mode's value for selected logits.
constexpr int64_t kSelectedLogits = 2;
} // namespace

struct NativeExecutor::State {
  std::string method;
  std::shared_ptr<const Package> package;
  std::shared_ptr<const Program> program;
  std::unique_ptr<EngineHost> host;
  std::shared_ptr<cache::Cache> cache;
  std::unique_ptr<cache::InstallGuard> guard;
  cache::BatchControl* control = nullptr;
  std::unique_ptr<batching::util::SessionTable> sessions;
  // Declared after the host and cache, so they outlive it.
  std::unique_ptr<EngineContext> context;
  std::unique_ptr<EngineExecutable> executable;
  std::optional<bool> initialization_result;
  std::vector<std::string> tap_names;
  std::vector<int64_t> tap_widths;
  size_t tap_row_elements = 0;
  bool taps_on_host = false;
  // Device storage may be reused only at the next run or verify.
  std::shared_ptr<RowsBuffer> tap_buffer;
  size_t tap_capacity = 0;
  int max_step_tokens = 0;
  int max_session_tokens = 0;
  int32_t vocab_size = 0;
  int offgraph_initial_capacity = 0;
  // Decode logits, sampled in place. Grown, never shrunk: resizing a fresh
  // vector each step cleared megabytes the engine then overwrote.
  std::vector<float> decode_logits;

  std::shared_ptr<NativeTapRows> make_taps(size_t rows);
  bool forward(
      EngineExecutable& exec,
      const batching::util::PackedStep& step,
      int off,
      int n,
      const std::vector<int64_t>& selector,
      NativeTapRows* taps);
};

NativeExecutor::NativeExecutor(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

NativeExecutor::~NativeExecutor() = default;

Result<std::unique_ptr<NativeExecutor>> NativeExecutor::create(
    NativeExecutorConfig config) {
  if (config.execution_policy.cpu_threads < 0) {
    ET_LOG(Error, "NativeExecutor: CPU thread count must be non-negative");
    return Error::InvalidArgument;
  }
  if (!config.make_host || config.max_sessions <= 0 ||
      config.max_session_tokens < 0 ||
      (config.offgraph_initial_capacity &&
       *config.offgraph_initial_capacity <= 0)) {
    ET_LOG(Error, "NativeExecutor: invalid engine or session limits");
    return Error::InvalidArgument;
  }
  try {
    auto state = std::make_unique<State>();
    state->method = config.method;
    state->tap_names = std::move(config.tap_names);
    state->taps_on_host = config.taps_on_host;
    state->package =
        std::make_shared<const Package>(Package::load(config.model_path));
    const ByteSpan bytes = state->package->program_bytes();
    state->program = std::make_shared<const Program>(
        Program::load(bytes.data(), bytes.size()));
    const Method& method = state->program->get_method(config.method);
    const auto geometry = offgraph_cache_geometry(method, *state->package);
    if (!geometry || method.graph.input_ids.size() != 3 ||
        state->package->metadata_int(llm::kLogitsToKeepMode) !=
            kSelectedLogits) {
      ET_LOG(
          Error,
          "NativeExecutor: %s needs an off-graph KV cache and selected "
          "logits (export_hf_llm.py --offgraph_cache --logits_to_keep "
          "selected)",
          config.model_path.c_str());
      return Error::InvalidProgram;
    }
    const std::optional<int64_t> context =
        state->package->metadata_int(llm::kMaxContextLen);
    if (!context || *context <= 0 ||
        *context > std::numeric_limits<int32_t>::max() ||
        config.max_session_tokens > *context) {
      ET_LOG(
          Error,
          "NativeExecutor: the session token limit must fit the package's "
          "context length");
      return Error::InvalidArgument;
    }
    state->max_session_tokens = config.max_session_tokens > 0
        ? config.max_session_tokens
        : static_cast<int>(*context);
    if (config.max_sessions >
        std::numeric_limits<int>::max() / state->max_session_tokens) {
      ET_LOG(Error, "NativeExecutor: the cell pool exceeds int range");
      return Error::InvalidArgument;
    }
    state->max_step_tokens = max_step_tokens(method);
    // The logits are the method's one user output. The engine numbers only
    // user outputs, so they are its output 0 whatever else the graph returns.
    std::optional<size_t> logits;
    for (size_t i = 0; i < method.output_specs.size(); ++i) {
      if (method.output_specs[i].kind != OutputKind::UserOutput) {
        continue;
      }
      if (logits) {
        ET_LOG(Error, "NativeExecutor: the method has several user outputs");
        return Error::InvalidProgram;
      }
      logits = i;
    }
    if (logits) {
      const auto& sizes = method.graph.value(method.graph.output_ids[*logits])
                              .tensor_meta()
                              .sizes;
      state->vocab_size =
          sizes.empty() ? 0 : static_cast<int32_t>(sizes.back());
    }
    if (state->vocab_size <= 0) {
      ET_LOG(Error, "NativeExecutor: the method returns no logits");
      return Error::InvalidProgram;
    }

    state->host = config.make_host();
    if (state->host == nullptr) {
      ET_LOG(Error, "NativeExecutor: the host factory returned no engine");
      return Error::InvalidArgument;
    }
    const auto kv_dtype =
        config.kv_dtype ? *config.kv_dtype : state->host->default_kv_dtype();
    try {
      state->host->validate_execution_policy(config.execution_policy, kv_dtype);
    } catch (const std::invalid_argument& error) {
      std::fprintf(stderr, "NativeExecutor: %s\n", error.what());
      return Error::InvalidArgument;
    } catch (const std::runtime_error& error) {
      std::fprintf(stderr, "NativeExecutor: %s\n", error.what());
      return Error::NotSupported;
    }

    // The batched cache API is marked experimental (ET_EXPERIMENTAL); this
    // executor is its intended user.
    // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
    cache::CacheConfig cache_config{
        .capacity = config.max_sessions * state->max_session_tokens,
        .kv_dtype = static_cast<int>(kv_dtype),
        .layer_storage = std::move(config.layer_storage),
        .kv_quant_impl = config.kv_quant_impl};
    if (const auto initial = config.offgraph_initial_capacity) {
      state->offgraph_initial_capacity =
          // @lint-ignore CLANGTIDY facebook-hte-Deprecated
          std::min(*initial, cache_config.capacity);
      // @lint-ignore CLANGTIDY facebook-hte-Deprecated
      cache_config.initial_capacity = state->offgraph_initial_capacity;
    }
    auto built = cache::CacheFactory::global().build(
        config.cache_backend_id,
        cache::kind::kBatched,
        *geometry,
        cache_config);
    if (!built.ok()) {
      ET_LOG(
          Error,
          "NativeExecutor: no batched cache for backend %s",
          config.cache_backend_id.c_str());
      return built.error();
    }
    state->cache = built.get();
    state->control = state->cache->as<cache::BatchControl>();
    if (state->control == nullptr) {
      return Error::InvalidType;
    }
    const std::optional<int> seq_limit = state->control->max_seqs();
    if (seq_limit && config.max_sessions > *seq_limit) {
      ET_LOG(
          Error,
          "NativeExecutor: %d resident sessions requested, but the cache "
          "holds %d",
          config.max_sessions,
          *seq_limit);
      return Error::InvalidArgument;
    }
    state->sessions = std::make_unique<batching::util::SessionTable>(
        *state->control,
        config.max_sessions,
        state->max_session_tokens,
        state->vocab_size,
        batching::util::SamplingDraws::kPositional,
        batching::util::SamplingCuts::kTopKThenTopP);

    state->guard = std::make_unique<cache::InstallGuard>(state->cache);
    executorch::runtime::BackendOptions<1> options;
    const char* key = nullptr;
    if (state->guard->set_option(options) != Error::Ok ||
        options.get_option(cache::kCacheKeyOption, key) != Error::Ok) {
      return Error::Internal;
    }
    state->context = state->host->create_context_with_policy(
        state->program,
        state->package,
        {{cache::kCacheKeyOption, key}},
        config.execution_policy);
    return std::unique_ptr<NativeExecutor>(
        new NativeExecutor(std::move(state)));
  } catch (const std::exception& error) {
    ET_LOG(Error, "NativeExecutor: creation failed: %s", error.what());
    return Error::InvalidProgram;
  }
}

int32_t NativeExecutor::vocab_size() const {
  return state_->vocab_size;
}

batching::Position NativeExecutor::max_session_tokens() const {
  return state_->max_session_tokens;
}

bool NativeExecutor::initialize() {
  if (state_->initialization_result.has_value()) {
    return *state_->initialization_result;
  }
  state_->initialization_result = false;
  try {
    MethodRewrite rewrite;
    const Method& method = state_->program->get_method(state_->method);
    std::optional<Annotations> annotations;
    if (!state_->tap_names.empty()) {
      annotations.emplace(*state_->package, "llm", kLlmAnnotationsVersion);
    }
    const auto activation = [&](const std::string& name) {
      const auto value = annotations->resolve(method, name);
      if (!value.data_key.empty()) {
        throw std::invalid_argument(
            name + " names a constant, not an activation");
      }
      return method.graph.value(value.value_id).name;
    };
    for (const auto& name : state_->tap_names) {
      rewrite.taps.push_back(activation(name));
    }
    if (!rewrite.taps.empty()) {
      state_->executable =
          state_->context->prepare(state_->method, rewrite).executable;
    } else {
      state_->executable = state_->context->compile(state_->method);
    }
    if (state_->executable->num_inputs() != 3 ||
        state_->executable->num_outputs() != 1 + rewrite.taps.size()) {
      return false;
    }
    for (size_t i = 0; i < rewrite.taps.size(); ++i) {
      const auto shape = state_->executable->output_sizes(i + 1);
      if (shape.empty() || shape.back() <= 0 ||
          static_cast<size_t>(shape.back()) >
              std::numeric_limits<int64_t>::max() - state_->tap_row_elements) {
        return false;
      }
      state_->tap_widths.push_back(shape.back());
      state_->tap_row_elements += static_cast<size_t>(shape.back());
    }
    if (!state_->tap_widths.empty() && !state_->taps_on_host) {
      try {
        state_->tap_buffer = state_->host->create_rows_buffer(
            ScalarType::Float,
            state_->max_step_tokens,
            static_cast<int64_t>(state_->tap_row_elements));
        state_->tap_capacity = static_cast<size_t>(state_->max_step_tokens);
      } catch (const std::runtime_error&) {
        state_->taps_on_host = true;
      }
    }
    state_->initialization_result = true;
    return true;
  } catch (const std::exception& error) {
    if (state_->offgraph_initial_capacity > 0) {
      std::fprintf(
          stderr,
          "NativeExecutor: startup with %d initial off-graph K/V rows failed: %s\n",
          state_->offgraph_initial_capacity,
          error.what());
    } else {
      ET_LOG(Error, "NativeExecutor: compilation failed: %s", error.what());
    }
    return false;
  }
}

size_t NativeExecutor::preferred_batch_tokens() const {
  return static_cast<size_t>(state_->max_step_tokens);
}

std::optional<batching::SessionId> NativeExecutor::open_session() {
  return state_->sessions->open();
}

void NativeExecutor::close_session(batching::SessionId session) {
  state_->sessions->close(session);
}

std::optional<batching::SessionId> NativeExecutor::clone(
    batching::SessionId source,
    batching::Position upto) {
  return state_->sessions->clone(source, upto);
}

void NativeExecutor::set_sampling(
    batching::SessionId session,
    const batching::SamplingParams& params,
    std::optional<uint64_t> seed) {
  state_->sessions->set_sampling(session, params, seed);
}

batching::Executor& NativeExecutor::executor() {
  return *this;
}

bool NativeExecutor::check(
    const batching::BatchInput& batch,
    spec::TargetPlan& plan) const {
  try {
    batching::util::SessionPlan checked;
    const auto checked_step = state_->sessions->check(batch, checked);
    if (!checked_step.ok() || checked_step->prepared) {
      return false;
    }
    plan = {std::move(checked.rewinds), std::move(checked.expected_positions)};
    return true;
  } catch (const std::exception& error) {
    ET_LOG(Error, "NativeExecutor: batch check failed: %s", error.what());
    return false;
  }
}

bool NativeExecutor::apply(const spec::TargetPlan& plan) {
  return state_->sessions->apply({plan.rewinds, plan.expected_positions});
}

batching::Position NativeExecutor::frontier(batching::SessionId sid) const {
  return state_->sessions->frontier(sid).value_or(-1);
}

size_t NativeExecutor::max_step_rows() const {
  return preferred_batch_tokens();
}

bool NativeExecutor::samples_by_position() const {
  return true;
}

std::optional<batching::Token> NativeExecutor::sample(
    batching::SessionId sid,
    float* logits,
    batching::Position position) {
  auto row =
      executorch::extension::make_tensor_ptr({1, state_->vocab_size}, logits);
  return state_->sessions->sample(sid, *row, 0, position);
}

bool NativeExecutor::taps_on_host() const {
  return state_->taps_on_host;
}

const float* NativeExecutor::decode_logits_data() const {
  return state_->decode_logits.data();
}

EngineHost& NativeExecutor::engine_host() const {
  return *state_->host;
}

std::optional<std::string> NativeExecutor::annotated_weight(
    const std::string& name) const {
  try {
    const Annotations annotations(
        *state_->package, "llm", kLlmAnnotationsVersion);
    const auto value =
        annotations.resolve(state_->program->get_method(state_->method), name);
    if (!value.data_key.empty()) {
      return value.data_key;
    }
  } catch (const std::runtime_error&) {
    return std::nullopt;
  }
  return std::nullopt;
}

ImportBase NativeExecutor::import_base() const {
  return {state_->package, state_->program, state_->method};
}

SharedConstantCandidates NativeExecutor::export_constants(
    std::vector<ShareCandidate> keys) const {
  SharedConstantCandidates candidates{
      .keys = std::move(keys), .policy = SharePolicy::kIfIdentical};
  if (!candidates.keys.empty()) {
    std::vector<std::string> source_keys;
    source_keys.reserve(candidates.keys.size());
    for (const auto& key : candidates.keys) {
      source_keys.push_back(key.source_key);
    }
    candidates.source = state_->context->export_constants(source_keys);
  }
  return candidates;
}

std::shared_ptr<NativeTapRows> NativeExecutor::State::make_taps(size_t rows) {
  if (tap_widths.empty() || rows == 0) {
    return {};
  }
  auto taps = std::make_shared<NativeTapRows>();
  taps->rows_ = rows;
  taps->row_elements_ = tap_row_elements;
  if (!taps_on_host && rows > tap_capacity) {
    tap_buffer = host->create_rows_buffer(
        ScalarType::Float, static_cast<int64_t>(rows), tap_row_elements);
    tap_capacity = rows;
  }
  taps->buffer_ = tap_buffer;
  if (!taps->buffer_) {
    if (rows > taps->host_rows_.max_size() / tap_row_elements) {
      throw std::length_error("NativeExecutor: too many tap rows");
    }
    taps->host_rows_.resize(rows * tap_row_elements);
  }
  return taps;
}

int64_t tap_output_rows(const std::vector<int64_t>& sizes, int64_t width) {
  if (sizes.empty() || sizes.back() != width) {
    return -1;
  }
  int64_t rows = 1;
  for (size_t d = 0; d + 1 < sizes.size(); ++d) {
    if (sizes[d] < 0 ||
        (sizes[d] > 0 &&
         rows > std::numeric_limits<int64_t>::max() / sizes[d])) {
      return -1;
    }
    rows *= sizes[d];
  }
  return rows;
}

bool NativeExecutor::State::forward(
    EngineExecutable& exec,
    const batching::util::PackedStep& step,
    int off,
    int n,
    const std::vector<int64_t>& selector,
    NativeTapRows* taps) {
  exec.resize_input(0, {1, n});
  exec.set_input(0, step.tokens.data() + off, n, ScalarType::Long);
  exec.resize_input(1, {n});
  exec.set_input(1, step.positions.data() + off, n, ScalarType::Long);
  exec.resize_input(2, {static_cast<int64_t>(selector.size())});
  exec.set_input(2, selector.data(), selector.size(), ScalarType::Long);
  int64_t column = 0;
  for (size_t i = 0; i < tap_widths.size(); ++i) {
    // A target-only call must not write to a buffer from a previous lease.
    if (tap_buffer) {
      exec.write_output_rows(
          i + 1, taps ? taps->buffer_ : nullptr, off, column);
    }
    column += tap_widths[i];
  }
  if (!control->declare_step(std::vector<int32_t>(
          step.seq_ids.begin() + off, step.seq_ids.begin() + off + n))) {
    ET_LOG(Error, "NativeExecutor: the cache refused %d tokens", n);
    return false;
  }
  exec.execute();
  for (size_t i = 0; taps && i < tap_widths.size(); ++i) {
    if (tap_output_rows(exec.output_sizes(i + 1), tap_widths[i]) != n) {
      ET_LOG(
          Error,
          "NativeExecutor: tap %zu did not return %d rows of %lld",
          i,
          n,
          static_cast<long long>(tap_widths[i]));
      return false;
    }
  }
  if (taps && !taps->buffer_) {
    column = 0;
    std::vector<float> slice;
    for (size_t i = 0; i < tap_widths.size(); ++i) {
      const size_t width = tap_widths[i];
      slice.resize(static_cast<size_t>(n) * width);
      exec.get_output(i + 1, slice.data(), slice.size(), ScalarType::Float);
      for (int row = 0; row < n; ++row) {
        std::copy_n(
            slice.data() + row * width,
            width,
            taps->host_rows_.data() + (off + row) * tap_row_elements + column);
      }
      column += width;
    }
  }
  return true;
}

bool NativeExecutor::execute(
    const batching::BatchInput& batch,
    batching::BatchOutput& out) {
  return run_impl(batch, out, nullptr);
}

bool NativeExecutor::run(
    const batching::BatchInput& batch,
    batching::BatchOutput& out,
    spec::TapLease& lease) {
  lease = {};
  return run_impl(batch, out, &lease);
}

bool NativeExecutor::run_impl(
    const batching::BatchInput& batch,
    batching::BatchOutput& out,
    spec::TapLease* lease) {
  out.outputs.clear();
  out.outputs.resize(batch.inputs.size());
  try {
    batching::util::SessionPlan plan;
    const auto step = state_->sessions->check(batch, plan);
    if (!step.ok()) {
      return false;
    }
    if (step->prepared) {
      ET_LOG(Error, "NativeExecutor: prepared inputs are unsupported");
      return false;
    }
    std::shared_ptr<NativeTapRows> taps =
        lease ? state_->make_taps(step->tokens.size()) : nullptr;
    if (!state_->sessions->apply(plan)) {
      return false;
    }
    std::vector<spec::TapRow> map;
    if (taps) {
      map.reserve(step->tokens.size());
    }
    size_t packed_row = 0;
    for (size_t i = 0; i < batch.inputs.size(); ++i) {
      const auto& input = batch.inputs[i];
      if (taps) {
        for (size_t end = packed_row + input.size; packed_row < end;
             ++packed_row) {
          map.push_back(
              {i,
               input.sid,
               static_cast<batching::Position>(step->positions[packed_row])});
        }
      }
    }
    // A batch wider than the method runs as several forwards, in order, so a
    // slice attends the cells its predecessors wrote.
    const int total = static_cast<int>(step->tokens.size());
    std::vector<float>& logits = state_->decode_logits;
    for (int off = 0; off < total; off += state_->max_step_tokens) {
      const int n = std::min(state_->max_step_tokens, total - off);
      EngineExecutable& executable = *state_->executable;
      const batching::util::SliceRows rows =
          batching::util::select_rows(*step, off, n);
      const auto k = static_cast<int64_t>(rows.selector.size());
      if (!state_->forward(
              executable, *step, off, n, rows.selector, taps.get())) {
        return false;
      }
      if (rows.inputs.empty()) {
        continue;
      }
      const auto elements = static_cast<size_t>(k * state_->vocab_size);
      if (logits.size() < elements) {
        logits.resize(elements);
      }
      executable.get_output(0, logits.data(), elements, ScalarType::Float);
      // Non-const: the sampler reduces each row in place.
      auto selected = executorch::extension::make_tensor_ptr(
          {static_cast<int32_t>(k), state_->vocab_size}, logits.data());
      for (size_t row = 0; row < rows.inputs.size(); ++row) {
        const size_t input = rows.inputs[row];
        const batching::SessionId session = batch.inputs[input].sid;
        const auto position = static_cast<batching::Position>(
            step->positions[step->logit_indices[input]] + 1);
        const auto token = state_->sessions->sample(
            session, *selected, static_cast<int>(row), position);
        if (!token) {
          return false;
        }
        out.outputs[input] = batching::Output{session, {*token}};
      }
    }
    if (lease) {
      *lease = {std::move(taps), std::move(map)};
    }
    return true;
  } catch (const std::exception& error) {
    ET_LOG(Error, "NativeExecutor: execution failed: %s", error.what());
    return false;
  }
}

bool NativeExecutor::verify(
    const std::vector<spec::VerifyOwner>& owners,
    spec::VerifyResult& out) {
  // Reuses the storage of the caller's logits, never another result's, and
  // shows no stale rows: exactly this verify's on success, none on failure.
  std::vector<float> logits = std::move(out.logits);
  out = {};
  const bool verified = verify_impl(owners, logits, out);
  if (!verified) {
    logits.clear();
    out = {};
  }
  out.logits = std::move(logits);
  return verified;
}

bool NativeExecutor::verify_impl(
    const std::vector<spec::VerifyOwner>& owners,
    std::vector<float>& logits,
    spec::VerifyResult& out) {
  try {
    std::vector<batching::util::VerifySequence> sequences;
    sequences.reserve(owners.size());
    size_t width = 0;
    for (const auto& owner : owners) {
      if (!owner.parents.empty() ||
          owner.proposals.size() >= max_step_rows() - width) {
        return false;
      }
      std::vector<batching::Token> tokens;
      tokens.reserve(1 + owner.proposals.size());
      tokens.push_back(owner.anchor);
      tokens.insert(
          tokens.end(), owner.proposals.begin(), owner.proposals.end());
      width += tokens.size();
      sequences.push_back({owner.sid, std::move(tokens)});
    }
    if (width == 0) {
      logits.clear();
      return true;
    }
    const auto step = state_->sessions->pack_verify(sequences);
    if (!step.ok()) {
      return false;
    }
    spec::VerifyResult result;
    auto taps = state_->make_taps(width);
    std::vector<int64_t> selector(width);
    std::iota(selector.begin(), selector.end(), int64_t{0});
    // Within the capacity a reused result brings, this does not allocate;
    // only elements past the current size are value-initialized.
    logits.resize(width * static_cast<size_t>(state_->vocab_size));
    result.first_row.reserve(owners.size());
    if (taps) {
      result.lease.map.reserve(width);
    }
    size_t row = 0;
    for (size_t i = 0; i < step->ranges.size(); ++i) {
      const auto& range = step->ranges[i];
      result.first_row.push_back(row);
      if (taps) {
        for (int j = 0; j < range.rows; ++j) {
          result.lease.map.push_back({i, range.sid, range.start + j});
        }
      }
      row += range.rows;
    }
    if (!state_->sessions->begin_verify(*step)) {
      return false;
    }
    const auto rollback = [&] {
      for (const auto& range : step->ranges) {
        try {
          if (state_->sessions->abandon_verify(range.sid)) {
            continue;
          }
        } catch (const std::exception& error) {
          ET_LOG(
              Error,
              "NativeExecutor: verify rollback failed: %s",
              error.what());
        }
        // Keep it pending to prevent access to unverifiable cache state.
        ET_LOG(
            Error, "NativeExecutor: verify left a session pending; close it");
      }
    };
    try {
      if (state_->forward(
              *state_->executable,
              step->packed,
              0,
              static_cast<int>(width),
              selector,
              taps.get())) {
        state_->executable->get_output(
            0, logits.data(), logits.size(), ScalarType::Float);
        if (state_->sessions->finish_verify(*step)) {
          result.lease.taps = std::move(taps);
          out = std::move(result);
          return true;
        }
      }
    } catch (...) {
      rollback();
      throw;
    }
    rollback();
    return false;
  } catch (const std::exception& error) {
    ET_LOG(Error, "NativeExecutor: verification failed: %s", error.what());
    return false;
  }
}

bool NativeExecutor::commit(
    batching::SessionId sid,
    const std::vector<int32_t>& path) {
  return state_->sessions->commit_verify(sid, path);
}

} // namespace ptn
