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
#include <string_view>
#include <utility>
#include <vector>

#include <executorch/backends/native/llm/batching/sampling.h>
#include <executorch/backends/native/runtime/Annotations.h>
#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/extension/llm/batching/token_mask.h>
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
  std::unique_ptr<EngineExecutable> prepared_executable;
  std::optional<NativePreparedPrefill> prepared_prefill;
  bool prepare_decoder_embeddings = false;
  // The width of the rows text_decoder reads.
  int64_t embedding_width = 0;
  std::unique_ptr<EngineExecutable> decoder_embeddings;
  size_t decoder_embedding_width = 0;
  // The prepared method's slots are found by name; the raw method's too once
  // the package declares the methods, and by position otherwise.
  NativeInputSlots raw_input_slots;
  NativeInputSlots prepared_input_slots;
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
  batching::TokenMask token_mask;

  std::shared_ptr<NativeTapRows> make_taps(size_t rows);
  bool prepare_text_decoder(const Annotations& annotations);
  bool prepare_token_embedding(int64_t width);
  bool forward(
      EngineExecutable& exec,
      const NativeInputSlots& input_slots,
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
    state->prepared_prefill = std::move(config.prepared_prefill);
    if (state->prepared_prefill &&
        (!state->prepared_prefill->accepts ||
         (!state->prepared_prefill->bind_slice &&
          !state->prepared_prefill->fill_slice))) {
      ET_LOG(
          Error,
          "NativeExecutor: a prepared prefill needs accepts and bind_slice or "
          "fill_slice");
      return Error::InvalidArgument;
    }
    state->prepare_decoder_embeddings = config.prepare_decoder_embeddings;
    if (state->prepare_decoder_embeddings && !state->prepared_prefill) {
      ET_LOG(
          Error, "NativeExecutor: decoder embeddings need a prepared prefill");
      return Error::InvalidArgument;
    }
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
    if (!state_->tap_names.empty() || state_->prepared_prefill) {
      annotations.emplace(*state_->package, "llm", kLlmAnnotationsVersion);
    }
    // Taps and prepared prefills, its only callers, load the annotations.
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
      ET_LOG(
          Error,
          "NativeExecutor: %s takes %zu inputs and returns %zu outputs, not 3 "
          "and %zu",
          state_->method.c_str(),
          state_->executable->num_inputs(),
          state_->executable->num_outputs(),
          1 + rewrite.taps.size());
      return false;
    }
    for (size_t i = 0; i < rewrite.taps.size(); ++i) {
      const auto shape = state_->executable->output_sizes(i + 1);
      if (shape.empty() || shape.back() <= 0 ||
          static_cast<size_t>(shape.back()) >
              std::numeric_limits<int64_t>::max() - state_->tap_row_elements) {
        ET_LOG(
            Error,
            "NativeExecutor: tap %s has no usable row width",
            state_->tap_names[i].c_str());
        return false;
      }
      state_->tap_widths.push_back(shape.back());
      state_->tap_row_elements += static_cast<size_t>(shape.back());
      // The device rows buffer is Float; the host path converts on read.
      if (state_->executable->output_dtype(i + 1) != ScalarType::Float) {
        state_->taps_on_host = true;
      }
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
    if (state_->prepared_prefill &&
        !state_->prepare_text_decoder(*annotations)) {
      return false;
    }
    if (state_->prepare_decoder_embeddings &&
        !state_->prepare_token_embedding(state_->embedding_width)) {
      return false;
    }
    if (state_->prepared_prefill && state_->prepared_prefill->initialize) {
      state_->prepared_prefill->initialize(*state_->host);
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

bool NativeExecutor::read_decoder_embeddings(
    executorch::runtime::Span<const batching::Token> tokens,
    executorch::runtime::Span<float> destination) {
  auto* executable = state_->decoder_embeddings.get();
  const size_t width = state_->decoder_embedding_width;
  const size_t rows = tokens.size();
  if (!state_->initialization_result.value_or(false) || !executable ||
      rows == 0 || rows > preferred_batch_tokens() ||
      // destination.size() == rows * width, without the overflow.
      destination.size() / rows != width || destination.size() % rows != 0) {
    return false;
  }
  std::vector<int64_t> ids;
  ids.reserve(rows);
  for (auto token : tokens) {
    if (token >= static_cast<uint64_t>(state_->vocab_size)) {
      return false;
    }
    ids.push_back(static_cast<int64_t>(token));
  }
  try {
    executable->resize_input(0, {1, static_cast<int64_t>(rows)});
    executable->set_input(0, ids.data(), rows, ScalarType::Long);
    executable->execute();
    if (executable->output_sizes(0) !=
        std::vector<int64_t>{
            1, static_cast<int64_t>(rows), static_cast<int64_t>(width)}) {
      return false;
    }
    executable->get_output(
        0, destination.data(), destination.size(), ScalarType::Float);
  } catch (const std::exception& e) {
    ET_LOG(Error, "NativeExecutor: token_embedding failed: %s", e.what());
    return false;
  }
  return true;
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

bool NativeExecutor::accepts(const batching::PreparedInput& input) const {
  return state_->initialization_result.value_or(false) &&
      state_->prepared_executable && state_->prepared_prefill->accepts(input);
}

batching::Executor& NativeExecutor::executor() {
  return *this;
}

bool NativeExecutor::check(
    const batching::BatchInput& batch,
    spec::TargetPlan& plan) const {
  try {
    for (const auto& input : batch.inputs) {
      const auto* prepared =
          std::get_if<batching::PreparedInputPtr>(&input.payload);
      if (prepared && (!*prepared || !accepts(**prepared))) {
        return false;
      }
    }
    batching::util::SessionPlan checked;
    if (!state_->sessions->check(batch, checked).ok()) {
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

const EngineContext& NativeExecutor::engine_context() const {
  return *state_->context;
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

namespace {

bool is_floating(ScalarType type) {
  return type == ScalarType::Float || type == ScalarType::Half ||
      type == ScalarType::BFloat16;
}

// The metadata of `method`'s input named `name`, or nullptr.
const TensorMeta* input_meta(const Method& method, std::string_view name) {
  for (const ValueId id : method.graph.input_ids) {
    const Value& value = method.graph.value(id);
    if (value.name == name && value.is_tensor()) {
      return &value.tensor_meta();
    }
  }
  return nullptr;
}

// The most rows one call of `method` takes: the T of its [1, T, H]
// inputs_embeds bound, or 0 without one.
int64_t embedding_rows_bound(const Method& method) {
  const TensorMeta* meta = input_meta(method, "inputs_embeds");
  return meta != nullptr && meta->sizes.size() == 3 ? meta->sizes[1] : 0;
}

// The metadata of `method`'s one user output, or nullptr.
const TensorMeta* user_output_meta(const Method& method) {
  const TensorMeta* found = nullptr;
  for (size_t i = 0; i < method.output_specs.size(); ++i) {
    if (method.output_specs[i].kind != OutputKind::UserOutput) {
      continue;
    }
    if (found != nullptr) {
      return nullptr;
    }
    found = &method.graph.value(method.graph.output_ids[i]).tensor_meta();
  }
  return found;
}

bool refuse(const std::string& why) {
  ET_LOG(Error, "NativeExecutor: %s", why.c_str());
  return false;
}

} // namespace

// The methods a package with media support adds beside `forward`, declared in
// its llm annotations (ET's multimodal method names): token ids to the rows the
// decoder reads, and those rows, a prompt's text and media rows spliced in
// order, to logits over the same off-graph cache.
// Compiles text_decoder, with forward's taps, for prepared prefills, after
// checking the package declares token_embedding and text_decoder and that
// the rows token_embedding returns are the rows text_decoder reads.
bool NativeExecutor::State::prepare_text_decoder(
    const Annotations& annotations) {
  const std::vector<std::string> names = program->method_names();
  for (const char* name :
       {method.c_str(), llm::kTokenEmbeddingMethod, llm::kTextModelMethod}) {
    if (!annotations.has_method(name) ||
        std::ranges::find(names, name) == names.end()) {
      return refuse(
          std::string("the package declares no ") + name +
          " method; export it with --embeddings_methods on");
    }
  }
  const Method& embedding = program->get_method(llm::kTokenEmbeddingMethod);
  const Method& decoder = program->get_method(llm::kTextModelMethod);
  const TensorMeta* ids = input_meta(embedding, "input_ids");
  const TensorMeta* produced = user_output_meta(embedding);
  const TensorMeta* rows = input_meta(decoder, "inputs_embeds");
  if (embedding.graph.input_ids.size() != 1 || ids == nullptr ||
      ids->dtype != ScalarType::Long || ids->sizes.size() != 2 ||
      ids->sizes[0] != 1) {
    return refuse("token_embedding must take input_ids, int64 [1, T]");
  }
  if (rows == nullptr || rows->sizes.size() != 3 || rows->sizes[0] != 1 ||
      rows->sizes[2] <= 0 || !is_floating(rows->dtype)) {
    return refuse("text_decoder must take inputs_embeds, floating [1, T, H]");
  }
  if (produced == nullptr || produced->sizes.size() != 3 ||
      produced->sizes[0] != 1 || produced->sizes[2] != rows->sizes[2] ||
      produced->dtype != rows->dtype) {
    return refuse(
        "token_embedding's rows are not the [1, T, " +
        std::to_string(rows->sizes[2]) +
        "] rows of text_decoder's inputs_embeds dtype");
  }
  MethodRewrite rewrite;
  for (const auto& name : tap_names) {
    AnnotatedValue value;
    try {
      value = annotations.resolve(decoder, name);
    } catch (const std::exception& error) {
      return refuse("tap " + name + " on text_decoder: " + error.what());
    }
    if (!value.data_key.empty() ||
        std::ranges::find(decoder.graph.input_ids, value.value_id) !=
            decoder.graph.input_ids.end()) {
      return refuse(
          "tap " + name + " names text_decoder's " +
          (value.data_key.empty() ? "input" : "constant") +
          ", not a value it computes");
    }
    rewrite.taps.push_back(decoder.graph.value(value.value_id).name);
  }
  auto prepared = context->prepare(llm::kTextModelMethod, rewrite);
  const auto slots = native_input_slots(prepared.signature);
  if (!slots || !slots->embeddings) {
    return refuse("text_decoder must take inputs_embeds");
  }
  if ((prepared_prefill->validate &&
       !prepared_prefill->validate(*prepared.executable, *slots->embeddings)) ||
      (prepared_prefill->fill_slice &&
       prepared.executable->input_dtype(*slots->embeddings) !=
           ScalarType::Float)) {
    return refuse(
        "the prepared prefill cannot bind text_decoder's inputs_embeds");
  }
  if (prepared.executable->num_outputs() != 1 + rewrite.taps.size()) {
    return refuse("text_decoder returns more than its logits and taps");
  }
  if (embedding_rows_bound(decoder) < max_step_tokens) {
    return refuse(
        "text_decoder takes fewer rows a call than forward's " +
        std::to_string(max_step_tokens));
  }
  // forward binds its inputs by name too, once a package declares the methods.
  const Method& raw = program->get_method(method);
  std::vector<std::string> forward_inputs(raw.graph.input_ids.size());
  std::transform(
      raw.graph.input_ids.begin(),
      raw.graph.input_ids.end(),
      forward_inputs.begin(),
      [&](ValueId id) { return raw.graph.value(id).name; });
  const auto forward_slots =
      native_input_slots({std::move(forward_inputs), {}});
  if (!forward_slots || !forward_slots->tokens) {
    return refuse(
        method + " must take input_ids, cache_position and logits_to_keep");
  }
  const auto logits = prepared.executable->output_sizes(0);
  if (logits.empty() || logits.back() != vocab_size ||
      prepared.executable->output_dtype(0) != executable->output_dtype(0)) {
    return refuse(
        "text_decoder's logits are not forward's " +
        std::to_string(vocab_size) + " columns");
  }
  for (size_t i = 0; i < tap_names.size(); ++i) {
    if (prepared.executable->output_sizes(i + 1) !=
            executable->output_sizes(i + 1) ||
        prepared.executable->output_dtype(i + 1) !=
            executable->output_dtype(i + 1)) {
      return refuse(
          "text_decoder returns tap " + tap_names[i] +
          " in another shape or dtype than forward");
    }
  }
  prepared_executable = std::move(prepared.executable);
  prepared_input_slots = *slots;
  raw_input_slots = *forward_slots;
  embedding_width = rows->sizes[2];
  return true;
}

// Compiles token_embedding for read_decoder_embeddings: token ids [1, T] to
// floating rows [1, T, width], for any step's rows.
bool NativeExecutor::State::prepare_token_embedding(int64_t width) {
  // A slice fills each input's rows with one read, so a read can take as few
  // as one row and as many as a step's.
  const Method& embedding = program->get_method(llm::kTokenEmbeddingMethod);
  const auto takes_rows = [&](const TensorMeta* meta) {
    if (meta == nullptr || meta->sizes.size() < 2) {
      return false;
    }
    const int64_t least =
        meta->lower_bounds.empty() ? meta->sizes[1] : meta->lower_bounds[1];
    return least <= 1 && meta->sizes[1] >= max_step_tokens;
  };
  if (!takes_rows(input_meta(embedding, "input_ids")) ||
      !takes_rows(user_output_meta(embedding))) {
    return refuse(
        "token_embedding must take and return every row count from 1 to " +
        std::to_string(max_step_tokens));
  }
  auto compiled = context->compile(llm::kTokenEmbeddingMethod);
  if (compiled->num_inputs() != 1 || compiled->num_outputs() != 1) {
    return refuse("token_embedding must take input_ids and return its rows");
  }
  const auto ids = compiled->input_sizes(0);
  if (compiled->input_dtype(0) != ScalarType::Long || ids.size() != 2 ||
      ids[0] != 1 || ids[1] < max_step_tokens) {
    return refuse(
        "token_embedding must take input_ids, int64 [1, T] with T up to " +
        std::to_string(max_step_tokens));
  }
  const auto produced = compiled->output_sizes(0);
  if (produced.size() != 3 || produced[0] != 1 || produced[1] != ids[1] ||
      produced[2] != width || !is_floating(compiled->output_dtype(0))) {
    return refuse(
        "token_embedding must return floating [1, T, " + std::to_string(width) +
        "] rows, text_decoder's inputs_embeds width");
  }
  decoder_embedding_width = static_cast<size_t>(width);
  decoder_embeddings = std::move(compiled);
  return true;
}

std::shared_ptr<NativeTapRows> NativeExecutor::State::make_taps(size_t rows) {
  if (tap_widths.empty() || rows == 0) {
    return {};
  }
  auto taps = std::make_shared<NativeTapRows>();
  taps->rows_ = rows;
  taps->row_elements_ = tap_row_elements;
  if (!taps_on_host && rows > tap_capacity) {
    // Executables keep the rows buffer they last wrote until bound again.
    for (auto* exec : {executable.get(), prepared_executable.get()}) {
      for (size_t i = 0; exec != nullptr && i < tap_widths.size(); ++i) {
        exec->write_output_rows(i + 1, nullptr, 0, 0);
      }
    }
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

std::optional<NativeInputSlots> native_input_slots(
    const PreparedSignature& signature) {
  NativeInputSlots out{.tokens = std::nullopt};
  std::optional<size_t> positions;
  std::optional<size_t> selector;
  for (size_t i = 0; i < signature.inputs.size(); ++i) {
    const std::string& name = signature.inputs[i];
    std::optional<size_t>* slot = name == "input_ids" ? &out.tokens
        : name == "inputs_embeds"                     ? &out.embeddings
        : name == "cache_position"                    ? &positions
        : name == "logits_to_keep"                    ? &selector
                                                      : nullptr;
    if (slot == nullptr || slot->has_value()) {
      ET_LOG(
          Error,
          "NativeExecutor: decoder input '%s' is %s",
          name.c_str(),
          slot == nullptr ? "unknown" : "repeated");
      return std::nullopt;
    }
    *slot = i;
  }
  if (!positions || !selector ||
      out.tokens.has_value() == out.embeddings.has_value()) {
    ET_LOG(
        Error,
        "NativeExecutor: a decoder takes input_ids or inputs_embeds, "
        "cache_position and logits_to_keep");
    return std::nullopt;
  }
  out.positions = *positions;
  out.selector = *selector;
  return out;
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
    const NativeInputSlots& input_slots,
    const batching::util::PackedStep& step,
    int off,
    int n,
    const std::vector<int64_t>& selector,
    NativeTapRows* taps) {
  if (input_slots.tokens) {
    exec.resize_input(*input_slots.tokens, {1, n});
    exec.set_input(
        *input_slots.tokens, step.tokens.data() + off, n, ScalarType::Long);
  }
  exec.resize_input(input_slots.positions, {n});
  exec.set_input(
      input_slots.positions, step.positions.data() + off, n, ScalarType::Long);
  exec.resize_input(
      input_slots.selector, {static_cast<int64_t>(selector.size())});
  exec.set_input(
      input_slots.selector, selector.data(), selector.size(), ScalarType::Long);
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
  out.refused = false;
  // Whether a forward of this batch has run, or its rewinds have truncated a
  // session, after either of which a failure has moved the cache.
  bool ran = false;
  bool truncated = false;
  try {
    for (const auto& input : batch.inputs) {
      const auto* prepared =
          std::get_if<batching::PreparedInputPtr>(&input.payload);
      if (prepared && (!*prepared || !accepts(**prepared))) {
        ET_LOG(
            Error,
            "NativeExecutor: %s",
            !*prepared ? "a prepared input is null"
                       : "no prepared prefill accepts a prepared input");
        return false;
      }
    }
    batching::util::SessionPlan plan;
    const auto step = state_->sessions->check(batch, plan);
    if (!step.ok()) {
      return false;
    }
    std::shared_ptr<NativeTapRows> taps =
        lease ? state_->make_taps(step->tokens.size()) : nullptr;
    std::vector<spec::TapRow> map;
    std::vector<bool> prepared_rows;
    if (taps) {
      map.reserve(step->tokens.size());
    }
    if (step->prepared) {
      prepared_rows.reserve(step->tokens.size());
    }
    size_t packed_row = 0;
    for (size_t i = 0; i < batch.inputs.size(); ++i) {
      const auto& input = batch.inputs[i];
      if (step->prepared) {
        prepared_rows.insert(
            prepared_rows.end(),
            input.size,
            std::holds_alternative<batching::PreparedInputPtr>(input.payload));
      }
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
    ET_DCHECK_MSG(
        !step->prepared || prepared_rows.size() == step->tokens.size(),
        "prepared row flags %zu for %zu packed rows",
        prepared_rows.size(),
        step->tokens.size());
    // A batch wider than the method runs as several forwards, in order, so a
    // slice attends the cells its predecessors wrote.
    const int total = static_cast<int>(step->tokens.size());
    // A slice ends where the payload kind changes, so raw rows keep the
    // activations the method computes. SessionTable::check packs input.size
    // rows for each input, so prepared_rows holds a flag for every packed row
    // (checked above).
    const auto slice_at = [&](int off) {
      const int n = std::min(state_->max_step_tokens, total - off);
      if (!step->prepared) {
        return n;
      }
      // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
      const auto begin = prepared_rows.begin() + off;
      return static_cast<int>(std::find(begin, begin + n, !*begin) - begin);
    };
    // Prepared slices get their rows before anything commits, so a refused one
    // fails the step with every session as it was. Rows a provider fills live
    // only for this run.
    std::vector<std::vector<float>> filled;
    if (step->prepared &&
        (state_->prepared_prefill->fill_slice ||
         state_->prepared_prefill->prepare_slice)) {
      const auto& prefill = *state_->prepared_prefill;
      for (int off = 0, n = 0; off < total; off += n) {
        n = slice_at(off);
        // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
        if (!prepared_rows[off]) {
          continue;
        }
        if (!prefill.fill_slice) {
          if (!prefill.prepare_slice(batch, off, n)) {
            return false;
          }
          continue;
        }
        auto rows = prefill.fill_slice(batch, off, n);
        if (!rows ||
            rows->size() !=
                static_cast<size_t>(n) *
                    static_cast<size_t>(state_->embedding_width)) {
          return false;
        }
        filled.push_back(std::move(*rows));
      }
    }
    size_t next_filled = 0;
    std::vector<float>& logits = state_->decode_logits;
    for (int off = 0, n = 0; off < total; off += n) {
      n = slice_at(off);
      // @lint-ignore CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
      const bool prepared_slice = step->prepared && prepared_rows[off];
      EngineExecutable& executable =
          prepared_slice ? *state_->prepared_executable : *state_->executable;
      const NativeInputSlots& slots = prepared_slice
          ? state_->prepared_input_slots
          : state_->raw_input_slots;
      if (prepared_slice && state_->prepared_prefill->fill_slice) {
        if (next_filled >= filled.size()) {
          return false;
        }
        std::vector<float> rows = std::move(filled[next_filled++]);
        executable.resize_input(
            *slots.embeddings, {1, n, state_->embedding_width});
        executable.set_input(
            *slots.embeddings, rows.data(), rows.size(), ScalarType::Float);
      } else if (
          prepared_slice &&
          !state_->prepared_prefill->bind_slice(
              executable, *slots.embeddings, batch, off, n)) {
        return false;
      }
      // Rewinds commit only once the first slice is bound.
      if (off == 0) {
        if (!state_->sessions->apply(plan)) {
          return false;
        }
        truncated = !plan.rewinds.empty();
      }
      const batching::util::SliceRows rows =
          batching::util::select_rows(*step, off, n);
      const auto k = static_cast<int64_t>(rows.selector.size());
      if (!state_->forward(
              executable, slots, *step, off, n, rows.selector, taps.get())) {
        return false;
      }
      ran = true;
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
        auto& output = out.outputs[input];
        output = detail::sample_output(
            session,
            state_->sessions->constraint(session),
            state_->token_mask,
            logits.data() + row * state_->vocab_size,
            state_->vocab_size,
            [&] {
              return state_->sessions->sample(
                  session, *selected, static_cast<int>(row), position);
            });
        if (!output) {
          return false;
        }
      }
    }
    if (lease) {
      *lease = {std::move(taps), std::move(map)};
    }
    return true;
  } catch (const ResourceExhausted& error) {
    ET_LOG(Error, "NativeExecutor: execution refused: %s", error.what());
    out.refused = !ran && !truncated;
    return false;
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
  bool refused = false;
  const bool verified = verify_impl(owners, logits, out, refused);
  if (!verified) {
    logits.clear();
    out = {};
    out.refused = refused;
  }
  out.logits = std::move(logits);
  return verified;
}

bool NativeExecutor::verify_impl(
    const std::vector<spec::VerifyOwner>& owners,
    std::vector<float>& logits,
    spec::VerifyResult& out,
    bool& refused) {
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
    // Returns whether every owner rolled back.
    const auto rollback = [&] {
      bool all = true;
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
        all = false;
      }
      return all;
    };
    try {
      if (state_->forward(
              *state_->executable,
              state_->raw_input_slots,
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
    } catch (const ResourceExhausted&) {
      refused = rollback();
      throw;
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
