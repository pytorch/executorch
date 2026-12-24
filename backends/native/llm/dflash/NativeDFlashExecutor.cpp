// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/llm/dflash/NativeDFlashExecutor.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/Annotations.h>
#include <executorch/backends/native/runtime/Imports.h>
#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/extension/llm/runner/constants.h>
#include <executorch/runtime/platform/log.h>

namespace ptn {

namespace batching = executorch::extension::llm::batching;
namespace spec = batching::speculative;
namespace llm = executorch::extension::llm;

namespace {

// get_logits_to_keep_mode's value for selected logits.
constexpr int64_t kSelectedLogits = 2;
constexpr const char* kDraftMethod = "draft_forward";

// What the draft package says about itself.
struct DraftFacts {
  std::string algorithm;
  std::vector<std::string> taps;
  int64_t block = 0;
  int64_t mask = 0;
  int64_t width = 0;
  std::optional<int64_t> vocab;
};

const std::vector<int64_t>& input_sizes(const Method& method, size_t i) {
  return method.graph.value(method.graph.input_ids.at(i)).tensor_meta().sizes;
}

DraftFacts read_draft(const std::string& path) {
  const Package package = Package::load(path);
  DFlashMetadata metadata;
  try {
    metadata = read_dflash_metadata(package);
  } catch (const std::runtime_error& error) {
    throw NativeDFlashPairingError(
        "algorithm",
        path + " carries no DFlash draft metadata: " + error.what());
  }
  DraftFacts facts;
  facts.taps = std::move(metadata.target_taps);
  // DFlash2 adds a candidate selector to DFlash.
  facts.algorithm = metadata.selector ? "dflash2" : "dflash";
  facts.block = metadata.block_size;
  facts.mask = static_cast<int64_t>(metadata.mask_token);
  facts.vocab = package.metadata_int(llm::kVocabSize);
  const ByteSpan bytes = package.program_bytes();
  const Program program = Program::load(bytes.data(), bytes.size());
  const std::vector<std::string> methods = program.method_names();
  if (std::ranges::find(methods, kDraftMethod) == methods.end()) {
    throw NativeDFlashPairingError(
        "algorithm", path + " has no " + kDraftMethod + " method");
  }
  const Method& method = program.get_method(kDraftMethod);
  if (method.graph.input_ids.size() != 5) {
    throw NativeDFlashPairingError(
        "algorithm", std::string(kDraftMethod) + " must take 5 inputs");
  }
  const std::vector<int64_t>& tokens = input_sizes(method, 0);
  if (facts.block < 2 || tokens.size() != 2 || tokens[1] != facts.block) {
    throw NativeDFlashPairingError(
        "block_size",
        "the draft's metadata says blocks of " + std::to_string(facts.block) +
            " rows; " + kDraftMethod + " takes " +
            (tokens.size() == 2 ? std::to_string(tokens[1]) : "other shapes"));
  }
  const std::vector<int64_t>& context = input_sizes(method, 1);
  if (context.empty()) {
    throw NativeDFlashPairingError(
        "hidden_width",
        std::string(kDraftMethod) + "'s target hidden states have no width");
  }
  facts.width = context.back();
  return facts;
}

// What the base's package says it serves, as NativeExecutor reports it.
struct BaseLimits {
  int32_t vocab = 0;
  batching::Position session_tokens = 0;
  size_t step_tokens = 0;

  bool operator==(const BaseLimits&) const = default;
};

std::string describe(const BaseLimits& limits) {
  return "vocabulary " + std::to_string(limits.vocab) + ", " +
      std::to_string(limits.session_tokens) + " session tokens, " +
      std::to_string(limits.step_tokens) + " tokens a call";
}

// Checks that the base returns selected logits and that its llm annotations
// name, as activations, every value the draft taps, each hidden rows
// [1, rows, width] whose bound holds a row for each token of the base's
// widest call, together as wide as a draft context row; then that it has the
// draft's vocabulary, and room for a block in one call. Returns the base's
// limits.
BaseLimits check_base(
    const NativeExecutorConfig& base,
    const DraftFacts& draft) {
  const Package package = Package::load(base.model_path);
  if (package.metadata_int(llm::kLogitsToKeepMode) != kSelectedLogits) {
    throw NativeDFlashPairingError(
        "selected_logits", "the base returns no selected logits");
  }
  const ByteSpan bytes = package.program_bytes();
  const Program program = Program::load(bytes.data(), bytes.size());
  const Method& method = program.get_method(base.method);
  std::optional<Annotations> annotations;
  try {
    annotations.emplace(package, "llm", kLlmAnnotationsVersion);
  } catch (const std::runtime_error& error) {
    throw NativeDFlashPairingError(
        "taps",
        std::string("the base has no llm annotations: ") + error.what());
  }
  const int64_t step_tokens = max_step_tokens(method);
  int64_t width = 0;
  for (const std::string& tap : draft.taps) {
    AnnotatedValue value;
    try {
      value = annotations->resolve(method, tap);
    } catch (const std::runtime_error& error) {
      throw NativeDFlashPairingError(
          "taps",
          "the base's llm annotations name no " + tap + ": " + error.what());
    }
    if (!value.data_key.empty()) {
      throw NativeDFlashPairingError(
          "taps", tap + " names a constant of the base, not an activation");
    }
    const std::vector<int64_t>& sizes =
        method.graph.value(value.value_id).tensor_meta().sizes;
    if (sizes.size() != 3 || sizes[0] != 1) {
      throw NativeDFlashPairingError(
          "hidden_width",
          "the base's " + tap + " has " + std::to_string(sizes.size()) +
              " dimensions, not hidden rows [1, rows, width]");
    }
    // Bounds that rows of the calls' sizes can meet are checked at the call.
    if (sizes[1] < step_tokens) {
      throw NativeDFlashPairingError(
          "hidden_rows",
          "the base's " + tap + " holds at most " + std::to_string(sizes[1]) +
              " rows a call; its calls take up to " +
              std::to_string(step_tokens) + " tokens, a row each");
    }
    width += sizes.back();
  }
  if (width != draft.width) {
    throw NativeDFlashPairingError(
        "hidden_width",
        "the base's " + std::to_string(draft.taps.size()) + " taps are " +
            std::to_string(width) + " values a token; the draft reads " +
            std::to_string(draft.width));
  }
  // The logits, [1, K, vocab], are the method's one user output.
  int64_t vocab = 0;
  for (size_t i = 0; i < method.output_specs.size(); ++i) {
    if (method.output_specs[i].kind == OutputKind::UserOutput) {
      const auto& sizes =
          method.graph.value(method.graph.output_ids[i]).tensor_meta().sizes;
      vocab = sizes.empty() ? 0 : sizes.back();
    }
  }
  if (!draft.vocab) {
    throw NativeDFlashPairingError(
        "vocab_size", "the draft records no vocabulary to pair by");
  }
  if (*draft.vocab != vocab) {
    throw NativeDFlashPairingError(
        "vocab_size",
        "the draft proposes from " + std::to_string(*draft.vocab) +
            " tokens; the base has " + std::to_string(vocab));
  }
  if (draft.mask < 0 || draft.mask >= vocab) {
    throw NativeDFlashPairingError(
        "mask_token",
        "the draft's mask token " + std::to_string(draft.mask) +
            " is outside the base's " + std::to_string(vocab) + " tokens");
  }
  const int64_t context = package.metadata_int(llm::kMaxContextLen).value_or(0);
  return {
      .vocab = static_cast<int32_t>(vocab),
      .session_tokens = base.max_session_tokens > 0
          ? base.max_session_tokens
          : static_cast<batching::Position>(context),
      .step_tokens = static_cast<size_t>(step_tokens)};
}

struct Pairing {
  SharedConstantCandidates candidates;
  // The draft keys of every pair, whether or not the base can lend it.
  std::vector<std::string> paired;
};

// Checks, from the packages' metadata alone, that each constant the draft
// imports binds to the base constant it names (bind_imports).
void check_imports(
    const std::string& draft_path,
    const NativeExecutorConfig& base) {
  Package draft = Package::load(draft_path);
  const ByteSpan bytes = draft.program_bytes();
  const Program program = Program::load(bytes.data(), bytes.size());
  ImportBase import_base{
      .package =
          std::make_shared<const Package>(Package::load(base.model_path)),
      .method = base.method};
  const ByteSpan base_bytes = import_base.package->program_bytes();
  import_base.program = std::make_shared<const Program>(
      Program::load(base_bytes.data(), base_bytes.size()));
  try {
    bind_imports(draft, program, import_base);
  } catch (const std::runtime_error& error) {
    throw NativeDFlashPairingError("imports", error.what());
  }
}

// The constants the draft imports, bound to the loaded base, as candidates
// that must use the base's storage: an imported constant is the base's own.
Pairing share_candidates(
    const std::string& draft_path,
    const NativeExecutor& base,
    bool required) {
  DFlashTargetRequirements requirements;
  try {
    requirements =
        DFlashDraft::target_requirements(draft_path, base.import_base());
  } catch (const std::runtime_error& error) {
    throw NativeDFlashPairingError("imports", error.what());
  }
  Pairing pairing;
  for (const ShareCandidate& wanted : requirements.shared) {
    pairing.paired.push_back(wanted.local_key);
  }
  if (required && requirements.shared.empty()) {
    throw NativeDFlashPairingError(
        "shared_constants", "the draft imports no constant to share");
  }
  if (!requirements.shared.empty()) {
    try {
      pairing.candidates =
          base.export_constants(std::move(requirements.shared));
    } catch (const std::invalid_argument& error) {
      throw NativeDFlashPairingError("shared_constants", error.what());
    }
  }
  pairing.candidates.policy = SharePolicy::kRequired;
  return pairing;
}

DFlashConstantSharing sharing_of(
    const std::string& draft_path,
    const std::vector<std::string>& paired,
    const std::vector<std::string>& shared) {
  DFlashConstantSharing sharing{
      .paired = paired.size(), .shared = shared.size()};
  const Package package = Package::load(draft_path);
  for (const std::string& key : paired) {
    if (std::find(shared.begin(), shared.end(), key) == shared.end()) {
      if (const auto info = package.constant_info(key)) {
        sharing.own_bytes += info->nbytes;
      }
    }
  }
  return sharing;
}

} // namespace

NativeDFlashPairingError::NativeDFlashPairingError(
    std::string check,
    const std::string& detail)
    : std::invalid_argument("dflash pairing: " + check + ": " + detail),
      check_(std::move(check)) {}

struct NativeDFlashExecutor::State {
  NativeDFlashExecutorConfig config;
  std::string algorithm;
  BaseLimits limits;
  int n_draft = 0;
  NativeExecutor* target = nullptr;
  NativeDFlashDrafter* drafter = nullptr;
  std::unique_ptr<batching::Executor> inner;
  std::optional<DFlashConstantSharing> sharing;
  // The first initialize()'s result, or what it threw, for every later call.
  std::optional<bool> initialized;
  std::exception_ptr failure;

  void report_failure(const std::string& reason) const {
    if (config.on_initialize_failed) {
      config.on_initialize_failed(reason);
    }
  }

  // Builds the base, then the draft sharing its constants, on this thread.
  bool build() {
    const EngineExecutionPolicy policy = config.target.execution_policy;
    const std::optional<ScalarType> base_kv_dtype = config.target.kv_dtype;
    const int sessions = config.draft_sessions > 0 ? config.draft_sessions
                                                   : config.target.max_sessions;
    const std::string cache_backend_id = config.target.cache_backend_id;
    const std::optional<int> base_initial =
        config.target.offgraph_initial_capacity;
    std::optional<executorch::extension::llm::cache::KVStorage>
        draft_kv_storage;
    for (const auto storage : config.target.layer_storage) {
      if (storage != executorch::extension::llm::cache::KVStorage::FP32) {
        draft_kv_storage = storage;
        break;
      }
    }
    if (draft_kv_storage || base_initial) {
      std::fprintf(
          stderr,
          "dflash: draft KV config: storage=%s (full-attn only) initial_capacity=%d\n",
          draft_kv_storage
              ? executorch::extension::llm::cache::kv_storage_traits(
                    *draft_kv_storage)
                    ->name
              : "default",
          base_initial.value_or(-1));
    }
    auto created = NativeExecutor::create(std::move(config.target));
    if (!created.ok()) {
      throw std::runtime_error(
          "dflash: the base failed to load: error " +
          std::to_string(static_cast<int>(created.error())));
    }
    std::unique_ptr<NativeExecutor> base = std::move(created.get());
    if (!base->initialize()) {
      throw std::runtime_error("dflash: the base failed to compile");
    }
    const BaseLimits loaded{
        .vocab = base->vocab_size(),
        .session_tokens = base->max_session_tokens(),
        .step_tokens = base->preferred_batch_tokens()};
    if (loaded != limits) {
      throw NativeDFlashPairingError(
          "limits",
          "the base serves " + describe(loaded) + ", not the " +
              describe(limits) + " reported before it initialized");
    }
    EngineHost& host = base->engine_host();
    const ScalarType kv_dtype = config.draft_kv_dtype.value_or(
        base_kv_dtype.value_or(host.default_kv_dtype()));
    if (kv_dtype != ScalarType::Float && kv_dtype != ScalarType::Half) {
      throw std::invalid_argument("dflash: the draft cache holds F32 or F16");
    }
    try {
      host.validate_execution_policy(policy, kv_dtype);
    } catch (const std::exception& error) {
      throw NativeDFlashPairingError("policy", error.what());
    }
    Pairing pairing = share_candidates(
        config.draft_path, *base, config.require_shared_constants);
    const size_t offered = pairing.candidates.keys.size();
    std::unique_ptr<NativeDFlashDrafter> made;
    try {
      made = NativeDFlashDrafter::create(
          host,
          {.draft_path = config.draft_path,
           .cache_backend_id = cache_backend_id,
           .max_sessions = sessions,
           .max_session_tokens = base->max_session_tokens(),
           .half = kv_dtype == ScalarType::Half,
           .execution_policy = policy,
           .import_base = base->import_base(),
           .shared_constants = std::move(pairing.candidates),
           .kv_storage = draft_kv_storage,
           .initial_capacity = base_initial,
           .context_on_host = base->taps_on_host(),
           .before_draft_call_for_testing =
               std::move(config.before_draft_call_for_testing)});
    } catch (const std::invalid_argument& error) {
      if (offered == 0) {
        throw;
      }
      throw NativeDFlashPairingError("shared_constants", error.what());
    }
    const std::vector<std::string> shared_keys =
        made->draft().shared_constant_keys();
    const size_t shared = shared_keys.size();
    if (shared != offered) {
      throw NativeDFlashPairingError(
          "shared_constants",
          "the draft shares " + std::to_string(shared) + " of the " +
              std::to_string(offered) + " constants it must share");
    }
    NativeExecutor* const base_ptr = base.get();
    NativeDFlashDrafter* const drafter_ptr = made.get();
    inner = spec::make_speculative_executor(
        std::move(base), std::move(made), config.speculative);
    if (!inner) {
      return false;
    }
    // Both live on in the inner executor, which owns them.
    // cppcheck-suppress danglingLifetime
    target = base_ptr;
    // cppcheck-suppress danglingLifetime
    drafter = drafter_ptr;
    if (!inner->initialize()) {
      return false;
    }
    sharing = sharing_of(config.draft_path, pairing.paired, shared_keys);
    return true;
  }
};

NativeDFlashExecutor::NativeDFlashExecutor(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

NativeDFlashExecutor::~NativeDFlashExecutor() = default;

bool NativeDFlashExecutor::initialize() {
  if (state_->initialized) {
    if (state_->failure) {
      std::rethrow_exception(state_->failure);
    }
    return *state_->initialized;
  }
  state_->initialized = false;
  try {
    state_->initialized = state_->build();
  } catch (const std::exception& error) {
    ET_LOG(Error, "%s", error.what());
    state_->failure = std::current_exception();
    state_->report_failure(error.what());
    throw;
  }
  if (!*state_->initialized) {
    const std::string reason =
        "dflash: the speculative executor failed to initialize";
    ET_LOG(Error, "%s", reason.c_str());
    state_->report_failure(reason);
    return false;
  }
  const DFlashConstantSharing& sharing = *state_->sharing;
  ET_LOG(
      Info,
      "dflash: the draft shares %zu of %zu paired constants with the base; "
      "%" PRIu64 " bytes held as its own copies",
      sharing.shared,
      sharing.paired,
      sharing.own_bytes);
  if (state_->config.on_initialized) {
    try {
      state_->config.on_initialized(sharing);
    } catch (...) {
      // A failed initialization serves nothing and reports no sharing.
      state_->failure = std::current_exception();
      state_->inner.reset();
      state_->sharing.reset();
      try {
        throw;
      } catch (const std::exception& error) {
        state_->report_failure(error.what());
      } catch (...) {
        state_->report_failure("dflash: the initialized callback threw");
      }
      throw;
    }
  }
  return true;
}

std::optional<DFlashConstantSharing> NativeDFlashExecutor::constant_sharing()
    const {
  return state_->sharing;
}

size_t NativeDFlashExecutor::preferred_batch_tokens() const {
  return state_->limits.step_tokens;
}

int32_t NativeDFlashExecutor::vocab_size() const {
  return state_->limits.vocab;
}

batching::Position NativeDFlashExecutor::max_session_tokens() const {
  return state_->limits.session_tokens;
}

batching::IdleMaintenanceResult NativeDFlashExecutor::on_idle() {
  if (!state_->inner) {
    return batching::IdleMaintenanceResult::Ok;
  }
  return state_->inner->on_idle();
}

std::optional<batching::SessionId> NativeDFlashExecutor::open_session() {
  if (!state_->inner) {
    return std::nullopt;
  }
  return state_->inner->open_session();
}

void NativeDFlashExecutor::close_session(batching::SessionId session) {
  if (state_->inner) {
    state_->inner->close_session(session);
  }
}

std::optional<batching::SessionId> NativeDFlashExecutor::clone(
    batching::SessionId source,
    batching::Position upto) {
  if (!state_->inner) {
    return std::nullopt;
  }
  return state_->inner->clone(source, upto);
}

void NativeDFlashExecutor::set_sampling(
    batching::SessionId session,
    const batching::SamplingParams& params,
    std::optional<uint64_t> seed) {
  if (state_->inner) {
    state_->inner->set_sampling(session, params, seed);
  }
}

bool NativeDFlashExecutor::accepts(const batching::PreparedInput& input) const {
  return state_->inner && state_->inner->accepts(input);
}

bool NativeDFlashExecutor::execute(
    const batching::BatchInput& batch,
    batching::BatchOutput& out) {
  return state_->inner && state_->inner->execute(batch, out);
}

const std::string& NativeDFlashExecutor::algorithm() const {
  return state_->algorithm;
}

int NativeDFlashExecutor::n_draft() const {
  return state_->n_draft;
}

NativeExecutor* NativeDFlashExecutor::target() const {
  return state_->target;
}

NativeDFlashDrafter* NativeDFlashExecutor::drafter() const {
  return state_->drafter;
}

// cppcheck-suppress unusedFunction
std::unique_ptr<NativeDFlashExecutor> create_native_dflash_executor(
    NativeDFlashExecutorConfig config) {
  const DraftFacts draft = read_draft(config.draft_path);
  const BaseLimits limits = check_base(config.target, draft);
  check_imports(config.draft_path, config.target);
  const int most = static_cast<int>(draft.block) - 1;
  const int wanted = config.speculative.n_draft;
  if (wanted < 0 || wanted > most) {
    throw NativeDFlashPairingError(
        "n_draft",
        std::to_string(wanted) + " proposals a step were asked; blocks of " +
            std::to_string(draft.block) + " make at most " +
            std::to_string(most));
  }
  config.speculative.n_draft = wanted > 0 ? wanted : most;
  // A verify writes the anchor and every proposal in one base call; the
  // draft's own calls take its block, never the base's.
  if (static_cast<size_t>(config.speculative.n_draft) + 1 >
      limits.step_tokens) {
    throw NativeDFlashPairingError(
        "n_draft",
        std::to_string(config.speculative.n_draft) +
            " proposals a step need base calls of " +
            std::to_string(config.speculative.n_draft + 1) +
            " tokens; the base takes " + std::to_string(limits.step_tokens));
  }
  config.target.tap_names = draft.taps;
  auto state = std::make_unique<NativeDFlashExecutor::State>();
  state->config = std::move(config);
  state->algorithm = draft.algorithm;
  state->limits = limits;
  state->n_draft = state->config.speculative.n_draft;
  return std::unique_ptr<NativeDFlashExecutor>(
      new NativeDFlashExecutor(std::move(state)));
}

} // namespace ptn
