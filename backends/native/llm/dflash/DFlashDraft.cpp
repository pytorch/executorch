// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/llm/dflash/DFlashDraft.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include <executorch/backends/native/runtime/OffGraphCache.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/Samples.h>
#include <executorch/backends/native/runtime/deserialize/ZipReader.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/runtime/backend/options.h>

namespace ptn {

namespace cache = executorch::extension::llm::cache;

namespace {

constexpr const char* kMethod = "draft_forward";

// Bounds on what block-proportional buffers a crafted package can ask for.
constexpr int64_t kMaxBlockSize = 1024;
constexpr int64_t kMaxTopK = 256;

void check_metadata(bool valid, const char* key, int64_t low, int64_t high) {
  if (!valid) {
    throw std::runtime_error(
        std::string("the draft package's DFlash metadata ") + key +
        " must be " + std::to_string(low) + " to " + std::to_string(high));
  }
}

int64_t required_metadata(const Package& package, const char* name) {
  const std::optional<int64_t> value = package.metadata_int(name);
  if (!value || *value < 0) {
    throw std::runtime_error(
        std::string("the draft package has no metadata ") + name +
        "; export it with export_dflash.py");
  }
  return *value;
}

std::vector<int64_t> long_values(const SampleTensor& tensor) {
  if (tensor.dtype != kLong) {
    throw std::runtime_error("draft sample index inputs must be Long");
  }
  std::vector<int64_t> values(tensor.bytes.size() / sizeof(int64_t));
  std::memcpy(
      values.data(), tensor.bytes.data(), values.size() * sizeof(int64_t));
  return values;
}

} // namespace

DFlashMetadata read_dflash_metadata(const Package& package) {
  DFlashMetadata metadata;
  metadata.block_size = required_metadata(package, kDFlashBlockSizeKey);
  const std::optional<int64_t> top_k =
      package.metadata_int(kDFlashSelectorTopKKey);
  metadata.selector = top_k.has_value();
  metadata.top_k = top_k.value_or(1);
  metadata.mask_token =
      static_cast<uint64_t>(required_metadata(package, kDFlashMaskTokenIdKey));
  metadata.max_context = required_metadata(package, kDFlashMaxContextKey);
  metadata.target_taps = package.metadata_strings(kDFlashTargetTapsKey)
                             .value_or(std::vector<std::string>{});
  check_metadata(
      metadata.block_size >= 2 && metadata.block_size <= kMaxBlockSize,
      kDFlashBlockSizeKey,
      2,
      kMaxBlockSize);
  check_metadata(
      metadata.top_k >= 1 && metadata.top_k <= kMaxTopK,
      kDFlashSelectorTopKKey,
      1,
      kMaxTopK);
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  check_metadata(
      metadata.max_context >= 1 && metadata.max_context <= kMaxInt,
      kDFlashMaxContextKey,
      1,
      kMaxInt);
  if (metadata.target_taps.empty()) {
    throw std::runtime_error(
        std::string("the draft package's DFlash metadata ") +
        kDFlashTargetTapsKey + " lists no taps");
  }
  return metadata;
}

std::vector<int64_t> DFlashProposal::greedy_path() const {
  std::vector<int64_t> path;
  int64_t previous = 0;
  for (int64_t row = 0; row < length; ++row) {
    const float* row_scores = scores.data() + (row * top_k + previous) * top_k;
    previous = std::max_element(row_scores, row_scores + top_k) - row_scores;
    path.push_back(candidate_ids[row * top_k + previous]);
  }
  return path;
}

// cppcheck-suppress unusedFunction
size_t greedy_accepts(
    const std::vector<int64_t>& path,
    const std::vector<int64_t>& choices) {
  size_t accepted = 0;
  while (accepted < path.size() && accepted < choices.size() &&
         choices[accepted] == path[accepted]) {
    ++accepted;
  }
  return accepted;
}

struct DFlashDraft::State {
  std::string path;
  std::shared_ptr<const Package> package;
  std::shared_ptr<const Program> program;
  std::shared_ptr<cache::Cache> kv;
  std::unique_ptr<cache::InstallGuard> guard;
  cache::BatchControl* batch = nullptr;
  std::unique_ptr<EngineContext> context;
  std::unique_ptr<EngineExecutable> executable;
  int64_t block = 0;
  int64_t top_k = 0;
  uint64_t mask = 0;
  int64_t width = 0;
  int64_t max_context = 0;
  int max_owners = 0;
  std::vector<std::string> target_taps;
  std::unordered_set<int32_t> seqs;

  // Runs the call whose inputs are set, after declaring its rows, and reads
  // its outputs: `proposals` rows of top_k candidates and their top_k scores
  // each for each of `owners`.
  std::pair<std::vector<int64_t>, std::vector<float>>
  run(const std::vector<int32_t>& seq_ids, int64_t owners, int64_t proposals) {
    if (!batch->declare_step(seq_ids)) {
      throw std::runtime_error(
          "the draft cache refused the step: out of cells or sequences");
    }
    executable->execute();
    const auto numel = [](const std::vector<int64_t>& sizes) {
      return std::accumulate(
          sizes.begin(), sizes.end(), int64_t{1}, std::multiplies<>());
    };
    const int64_t id_count = numel(executable->output_sizes(0));
    const int64_t score_count = numel(executable->output_sizes(1));
    const int64_t want_ids = owners * proposals * top_k;
    if (id_count != want_ids || score_count != want_ids * top_k) {
      throw std::runtime_error(
          "draft_forward returned " + std::to_string(id_count) +
          " candidates and " + std::to_string(score_count) + " scores for " +
          std::to_string(owners) + " owners' " + std::to_string(proposals) +
          " rows, not " + std::to_string(want_ids) + " and " +
          std::to_string(want_ids * top_k));
    }
    std::vector<int64_t> ids(static_cast<size_t>(id_count));
    std::vector<float> scores(static_cast<size_t>(score_count));
    executable->get_output(0, ids.data(), ids.size(), kLong);
    executable->get_output(1, scores.data(), scores.size(), kFloat);
    return {std::move(ids), std::move(scores)};
  }

  void set_input(
      size_t i,
      const std::vector<int64_t>& sizes,
      const void* data,
      size_t numel,
      ScalarType dtype) {
    executable->resize_input(i, sizes);
    executable->set_input(i, data, numel, dtype);
  }
};

DFlashDraft::DFlashDraft(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

DFlashDraft::~DFlashDraft() = default;

std::unique_ptr<DFlashDraft> DFlashDraft::load(
    EngineHost& host,
    const std::string& path,
    const char* cache_backend_id,
    int capacity,
    bool half,
    const ImportBase& base,
    SharedConstantCandidates candidates,
    const EngineExecutionPolicy& policy,
    std::optional<int> max_seqs,
    std::optional<cache::KVStorage> kv_storage,
    std::optional<int> initial_capacity) {
  auto state = std::make_unique<State>();
  state->path = path;
  Package loaded = Package::load(path);
  const ByteSpan bytes = loaded.program_bytes();
  state->program = std::make_shared<const Program>(
      Program::load(bytes.data(), bytes.size()));
  bind_imports(loaded, *state->program, base);
  state->package = std::make_shared<const Package>(std::move(loaded));
  const Method& method = state->program->get_method(kMethod);
  const std::optional<cache::CacheGeometry> geometry =
      offgraph_cache_geometry(method, *state->package);
  if (!geometry || !geometry->dflash_block_size) {
    throw std::runtime_error(
        "draft_forward attends no DFlash cell cache; export it with "
        "export_dflash.py");
  }
  DFlashMetadata metadata = read_dflash_metadata(*state->package);
  state->block = metadata.block_size;
  state->top_k = metadata.top_k;
  state->mask = metadata.mask_token;
  state->max_context = metadata.max_context;
  state->target_taps = std::move(metadata.target_taps);

  cache::CacheConfig cfg;
  cfg.capacity = capacity;
  cfg.kv_dtype = static_cast<int>(half ? ScalarType::Half : ScalarType::Float);
  cfg.max_write = static_cast<int>(state->max_context + state->block);
  cfg.max_seqs = max_seqs;
  if (kv_storage && *kv_storage != cache::KVStorage::FP32) {
    cfg.layer_storage = cache::full_attention_storage(*geometry, *kv_storage);
  }
  if (initial_capacity && *initial_capacity > 0) {
    cfg.initial_capacity = std::min(*initial_capacity, capacity);
  }
  auto built = cache::CacheFactory::global().build(
      cache_backend_id, cache::kind::kBatchedCell, *geometry, cfg);
  if (!built.ok()) {
    throw std::runtime_error(
        "failed to build the draft's cell cache: error " +
        std::to_string(static_cast<int>(built.error())));
  }
  state->kv = built.get();
  state->batch = state->kv->as<cache::BatchControl>();
  if (state->batch == nullptr) {
    throw std::runtime_error("the draft's cache has no batch control");
  }
  state->guard = std::make_unique<cache::InstallGuard>(state->kv);
  executorch::runtime::BackendOptions<1> options;
  const char* key = nullptr;
  if (state->guard->set_option(options) != executorch::runtime::Error::Ok ||
      options.get_option(cache::kCacheKeyOption, key) !=
          executorch::runtime::Error::Ok) {
    throw std::runtime_error("failed to publish the draft's cache key");
  }
  state->context = host.create_context_sharing_constants_with_policy(
      state->program,
      state->package,
      EngineContextOptions{{cache::kCacheKeyOption, key}},
      std::move(candidates),
      policy);
  state->executable = state->context->compile(kMethod);
  if (state->executable->num_inputs() != 5 ||
      state->executable->num_outputs() != 2) {
    throw std::runtime_error(
        "draft_forward must take 5 inputs and return candidates and scores");
  }
  // Before any resize, sizes are the serialized upper bounds: tokens [owners,
  // block], context rows [1, rows, width], candidates [owners, rows, top_k]
  // and scores [owners, rows, top_k, top_k].
  const std::vector<int64_t> token_sizes = state->executable->input_sizes(0);
  const std::vector<int64_t> context_sizes = state->executable->input_sizes(1);
  const std::vector<int64_t> candidate_sizes =
      state->executable->output_sizes(0);
  const std::vector<int64_t> score_sizes = state->executable->output_sizes(1);
  if (token_sizes.size() != 2 || context_sizes.size() != 3 ||
      candidate_sizes.size() != 3 || score_sizes.size() != 4) {
    throw std::runtime_error(
        "draft_forward's inputs or outputs do not have a draft's ranks");
  }
  if (token_sizes.back() != state->block) {
    throw std::runtime_error(
        "the draft's metadata gives a block of " +
        std::to_string(state->block) + " rows; draft_forward takes " +
        std::to_string(token_sizes.back()));
  }
  if (candidate_sizes.back() != state->top_k) {
    throw std::runtime_error(
        "the draft returns " + std::to_string(candidate_sizes.back()) +
        " candidates a row; its metadata says " + std::to_string(state->top_k));
  }
  if (score_sizes[2] != state->top_k || score_sizes[3] != state->top_k) {
    throw std::runtime_error(
        "the draft's scores are not top_k by top_k a row, for a top_k of " +
        std::to_string(state->top_k));
  }
  if (state->max_context > context_sizes[1]) {
    throw std::runtime_error(
        "the draft's metadata takes " + std::to_string(state->max_context) +
        " context rows a call; draft_forward takes " +
        std::to_string(context_sizes[1]));
  }
  state->width = context_sizes.back();
  state->max_owners = static_cast<int>(token_sizes.front());
  return std::unique_ptr<DFlashDraft>(new DFlashDraft(std::move(state)));
}

int64_t DFlashDraft::block_size() const {
  return state_->block;
}

int64_t DFlashDraft::top_k() const {
  return state_->top_k;
}

uint64_t DFlashDraft::mask_token() const {
  return state_->mask;
}

int64_t DFlashDraft::context_width() const {
  return state_->width;
}

int64_t DFlashDraft::max_context() const {
  return state_->max_context;
}

const std::vector<std::string>& DFlashDraft::target_taps() const {
  return state_->target_taps;
}

DFlashTargetRequirements DFlashDraft::target_requirements(
    const std::string& path,
    const ImportBase& base) {
  Package package = Package::load(path);
  DFlashTargetRequirements requirements;
  requirements.taps = read_dflash_metadata(package).target_taps;
  if (base.package == nullptr) {
    return requirements;
  }
  const ByteSpan bytes = package.program_bytes();
  bind_imports(package, Program::load(bytes.data(), bytes.size()), base);
  for (const ConstantImport& import : package.imports()) {
    requirements.shared.push_back(
        {import.data_key,
         package.import_source(import.data_key)->key,
         /*imported=*/true});
  }
  return requirements;
}

std::vector<std::string> DFlashDraft::shared_constant_keys() const {
  return state_->context->shared_constant_keys();
}

const EngineContext& DFlashDraft::context() const {
  return *state_->context;
}

int DFlashDraft::max_seqs() const {
  return state_->batch->max_seqs().value_or(state_->batch->capacity());
}

bool DFlashDraft::can_draft(const std::vector<Owner>& owners, int proposals)
    const {
  const State& s = *state_;
  if (owners.empty() || static_cast<int>(owners.size()) > max_seqs() ||
      static_cast<int>(owners.size()) > s.max_owners || proposals < 1 ||
      proposals >= s.block) {
    return false;
  }
  int64_t context = 0;
  int64_t cells = 0;
  for (const int32_t seq : s.seqs) {
    cells += s.batch->pos(seq);
  }
  for (const Owner& owner : owners) {
    if (owner.context_count < 0 || !s.seqs.contains(owner.seq)) {
      return false;
    }
    context += owner.context_count;
    cells += owner.context_count + s.block;
  }
  return context >= 1 && context <= s.max_context &&
      cells <= s.batch->capacity();
}

int DFlashDraft::max_owners() const {
  return state_->max_owners;
}

std::optional<int32_t> DFlashDraft::seq_clone(int32_t seq, int upto) {
  if (!state_->seqs.contains(seq)) {
    return std::nullopt;
  }
  const std::optional<int32_t> clone = state_->batch->seq_clone(seq, upto);
  if (clone) {
    state_->seqs.insert(*clone);
  }
  return clone;
}

void DFlashDraft::clear() {
  state_->batch->clear();
  state_->seqs.clear();
}

int32_t DFlashDraft::seq_new() {
  const std::optional<int32_t> seq = state_->batch->seq_new();
  if (!seq) {
    throw std::runtime_error("the draft cache has no free sequence");
  }
  state_->seqs.insert(*seq);
  return *seq;
}

bool DFlashDraft::seq_rm(int32_t seq) {
  state_->seqs.erase(seq);
  return state_->batch->seq_rm(seq);
}

bool DFlashDraft::rewind(int32_t seq, int position) {
  return state_->batch->rewind(seq, position);
}

int DFlashDraft::pos(int32_t seq) const {
  return state_->batch->pos(seq);
}

std::vector<DFlashDraft::Proposal> DFlashDraft::step(
    const std::vector<Owner>& owners,
    int proposals,
    std::shared_ptr<const RowsBuffer> context_rows) {
  State& s = *state_;
  const auto n = static_cast<int64_t>(owners.size());
  if (n == 0 || proposals < 1 || proposals >= s.block) {
    throw std::invalid_argument(
        "a draft call needs owners and 1 to block_size - 1 proposals");
  }
  int64_t context = 0;
  for (const Owner& owner : owners) {
    if (owner.context_count < 0 ||
        (owner.context_count > 0 && context_rows == nullptr &&
         owner.context == nullptr)) {
      throw std::invalid_argument("an owner's context rows are missing");
    }
    context += owner.context_count;
  }
  if (context < 1 || context > s.max_context) {
    throw std::invalid_argument(
        "a draft call takes 1 to " + std::to_string(s.max_context) +
        " new context rows, not " + std::to_string(context));
  }
  std::vector<int64_t> tokens(static_cast<size_t>(n * s.block), s.mask);
  std::vector<float> hidden;
  std::vector<RowRange> ranges;
  std::vector<int64_t> positions;
  std::vector<int64_t> kv_order;
  std::vector<int32_t> seq_ids;
  std::vector<int> starts;
  for (int64_t i = 0; i < n; ++i) {
    const Owner& owner = owners[i];
    tokens[i * s.block] = static_cast<int64_t>(owner.anchor);
    if (context_rows != nullptr) {
      if (owner.context_count > 0) {
        ranges.push_back({owner.context_row, owner.context_count});
      }
    } else {
      hidden.insert(
          hidden.end(),
          owner.context,
          owner.context + owner.context_count * s.width);
    }
    starts.push_back(s.batch->pos(owner.seq));
    for (int64_t r = 0; r < owner.context_count; ++r) {
      positions.push_back(starts.back() + r);
    }
  }
  int64_t offset = 0;
  for (int64_t i = 0; i < n; ++i) {
    const Owner& owner = owners[i];
    for (int64_t r = 0; r < s.block; ++r) {
      positions.push_back(starts.at(i) + owner.context_count + r);
    }
    for (int64_t r = 0; r < owner.context_count; ++r) {
      kv_order.push_back(offset + r);
    }
    for (int64_t r = 0; r < s.block; ++r) {
      kv_order.push_back(context + i * s.block + r);
    }
    seq_ids.insert(seq_ids.end(), owner.context_count + s.block, owner.seq);
    offset += owner.context_count;
  }
  std::vector<int64_t> proposal_rows(static_cast<size_t>(proposals));
  std::iota(proposal_rows.begin(), proposal_rows.end(), 1);
  const auto rows = static_cast<int64_t>(positions.size());
  s.set_input(0, {n, s.block}, tokens.data(), tokens.size(), kLong);
  if (context_rows != nullptr) {
    s.executable->resize_input(1, {1, context, s.width});
    s.executable->read_input_rows(1, std::move(context_rows), ranges);
  } else {
    s.set_input(1, {1, context, s.width}, hidden.data(), hidden.size(), kFloat);
  }
  s.set_input(2, {rows}, positions.data(), positions.size(), kLong);
  s.set_input(3, {rows}, kv_order.data(), kv_order.size(), kLong);
  s.set_input(
      4, {proposals}, proposal_rows.data(), proposal_rows.size(), kLong);
  std::pair<std::vector<int64_t>, std::vector<float>> outputs;
  try {
    outputs = s.run(seq_ids, n, proposals);
  } catch (...) {
    // The step's rows may be declared; leave each sequence as it was.
    for (int64_t i = 0; i < n; ++i) {
      s.batch->rewind(owners[i].seq, starts.at(i));
    }
    throw;
  }
  auto& [ids, scores] = outputs;
  for (int64_t i = 0; i < n; ++i) {
    // context_count <= context <= max_context, which load() bounds to int.
    const int kept = starts.at(i) + static_cast<int>(owners[i].context_count);
    if (!s.batch->rewind(owners[i].seq, kept)) {
      throw std::runtime_error("failed to rewind a draft block");
    }
  }
  const int64_t id_row = proposals * s.top_k;
  const int64_t score_row = id_row * s.top_k;
  std::vector<Proposal> out(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    out[i].length = proposals;
    out[i].top_k = s.top_k;
    out[i].candidate_ids.assign(
        ids.begin() + i * id_row, ids.begin() + (i + 1) * id_row);
    out[i].scores.assign(
        scores.begin() + i * score_row, scores.begin() + (i + 1) * score_row);
  }
  return out;
}

size_t DFlashDraft::verify_samples(const std::string& set, std::FILE* report) {
  State& s = *state_;
  const SampleSet samples = read_sample_set(ZipReader::open(s.path), set);
  size_t failed = 0;
  for (size_t i = 0; i < samples.samples.size(); ++i) {
    for (const SampleCall& call : samples.samples[i].calls) {
      if (call.method != kMethod || call.inputs.size() != 5 || !call.outputs ||
          call.outputs->size() != 2) {
        throw std::runtime_error(
            "draft samples must call draft_forward with its 5 inputs and "
            "record both outputs");
      }
      s.batch->clear();
      s.seqs.clear();
      // The cache takes each owner's context rows and then its block: its
      // run ends with the block's rows, which follow every context row.
      const int64_t context = call.inputs[1].sizes.at(1);
      const std::vector<int64_t> kv_order = long_values(call.inputs[3]);
      std::vector<int32_t> seq_ids;
      int32_t seq = s.batch->seq_new().value();
      int64_t block_rows = 0;
      for (const int64_t row : kv_order) {
        seq_ids.push_back(seq);
        block_rows += row >= context ? 1 : 0;
        if (block_rows == s.block && seq_ids.size() < kv_order.size()) {
          seq = s.batch->seq_new().value();
          block_rows = 0;
        }
      }
      for (size_t k = 0; k < 5; ++k) {
        const SampleTensor& input = call.inputs[k];
        const size_t element = input.dtype == kLong ? 8 : 4;
        s.set_input(
            k,
            input.sizes,
            input.bytes.data(),
            input.bytes.size() / element,
            input.dtype);
      }
      const auto [ids, scores] = s.run(
          seq_ids, call.inputs[0].sizes.at(0), call.inputs[4].sizes.at(0));
      const std::vector<int64_t> want_ids = long_values((*call.outputs)[0]);
      const SampleTensor& want_scores = (*call.outputs)[1];
      if (want_ids.size() != ids.size() ||
          want_scores.bytes.size() != scores.size() * sizeof(float)) {
        throw std::runtime_error("draft sample outputs have other shapes");
      }
      const Tolerance tol = call.tol.value_or(Tolerance{1e-3, 1e-3});
      const auto* want =
          reinterpret_cast<const float*>(want_scores.bytes.data());
      // A row of candidates the engine ranks differently is a mismatch; the
      // scores of rows that agree must meet the tolerance. How far differing
      // rows are off is reported as the eager candidates each keeps and
      // whether it keeps the top one.
      const size_t rows = ids.size() / s.top_k;
      size_t differing = 0;
      size_t kept = 0;
      size_t same_top = 0;
      double worst = 0.0;
      double peak = 0.0;
      for (size_t r = 0; r < rows; ++r) {
        const auto first = ids.begin() + r * s.top_k;
        std::vector<int64_t> got(first, first + s.top_k);
        std::vector<int64_t> expected(
            want_ids.begin() + r * s.top_k,
            want_ids.begin() + (r + 1) * s.top_k);
        same_top += got.at(0) == expected.at(0) ? 1 : 0;
        kept += std::ranges::count_if(expected, [&got](int64_t id) {
          return std::ranges::find(got, id) != got.end();
        });
        if (got != expected) {
          ++differing;
          continue;
        }
        for (int64_t k = 0; k < s.top_k * s.top_k; ++k) {
          const size_t at = r * s.top_k * s.top_k + k;
          const double excess = std::abs(scores[at] - want[at]) -
              (tol.atol + tol.rtol * std::abs(want[at]));
          // NaN scores count as out of tolerance.
          worst = std::isnan(excess) ? std::numeric_limits<double>::infinity()
                                     : std::max(worst, excess);
          peak = std::max(peak, static_cast<double>(std::abs(want[at])));
        }
      }
      const bool ok = differing == 0 && worst <= 0.0;
      failed += ok ? 0 : 1;
      std::fprintf(
          report,
          "draft sample %zu: %zu of %zu candidate rows match (%.1f%% of eager "
          "candidates kept, top one kept in %zu), worst score excess over "
          "tolerance %.3g of scores up to %.3g: %s\n",
          i,
          rows - differing,
          rows,
          100.0 * static_cast<double>(kept) /
              static_cast<double>(rows * s.top_k),
          same_top,
          worst,
          peak,
          ok ? "ok" : "MISMATCH");
    }
  }
  s.batch->clear();
  s.seqs.clear();
  return failed;
}

} // namespace ptn
