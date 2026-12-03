/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/mlx_executor.h>

#include <executorch/backends/mlx/runtime/backend_options.h>
#include <executorch/examples/models/muse-glimmer/runtime/dflash_mode.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/dflash2_sampling.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/sampling.h>
#include <executorch/examples/models/muse-glimmer/runtime/model_embeddings.h>
#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/llm/runner/model_metadata.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/extension/llm/sampler/util.h>
#include <executorch/extension/tensor/tensor_ptr_maker.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>

namespace executorch::extension::llm {
namespace {
using muse_glimmer_abi::check_constant_method;
using muse_glimmer_abi::dense_tensor;
using muse_glimmer_abi::tensor_abi;
using runtime::Error;
constexpr const char* kDecoder = "forward_from_embeddings";
constexpr const char* kBackend = "MLXBackend";

Error check_mlx_backends(const runtime::MethodMeta& meta) {
  return muse_glimmer_abi::check_backends(meta, kBackend);
}

uint64_t prediction_seed(uint64_t seed, batching::Position position) {
  // SplitMix64: absolute prediction positions, not forward or draw counts.
  uint64_t value =
      seed + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(position) + 1);
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  value ^= value >> 31;
  // Sampler's xorshift generator has an absorbing state at zero.
  return value == 0 ? 0x9e3779b97f4a7c15ULL : value;
}

std::mt19937 draw_rng(uint64_t seed, batching::Position position, int purpose) {
  const auto value =
      prediction_seed(seed ^ prediction_seed(purpose, 0), position);
  std::seed_seq words{
      static_cast<uint32_t>(value), static_cast<uint32_t>(value >> 32)};
  return std::mt19937(words);
}
} // namespace

struct MuseGlimmerMLXExecutor::DFlash {
  explicit DFlash(aten::ScalarType activation_dtype)
      : activation_dtype(activation_dtype) {}

  const aten::ScalarType activation_dtype;
  std::unique_ptr<cache::InstallGuard> guard;
  cache::BatchControl* ctl = nullptr;
  int block = 0, mask = 0, hidden = 0, context = 0, max_owners = 0;
  int verify_block = 0, selector_top_k = 0;
  int tree_budget = 0, tree_rows = 0;
  // PairTree DFlash2 runs every draft call through its own method, whose
  // first outputs are draft_forward's, so the worker loads one copy of the
  // draft's constants.
  const char* method() const {
    return tree_budget ? kDFlash2PairTreeMethod : "draft_forward";
  }
  size_t row_bytes() const {
    return static_cast<size_t>(hidden) * runtime::elementSize(activation_dtype);
  }
};

MuseGlimmerMLXExecutor::MuseGlimmerMLXExecutor(
    std::unique_ptr<Module> module,
    std::shared_ptr<cache::Cache> cache,
    std::shared_ptr<const MuseGlimmerPreparationSpec> spec,
    std::string pos_embed_path,
    int max_sessions)
    : install_guard_(cache),
      module_(std::move(module)),
      ctl_(cache->as<cache::BatchControl>()),
      spec_(std::move(spec)),
      embeddings_(std::make_unique<MuseGlimmerModelEmbeddings>(
          spec_,
          std::move(pos_embed_path))),
      max_sessions_(max_sessions) {}

MuseGlimmerMLXExecutor::~MuseGlimmerMLXExecutor() = default;

runtime::Result<MuseGlimmerBackend> MuseGlimmerMLXExecutor::create(
    const MuseGlimmerBackendConfig& config,
    std::string* note) {
#if ET_HAS_EXCEPTIONS
  try {
#endif
    if (config.backend != "mlx" || config.model_path.empty() ||
        config.max_sessions <= 0 || config.max_session_tokens < 0 ||
        config.max_session_tokens == 1 || config.max_vision_patches < 4 ||
        config.image_limits.max_encoded_bytes == 0 ||
        config.image_limits.max_image_pixels <= 0 ||
        config.image_limits.max_image_dimension <= 0 ||
        config.dflash_n_draft < 0 ||
        ((config.dflash_n_draft != 0 ||
          config.dflash_tree_budget.value_or(0) != 0 ||
          config.dflash_serial_only) &&
         !config.use_dflash)) {
      return Error::InvalidArgument;
    }
    std::vector<std::string> data_files;
    if (!config.data_path.empty()) {
      data_files.push_back(config.data_path);
    }
    auto module = std::make_unique<Module>(
        config.model_path,
        data_files,
        Module::LoadMode::MmapUseMlockIgnoreErrors,
        nullptr,
        nullptr,
        nullptr,
        /*share_memory_arenas=*/true);
    ET_CHECK_OK_OR_RETURN_ERROR(module->load());
    ET_ASSIGN_OR_RETURN(names, module->method_names());
    if (!names.count(kDecoder) || !names.count("embed_text") ||
        (config.use_dflash && !names.count("draft_forward")) ||
        names.count("get_mutable_buffer_metadata")) {
      return Error::InvalidProgram;
    }
    for (const char* name :
         {kActivationDtype,
          kLogitsToKeepMode,
          kMaxContextLen,
          kMaxSeqLen,
          "get_max_prefill_chunk",
          kVocabSize,
          kNumCaches,
          kKVHeads,
          kHeadDims,
          kWindows}) {
      ET_CHECK_OK_OR_RETURN_ERROR(check_constant_method(*module, name));
    }
    ET_ASSIGN_OR_RETURN(dtype, read_activation_dtype(*module));
    ET_ASSIGN_OR_RETURN(mode, read_logits_to_keep_mode(*module));
    ET_ASSIGN_OR_RETURN(context, read_max_context_length(*module));
    ET_ASSIGN_OR_RETURN(width, read_max_seq_len(*module));
    ET_ASSIGN_OR_RETURN(
        prefill,
        detail::read_required_positive_int(*module, "get_max_prefill_chunk"));
    ET_ASSIGN_OR_RETURN(vocab, read_vocab_size(*module));
    ET_ASSIGN_OR_RETURN(geometry, read_cache_geometry(*module));
    if ((dtype != aten::ScalarType::Half &&
         dtype != aten::ScalarType::BFloat16) ||
        mode != LogitsToKeepMode::Selected || context <= 1 ||
        context > std::numeric_limits<int32_t>::max() ||
        vocab > std::numeric_limits<int32_t>::max() || vocab <= 200092 ||
        config.bos_id >= static_cast<uint64_t>(vocab) || width != prefill ||
        width > context) {
      return Error::InvalidProgram;
    }
    if (config.max_session_tokens > context) {
      ET_LOG(
          Error,
          "Muse Glimmer requested context %d exceeds exported context %lld",
          config.max_session_tokens,
          static_cast<long long>(context));
      return Error::InvalidProgram;
    }
    ET_ASSIGN_OR_RETURN(meta, module->method_meta(kDecoder));
    const bool target_taps = names.count("draft_forward") != 0;
    if (meta.num_inputs() != 3 || meta.num_outputs() != (target_taps ? 2 : 1)) {
      return Error::InvalidProgram;
    }
    ET_CHECK_OK_OR_RETURN_ERROR(check_mlx_backends(meta));
    ET_ASSIGN_OR_RETURN(input, meta.input_tensor_meta(0));
    ET_ASSIGN_OR_RETURN(positions, meta.input_tensor_meta(1));
    ET_ASSIGN_OR_RETURN(selector, meta.input_tensor_meta(2));
    ET_ASSIGN_OR_RETURN(logits, meta.output_tensor_meta(0));
    if (input.sizes().size() != 3 || selector.sizes().size() != 1) {
      return Error::InvalidProgram;
    }
    const int32_t hidden = input.sizes()[2];
    const int32_t rows = selector.sizes()[0];
    if (!tensor_abi(input, dtype, {1, width, hidden}) ||
        !tensor_abi(positions, aten::ScalarType::Long, {width}) ||
        rows < width || !tensor_abi(selector, aten::ScalarType::Long, {rows}) ||
        !tensor_abi(logits, aten::ScalarType::Float, {1, rows, vocab})) {
      return Error::InvalidProgram;
    }
    ET_ASSIGN_OR_RETURN(embed_meta, module->method_meta("embed_text"));
    if (embed_meta.num_inputs() != 1 || embed_meta.num_outputs() != 1) {
      return Error::InvalidProgram;
    }
    ET_CHECK_OK_OR_RETURN_ERROR(check_mlx_backends(embed_meta));
    ET_ASSIGN_OR_RETURN(embed_input, embed_meta.input_tensor_meta(0));
    ET_ASSIGN_OR_RETURN(embed_output, embed_meta.output_tensor_meta(0));
    if (embed_input.sizes().size() != 2) {
      return Error::InvalidProgram;
    }
    const int32_t embed_capacity = embed_input.sizes()[1];
    if (embed_capacity < width ||
        !tensor_abi(embed_input, aten::ScalarType::Long, {1, embed_capacity}) ||
        !tensor_abi(embed_output, dtype, {1, embed_capacity, hidden})) {
      return Error::InvalidProgram;
    }
    const bool has_vision = names.count("vision_encoder") != 0;
    int64_t max_soft_tokens = 0;
    if (has_vision) {
      ET_ASSIGN_OR_RETURN(
          soft_tokens,
          muse_glimmer_abi::check_vision_abi(
              *module, hidden, dtype, config.max_vision_patches, kBackend));
      max_soft_tokens = soft_tokens;
    }
    const int session_capacity = config.max_session_tokens
        ? config.max_session_tokens
        : static_cast<int>(context);
    if (session_capacity >
        std::numeric_limits<int>::max() / config.max_sessions) {
      return Error::InvalidArgument;
    }
    cache::CacheConfig cache_config{};
    // Each cache shares one logical token budget across all sessions.
    cache_config.capacity = config.max_sessions * session_capacity;
    cache_config.kv_dtype = static_cast<int>(dtype);
    cache_config.max_write = static_cast<int>(width);
    std::unique_ptr<DFlash> dflash;
    if (config.use_dflash) {
      for (const auto* name :
           {"get_block_size",
            "get_mask_token_id",
            "get_n_target_layers",
            "get_draft_n_caches",
            "get_draft_kv_heads",
            "get_draft_head_dims",
            "get_draft_windows"}) {
        ET_CHECK_OK_OR_RETURN_ERROR(check_constant_method(*module, name));
      }
      ET_ASSIGN_OR_RETURN(
          max_block,
          detail::read_required_positive_int(*module, "get_block_size"));
      if (names.count("get_dflash_selector_top_k")) {
        ET_CHECK_OK_OR_RETURN_ERROR(
            check_constant_method(*module, "get_dflash_selector_top_k"));
      }
      ET_ASSIGN_OR_RETURN(
          selector_top_k,
          detail::read_int_method(*module, "get_dflash_selector_top_k"));
      const int64_t top_k = selector_top_k.value_or(0);
      if (top_k < 0 || top_k > vocab) {
        return Error::InvalidProgram;
      }
      const int64_t verify_block = config.dflash_n_draft
          ? static_cast<int64_t>(config.dflash_n_draft) + 1
          : max_block;
      if (verify_block < 2 || verify_block > max_block) {
        return Error::InvalidArgument;
      }
      // DFlash2 attention and convolution use the full trained block, even
      // when the caller asks to verify fewer proposals.
      const int64_t block = top_k ? max_block : verify_block;
      ET_ASSIGN_OR_RETURN(
          mask, detail::read_int_method(*module, "get_mask_token_id"));
      ET_ASSIGN_OR_RETURN(
          taps,
          detail::read_required_positive_int(*module, "get_n_target_layers"));
      ET_ASSIGN_OR_RETURN(
          nc,
          detail::read_required_positive_int(*module, "get_draft_n_caches"));
      ET_ASSIGN_OR_RETURN(
          heads, detail::read_int_tensor_method(*module, "get_draft_kv_heads"));
      ET_ASSIGN_OR_RETURN(
          dims, detail::read_int_tensor_method(*module, "get_draft_head_dims"));
      ET_ASSIGN_OR_RETURN(
          windows,
          detail::read_int_tensor_method(*module, "get_draft_windows"));
      ET_ASSIGN_OR_RETURN(dm, module->method_meta("draft_forward"));
      ET_CHECK_OK_OR_RETURN_ERROR(check_mlx_backends(dm));
      if (dm.num_inputs() != (top_k ? 5 : 4) ||
          dm.num_outputs() != (top_k ? 2 : 1) || block > context || !mask ||
          *mask < 0 || *mask >= vocab || taps > geometry.layers.size() ||
          nc != heads.size() || nc != dims.size() || nc != windows.size()) {
        return Error::InvalidProgram;
      }
      ET_ASSIGN_OR_RETURN(dt, dm.input_tensor_meta(0));
      ET_ASSIGN_OR_RETURN(dh, dm.input_tensor_meta(1));
      ET_ASSIGN_OR_RETURN(dp, dm.input_tensor_meta(2));
      ET_ASSIGN_OR_RETURN(order, dm.input_tensor_meta(3));
      ET_ASSIGN_OR_RETURN(dl, dm.output_tensor_meta(0));
      ET_ASSIGN_OR_RETURN(th, meta.output_tensor_meta(1));
      if (dt.sizes().size() != 2 || dh.sizes().size() != 3 ||
          th.sizes().size() != 3) {
        return Error::InvalidProgram;
      }
      const int64_t owners = dt.sizes()[0];
      const int64_t q = owners * dt.sizes()[1], c = dh.sizes()[1],
                    h = th.sizes()[2];
      if (owners <= 0 || q < block || c <= 0 || h != taps * hidden ||
          c + q > std::numeric_limits<int>::max() ||
          width + block > std::numeric_limits<int>::max() ||
          !tensor_abi(dt, aten::ScalarType::Long, {owners, max_block}) ||
          !tensor_abi(dh, dtype, {1, c, h}) ||
          !tensor_abi(dp, aten::ScalarType::Long, {c + q}) ||
          !tensor_abi(order, aten::ScalarType::Long, {c + q}) ||
          !tensor_abi(th, dtype, {1, width, h})) {
        return Error::InvalidProgram;
      }
      if (top_k) {
        ET_ASSIGN_OR_RETURN(proposal_rows, dm.input_tensor_meta(4));
        ET_ASSIGN_OR_RETURN(scores, dm.output_tensor_meta(1));
        if (!tensor_abi(
                proposal_rows, aten::ScalarType::Long, {max_block - 1}) ||
            !tensor_abi(
                dl, aten::ScalarType::Long, {owners, max_block - 1, top_k}) ||
            !tensor_abi(
                scores,
                aten::ScalarType::Float,
                {owners, max_block - 1, top_k, top_k})) {
          return Error::InvalidProgram;
        }
      } else if (!tensor_abi(dl, aten::ScalarType::Float, {1, q, vocab})) {
        return Error::InvalidProgram;
      }
      const int tree_rows =
          static_cast<int>(std::min<int64_t>(pairtree::kMaxRows, width));
      cache::CacheGeometry dg;
      dg.dflash_block_size = static_cast<int>(block);
      auto dc = cache_config;
      dc.max_write = static_cast<int>(c);
      for (size_t i = 0; i < heads.size(); ++i) {
        if (windows[i] < 0 ||
            windows[i] > std::numeric_limits<int>::max() - c + 1) {
          return Error::InvalidProgram;
        }
        using Kind = cache::LayerPolicy::Kind;
        const auto kind = windows[i] ? Kind::Ring : Kind::Flat;
        dg.layers.push_back({{kind, windows[i]}, heads[i], dims[i]});
      }
      if (!cache::valid(dg, dc)) {
        return Error::InvalidProgram;
      }
      ET_ASSIGN_OR_RETURN(
          dcache,
          cache::CacheFactory::global().build(
              kBackend, cache::kind::kBatched, dg, dc));
      auto* dctl = dcache->as<cache::BatchControl>();
      if (!dctl || dctl->capacity() < dc.capacity ||
          (dctl->max_seqs() && config.max_sessions > *dctl->max_seqs())) {
        return Error::InvalidProgram;
      }
      dflash = std::make_unique<DFlash>(dtype);
      dflash->guard = std::make_unique<cache::InstallGuard>(dcache);
      dflash->ctl = dctl;
      dflash->block = static_cast<int>(block);
      dflash->verify_block = static_cast<int>(verify_block);
      dflash->selector_top_k = static_cast<int>(top_k);
      dflash->tree_rows = tree_rows;
      dflash->mask = static_cast<int>(*mask);
      dflash->hidden = static_cast<int>(h);
      dflash->context = static_cast<int>(c);
      dflash->max_owners = static_cast<int>(owners);
      cache_config.max_write = static_cast<int>(width + block);
    }
    for (const auto& layer : geometry.layers) {
      if (layer.policy.window >
          std::numeric_limits<int>::max() - *cache_config.max_write + 1) {
        return Error::InvalidProgram;
      }
    }
    if (!cache::valid(geometry, cache_config)) {
      return Error::InvalidProgram;
    }
    ET_ASSIGN_OR_RETURN(
        cache,
        cache::CacheFactory::global().build(
            kBackend, cache::kind::kBatched, geometry, cache_config));
    auto* ctl = cache ? cache->as<cache::BatchControl>() : nullptr;
    if (!ctl) {
      return Error::InvalidType;
    }
    std::string mode_note;
    if (dflash) {
      const int top_k = dflash->selector_top_k;
      // A valid PairTree method takes draft_forward's inputs and returns its
      // outputs plus the candidates' unary logits and logsumexp. Reading its
      // metadata does not load it.
      bool pairtree = top_k > 0 && names.count(kDFlash2PairTreeMethod) > 0;
      if (pairtree) {
        const auto dm = module->method_meta("draft_forward");
        const auto pm = module->method_meta(kDFlash2PairTreeMethod);
        const auto same = [](const auto& a, const auto& b) {
          return a.ok() && b.ok() && a->scalar_type() == b->scalar_type() &&
              std::equal(
                     a->sizes().begin(),
                     a->sizes().end(),
                     b->sizes().begin(),
                     b->sizes().end());
        };
        pairtree = dm.ok() && pm.ok() && check_mlx_backends(*pm) == Error::Ok &&
            pm->num_inputs() == dm->num_inputs() && pm->num_outputs() == 3;
        for (size_t i = 0; pairtree && i < pm->num_inputs(); ++i) {
          pairtree = same(pm->input_tensor_meta(i), dm->input_tensor_meta(i));
        }
        for (size_t i = 0; pairtree && i < 2; ++i) {
          pairtree = same(pm->output_tensor_meta(i), dm->output_tensor_meta(i));
        }
        if (pairtree) {
          const auto ids = dm->output_tensor_meta(0);
          const auto extras = pm->output_tensor_meta(2);
          pairtree = ids.ok() && extras.ok() &&
              tensor_abi(*extras,
                         aten::ScalarType::Float,
                         {ids->sizes()[0], ids->sizes()[1], top_k + 1});
        }
      }
      const auto mode = resolve_dflash_mode(
          {config.dflash_tree_budget,
           config.dflash_serial_only,
           DFlashBackendKind::kMlx,
           config.max_decode_sequences},
          {pairtree, ctl->supports_tree_steps(), dflash->tree_rows - 1});
      if (mode.error != Error::Ok) {
        const bool too_wide = !config.dflash_serial_only && pairtree &&
            ctl->supports_tree_steps() &&
            config.dflash_tree_budget.value_or(0) > dflash->tree_rows - 1;
        const auto refusal = std::string("MLX DFlash: ") + mode.reason +
            (too_wide ? " (a tree verify takes at most " +
                     std::to_string(dflash->tree_rows) +
                     " rows: the root and B nodes)"
                      : std::string());
        ET_LOG(Error, "%s", refusal.c_str());
        if (note) {
          *note = refusal;
        }
        return mode.error;
      }
      if (top_k) {
        mode_note =
            (mode.tree_budget ? "MLX DFlash: PairTree DFlash2, tree budget " +
                     std::to_string(mode.tree_budget)
                              : std::string("MLX DFlash: Serial DFlash2")) +
            " (" + mode.reason + ")";
      }
      dflash->tree_budget = mode.tree_budget;
    }
    const auto seq_limit = ctl->max_seqs();
    if (ctl->capacity() < cache_config.capacity ||
        (seq_limit && config.max_sessions > *seq_limit)) {
      return Error::InvalidArgument;
    }
    auto spec = std::make_shared<const MuseGlimmerPreparationSpec>(
        MuseGlimmerPreparationSpec{
            dtype,
            hidden,
            session_capacity,
            static_cast<int32_t>(width),
            static_cast<int32_t>(vocab),
            has_vision,
            max_soft_tokens,
            config.image_limits,
            config.bos_id});
    auto path = config.pos_embed_path;
    if (path.empty()) {
      const auto slash = config.model_path.find_last_of('/');
      path = (slash == std::string::npos ? "."
                                         : config.model_path.substr(0, slash)) +
          "/pos_embed.bin";
    }
    auto executor =
        std::unique_ptr<MuseGlimmerMLXExecutor>(new MuseGlimmerMLXExecutor(
            std::move(module),
            std::move(cache),
            spec,
            std::move(path),
            config.max_sessions));
    executor->dflash_ = std::move(dflash);
    executor->target_taps_ = target_taps;
    if (!mode_note.empty()) {
      ET_LOG(Info, "%s", mode_note.c_str());
      if (note) {
        *note = std::move(mode_note);
      }
    }
    return MuseGlimmerBackend{std::move(executor), spec};
#if ET_HAS_EXCEPTIONS
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer executor creation failed: %s", error.what());
    return Error::Internal;
  }
#endif
}

bool MuseGlimmerMLXExecutor::initialize() {
  if (initialization_attempted_) {
    return initialized_;
  }
  initialization_attempted_ = true;
#if ET_HAS_EXCEPTIONS
  try {
#endif
    runtime::BackendOptions<2> options;
    auto error = options.set_option(backends::mlx::kClearCacheIntervalKey, 1);
    if (error == Error::Ok) {
      error = batching::load_method_with_cache(
          *module_, kDecoder, kBackend, install_guard_, options);
    }
    if (error == Error::Ok && dflash_) {
      error = batching::load_method_with_cache(
          *module_, dflash_->method(), kBackend, *dflash_->guard, options);
    }
    if (error == Error::Ok) {
      error = embeddings_->initialize(*module_);
    }
    if (error != Error::Ok) {
      ET_LOG(
          Error,
          "Muse Glimmer initialization failed: %d",
          static_cast<int>(error));
      return false;
    }
    initialized_ = true;
    if (dflash_) {
      ET_LOG(
          Info,
          "Muse Glimmer %s: draft block %d, up to %d greedy proposals per round",
          dflash_->selector_top_k ? "DFlash2" : "DFlash",
          dflash_->block,
          dflash_->verify_block - 1);
    }
    return true;
#if ET_HAS_EXCEPTIONS
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer initialization failed: %s", error.what());
    return false;
  }
#endif
}

size_t MuseGlimmerMLXExecutor::preferred_batch_tokens() const {
  return static_cast<size_t>(spec_->max_forward_tokens);
}

std::optional<batching::SessionId> MuseGlimmerMLXExecutor::publish_session(
    int32_t seq_id,
    batching::Position position,
    const SessionState* source) {
  return batching::publish_sequence(
      *ctl_,
      seq_id,
      position,
      next_session_,
      [&](batching::SessionId session, int32_t sequence) {
        SessionState state =
            source ? *source : SessionState{sequence, std::nullopt};
        state.seq_id = sequence;
        state.sampling.reset();
        if (!dflash_) {
          return sessions_.emplace(session, std::move(state)).second;
        }
        const int keep = source
            ? std::min(position, dflash_->ctl->pos(source->draft_id))
            : 0;
        auto draft_id = keep ? dflash_->ctl->seq_clone(source->draft_id, keep)
                             : dflash_->ctl->seq_new();
        if (!draft_id) {
          return false;
        }
        batching::SequenceGuard guard(*dflash_->ctl, *draft_id);
        const size_t bytes =
            static_cast<size_t>(position - keep) * dflash_->row_bytes();
        if (dflash_->ctl->pos(*draft_id) != keep ||
            bytes > state.hidden.size()) {
          return false;
        }
        state.draft_id = *draft_id;
        state.hidden.resize(bytes);
        if (!sessions_.emplace(session, std::move(state)).second) {
          return false;
        }
        guard.release();
        return true;
      });
}

std::optional<batching::SessionId> MuseGlimmerMLXExecutor::open_session() {
  if (!initialized_ || next_session_ == 0 ||
      sessions_.size() >= static_cast<size_t>(max_sessions_)) {
    return std::nullopt;
  }
#if ET_HAS_EXCEPTIONS
  try {
#endif
    auto seq_id = ctl_->seq_new();
    return seq_id ? publish_session(*seq_id, 0) : std::nullopt;
#if ET_HAS_EXCEPTIONS
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer session creation failed: %s", error.what());
    return std::nullopt;
  }
#endif
}

void MuseGlimmerMLXExecutor::close_session(batching::SessionId session) {
  const auto it = sessions_.find(session);
  if (it != sessions_.end()) {
    ctl_->seq_rm(it->second.seq_id);
    if (dflash_) {
      dflash_->ctl->seq_rm(it->second.draft_id);
    }
    sessions_.erase(it);
  }
}

std::optional<batching::SessionId> MuseGlimmerMLXExecutor::clone(
    batching::SessionId source,
    batching::Position upto) {
  const auto it = sessions_.find(source);
  if (!initialized_ || it == sessions_.end() || upto < 0 ||
      upto > spec_->max_context_length || next_session_ == 0 ||
      sessions_.size() >= static_cast<size_t>(max_sessions_)) {
    return std::nullopt;
  }
#if ET_HAS_EXCEPTIONS
  try {
#endif
    if (upto > ctl_->pos(it->second.seq_id)) {
      return std::nullopt;
    }
    auto seq_id = ctl_->seq_clone(it->second.seq_id, upto);
    return seq_id ? publish_session(*seq_id, upto, &it->second) : std::nullopt;
#if ET_HAS_EXCEPTIONS
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer session clone failed: %s", error.what());
    return std::nullopt;
  }
#endif
}

void MuseGlimmerMLXExecutor::set_sampling(
    batching::SessionId session,
    const batching::SamplingParams& params,
    std::optional<uint64_t> seed) {
  const auto it = sessions_.find(session);
  if (it == sessions_.end()) {
    return;
  }
  auto& state = it->second;
  state.sampling.reset();
  if (!std::isfinite(params.temperature) || params.temperature < 0 ||
      !std::isfinite(params.top_p) || params.top_p < 0 || params.top_p > 1) {
    return;
  }
#if ET_HAS_EXCEPTIONS
  try {
#endif
    if (seed) {
      state.seed = *seed;
    } else {
      std::random_device device;
      state.seed = (static_cast<uint64_t>(device()) << 32) ^ device();
    }
    state.sampling = params;
#if ET_HAS_EXCEPTIONS
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer sampling setup failed: %s", error.what());
  }
#endif
}

bool MuseGlimmerMLXExecutor::accepts(
    const batching::PreparedInput& input) const {
  return embeddings_->accepts(input);
}

runtime::Result<MuseGlimmerMLXExecutor::Rewinds>
MuseGlimmerMLXExecutor::validate_batch(
    const batching::BatchInput& batch) const {
  Rewinds rewinds;
  std::unordered_map<int32_t, int> cursors;
  for (const auto& input : batch.inputs) {
    const auto session = sessions_.find(input.sid);
    if (session == sessions_.end() ||
        (input.produce_output && !session->second.sampling)) {
      return Error::InvalidArgument;
    }
    size_t size = 0;
    const auto* raw = std::get_if<batching::TokenInputPtr>(&input.payload);
    if (raw) {
      if (!*raw) {
        return Error::InvalidArgument;
      }
      size = (*raw)->size();
    } else {
      const auto& prepared =
          std::get<batching::PreparedInputPtr>(input.payload);
      if (!prepared || !accepts(*prepared)) {
        return Error::InvalidArgument;
      }
      size = prepared->size();
    }
    if (input.size == 0 || input.offset > size ||
        input.size > size - input.offset || input.position < 0 ||
        input.position > spec_->max_context_length ||
        input.offset >
            static_cast<size_t>(spec_->max_context_length - input.position)) {
      return Error::InvalidArgument;
    }
    const int start = input.position + static_cast<int>(input.offset);
    if (input.size > static_cast<size_t>(spec_->max_context_length - start)) {
      return Error::OutOfResources;
    }
    if (raw) {
      for (size_t i = input.offset; i < input.offset + input.size; ++i) {
        if ((**raw)[i] >= static_cast<uint64_t>(spec_->vocab_size)) {
          return Error::InvalidArgument;
        }
      }
    }
    const int32_t seq_id = session->second.seq_id;
    const auto [cursor, first] = cursors.try_emplace(seq_id, ctl_->pos(seq_id));
    if (cursor->second < 0 || start > cursor->second ||
        (!first && start != cursor->second)) {
      return Error::InvalidArgument;
    }
    if (start < cursor->second) {
      // Rewind preserves sequence identity even for an empty prefix.
      // Evicted history may still make rewind fail when applied below.
      rewinds.emplace_back(input.sid, start);
    }
    cursor->second = start + static_cast<int>(input.size);
  }
  return rewinds;
}

std::optional<batching::Token> MuseGlimmerMLXExecutor::sample_row(
    aten::Tensor& logits,
    int row,
    batching::SessionId session,
    batching::Position prediction_position,
    bool draft) {
  const auto it = sessions_.find(session);
  if (it == sessions_.end() || !it->second.sampling || row < 0 ||
      row >= logits.size(1)) {
    return std::nullopt;
  }
  const auto& params = *it->second.sampling;
  if (dflash_) {
    const auto* values = logits.const_data_ptr<float>() +
        static_cast<size_t>(row) * spec_->vocab_size;
    if (!std::all_of(values, values + spec_->vocab_size, [](float v) {
          return std::isfinite(v);
        })) {
      return std::nullopt;
    }
    if (draft || params.temperature == 0) {
      return muse_glimmer::argmax_index(values, spec_->vocab_size);
    }
    const auto p = muse_glimmer::sampling_probabilities(
        values,
        spec_->vocab_size,
        params.temperature,
        params.top_k,
        params.top_p);
    auto rng = draw_rng(it->second.seed, prediction_position, 0);
    return muse_glimmer::categorical_sample(rng, p.data(), p.size());
  }
  Sampler sampler(
      spec_->vocab_size,
      params.temperature,
      params.top_p,
      prediction_seed(it->second.seed, prediction_position));
  sampler.set_topk(params.top_k);
  return batching::sample_from_row(logits, row, sampler);
}

bool MuseGlimmerMLXExecutor::rewind(SessionState& state, int position) {
  if (!ctl_->rewind(state.seq_id, position)) {
    return false;
  }
  if (dflash_) {
    const int frontier = dflash_->ctl->pos(state.draft_id);
    const size_t keep = static_cast<size_t>(std::max(0, position - frontier)) *
        dflash_->row_bytes();
    if (keep > state.hidden.size() ||
        (position < frontier &&
         !dflash_->ctl->rewind(state.draft_id, position))) {
      return false;
    }
    state.hidden.resize(keep);
  }
  return true;
}

bool MuseGlimmerMLXExecutor::drain(batching::SessionId session) {
  auto& state = sessions_.at(session);
  while (state.hidden.size() / dflash_->row_bytes() >
         static_cast<size_t>(dflash_->context)) {
    const int count = std::min(
        dflash_->context,
        spec_->max_context_length - dflash_->block -
            dflash_->ctl->pos(state.draft_id));
    if (count <= 0) {
      break;
    }
    if (!draft(
            {session},
            {static_cast<batching::Token>(dflash_->mask)},
            count,
            nullptr)) {
      return false;
    }
  }
  return true;
}

bool MuseGlimmerMLXExecutor::draft(
    const std::vector<batching::SessionId>& owners,
    const std::vector<batching::Token>& anchors,
    int context_limit,
    batching::BatchInput* verification,
    TreeRound* tree) {
  const int b = dflash_->block;
  const bool round = verification || tree;
  if (owners.empty() || owners.size() != anchors.size() ||
      owners.size() > static_cast<size_t>(dflash_->max_owners) ||
      context_limit < 0 || context_limit > dflash_->context) {
    return false;
  }
  const int q = static_cast<int>(owners.size()) * b;
  std::vector<int64_t> tokens(q, dflash_->mask), positions, order;
  std::vector<int32_t> ids;
  std::vector<int> counts, ends;
  std::vector<uint8_t> hidden;
  for (size_t i = 0; i < owners.size(); ++i) {
    auto& state = sessions_.at(owners[i]);
    const int start = dflash_->ctl->pos(state.draft_id);
    const int count = std::min<size_t>(
        context_limit, state.hidden.size() / dflash_->row_bytes());
    if (start < 0 || start > spec_->max_context_length - b - count ||
        (round && count * dflash_->row_bytes() != state.hidden.size())) {
      return false;
    }
    tokens[i * b] = anchors[i];
    counts.push_back(count);
    ends.push_back(start + count);
    context_limit -= count;
    hidden.insert(
        hidden.end(),
        state.hidden.begin(),
        state.hidden.begin() + count * dflash_->row_bytes());
    for (int j = 0; j < count; ++j) {
      positions.push_back(start + j);
    }
    ids.insert(ids.end(), count + b, state.draft_id);
  }
  const int c = static_cast<int>(positions.size());
  int offset = 0;
  for (size_t i = 0; i < owners.size(); ++i) {
    for (int j = 0; j < counts[i]; ++j) {
      order.push_back(offset++);
    }
    for (int j = 0; j < b; ++j) {
      positions.push_back(ends[i] + j);
      order.push_back(c + i * b + j);
    }
  }
  auto token_tensor =
      make_tensor_ptr({static_cast<int>(owners.size()), b}, std::move(tokens));
  auto hidden_tensor = make_tensor_ptr(
      {1, c, dflash_->hidden}, std::move(hidden), spec_->activation_dtype);
  auto position_tensor = make_tensor_ptr({c + q}, std::move(positions));
  auto order_tensor = make_tensor_ptr({c + q}, std::move(order));
  if (!dflash_->ctl->declare_step(ids)) {
    return false;
  }
  const int k = dflash_->selector_top_k;
  const int v = dflash_->verify_block;
  const int proposals = round ? v - 1 : 1;
  std::vector<runtime::EValue> inputs{
      *token_tensor, *hidden_tensor, *position_tensor, *order_tensor};
  TensorPtr proposal_tensor;
  if (k) {
    std::vector<int64_t> proposal_rows(proposals);
    std::iota(proposal_rows.begin(), proposal_rows.end(), 1);
    proposal_tensor = make_tensor_ptr({proposals}, std::move(proposal_rows));
    inputs.emplace_back(*proposal_tensor);
  }
  auto result = module_->execute(dflash_->method(), inputs);
  if (!result.ok() ||
      result->size() != (k ? (dflash_->tree_budget ? 3 : 2) : 1) ||
      !result->at(0).isTensor()) {
    return false;
  }
  auto logits = result->at(0).toTensor();
  const int64_t* candidate_ids = nullptr;
  const float* candidate_scores = nullptr;
  if (k) {
    if (!result->at(1).isTensor()) {
      return false;
    }
    const auto scores = result->at(1).toTensor();
    if (logits.dim() != 3 || logits.size(0) != owners.size() ||
        logits.size(1) != proposals || logits.size(2) != k ||
        logits.scalar_type() != aten::ScalarType::Long ||
        !dense_tensor(logits) || scores.dim() != 4 ||
        scores.size(0) != owners.size() || scores.size(1) != proposals ||
        scores.size(2) != k || scores.size(3) != k ||
        scores.scalar_type() != aten::ScalarType::Float ||
        !dense_tensor(scores)) {
      return false;
    }
    candidate_ids = logits.const_data_ptr<int64_t>();
    candidate_scores = scores.const_data_ptr<float>();
    if (tree) {
      if (!result->at(2).isTensor()) {
        return false;
      }
      const auto extras = result->at(2).toTensor();
      if (extras.dim() != 3 || extras.size(0) != owners.size() ||
          extras.size(1) != proposals || extras.size(2) != k + 1 ||
          extras.scalar_type() != aten::ScalarType::Float ||
          !dense_tensor(extras)) {
        return false;
      }
      tree->trees.clear();
      for (size_t i = 0; i < owners.size(); ++i) {
        if (sessions_.at(owners[i]).sampling->temperature != 0) {
          tree->trees.emplace_back(); // its chain follows below
          continue;
        }
        const size_t row = i * proposals;
        auto nodes = pairtree::build(
            {candidate_ids + row * k,
             candidate_scores + row * k * k,
             extras.const_data_ptr<float>() + row * (k + 1),
             proposals,
             k},
            tree->budgets[i]);
        if (!nodes || nodes->empty()) {
          // Serial DFlash2 verifies this round, and reports a non-finite
          // score on its own path as it always does.
          tree->trees.clear();
          break;
        }
        tree->trees.push_back(std::move(*nodes));
      }
    }
  } else if (
      logits.dim() != 3 || logits.size(0) != 1 || logits.size(1) != q ||
      logits.size(2) != spec_->vocab_size ||
      logits.scalar_type() != aten::ScalarType::Float ||
      !dense_tensor(logits)) {
    return false;
  }
  for (size_t i = 0; i < owners.size(); ++i) {
    auto& state = sessions_.at(owners[i]);
    if (dflash_->ctl->pos(state.draft_id) != ends[i]) {
      return false;
    }
    state.hidden.erase(
        state.hidden.begin(),
        state.hidden.begin() + counts[i] * dflash_->row_bytes());
  }
  // The Serial DFlash2 proposals: verified linearly, or as a sampled owner's
  // chain in a tree round.
  auto proposals_of = [&](size_t i, std::vector<batching::Token>& block) {
    const auto& state = sessions_.at(owners[i]);
    if (k) {
      std::vector<std::vector<float>> probabilities;
      muse_glimmer::SamplingWorkspace workspace;
      auto rng = draw_rng(state.seed, ends[i], 1);
      // Preserve the existing greedy proposal policy: verification accepts
      // against a point-mass draft distribution.
      return muse_glimmer::sample_dflash2_path(
          rng,
          candidate_ids + i * proposals * k,
          candidate_scores + i * proposals * k * k,
          v - 1,
          k,
          spec_->vocab_size,
          0,
          true,
          block,
          probabilities,
          workspace);
    }
    for (int j = 1; j < v; ++j) {
      auto token = sample_row(logits, i * b + j, owners[i], ends[i] + j, true);
      if (!token) {
        return false;
      }
      block[j] = *token;
    }
    return true;
  };
  if (tree && !tree->trees.empty()) {
    for (size_t i = 0; i < owners.size(); ++i) {
      if (sessions_.at(owners[i]).sampling->temperature == 0) {
        continue;
      }
      std::vector<batching::Token> block(v, anchors[i]);
      if (!proposals_of(i, block)) {
        return false;
      }
      auto& chain = tree->trees[i];
      chain.clear();
      for (int d = 1; d < v; ++d) {
        chain.push_back({static_cast<std::int64_t>(block[d]), d - 2, d, 0});
      }
    }
    return true;
  }
  for (size_t i = 0; verification && i < owners.size(); ++i) {
    auto block = std::make_shared<std::vector<batching::Token>>(v, anchors[i]);
    if (!proposals_of(i, *block)) {
      return false;
    }
    for (int j = 0; j < v; ++j) {
      verification->inputs.push_back(
          {owners[i],
           true,
           static_cast<size_t>(j),
           1,
           batching::TokenInputPtr(block),
           ends[i]});
    }
  }
  return true;
}

bool MuseGlimmerMLXExecutor::speculate(
    const batching::BatchInput& batch,
    batching::BatchOutput& out,
    bool input_anchors) {
  const bool trees = dflash_->tree_budget > 0;
  const int b = dflash_->verify_block;
  size_t cursor = 0;
  while (cursor < batch.inputs.size()) {
    std::vector<batching::SessionId> owners;
    std::vector<batching::Token> anchors;
    std::vector<size_t> indices;
    size_t context = 0;
    // With a tree budget, a round holding a greedy session is one PairTree
    // round: its sampled sessions' Serial DFlash2 chains share its target
    // forward, each taking its full verify_block rows; every greedy session
    // needs a root and a node. A round of sampled sessions only is Serial.
    int greedy = 0, chain_rows = 0;
    while (cursor < batch.inputs.size()) {
      const auto& input = batch.inputs[cursor];
      auto& state = sessions_.at(input.sid);
      const int end = input.position + input.offset + input.size -
          static_cast<int>(input_anchors);
      if (!out.outputs[cursor] || end != ctl_->pos(state.seq_id) ||
          end > spec_->max_context_length - dflash_->block) {
        ++cursor;
        continue;
      }
      if (!drain(input.sid)) {
        return false;
      }
      const size_t count = state.hidden.size() / dflash_->row_bytes();
      const bool samples = state.sampling->temperature != 0;
      const bool tree_round = trees && (greedy > 0 || !samples);
      const int round_rows =
          chain_rows + (samples ? b : 0) + 2 * (greedy + !samples);
      if (owners.size() == static_cast<size_t>(dflash_->max_owners) ||
          context + count > static_cast<size_t>(dflash_->context) ||
          (tree_round && round_rows > dflash_->tree_rows)) {
        break;
      }
      context += count;
      greedy += !samples;
      chain_rows += samples ? b : 0;
      owners.push_back(input.sid);
      anchors.push_back(
          input_anchors ? (*std::get<batching::TokenInputPtr>(
                              input.payload))[input.offset]
                        : out.outputs[cursor]->tokens.front());
      indices.push_back(cursor++);
    }
    if (owners.empty()) {
      continue;
    }
    std::optional<TreeRound> tree;
    if (trees && greedy > 0) {
      // A sampled owner's chain takes its full rows; each greedy owner's tree
      // fits its share of the rows the chains leave, and its context.
      tree.emplace();
      for (const auto owner : owners) {
        const auto& state = sessions_.at(owner);
        tree->budgets.push_back(
            state.sampling->temperature != 0
                ? b - 1
                : pairtree::round_budget(
                      dflash_->tree_budget,
                      dflash_->tree_rows - chain_rows,
                      greedy,
                      spec_->max_context_length - ctl_->pos(state.seq_id) - 1));
      }
    }
    batching::BatchInput verification;
    if (!draft(
            owners,
            anchors,
            dflash_->context,
            &verification,
            tree ? &*tree : nullptr)) {
      return false;
    }
    if (tree && tree->trees.empty()) {
      stats_.tree_fallback_cycles += greedy;
    }
    if (tree && !tree->trees.empty()) {
      if (!speculate_tree(owners, anchors, indices, tree->trees, out)) {
        return false;
      }
      stats_.tree_cycles += greedy;
      continue;
    }
    batching::BatchOutput predictions;
    if (!execute_impl(verification, predictions, true)) {
      return false;
    }
    for (size_t i = 0; i < owners.size(); ++i) {
      auto& state = sessions_.at(owners[i]);
      auto& output = out.outputs[indices[i]]->tokens;
      const auto& input = verification.inputs[i * b];
      const auto& block = *std::get<batching::TokenInputPtr>(input.payload);
      for (int j = 0; j < b; ++j) {
        const auto& prediction = predictions.outputs[i * b + j];
        if (!prediction || prediction->tokens.size() != 1) {
          return false;
        }
        const auto token = prediction->tokens.front();
        const int position = input.position + j + 1;
        // For a greedy draft, matching a target draw accepts with p(proposal).
        // Reuse its per-position RNG so batching/chunking cannot change draws.
        output.push_back(token);
        if (j + 1 < b && token == block[j + 1]) {
          continue;
        }
        // Leave the returned correction/bonus uncommitted.
        if (!rewind(state, position)) {
          return false;
        }
        break;
      }
    }
  }
  return true;
}

bool MuseGlimmerMLXExecutor::speculate_tree(
    const std::vector<batching::SessionId>& owners,
    const std::vector<batching::Token>& anchors,
    const std::vector<size_t>& indices,
    const std::vector<std::vector<pairtree::Node>>& trees,
    batching::BatchOutput& out) {
  // Each owner's anchor roots its tree; node i sits at step row base + 1 + i.
  const int owner_count = static_cast<int>(owners.size());
  std::vector<int64_t> positions;
  std::vector<int32_t> seq_ids, parents;
  std::vector<batching::Input> inputs;
  std::vector<int> bases, starts;
  for (int i = 0; i < owner_count; ++i) {
    const auto& state = sessions_.at(owners[i]);
    const int start = ctl_->pos(state.seq_id);
    const int base = static_cast<int>(positions.size());
    bases.push_back(base);
    starts.push_back(start);
    auto tokens = std::make_shared<std::vector<batching::Token>>(1, anchors[i]);
    positions.push_back(start);
    parents.push_back(-1);
    for (const auto& node : trees[i]) {
      if (node.token < 0 || node.token >= spec_->vocab_size) {
        return false;
      }
      tokens->push_back(static_cast<batching::Token>(node.token));
      positions.push_back(start + node.depth);
      parents.push_back(base + 1 + node.parent);
    }
    seq_ids.insert(seq_ids.end(), tokens->size(), state.seq_id);
    inputs.push_back(
        {owners[i],
         false,
         0,
         tokens->size(),
         batching::TokenInputPtr(std::move(tokens)),
         start});
  }
  const auto n = static_cast<aten::SizesType>(positions.size());
  auto embeddings = embeddings_->materialize(*module_, inputs);
  if (!embeddings.ok() || !*embeddings ||
      (*embeddings)->scalar_type() != spec_->activation_dtype ||
      (*embeddings)->dim() != 3 || (*embeddings)->size(0) != 1 ||
      (*embeddings)->size(1) != n ||
      (*embeddings)->size(2) != spec_->hidden_dim ||
      !dense_tensor(**embeddings)) {
    return false;
  }
  std::vector<int64_t> selectors(n);
  std::iota(selectors.begin(), selectors.end(), 0);
  auto position_tensor = make_tensor_ptr({n}, std::move(positions));
  auto selector_tensor = make_tensor_ptr({n}, std::move(selectors));
  if (!ctl_->declare_tree_step(seq_ids, parents)) {
    return false;
  }
  auto result = module_->execute(
      kDecoder, {*embeddings, position_tensor, selector_tensor});
  ++stats_.target_forwards;
  if (!result.ok() || result->size() != 2 || !result->at(0).isTensor() ||
      !result->at(1).isTensor()) {
    return false;
  }
  auto logits = result->at(0).toTensor();
  const auto& hidden = result->at(1).toTensor();
  if (logits.scalar_type() != aten::ScalarType::Float || logits.dim() != 3 ||
      logits.size(0) != 1 || logits.size(1) != n ||
      logits.size(2) != spec_->vocab_size || !dense_tensor(logits) ||
      hidden.dim() != 3 || hidden.size(0) != 1 || hidden.size(1) != n ||
      hidden.size(2) != dflash_->hidden ||
      hidden.scalar_type() != spec_->activation_dtype ||
      !dense_tensor(hidden)) {
    return false;
  }
  std::vector<int32_t> keep;
  std::vector<pairtree::Walk> walks;
  for (int i = 0; i < owner_count; ++i) {
    const auto& nodes = trees[i];
    std::vector<int64_t> predictions;
    for (int row = bases[i]; row <= bases[i] + static_cast<int>(nodes.size());
         ++row) {
      const int depth = row == bases[i] ? 0 : nodes[row - bases[i] - 1].depth;
      const auto token =
          sample_row(logits, row, owners[i], starts[i] + depth + 1);
      if (!token) {
        return false;
      }
      predictions.push_back(static_cast<int64_t>(*token));
    }
    walks.push_back(pairtree::walk(nodes, predictions));
    keep.push_back(bases[i]);
    for (const int node : walks.back().path) {
      keep.push_back(bases[i] + 1 + node);
    }
  }
  if (!ctl_->retain_tree(keep)) {
    return false;
  }
  const auto* rows = static_cast<const uint8_t*>(hidden.const_data_ptr());
  const size_t row_bytes = dflash_->row_bytes();
  for (int i = 0, kept = 0; i < owner_count; ++i) {
    const auto& walk = walks[i];
    const int count = 1 + static_cast<int>(walk.path.size());
    auto& state = sessions_.at(owners[i]);
    if (ctl_->pos(state.seq_id) != starts[i] + count ||
        dflash_->ctl->pos(state.draft_id) + state.hidden.size() / row_bytes !=
            static_cast<size_t>(starts[i])) {
      return false;
    }
    for (int j = 0; j < count; ++j, ++kept) {
      const auto* row = rows + keep[kept] * row_bytes;
      state.hidden.insert(state.hidden.end(), row, row + row_bytes);
    }
    auto& output = out.outputs[indices[i]]->tokens;
    for (const int node : walk.path) {
      output.push_back(static_cast<batching::Token>(trees[i][node].token));
    }
    output.push_back(static_cast<batching::Token>(walk.token));
  }
  return true;
}

bool MuseGlimmerMLXExecutor::execute(
    const batching::BatchInput& batch,
    batching::BatchOutput& out) {
  return execute_impl(batch, out, false);
}

bool MuseGlimmerMLXExecutor::execute_impl(
    const batching::BatchInput& batch,
    batching::BatchOutput& out,
    bool verification) {
#if ET_HAS_EXCEPTIONS
  try {
#endif
    out.outputs.clear();
    out.outputs.resize(batch.inputs.size());
    if (!initialized_) {
      return false;
    }
    auto rewinds = validate_batch(batch);
    if (!rewinds.ok()) {
      ET_LOG(Error, "Muse Glimmer rejected an invalid batch");
      return false;
    }
    for (const auto& [session, position] : *rewinds) {
      if (!rewind(sessions_.at(session), position)) {
        return false;
      }
    }
    batching::BatchOutput pending;
    pending.outputs.resize(batch.inputs.size());
    // Verification can commit a single input token as the draft anchor.
    if (dflash_ && !verification && !batch.inputs.empty()) {
      std::vector<batching::SessionId> owners;
      bool input_anchors = true;
      for (const auto& input : batch.inputs) {
        const auto& state = sessions_.at(input.sid);
        const int start = input.position + input.offset;
        // Older draft artifacts require at least one new context row.
        if (!input.produce_output || input.size != 1 ||
            !std::holds_alternative<batching::TokenInputPtr>(input.payload) ||
            start != ctl_->pos(state.seq_id) || state.hidden.empty() ||
            start > spec_->max_context_length - dflash_->block ||
            std::find(owners.begin(), owners.end(), input.sid) !=
                owners.end()) {
          input_anchors = false;
          break;
        }
        owners.push_back(input.sid);
      }
      if (input_anchors) {
        for (size_t i = 0; i < batch.inputs.size(); ++i) {
          pending.outputs[i] = batching::Output{batch.inputs[i].sid, {}};
        }
        if (!speculate(batch, pending, true) ||
            std::any_of(
                pending.outputs.begin(),
                pending.outputs.end(),
                [](const auto& output) {
                  return !output || output->tokens.empty();
                })) {
          return false;
        }
        out = std::move(pending);
        return true;
      }
    }
    size_t input_index = 0;
    size_t consumed = 0;
    while (input_index < batch.inputs.size()) {
      std::vector<batching::Input> slices;
      std::vector<int64_t> positions;
      std::vector<int32_t> seq_ids;
      std::vector<int64_t> selectors;
      std::vector<size_t> selected_inputs;
      const size_t width = preferred_batch_tokens();
      while (input_index < batch.inputs.size() && positions.size() < width) {
        const auto& input = batch.inputs[input_index];
        const size_t count =
            std::min(input.size - consumed, width - positions.size());
        auto slice = input;
        slice.offset += consumed;
        slice.size = count;
        slice.produce_output =
            input.produce_output && consumed + count == input.size;
        // position remains the backing's base, even on later physical slices.
        const int64_t start = static_cast<int64_t>(slice.position) +
            static_cast<int64_t>(slice.offset);
        for (size_t i = 0; i < count; ++i) {
          positions.push_back(start + static_cast<int64_t>(i));
        }
        seq_ids.insert(seq_ids.end(), count, sessions_.at(input.sid).seq_id);
        if (slice.produce_output) {
          selectors.push_back(static_cast<int64_t>(positions.size()) - 1);
          selected_inputs.push_back(input_index);
        }
        slices.push_back(std::move(slice));
        consumed += count;
        if (consumed == input.size) {
          ++input_index;
          consumed = 0;
        }
      }
      const auto n = static_cast<aten::SizesType>(positions.size());
      if (selectors.empty()) {
        selectors.push_back(n - 1);
      }
      const auto rows = static_cast<aten::SizesType>(selectors.size());
      if (dflash_ && !verification) {
        for (const auto& slice : slices) {
          if (!drain(slice.sid)) {
            return false;
          }
        }
      }
      auto embeddings = embeddings_->materialize(*module_, slices);
      if (!embeddings.ok() || !*embeddings ||
          (*embeddings)->scalar_type() != spec_->activation_dtype ||
          (*embeddings)->dim() != 3 || (*embeddings)->size(0) != 1 ||
          (*embeddings)->size(1) != n ||
          (*embeddings)->size(2) != spec_->hidden_dim ||
          !dense_tensor(**embeddings)) {
        return false;
      }
      auto position_tensor = make_tensor_ptr({n}, std::move(positions));
      auto selector_tensor = make_tensor_ptr({rows}, std::move(selectors));
      if (!ctl_->declare_step(seq_ids)) {
        return false;
      }
      auto result = module_->execute(
          kDecoder, {*embeddings, position_tensor, selector_tensor});
      ++stats_.target_forwards;
      if (!result.ok() || result->size() != (target_taps_ ? 2 : 1) ||
          !result->at(0).isTensor()) {
        return false;
      }
      auto logits = result->at(0).toTensor();
      if (logits.scalar_type() != aten::ScalarType::Float ||
          logits.dim() != 3 || logits.size(0) != 1 || logits.size(1) != rows ||
          logits.size(2) != spec_->vocab_size || !dense_tensor(logits)) {
        return false;
      }
      if (dflash_) {
        if (!result->at(1).isTensor()) {
          return false;
        }
        const auto& hidden = result->at(1).toTensor();
        if (hidden.dim() != 3 || hidden.size(0) != 1 || hidden.size(1) != n ||
            hidden.size(2) != dflash_->hidden ||
            hidden.scalar_type() != spec_->activation_dtype ||
            !dense_tensor(hidden)) {
          return false;
        }
        const auto* data = static_cast<const uint8_t*>(hidden.const_data_ptr());
        for (const auto& slice : slices) {
          auto& state = sessions_.at(slice.sid);
          if (dflash_->ctl->pos(state.draft_id) +
                  state.hidden.size() / dflash_->row_bytes() !=
              static_cast<size_t>(slice.position) + slice.offset) {
            return false;
          }
          const auto bytes = slice.size * dflash_->row_bytes();
          state.hidden.insert(state.hidden.end(), data, data + bytes);
          data += bytes;
        }
      }
      // Consume selected rows once, before the next materialization or forward
      // reuses the module arena. Dummy prefill logits are discarded.
      for (size_t row = 0; row < selected_inputs.size(); ++row) {
        const size_t index = selected_inputs[row];
        const auto& input = batch.inputs[index];
        const auto end = static_cast<batching::Position>(
            static_cast<int64_t>(input.position) + input.offset + input.size);
        const auto token =
            sample_row(logits, static_cast<int>(row), input.sid, end);
        if (!token) {
          return false;
        }
        // This singleton prediction remains uncommitted until runner feedback.
        pending.outputs[index] = batching::Output{input.sid, {*token}};
      }
    }
    if (dflash_ && !verification && !speculate(batch, pending)) {
      return false;
    }
    out = std::move(pending);
    return true;
#if ET_HAS_EXCEPTIONS
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer execution failed: %s", error.what());
    return false;
  }
#endif
}

} // namespace executorch::extension::llm
