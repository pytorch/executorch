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
#include <utility>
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

} // namespace

struct MuseGlimmerNativeExecutor::State {
  // Rows of one forward: the selected logits and the inputs they belong to.
  struct ForwardRows {
    std::vector<float> logits;
    std::vector<size_t> inputs;
  };

  MuseGlimmerNativeConfig config;
  std::shared_ptr<const ptn::Package> package;
  std::shared_ptr<const ptn::Program> program;
  std::shared_ptr<const ptn::Package> vision_package;
  std::shared_ptr<const ptn::Program> vision_program;
  std::unique_ptr<ptn::EngineHost> host;
  std::shared_ptr<cache::Cache> cache;
  std::unique_ptr<cache::InstallGuard> guard;
  cache::BatchControl* control = nullptr;
  std::unique_ptr<batching::util::SessionTable> sessions;
  // Declared after the host and cache, so they outlive these.
  std::unique_ptr<ptn::EngineContext> context;
  // The vision encoder's own context, which takes no cache: its compute
  // buffers add to the model's rather than sharing them.
  std::unique_ptr<ptn::EngineContext> vision_context;
  std::unique_ptr<ptn::EngineExecutable> forward;
  std::unique_ptr<ptn::EngineExecutable> from_embeddings;
  std::unique_ptr<ptn::EngineExecutable> embed_text;
  std::unique_ptr<ptn::EngineExecutable> vision_encoder;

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

  // Packs and runs inputs; each producing input samples one token.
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
    return true;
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
  if (config.max_sessions <= 0 || config.max_session_tokens < 0) {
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

    // Prefill, decode and image steps each take their own shapes;
    // caching their graphs skips relowering whenever the mix changes.
    s.host = ptn::GgmlEngineHost::create(
        {.device = config.gpu ? ptn::GgmlDevice::Gpu : ptn::GgmlDevice::Cpu,
         .max_cached_graphs = 16});
    s.context = bind_context(*s.host, s.program, s.package, *s.guard);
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
  return state_->sessions->open();
}

void MuseGlimmerNativeExecutor::close_session(batching::SessionId session) {
  state_->sessions->close(session);
}

std::optional<batching::SessionId> MuseGlimmerNativeExecutor::clone(
    batching::SessionId source,
    batching::Position upto) {
  return state_->sessions->clone(source, upto);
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
    return state_->run_plain(batch, out);
  } catch (const std::exception& error) {
    ET_LOG(Error, "Muse Glimmer native: execution failed: %s", error.what());
    return false;
  }
}

} // namespace executorch::extension::llm
