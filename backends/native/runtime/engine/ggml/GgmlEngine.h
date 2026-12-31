// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/backends/native/runtime/engine/Engine.h>

namespace executorch::extension::llm::cache {
class Cache;
} // namespace executorch::extension::llm::cache

namespace ptn {

// CacheFactory backend id of the ggml engine's off-graph KV caches. A method
// that calls kvcache::update_and_attend compiles only in a context created
// with the kCacheKeyOption ("llm_cache_registry_key") option naming a cache
// built under this id: kind::kSingle for one sequence, or kind::kBatched /
// kind::kBatchedCell for many sequences over shared cells.
inline constexpr char kGgmlCacheBackendId[] = "NativeGgml";

// Registers the ggml cache builders with CacheFactory::global(). Idempotent.
void register_ggml_cache_builders();

enum class GgmlDevice {
  Cpu,
  // The GPU backend is whichever one ggml registers (CUDA, HIP, ...), linked
  // or loaded as a module; with gpu_backend empty, device_index counts its Gpu
  // and IntegratedGpu devices in registry order, as GgmlDeviceInfo::gpu_index
  // numbers them (see GgmlDeviceInfo::id for gpu_backend).
  Gpu,
};

// Attention lowering, as the reference GGUF runtime's flash attention
// setting. One device runs a context, so Auto does not probe per layer as
// that runtime's auto does: it is On.
enum class GgmlFlashAttention {
  Auto,
  // Every attention is one ggml_flash_attn_ext with F32 accumulation.
  On,
  // The reference GGUF runtime's attention without flash attention: K^T Q in
  // a mul_mat that must not accumulate in F16, a masked scaled soft_max, then
  // V times the probabilities, V transposed into a copy per call.
  Off,
};

struct GgmlEngineOptions {
  GgmlDevice device = GgmlDevice::Cpu;
  int device_index = 0;
  // Threads for the ggml CPU backend, which also runs ops the GPU backend
  // lacks. 0 keeps ggml's default of 4, not the host core count.
  int cpu_threads = 0;
  // Minimum node capacity of each ggml graph and of the backend scheduler;
  // a method whose lowerings need more nodes gets the room they need.
  size_t graph_size = 4096;
  // Graphs each executable keeps, keyed by the shapes of all inputs, whether
  // each host-computed flag a product is multiplied by is 1 and, for each
  // host-evaluated attention mask, the range of keys some query attends,
  // rounded out to 256 keys: a decode step whose range crosses a 256-key
  // boundary builds a new graph. A call matching a cached key replays the
  // graph with fresh input bytes, skipping lowering. Entries share the
  // context's compute buffers, reserved at compile for each method's worst
  // case, so a hit after another graph ran is laid out in them again. 0
  // rebuilds the graph on every call; at most 16.
  size_t max_cached_graphs = 1;
  // For testing: answers in place of the GPU whether it runs an attention
  // that reads a KV cache over F16 keys and values, so that a test on any
  // device can exercise the choice of F16 KV caches (see
  // f32_gpu_kv_cache_for_testing). It is asked only about attentions whose
  // shapes the lowering accepts.
  bool (*gpu_runs_f16_attention_for_testing)() = nullptr;
  // Prints, for each newly built graph, its node count per ggml op, the
  // experts and tokens of each expert matmul, the key extents it was built
  // for, its widest input-dependent dim and its count of matmuls of quantized
  // weights to stderr, which shows whether a lowering rewrite fired.
  bool print_graph_ops = false;
  // Prints, after each compile and when the context is destroyed, the
  // context's constant and compute buffer bytes and the device's free memory
  // to stderr.
  bool print_memory = false;
  // Testing only. Default (false): matrix multiplies with an F16 operand
  // accumulate in F16 on CUDA, as llama.cpp's cuBLAS GEMMs do. Set: they
  // accumulate in F32, at 2-3x prefill and 4x decode GEMM time plus a
  // transient F32 weight copy. Ops: F16 linear, matmul, mm, bmm and
  // convolution; CUDA only.
  bool cuda_f32_accumulation_for_testing = false;
  // Testing only. Default (false): ggml backends quantize the activations of
  // a matmul whose weights alone are quantized (int4, int8 or GGUF) in the
  // weights' block format, as llama.cpp does. Set: those weights load
  // dequantized to F32, about 4-12x their packed size by type (q8_0 ~3.8x,
  // q4_k ~7x, q2_k ~12x), and their matmuls run without activation
  // quantization; weights of linears whose activations the model quantizes
  // itself keep their blocks, as do weights only embeddings read. Ops: linear
  // and expert gathers over weight-only quantized weights.
  bool dequantize_weight_only_for_testing = false;
  // Testing only. Default (false): topk is llama.cpp's ggml_argsort_top_k, one
  // argsort that leaves a row holding NaN in an unspecified order.
  // Set: NaN ranks above every value, +inf included (below, for the smallest),
  // as eager does, at a NaN key map and a second argsort per topk.
  // Ops: topk, including the largest topk of an F32 last-dim softmax, which
  // otherwise runs as ggml's MoE router. A largest top 1 of rows of 64 to
  // 2^24 values is an argmax: by default ggml_argmax, the reference runtime's
  // greedy pick, which returns the last tied maximum on the CPU and an
  // unspecified one on GPUs, and an unspecified index for a row holding NaN
  // (0 for a row of only NaN); set, eager's first maximum or first NaN. A
  // largest topk of up to 64 of rows of 8192 to 2^24 values selects with
  // ggml_top_k and sorts the k by value, then column; which columns of a tied
  // k-th value it keeps differs by device (the lowest in the vendored radix
  // kernel of CUDA and HIP), and values closer than 2^-126 may come out in any
  // order on CUDA; set, it sorts as above.
  bool exact_topk_for_testing = false;
  // Testing only. Default (false): tanh GELU is ggml_gelu, as in llama.cpp;
  // ggml-cpu reads it from an F16 table, a few 1e-4 off eager in F32.
  // Set: the CPU builds tanh GELU from exact ops, x * (1 + tanh(c * (x +
  // 0.044715 x^3))) / 2, as eager does, at five more kernels per GELU.
  // Ops: gelu with approximate="tanh"; CPU only (GPU backends evaluate
  // ggml_gelu in F32 either way).
  bool exact_gelu_for_testing = false;
  // Testing only. Default (false): F32 keys and values are cast to F16 right
  // before flash attention, as the reference GGUF runtime does, a few 1e-4
  // RMS from eager; CUDA and HIP flash attention reads F16 keys and values
  // either way. Set: the CPU's flash attention reads F32 keys and values as
  // they are. Ops: scaled_dot_product_attention, the custom SDPA and
  // update_and_attend; all backends. Quantized off-graph K/V are converted to
  // F32 before attention.
  bool f32_attention_kv_for_testing = false;
  // Testing only. Default (false): on CUDA and HIP, a mutable F32 buffer that
  // starts zeroed, that only row writes update and that only attention reads
  // is stored in F16, as llama.cpp stores KV caches. Those backends' flash
  // attention rounds F32 keys and values to F16 on every call, exactly as the
  // F16 rows written once round them, so results match while decoding moves
  // half the cache bytes; a cache an attention without a GPU kernel reads
  // stays F32. Set: KV caches stay F32. In-graph caches only: an off-graph
  // cache takes its storage from CacheConfig::kv_dtype and
  // CacheConfig::layer_storage. Ops: KV-cache buffers
  // read by scaled_dot_product_attention and the custom SDPA; CUDA and HIP
  // only.
  bool f32_gpu_kv_cache_for_testing = false;
  // Default (true): nodes that read only unquantized constants are computed
  // once, when the executable is compiled, and every call reads their
  // results. False (testing only): they are computed on every call.
  bool fold_constants = true;
  // Default (true): compile reads every page of the constants a CPU device
  // reads in place from a mapped package (in_place_constant_bytes), so calls
  // do not fault them in from disk. False: their pages are read on first use,
  // which compiles faster and slows the first calls on a cold page cache.
  // Affects only those constants. Whether a constant is read in place follows
  // its backing storage, not how its package was loaded: one a file mapping
  // backs (a package from a path or from OwnedBytes::from_file, which maps by
  // default, or an import an in-memory draft resolves through a mapped base)
  // is read in place, and its file must not be modified in place or
  // truncated (truncation raises SIGBUS) until the last borrower releases it;
  // shared constants can outlive the context that made them. Replace such a
  // file by writing a new one and renaming it. Only heap-backed constants are
  // copied at compile.
  bool prefault_mapped_constants = true;
  // Ops: scaled_dot_product_attention, the custom SDPA and
  // kvcache.update_and_attend. Off: quantized off-graph K/V are converted to
  // F32 before attention.
  GgmlFlashAttention flash_attention = GgmlFlashAttention::Auto;
  // Directory a ggml built with GGML_BACKEND_DL loads its backend modules
  // (libggml-<backend>*.so) from. They load once per process, from the
  // directory of the first host or ggml_backend_report() call that registers
  // a backend: a later one naming another directory throws
  // std::invalid_argument, and one leaving this empty uses that load. Empty
  // for the first one loads from GGML_BACKEND_DIR when ggml was built with
  // one, else the executable's directory, never the working directory; the
  // directory must be trusted, as its modules run as code. Only Linux and
  // macOS find the executable's directory; elsewhere an empty one throws. A
  // ggml that links its backends refuses a directory. A CPU host also loads
  // and initializes the GPU modules there.
  std::string backend_dir;
  // For GgmlDevice::Gpu, the registry name of the backend whose Gpu and
  // IntegratedGpu devices device_index counts (CUDA, ROCm, MTL, ..., in any
  // case); empty counts every backend's, as GgmlDeviceInfo::gpu_index does.
  std::string gpu_backend;
};

enum class GgmlDeviceType {
  Cpu,
  Gpu,
  IntegratedGpu,
  Accelerator,
};

struct GgmlDeviceInfo {
  std::string name;
  std::string description;
  // Its backend's registry name: CPU, CUDA, ROCm, MTL, ...
  std::string backend;
  GgmlDeviceType type = GgmlDeviceType::Cpu;
  // The GgmlEngineOptions::device_index of a GPU host that takes this device
  // when gpu_backend is empty (see id); -1 for devices a GPU host does not
  // take.
  int gpu_index = -1;
  // Bytes.
  size_t memory_free = 0;
  size_t memory_total = 0;
  // The name set_ggml_device takes for this device: "cpu" for the CPU device,
  // "<backend>:<n>" for a Gpu or IntegratedGpu device, its backend lowercased
  // and n counting that backend's Gpu and IntegratedGpu devices in registry
  // order; empty for the rest.
  std::string id;
  // The device's lowercase PCI bus id as its backend reports it
  // ("0000:c1:00.0"; CUDA adds "-v<n>" to virtual devices); empty when the
  // backend reports none. Two device lists name the same GPU when the ids
  // match, whatever order each enumerates in.
  std::string device_id;
};

// Why a backend contributes no device: a module ggml does not load, with the
// loader's reason; a backend that registered no device; as module
// "backend_dir", a directory ggml can load no module from; or, as module
// "CPU", no CPU backend at all, which host creation refuses.
struct GgmlBackendIssue {
  std::string module;
  std::string reason;
};

struct GgmlBackendReport {
  // The directory backend modules loaded from; empty when ggml links its
  // backends.
  std::string backend_dir;
  // ggml built with GGML_BACKEND_DL.
  bool dynamic = false;
  // In registry order.
  std::vector<GgmlDeviceInfo> devices;
  std::vector<GgmlBackendIssue> issues;
  // ggml's warnings and errors while it registered the backends, such as why
  // one found no device; ggml does not say which backend logged a line.
  std::string log;
};

// Reports the devices ggml's backends registered and why any backend
// registered none. Backends load once per process: the first call here or
// host that registers a backend picks the module directory, with the
// backend_dir rules, and later calls report that load. A static build's CPU
// host never registers the backends ggml links, but the report does, so it
// starts a linked GPU runtime. Needs no host, and still reports when no CPU
// backend loaded; `log` misses what linked backends logged if something used
// ggml's registry first. The first call or host that loads installs a logger
// that passes every line on to the logger set before it and stays installed;
// ggml keeps its logger without a lock, so no other thread should log through
// ggml during that first load. A logger an embedding sets later replaces it,
// and later loads then record no `log`.
GgmlBackendReport ggml_backend_report(std::string_view backend_dir);

// The running executable, absolute, whose directory an empty backend_dir
// loads the modules from unless ggml was built with GGML_BACKEND_DIR. Empty on
// platforms other than Linux and macOS.
std::string ggml_executable_path();

// Sets options' device, device_index and gpu_backend from a device name:
// "cpu"; "gpu" or "gpu:<n>" for the n-th Gpu or IntegratedGpu device of any
// backend; or "<backend>" or "<backend>:<n>" for that backend's n-th, as
// GgmlDeviceInfo::id names them (cuda:0, rocm:1, ...), where <backend> is
// any name without ':'. Returns whether the name gives an index. Throws
// std::invalid_argument on a malformed name; creating a host refuses a
// backend without that device.
bool set_ggml_device(GgmlEngineOptions& options, std::string_view name);

class GgmlEngineContext;
struct GgmlKvCache;

class GgmlEngineHost final : public EngineHost {
 public:
  static std::unique_ptr<GgmlEngineHost> create(GgmlEngineOptions options = {});

  ~GgmlEngineHost() override;

  const std::string& name() const override;
  const std::string& device_name() const override;
  ScalarType default_kv_dtype() const override;

  std::unique_ptr<EngineContext> create_context(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package) override;

  // Accepts kCacheKeyOption, resolved through CacheRegistry::global(). Contexts
  // bound to one cache share its sequences: the caller must serialize them.
  std::unique_ptr<EngineContext> create_context_with_options(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& options) override;

  void validate_execution_policy(
      const EngineExecutionPolicy& policy,
      std::optional<ScalarType> offgraph_kv_dtype) const override;
  std::unique_ptr<EngineContext> create_context_with_policy(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& bindings,
      const EngineExecutionPolicy& policy) override;

  // Rows in the memory of the device this host's contexts run on. An output
  // writes at most 2^32 - 1 values into one per execute, on every device.
  std::shared_ptr<RowsBuffer> create_rows_buffer(
      ScalarType dtype,
      int64_t rows,
      int64_t row_elements) override;
  void copy_rows(
      const RowsBuffer& from,
      RowRange rows,
      RowsBuffer& to,
      int64_t first_row) override;

  // Shares constants another context of this host exported: a candidate whose
  // local constant has the source's metadata and package bytes, and whose
  // bindings would load exactly what the source holds (not, for example,
  // under another dequantization option), uses the source's tensor; the
  // others load from `package`, or throw under SharePolicy::kRequired.
  std::unique_ptr<EngineContext> create_context_sharing_constants(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& options,
      SharedConstantCandidates candidates) override;
  std::unique_ptr<EngineContext> create_context_sharing_constants_with_policy(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& options,
      SharedConstantCandidates candidates,
      const EngineExecutionPolicy& policy) override;

  std::unique_ptr<GgmlEngineContext> create_ggml_context(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& options = {});

 private:
  std::unique_ptr<GgmlEngineContext> create_ggml_context_impl(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& bindings,
      const EngineExecutionPolicy& policy);

  struct Impl;

  explicit GgmlEngineHost(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

class GgmlEngineContext final : public EngineContext {
 public:
  ~GgmlEngineContext() override;

  // Lends constants that are self-contained, a plain or packed (GGUF) tensor,
  // and that this context loaded itself; one whose values depend on other
  // constants, such as an AffineGroup weight and its scales, is refused, and
  // one used from another context's storage is lent only by that context.
  std::shared_ptr<const SharedConstants> export_constants(
      const std::vector<std::string>& data_keys) const override;
  std::vector<std::string> shared_constant_keys() const override;

  size_t materialized_constant_bytes() const;
  // The CPU threads its executables' CPU backends run on, from the host's
  // options and the context's execution policy; 0: ggml's default.
  int cpu_threads() const;
  // Bytes of the distinct constants bound to another context's storage
  // rather than loaded; materialized_constant_bytes() excludes them.
  size_t deduped_constant_bytes() const;
  // Constant bytes copied onto the heap on their way into ggml buffers, rather
  // than read in place from the package.
  size_t heap_copied_constant_bytes() const;
  // Bytes of constants a CPU context binds in place in a mapped package, its
  // own or the base an import reads, where its tensors read them, rather than
  // loads into its own buffers;
  // materialized_constant_bytes() excludes them.
  size_t in_place_constant_bytes() const;
  // Bytes of F32 KV caches stored in F16 (see f32_gpu_kv_cache_for_testing).
  size_t f16_kv_cache_bytes() const;
  // Bytes of the off-graph KV cache storage the context binds, as allocated
  // so far; 0 when it binds none.
  size_t offgraph_kv_cache_bytes() const;
  // Bytes of the compute buffers every executable of the context shares, and
  // how often they grew: once per method whose worst case needs more room.
  size_t compute_buffer_bytes() const;
  size_t compute_buffer_allocations() const;

 private:
  friend class GgmlEngineHost;

  struct Impl;

  GgmlEngineContext(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      GgmlEngineOptions options,
      std::shared_ptr<executorch::extension::llm::cache::Cache> cache,
      GgmlKvCache kv_cache,
      const void* host);
  void share_constants(const SharedConstantCandidates& candidates);

  std::unique_ptr<EngineExecutable> compile_method(
      const Method& method) override;

  void print_memory(const std::string& when) const;

  std::unique_ptr<Impl> impl_;
};

} // namespace ptn
