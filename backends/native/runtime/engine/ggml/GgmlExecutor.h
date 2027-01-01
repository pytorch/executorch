// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ggml-backend.h>
#include <ggml-cpp.h>

#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlCache.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/backends/native/runtime/graph/TensorMeta.h>

namespace ptn {

struct Method;
class Package;

// Whether a GPU host can take `device`: a Gpu or IntegratedGpu device.
bool is_ggml_gpu_device(ggml_backend_dev_t device);

// Returns the options.device_index-th device in ggml's registry that a GPU host
// can take, counting only options.gpu_backend's devices when it names one.
// Throws if ggml's backends register no such device.
ggml_backend_dev_t select_ggml_gpu_device(const GgmlEngineOptions& options);

// The compute device: a ggml meta device over ET_NATIVE_META_GPUS when set
// (tensor-parallel spike), else select_ggml_gpu_device.
ggml_backend_dev_t select_ggml_compute_device(const GgmlEngineOptions& options);

// `text` with ASCII letters lowercased, as device ids spell backend names.
std::string ascii_lowercase(std::string_view text);

// A device in ggml's registry, as device numbering sees it.
struct GgmlRegistryDevice {
  // Its backend's registry name; empty unless `gpu`.
  std::string backend;
  // Whether a GPU host can take it.
  bool gpu = false;
  // Whether it is a CPU device; a CPU host takes the first.
  bool cpu = false;
};

// A device a GPU host can take, numbered as hosts and the backend report
// number it.
struct GgmlGpuNumber {
  // Its position in ggml's registry.
  size_t registry_index = 0;
  // Its backend's registry name.
  std::string backend;
  // Among every backend's GPU devices: GgmlDeviceInfo::gpu_index.
  int gpu_index = 0;
  // Among its backend's GPU devices.
  int backend_index = 0;
  // GgmlDeviceInfo::id: "<backend lowercased>:<backend_index>".
  std::string id;
};

// Numbers the GPU devices among `devices`, given in registry order.
std::vector<GgmlGpuNumber> number_ggml_gpus(
    const std::vector<GgmlRegistryDevice>& devices);

// The devices of ggml's registry, in order.
std::vector<GgmlRegistryDevice> ggml_registry_devices();

// The GPU devices of ggml's registry, numbered.
std::vector<GgmlGpuNumber> ggml_gpu_numbers();

// GgmlDeviceInfo::id of each of `devices`, given in registry order: a GPU's
// id, "cpu" for the first CPU device, the one a CPU host opens, and empty for
// the rest.
std::vector<std::string> ggml_device_ids(
    const std::vector<GgmlRegistryDevice>& devices);

// The device_index-th of `gpus` that `gpu_backend` (in any case) registered,
// or of all of them when it is empty; none when there is none.
std::optional<GgmlGpuNumber> find_ggml_gpu(
    const std::vector<GgmlGpuNumber>& gpus,
    std::string_view gpu_backend,
    int device_index);

// Why ggml's backends registered no device, "module: reason" joined by "; ",
// then what ggml logged while registering them; empty when nothing failed.
std::string ggml_backend_issue_summary();

struct GgmlLoadPlan;

namespace ggml_detail {
struct GraphInstance;
} // namespace ggml_detail

// Storage the executables of one context share. `keys` are the data keys that
// any method of its program writes; `storage` holds each one's buffer. Program
// validation has already required every binding of a key to have the same
// metadata. `constants` holds the device tensors of immutable constants, keyed
// by their load plans: the package bytes they load, where, and every transform
// that decides their device bytes; and of results computed once from them,
// keyed by their op chain. The context owns `storage` from the first successful
// compile that binds each key, so releasing executables keeps its value; a
// constant lives while an executable holds it.
struct GgmlContextState {
  // The GgmlEngineHost that created the context, whose rows buffers its
  // executables bind.
  const void* host = nullptr;
  struct Constant {
    std::weak_ptr<ggml_tensor> tensor;
    // How the tensor was loaded, which every later binder must match.
    std::shared_ptr<const GgmlLoadPlan> plan;
    // The metadata of the binding that loaded it, and whether its device
    // values depend on other constants (row scales, a folded scale).
    TensorMeta meta;
    bool derived = false;
  };

  std::unordered_set<std::string> keys;
  std::unordered_map<std::string, std::shared_ptr<ggml_tensor>> storage;
  // Every method of the program, which a key's storage type must suit.
  std::vector<const Method*> methods;
  std::unordered_map<std::string, Constant> constants;
  // A constant another context loaded and lends: its device tensor, how it
  // was loaded, and its metadata.
  struct Lent {
    std::shared_ptr<ggml_tensor> tensor;
    std::shared_ptr<const GgmlLoadPlan> plan;
    TensorMeta meta;
  };
  // Constants proven identical, in metadata and package bytes, to a constant
  // another context lends, by the owner key of the data key they replace. A
  // binding uses the lent tensor only if it would load exactly what its plan
  // recorded; otherwise it loads its own, or throws when `share_required`.
  // The context holds the tensor until a compile that loads it another way
  // succeeds, then only watches it: a later binding that matches still uses
  // it while its source holds it.
  struct Borrowed {
    std::shared_ptr<ggml_tensor> held;
    std::weak_ptr<ggml_tensor> tensor;
    std::shared_ptr<const GgmlLoadPlan> plan;
  };
  std::unordered_map<std::string, Borrowed> borrowed;
  bool share_required = false;
  // The data keys bound to lent tensors, and the distinct bytes they reuse,
  // since the context was created.
  std::set<std::string> shared_keys;
  std::unordered_set<const ggml_tensor*> deduped;
  size_t deduped_bytes = 0;
  // Bytes of the constants compiles bound in place in a mapped package.
  size_t in_place_bytes = 0;

  // The backends every executable of the context runs on, and the one
  // scheduler whose compute buffers all their graphs allocate from. Each
  // compile reserves the buffers for its method's worst-case graph, which
  // `reserved` keeps for the scheduler's next growth.
  std::vector<ggml_backend_ptr> backends;
  ggml_backend_t primary_backend = nullptr;
  ggml_backend_sched_ptr scheduler;
  size_t scheduler_size = 0;
  std::vector<std::weak_ptr<const ggml_detail::GraphInstance>> reserved;
  // The graph the scheduler holds an allocation for, or null.
  const ggml_cgraph* allocated = nullptr;
  // Bytes of the scheduler's compute buffers, the most they have held, and
  // how often they grew.
  size_t compute_buffer_bytes = 0;
  size_t compute_buffer_peak_bytes = 0;
  size_t compute_buffer_allocations = 0;
};

// Rows a GgmlEngineHost keeps in its device's memory, as one [row_elements,
// rows] tensor.
struct GgmlRowsBuffer final : RowsBuffer {
  explicit GgmlRowsBuffer(const void* host) : RowsBuffer(host) {}

  ggml_context_ptr context;
  ggml_backend_buffer_ptr buffer;
  ggml_tensor* tensor = nullptr;
  int64_t rows = 0;
  int64_t row_elements = 0;
};

// Throws std::invalid_argument for a dtype other than Float, a nonpositive
// extent or more rows than int32 indices reach.
std::shared_ptr<GgmlRowsBuffer> make_ggml_rows_buffer(
    const void* host,
    ggml_backend_dev_t device,
    ScalarType dtype,
    int64_t rows,
    int64_t row_elements);

// Copies `rows` of `from` into `to` from row `first_row`, buffer to buffer on
// their device. Throws std::invalid_argument for buffers of another host or
// width, or overlapping rows of one buffer, and std::out_of_range for rows
// outside either.
void copy_ggml_rows(
    const void* host,
    const RowsBuffer& from,
    RowRange rows,
    RowsBuffer& to,
    int64_t first_row);

// Constants a context lends, by the data key the exporter named, and the
// package they loaded from, whose bytes a borrower's must equal; `host`
// identifies the GgmlEngineHost whose contexts may share them.
struct GgmlSharedConstants final : SharedConstants {
  explicit GgmlSharedConstants(const void* host) : SharedConstants(host) {}

  std::shared_ptr<const Package> package;
  std::unordered_map<std::string, GgmlContextState::Lent> constants;
};

// The constants of `state` that `data_keys` of `package` name, as live
// executables loaded them, with the metadata of the binding that loaded each,
// lent under the identity of `state`'s host.
// Throws std::invalid_argument for a key the package lacks, one no live
// executable of `state` loaded (unread, released, or used from another
// context's storage, which only that context lends), one loaded more than one
// way, or one whose device values depend on other constants, such as an
// AffineGroup weight and its scales or a weight a batch norm scales.
std::shared_ptr<const GgmlSharedConstants> export_ggml_constants(
    const GgmlContextState& state,
    std::shared_ptr<const Package> package,
    const std::vector<std::string>& data_keys);

// Why the constant `local_key` of `package` cannot use the lent `source_key`:
// it is not lent, absent, written or unread by every method of `methods` (a
// binding no node uses is never loaded), of other metadata in one, or of
// other bytes. Empty when it is identical. Bytes are compared in place where
// both packages map them; a package read through file I/O copies each tensor
// whole first. An `imported` candidate compares no bytes: it must be a bound
// import of the source's own constant.
std::string unshareable_constant(
    const GgmlSharedConstants& shared,
    const std::string& source_key,
    const Package& package,
    const std::vector<const Method*>& methods,
    const std::string& local_key,
    bool imported);

// `kv_cache`, which must outlive the executable, serves the method's
// kvcache::update_and_attend calls; a method with such calls and no cache
// does not compile.
std::unique_ptr<EngineExecutable> make_ggml_executable(
    const Method& method,
    const Package& package,
    const GgmlEngineOptions& options,
    size_t* materialized_constant_bytes,
    size_t* heap_copied_constant_bytes,
    size_t* f16_kv_cache_bytes,
    GgmlContextState& state,
    GgmlKvCache kv_cache = {});

} // namespace ptn
