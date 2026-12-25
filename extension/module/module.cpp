/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/module/module.h>

#include <cstring>
#include <functional>

#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/data_loader/mmap_data_loader.h>
#include <executorch/extension/flat_tensor/flat_tensor_data_map.h>
#include <executorch/extension/memory_allocator/malloc_memory_allocator.h>
#include <executorch/extension/module/ptn_module.h>
#include <executorch/extension/named_data_map/merged_data_map.h>
#include <executorch/runtime/core/device_memory_buffer.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/platform/runtime.h>

namespace executorch {
namespace extension {
namespace ET_MODULE_NAMESPACE {

using ET_MERGED_DATA_MAP_NAMESPACE::MergedDataMap;
using ET_RUNTIME_NAMESPACE::Kernel;
using ET_RUNTIME_NAMESPACE::MethodMeta;
using ET_RUNTIME_NAMESPACE::Program;

namespace {
runtime::Result<bool> is_ptn_source(runtime::DataLoader& loader) {
  auto size = loader.size();
  if (!size.ok()) {
    return size.error();
  }
  if (*size < 2) {
    return false;
  }
  // DataLoader requires a segment kind; this prefix belongs to the top-level
  // program artifact.
  auto head = loader.load(
      /*offset=*/0,
      /*size=*/2,
      runtime::DataLoader::SegmentInfo(
          runtime::DataLoader::SegmentInfo::Type::Program));
  if (!head.ok()) {
    return head.error();
  }
  auto data = head->data_safe();
  if (!data.ok()) {
    return data.error();
  }
  if (head->size() < 2 || *data == nullptr) {
    return runtime::Error::InvalidProgram;
  }
  const auto* bytes = static_cast<const uint8_t*>(*data);
  // PTN packages are ZIP archives, whose signatures begin with "PK". The PTN
  // provider performs full package validation after this routing check.
  return bytes[0] == 'P' && bytes[1] == 'K';
}

// Returns true if a run may reuse the planned memory of this tensor input for
// other values. It may not if the input is also an output, for example a state
// that the method updates in place and that carries over to the next run.
bool is_input_memory_reused(const Method& method, size_t input_index) {
  const auto meta = method.method_meta().input_tensor_meta(input_index);
  if (!meta.ok() || !meta->is_memory_planned()) {
    return false;
  }
  const auto* input = &method.get_input(input_index);
  for (size_t i = 0; i < method.outputs_size(); ++i) {
    if (&method.get_output(i) == input) {
      return false;
    }
  }
  return true;
}

runtime::Result<std::unique_ptr<runtime::DataLoader>> make_data_loader(
    const std::string& file_path,
    Module::LoadMode mode) {
  std::unique_ptr<runtime::DataLoader> data_loader;
  switch (mode) {
    case Module::LoadMode::File: {
      auto res = FileDataLoader::from(file_path.c_str());
      if (!res.ok()) {
        return res.error();
      }
      data_loader = std::make_unique<std::remove_reference_t<decltype(*res)>>(
          std::move(*res));
      break;
    }
    case Module::LoadMode::Mmap: {
      auto res_mmap = MmapDataLoader::from(
          file_path.c_str(), MmapDataLoader::MlockConfig::NoMlock);
      if (!res_mmap.ok()) {
        return res_mmap.error();
      }
      data_loader =
          std::make_unique<std::remove_reference_t<decltype(*res_mmap)>>(
              std::move(*res_mmap));
      break;
    }
    case Module::LoadMode::MmapUseMlock: {
      auto res_mlock = MmapDataLoader::from(file_path.c_str());
      if (!res_mlock.ok()) {
        return res_mlock.error();
      }
      data_loader =
          std::make_unique<std::remove_reference_t<decltype(*res_mlock)>>(
              std::move(*res_mlock));
      break;
    }
    case Module::LoadMode::MmapUseMlockIgnoreErrors: {
      auto res_mlock_ignore = MmapDataLoader::from(
          file_path.c_str(), MmapDataLoader::MlockConfig::UseMlockIgnoreErrors);
      if (!res_mlock_ignore.ok()) {
        return res_mlock_ignore.error();
      }
      data_loader = std::make_unique<
          std::remove_reference_t<decltype(*res_mlock_ignore)>>(
          std::move(*res_mlock_ignore));
      break;
    }
    case Module::LoadMode::MmapUseMadvise: {
      auto res_madvise = MmapDataLoader::from(
          file_path.c_str(), MmapDataLoader::MlockConfig::UseMadvise);
      if (!res_madvise.ok()) {
        return res_madvise.error();
      }
      data_loader =
          std::make_unique<std::remove_reference_t<decltype(*res_madvise)>>(
              std::move(*res_madvise));
      break;
    }
  }
  return data_loader;
}
} // namespace

Module::Module(
    const std::string& file_path,
    const LoadMode load_mode,
    std::unique_ptr<runtime::EventTracer> event_tracer,
    std::unique_ptr<runtime::MemoryAllocator> memory_allocator,
    std::unique_ptr<runtime::MemoryAllocator> temp_allocator,
    bool share_memory_arenas)
    : file_path_(file_path),
      load_mode_(load_mode),
      memory_allocator_(
          memory_allocator ? std::move(memory_allocator)
                           : std::make_unique<MallocMemoryAllocator>()),
      temp_allocator_(
          temp_allocator ? std::move(temp_allocator)
                         : std::make_unique<MallocMemoryAllocator>()),
      event_tracer_(std::move(event_tracer)),
      share_memory_arenas_(share_memory_arenas) {
  runtime::runtime_init();
}

Module::Module(
    const std::string& file_path,
    const std::string& data_map_path,
    const LoadMode load_mode,
    std::unique_ptr<runtime::EventTracer> event_tracer,
    std::unique_ptr<runtime::MemoryAllocator> memory_allocator,
    std::unique_ptr<runtime::MemoryAllocator> temp_allocator,
    bool share_memory_arenas)
    : file_path_(file_path),
      load_mode_(load_mode),
      memory_allocator_(
          memory_allocator ? std::move(memory_allocator)
                           : std::make_unique<MallocMemoryAllocator>()),
      temp_allocator_(
          temp_allocator ? std::move(temp_allocator)
                         : std::make_unique<MallocMemoryAllocator>()),
      event_tracer_(std::move(event_tracer)),
      share_memory_arenas_(share_memory_arenas) {
  if (!data_map_path.empty()) {
    data_files_.push_back(data_map_path);
  }
  runtime::runtime_init();
}

Module::Module(
    const std::string& file_path,
    std::vector<std::string> data_files,
    const LoadMode load_mode,
    std::unique_ptr<runtime::EventTracer> event_tracer,
    std::unique_ptr<runtime::MemoryAllocator> memory_allocator,
    std::unique_ptr<runtime::MemoryAllocator> temp_allocator,
    bool share_memory_arenas)
    : file_path_(file_path),
      data_files_(std::move(data_files)),
      load_mode_(load_mode),
      memory_allocator_(
          memory_allocator ? std::move(memory_allocator)
                           : std::make_unique<MallocMemoryAllocator>()),
      temp_allocator_(
          temp_allocator ? std::move(temp_allocator)
                         : std::make_unique<MallocMemoryAllocator>()),
      event_tracer_(std::move(event_tracer)),
      share_memory_arenas_(share_memory_arenas) {
  runtime::runtime_init();
}

Module::Module(
    std::unique_ptr<runtime::DataLoader> data_loader,
    std::unique_ptr<runtime::MemoryAllocator> memory_allocator,
    std::unique_ptr<runtime::MemoryAllocator> temp_allocator,
    std::unique_ptr<runtime::EventTracer> event_tracer,
    std::unique_ptr<runtime::DataLoader> data_map_loader,
    bool share_memory_arenas)
    : data_loader_(std::move(data_loader)),
      memory_allocator_(
          memory_allocator ? std::move(memory_allocator)
                           : std::make_unique<MallocMemoryAllocator>()),
      temp_allocator_(
          temp_allocator ? std::move(temp_allocator)
                         : std::make_unique<MallocMemoryAllocator>()),
      event_tracer_(std::move(event_tracer)),
      share_memory_arenas_(share_memory_arenas) {
  if (data_map_loader) {
    data_map_loaders_.push_back(std::move(data_map_loader));
  }
  runtime::runtime_init();
}

Module::Module(
    std::shared_ptr<Program> program,
    std::unique_ptr<runtime::MemoryAllocator> memory_allocator,
    std::unique_ptr<runtime::MemoryAllocator> temp_allocator,
    std::unique_ptr<runtime::EventTracer> event_tracer,
    std::unique_ptr<runtime::DataLoader> data_map_loader,
    bool share_memory_arenas)
    : program_(std::move(program)),
      memory_allocator_(
          memory_allocator ? std::move(memory_allocator)
                           : std::make_unique<MallocMemoryAllocator>()),
      temp_allocator_(
          temp_allocator ? std::move(temp_allocator)
                         : std::make_unique<MallocMemoryAllocator>()),
      event_tracer_(std::move(event_tracer)),
      share_memory_arenas_(share_memory_arenas) {
  if (data_map_loader) {
    data_map_loaders_.push_back(std::move(data_map_loader));
  }
  runtime::runtime_init();
}

runtime::Error Module::load(const Program::Verification verification) {
  return load_internal(verification);
}

runtime::Error Module::load(
    const LoadBackendOptionsMap& backend_options,
    const Program::Verification verification) {
  if (ptn_ && backend_options.size() != 0) {
    return runtime::Error::NotSupported;
  }
  // load_internal does not read backend options, so run it first; on
  // failure we skip the deep-copy work entirely and leave the prior
  // installed options (if any) in place.
  ET_CHECK_OK_OR_RETURN_ERROR(
      load_internal(verification, backend_options.size() != 0));

  // Deep-copy the input into local storage so the Module owns the
  // BackendOption arrays for the lifetime of any methods loaded with
  // these options. Build BOTH the storage and the map in locals so any
  // mid-loop failure (or exception from emplace) leaves the prior
  // installed state untouched -- the two members are only committed
  // together at the end on full success.
  //
  // local_storage is reserve()'d up front, so emplace_back() never
  // reallocates the outer buffer and the inner vectors keep stable
  // addresses while we build local_map. The final move of
  // local_storage into backend_options_storage_ uses std::vector's
  // O(1) buffer transfer, so the heap buffers that local_map's spans
  // point into remain valid after the move; the static_assert documents
  // the inner-vector property we rely on for that span stability.
  static_assert(
      std::is_nothrow_move_constructible_v<std::vector<runtime::BackendOption>>,
      "Moving local_storage must not move-construct the inner vectors; "
      "local_map's spans reference their heap buffers.");

  std::vector<std::vector<runtime::BackendOption>> local_storage;
  local_storage.reserve(backend_options.size());
  LoadBackendOptionsMap local_map;
  for (size_t i = 0; i < backend_options.size(); ++i) {
    const auto entry = backend_options.entry_at(i);
    local_storage.emplace_back(entry.options.begin(), entry.options.end());
    auto& owned = local_storage.back();
    // The input map was already valid, so set_options should not fail
    // here; assert it loudly rather than leaving partial state behind.
    ET_CHECK_OK_OR_RETURN_ERROR(local_map.set_options(
        entry.backend_id,
        runtime::Span<runtime::BackendOption>(owned.data(), owned.size())));
  }

  // Single commit point: both members updated together.
  backend_options_storage_ = std::move(local_storage);
  backend_options_map_ = std::move(local_map);

  return runtime::Error::Ok;
}

runtime::Error Module::load_internal(
    const Program::Verification verification,
    bool has_backend_options) {
  // Not is_loaded(), which a subclass can override: a second load would
  // either find no loader or replace the program that loaded methods use.
  if (!program_ && !ptn_) {
    // Open the file on every attempt, so a failed attempt leaves it closed and
    // a retry reads it as it is now.
    std::unique_ptr<runtime::DataLoader> file_loader;
    if (!data_loader_) {
      auto data_loader_result = make_data_loader(file_path_, load_mode_);
      if (!data_loader_result.ok()) {
        return data_loader_result.error();
      }
      file_loader = std::move(*data_loader_result);
    }
    runtime::DataLoader& loader = file_loader ? *file_loader : *data_loader_;
    auto ptn_detection_result = is_ptn_source(loader);
    if (!ptn_detection_result.ok()) {
      return ptn_detection_result.error();
    }
    if (*ptn_detection_result) {
      if (load_mode_ != LoadMode::File && load_mode_ != LoadMode::Mmap) {
        return runtime::Error::NotSupported;
      }
      if (has_backend_options) {
        return runtime::Error::NotSupported;
      }
      if (!data_files_.empty() || !data_map_loaders_.empty()) {
        return runtime::Error::InvalidArgument;
      }
      const ET_PTN_MODULE_NAMESPACE::internal::PtnSource source =
          file_path_.empty()
          ? ET_PTN_MODULE_NAMESPACE::internal::PtnSource(
                std::ref(*data_loader_))
          : ET_PTN_MODULE_NAMESPACE::internal::PtnSource(
                ET_PTN_MODULE_NAMESPACE::internal::PtnFileSource{
                    file_path_,
                    load_mode_ == LoadMode::Mmap
                        ? ET_PTN_MODULE_NAMESPACE::internal::PtnFileSource::
                              Mode::Mmap
                        : ET_PTN_MODULE_NAMESPACE::internal::PtnFileSource::
                              Mode::Read});
      auto ptn_load_result =
          ET_PTN_MODULE_NAMESPACE::load_ptn(source, verification);
      if (!ptn_load_result.ok()) {
        return ptn_load_result.error();
      }
      ptn_ = std::move(*ptn_load_result);
      return runtime::Error::Ok;
    }
    auto res_program = Program::load(&loader, verification);
    if (!res_program.ok()) {
      return res_program.error();
    }
    // The program reads from its loader, so it owns the loader. A pair deletes
    // the program first. It is allocated before it takes the loader, so a
    // failed allocation leaves the loader for a retry.
    auto program_and_loader = std::make_shared<
        std::pair<std::unique_ptr<runtime::DataLoader>, Program>>(
        nullptr, std::move(*res_program));
    // Only after the program loads, so a failed attempt keeps no data maps
    // that a retry would reuse after the files change.
    ET_CHECK_OK_OR_RETURN_ERROR(load_data_maps());
    program_and_loader->first =
        std::move(file_loader ? file_loader : data_loader_);
    program_ = std::shared_ptr<Program>(
        program_and_loader, &program_and_loader->second);
  }
  // A Module made from a shared program starts with its program set, so its
  // data maps load here.
  return load_data_maps();
}

runtime::Error Module::load_data_maps() {
  if (merged_data_map_ || (data_files_.empty() && data_map_loaders_.empty())) {
    return runtime::Error::Ok;
  }
  std::vector<std::unique_ptr<runtime::DataLoader>> file_loaders;
  file_loaders.reserve(data_files_.size());
  for (const auto& data_file : data_files_) {
    auto data_map_loader_result = make_data_loader(data_file, load_mode_);
    if (!data_map_loader_result.ok()) {
      return data_map_loader_result.error();
    }
    file_loaders.push_back(std::move(*data_map_loader_result));
  }
  std::vector<std::unique_ptr<NamedDataMap>> named_data_maps;
  std::vector<const NamedDataMap*> raw_data_maps;
  for (const auto* loaders : {&data_map_loaders_, &file_loaders}) {
    for (const auto& loader : *loaders) {
      auto res_flat_tensor = FlatTensorDataMap::load(loader.get());
      if (!res_flat_tensor.ok()) {
        return res_flat_tensor.error();
      }
      named_data_maps.push_back(
          std::make_unique<std::remove_reference_t<decltype(*res_flat_tensor)>>(
              std::move(*res_flat_tensor)));
      raw_data_maps.push_back(named_data_maps.back().get());
    }
  }
  auto res_merged = MergedDataMap::load(runtime::Span<const NamedDataMap*>(
      raw_data_maps.data(), raw_data_maps.size()));
  if (!res_merged.ok()) {
    return res_merged.error();
  }
  // Allocate everything first, so the members change only when nothing can
  // throw.
  auto merged_data_map =
      std::make_unique<std::remove_reference_t<decltype(*res_merged)>>(
          std::move(*res_merged));
  data_map_loaders_.reserve(data_map_loaders_.size() + file_loaders.size());
  for (auto& file_loader : file_loaders) {
    data_map_loaders_.push_back(std::move(file_loader));
  }
  named_data_maps_ = std::move(named_data_maps);
  merged_data_map_ = std::move(merged_data_map);
  return runtime::Error::Ok;
}

runtime::Result<size_t> Module::num_methods() {
  ET_CHECK_OK_OR_RETURN_ERROR(load());
  if (ptn_) {
    return ptn_->num_methods();
  }
  return program_->num_methods();
}

runtime::Result<std::unordered_set<std::string>> Module::method_names() {
  ET_CHECK_OK_OR_RETURN_ERROR(load());
  if (ptn_) {
    return ptn_->method_names();
  }
  const auto method_count = program_->num_methods();
  std::unordered_set<std::string> result;
  result.reserve(method_count);

  for (auto index = 0; index < method_count; ++index) {
    result.emplace(program_->get_method_name(index).get());
  }
  return result;
}

std::unique_ptr<Module::PlannedMemory> Module::make_planned_memory(
    const std::vector<size_t>& buffer_sizes) {
  auto planned = std::make_unique<PlannedMemory>();
  planned->planned_buffers.reserve(buffer_sizes.size());
  planned->planned_spans.reserve(buffer_sizes.size());
  for (size_t size : buffer_sizes) {
    planned->planned_buffers.emplace_back(size);
    planned->planned_spans.emplace_back(
        planned->planned_buffers.back().data(), size);
  }
  planned->planned_memory =
      std::make_unique<runtime::HierarchicalAllocator>(runtime::Span(
          planned->planned_spans.data(), planned->planned_spans.size()));
  return planned;
}

std::unique_ptr<Module::PlannedMemory>
Module::make_planned_memory_with_shared_arenas(
    const std::vector<size_t>& buffer_sizes,
    std::vector<std::vector<uint8_t>>& shared_arenas) {
  auto planned = std::make_unique<PlannedMemory>();
  planned->planned_buffers.reserve(buffer_sizes.size());
  planned->planned_spans.reserve(buffer_sizes.size());
  for (size_t i = 0; i < buffer_sizes.size(); i++) {
    if (i < shared_arenas.size()) {
      planned->planned_buffers.emplace_back();
      planned->planned_spans.emplace_back(
          shared_arenas[i].data(), shared_arenas[i].size());
    } else {
      planned->planned_buffers.emplace_back(buffer_sizes[i]);
      planned->planned_spans.emplace_back(
          planned->planned_buffers.back().data(), buffer_sizes[i]);
    }
  }
  planned->planned_memory =
      std::make_unique<runtime::HierarchicalAllocator>(runtime::Span(
          planned->planned_spans.data(), planned->planned_spans.size()));
  return planned;
}

runtime::Result<std::unique_ptr<Module::PlannedMemory>>
Module::make_planned_memory_with_devices(
    const ET_RUNTIME_NAMESPACE::MethodMeta& method_meta) {
  auto planned = std::make_unique<PlannedMemory>();
  const size_t num_buffers = method_meta.num_memory_planned_buffers();
  planned->planned_buffers.reserve(num_buffers);
  planned->planned_spans.reserve(num_buffers);
  planned->device_buffers.reserve(num_buffers);
  planned->planned_devices.reserve(num_buffers);

  for (size_t i = 0; i < num_buffers; ++i) {
    auto size = method_meta.memory_planned_buffer_size(i);
    ET_CHECK_OK_OR_RETURN_ERROR(
        size.error(), "Failed to get buffer size for index %zu", i);
    auto device = method_meta.memory_planned_buffer_device(i);
    ET_CHECK_OK_OR_RETURN_ERROR(
        device.error(), "Failed to get buffer device for index %zu", i);
    planned->planned_devices.push_back(device.get());

    if (device->is_cpu()) {
      planned->planned_buffers.emplace_back(size.get());
      planned->planned_spans.emplace_back(
          planned->planned_buffers.back().data(), size.get());
    } else {
      // Allocate device memory via DeviceAllocator and store the RAII buffer.
      planned->planned_buffers.emplace_back(); // empty CPU placeholder
      // Whether a device allocator exists, and whether the device has room,
      // are properties of the machine rather than of the program, so report
      // them to the caller instead of aborting the process.
      auto dmb = runtime::DeviceMemoryBuffer::create(
          size.get(), device->type(), device->index());
      ET_CHECK_OK_OR_RETURN_ERROR(
          dmb.error(),
          "Failed to allocate device memory for buffer %zu (device_type=%d, device_index=%d)",
          i,
          static_cast<int>(device->type()),
          static_cast<int>(device->index()));
      planned->planned_spans.emplace_back(dmb->as_span());
      planned->device_buffers.push_back(std::move(dmb.get()));
    }
  }

  // HierarchicalAllocator owns the per-buffer Device metadata so the
  // MemoryManager can later expose it via planned_buffer_devices().
  planned->planned_memory = std::make_unique<runtime::HierarchicalAllocator>(
      runtime::Span<runtime::Span<uint8_t>>(
          planned->planned_spans.data(), planned->planned_spans.size()),
      runtime::Span<const runtime::etensor::Device>(
          planned->planned_devices.data(), planned->planned_devices.size()));
  return planned;
}

runtime::Result<std::vector<size_t>> Module::get_mem_planned_buffer_sizes(
    const std::string& method_name) {
  ET_CHECK_OK_OR_RETURN_ERROR(load());
  if (ptn_) {
    return runtime::Error::NotSupported;
  }
  auto meta_res = program_->method_meta(method_name.c_str());
  ET_CHECK_OK_OR_RETURN_ERROR(meta_res.error());
  auto meta = meta_res.get();
  std::vector<size_t> sizes;
  sizes.reserve(meta.num_memory_planned_buffers());
  for (size_t i = 0; i < meta.num_memory_planned_buffers(); i++) {
    auto size = meta.memory_planned_buffer_size(i);
    ET_CHECK_OK_OR_RETURN_ERROR(size.error());
    sizes.push_back(size.get());
  }
  return sizes;
}

runtime::Result<std::vector<size_t>>
Module::get_max_mem_planned_buffer_sizes() {
  std::vector<size_t> result;
  auto method_names_res = method_names();
  ET_CHECK_OK_OR_RETURN_ERROR(method_names_res.error());
  for (const auto& name : method_names_res.get()) {
    auto sizes_res = get_mem_planned_buffer_sizes(name);
    ET_CHECK_OK_OR_RETURN_ERROR(sizes_res.error());
    auto& sizes = sizes_res.get();
    if (sizes.size() > result.size()) {
      result.resize(sizes.size(), 0);
    }
    for (size_t i = 0; i < sizes.size(); i++) {
      if (sizes[i] > result[i]) {
        result[i] = sizes[i];
      }
    }
  }
  return result;
}

runtime::Error Module::load_method(
    const std::string& method_name,
    runtime::HierarchicalAllocator* planned_memory,
    torch::executor::EventTracer* event_tracer,
    const LoadBackendOptionsMap* backend_options,
    std::vector<Kernel> kernel_registry) {
  if (!is_method_loaded(method_name)) {
    ET_CHECK_OK_OR_RETURN_ERROR(load());
    if (ptn_) {
      if (planned_memory != nullptr || event_tracer != nullptr ||
          (backend_options != nullptr && backend_options->size() != 0) ||
          !kernel_registry.empty()) {
        return runtime::Error::NotSupported;
      }
      return ptn_->load_method(method_name);
    }

    // Use passed backend_options, or fall back to stored ones from load().
    // An empty stored map behaves identically to nullptr downstream, so we
    // only forward the stored map when it actually has entries.
    const LoadBackendOptionsMap* effective_backend_options = backend_options
        ? backend_options
        : (backend_options_map_.size() > 0 ? &backend_options_map_ : nullptr);

    MethodHolder method_holder;

    if (!planned_memory) {
      // Check if any buffers need device memory allocation.
      auto meta_res = program_->method_meta(method_name.c_str());
      ET_CHECK_OK_OR_RETURN_ERROR(meta_res.error());
      auto& meta = meta_res.get();

      // A failed device query must not read as "this buffer is on the host",
      // which would silently hand a backend host memory. The loop bounds i by
      // num_memory_planned_buffers(), so the callee's range check cannot fire
      // today; this keeps the failure handled if that ever stops holding.
      bool has_device_buffers = false;
      for (size_t i = 0; i < meta.num_memory_planned_buffers(); ++i) {
        auto dev = meta.memory_planned_buffer_device(i);
        ET_CHECK_OK_OR_RETURN_ERROR(
            dev.error(), "Failed to get buffer device for index %zu", i);
        if (!dev->is_cpu()) {
          has_device_buffers = true;
          break;
        }
      }

      if (has_device_buffers) {
        // Device memory with shared arenas is not yet supported.
        ET_CHECK_OR_RETURN_ERROR(
            !share_memory_arenas_,
            NotSupported,
            "Device memory buffers are not yet compatible with "
            "share_memory_arenas. Please disable share_memory_arenas "
            "when using models with device-planned memory.");

        // Device-aware path: allocate CPU and device buffers. The device
        // span is owned by the HierarchicalAllocator inside PlannedMemory.
        auto planned_res = make_planned_memory_with_devices(meta);
        ET_CHECK_OK_OR_RETURN_ERROR(planned_res.error());
        method_holder.planned_memory = std::move(planned_res.get());
        planned_memory = method_holder.planned_memory->planned_memory.get();
      } else if (!share_memory_arenas_) {
        auto sizes_res = get_mem_planned_buffer_sizes(method_name);
        ET_CHECK_OK_OR_RETURN_ERROR(sizes_res.error());
        method_holder.planned_memory = make_planned_memory(sizes_res.get());
        planned_memory = method_holder.planned_memory->planned_memory.get();
      } else {
        auto sizes_res = get_mem_planned_buffer_sizes(method_name);
        ET_CHECK_OK_OR_RETURN_ERROR(sizes_res.error());
        auto& sizes = sizes_res.get();
        if (shared_arenas_.empty()) {
          auto max_res = get_max_mem_planned_buffer_sizes();
          ET_CHECK_OK_OR_RETURN_ERROR(max_res.error());
          auto& max_sizes = max_res.get();
          // Only share for mem_id=1,2.
          size_t shared = (max_sizes.size() > 2) ? 2 : max_sizes.size();
          for (size_t i = 0; i < shared; i++) {
            shared_arenas_.emplace_back(max_sizes[i]);
          }
        }
        method_holder.planned_memory =
            make_planned_memory_with_shared_arenas(sizes, shared_arenas_);
        planned_memory = method_holder.planned_memory->planned_memory.get();
      }
    }

    method_holder.memory_manager = std::make_unique<runtime::MemoryManager>(
        memory_allocator_.get(), planned_memory, temp_allocator_.get());
    method_holder.kernel_registry = std::move(kernel_registry);
    auto res_method = program_->load_method(
        method_name.c_str(),
        method_holder.memory_manager.get(),
        event_tracer ? event_tracer : this->event_tracer(),
        merged_data_map_.get(),
        effective_backend_options,
        runtime::Span<const Kernel>(
            method_holder.kernel_registry.data(),
            method_holder.kernel_registry.size()));
    if (!res_method.ok()) {
      return res_method.error();
    }
    method_holder.method =
        std::make_unique<std::remove_reference_t<decltype(*res_method)>>(
            std::move(*res_method));
    methods_.emplace(method_name, std::move(method_holder));
  }
  return runtime::Error::Ok;
}

ET_NODISCARD runtime::Result<Method*> Module::method(
    const std::string& method_name) {
  ET_CHECK_OK_OR_RETURN_ERROR(load());
  if (ptn_) {
    return runtime::Error::NotSupported;
  }
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  return methods_[method_name].method.get();
}

runtime::Result<MethodMeta> Module::method_meta(
    const std::string& method_name) {
  ET_CHECK_OK_OR_RETURN_ERROR(load());
  if (ptn_) {
    return ptn_->method_meta(method_name);
  }
  return program_->method_meta(method_name.c_str());
}

runtime::Result<std::vector<runtime::EValue>> Module::execute(
    const std::string& method_name,
    const std::vector<runtime::EValue>& input_values) {
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  if (ptn_) {
    return ptn_->execute(method_name, input_values);
  }
  auto& method_holder = methods_.at(method_name);
  auto& method = method_holder.method;
  for (auto index = 0; index < input_values.size(); ++index) {
    ET_CHECK_OK_OR_RETURN_ERROR(method->set_input(input_values[index], index));
  }
  for (const auto& [index, input] : method_holder.preset_inputs) {
    if (index < input_values.size()) {
      continue;
    }
    ET_CHECK_OR_RETURN_ERROR(
        !input.cleared, InvalidArgument, "Input %zu has been cleared.", index);
    const auto& tensor = method->get_input(index).toTensor();
    ET_CHECK_OK_OR_RETURN_ERROR(ET_RUNTIME_NAMESPACE::resize_tensor(
        tensor, {input.sizes.data(), input.sizes.size()}));
#ifdef USE_ATEN_LIB
    // resize_tensor() reset the strides to contiguous ones.
    tensor.unsafeGetTensorImpl()->set_sizes_and_strides(
        input.sizes, input.strides);
#endif
    if (!input.data.empty()) {
      std::memcpy(
          tensor.mutable_data_ptr(), input.data.data(), input.data.size());
    }
  }
  ET_CHECK_OK_OR_RETURN_ERROR(method->execute());
  const auto outputs_size = method->outputs_size();
  std::vector<runtime::EValue> outputs(outputs_size);
  ET_CHECK_OK_OR_RETURN_ERROR(
      method->get_outputs(outputs.data(), outputs_size));

  return outputs;
}

runtime::Error Module::set_input(
    const std::string& method_name,
    const runtime::EValue& input_value,
    size_t input_index) {
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  if (ptn_) {
    return ptn_->set_input(method_name, input_value, input_index);
  }
  auto& method_holder = methods_.at(method_name);
  auto& method = method_holder.method;
  const auto tag = method->method_meta().input_tag(input_index);
  if (input_value.isNone() && tag.ok() && *tag == runtime::Tag::Tensor) {
    method_holder.preset_inputs[input_index] = {/*cleared=*/true};
    return runtime::Error::Ok;
  }
  ET_CHECK_OK_OR_RETURN_ERROR(method->set_input(input_value, input_index));
  method_holder.preset_inputs.erase(input_index);
  if (input_value.isTensor() && is_input_memory_reused(*method, input_index)) {
    const auto& tensor = method->get_input(input_index).toTensor();
    const auto* data = static_cast<const uint8_t*>(tensor.const_data_ptr());
    method_holder.preset_inputs[input_index] = {
        /*cleared=*/false,
        {tensor.sizes().begin(), tensor.sizes().end()},
        {tensor.strides().begin(), tensor.strides().end()},
        {data, data + tensor.nbytes()}};
  }
  return runtime::Error::Ok;
}

runtime::Error Module::set_inputs(
    const std::string& method_name,
    const std::vector<runtime::EValue>& input_values) {
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  if (ptn_) {
    return ptn_->set_inputs(method_name, input_values);
  }
  const auto inputs_size = methods_.at(method_name).method->inputs_size();
  ET_CHECK_OR_RETURN_ERROR(
      input_values.size() == inputs_size,
      InvalidArgument,
      "input size: %zu is not equal to method input size: %zu",
      input_values.size(),
      inputs_size);
  for (size_t index = 0; index < inputs_size; ++index) {
    ET_CHECK_OK_OR_RETURN_ERROR(
        set_input(method_name, input_values[index], index));
  }
  return runtime::Error::Ok;
}

runtime::Error Module::set_output(
    const std::string& method_name,
    runtime::EValue output_value,
    size_t output_index) {
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  if (ptn_) {
    return ptn_->set_output(method_name, std::move(output_value), output_index);
  }
  auto& method = methods_.at(method_name).method;
  ET_CHECK_OR_RETURN_ERROR(
      output_value.isTensor(),
      InvalidArgument,
      "output type: %zu is not tensor",
      (size_t)output_value.tag);
  const auto& output_tensor = output_value.toTensor();
  return method->set_output_data_ptr(
      output_tensor.mutable_data_ptr(), output_tensor.nbytes(), output_index);
}

runtime::Error Module::set_outputs(
    const std::string& method_name,
    const std::vector<runtime::EValue>& output_values) {
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  if (ptn_) {
    return ptn_->set_outputs(method_name, output_values);
  }
  auto& method = methods_.at(method_name).method;
  const auto outputs_size = method->outputs_size();
  ET_CHECK_OR_RETURN_ERROR(
      output_values.size() == outputs_size,
      InvalidArgument,
      "output size: %zu is not equal to method output size: %zu",
      output_values.size(),
      outputs_size);
  for (auto index = 0; index < outputs_size; ++index) {
    ET_CHECK_OK_OR_RETURN_ERROR(
        set_output(method_name, output_values[index], index));
  }
  return runtime::Error::Ok;
}

runtime::Result<std::vector<runtime::EValue>> Module::get_outputs(
    const std::string& method_name) {
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  if (ptn_) {
    return ptn_->get_outputs(method_name);
  }
  auto& method = methods_.at(method_name).method;
  const auto outputs_size = method->outputs_size();
  std::vector<runtime::EValue> outputs(outputs_size);
  ET_CHECK_OK_OR_RETURN_ERROR(
      method->get_outputs(outputs.data(), outputs_size));
  return outputs;
}

runtime::Result<runtime::EValue> Module::get_output(
    const std::string& method_name,
    size_t output_index) {
  ET_CHECK_OK_OR_RETURN_ERROR(load_method(method_name));
  if (ptn_) {
    return ptn_->get_output(method_name, output_index);
  }
  auto& method = methods_.at(method_name).method;
  ET_CHECK_OR_RETURN_ERROR(
      output_index < method->outputs_size(),
      InvalidArgument,
      "output index: %zu is out of range",
      output_index);
  return method->get_output(output_index);
}

runtime::Result<Module::Format> Module::format() {
  ET_CHECK_OK_OR_RETURN_ERROR(load());
  return ptn_ ? Format::Ptn : Format::Pte;
}

bool Module::unload_method(const std::string& method_name) {
  return ptn_ ? ptn_->unload_method(method_name) : methods_.erase(method_name);
}

bool Module::is_method_loaded(const std::string& method_name) const {
  return ptn_ ? ptn_->is_method_loaded(method_name)
              : methods_.count(method_name) != 0;
}

} // namespace ET_MODULE_NAMESPACE
} // namespace extension
} // namespace executorch
