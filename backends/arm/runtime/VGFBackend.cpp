/*
 * Copyright 2025-2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <list>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

#include <c10/util/safe_numerics.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

#ifdef ET_EVENT_TRACER_ENABLED
#include <executorch/runtime/core/event_tracer_hooks_delegate.h>
#endif

using executorch::aten::Tensor;
using executorch::runtime::ArrayRef;
using executorch::runtime::Backend;
using executorch::runtime::BackendExecutionContext;
using executorch::runtime::BackendInitContext;
using executorch::runtime::CompileSpec;
using executorch::runtime::DelegateHandle;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::toString;

#ifdef ET_EVENT_TRACER_ENABLED
using executorch::runtime::event_tracer_end_profiling_delegate;
using executorch::runtime::event_tracer_start_profiling_delegate;
using executorch::runtime::EventTracer;
using executorch::runtime::EventTracerEntry;
#endif

// We use the platform and runtime environment provided by the Vulkan delegate
#include <executorch/backends/vulkan/runtime/vk_api/vk_api.h>

#include <executorch/backends/arm/runtime/VGFVulkanFeatures.h>

// Dependencies for processing VGF files into Vulkan calls
#include <vgf/decoder.hpp>
#include <vgf/vulkan_helpers.generated.hpp>

#include <executorch/backends/arm/runtime/VGFBoundaryIO.h>
#include <executorch/backends/arm/runtime/VGFExecutionStats.h>
#include <executorch/backends/arm/runtime/VGFExternalIO.h>
#include <executorch/backends/arm/runtime/VGFGpuIOContract.h>
#include <executorch/backends/arm/runtime/VGFSetup.h>
#include <executorch/backends/arm/runtime/VGFSharedDevice.h>
#if defined(EXECUTORCH_VGF_SHARED_DEVICE) && EXECUTORCH_VGF_SHARED_DEVICE
#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>
#include <exception>
#endif

namespace executorch {
namespace backends {
namespace vgf {

/*
 * Simple function to populate function pointers for the relevant Tensor
 * and DataGraph extension APIs.
 */
VkResult vkml_load_extensions(VkDevice const* device) {
  // Note:
  //    We no longer PFN_vkCreateTensorARM)vkGetDeviceProcAddr(*device,
  //    "vkCreateTensorARM"); We just verify that the function pointers have
  //    been populated by the loader
  if (vkCreateTensorARM && vkDestroyTensorARM && vkCreateTensorViewARM &&
      vkDestroyTensorViewARM && vkGetTensorMemoryRequirementsARM &&
      vkBindTensorMemoryARM && vkCreateDataGraphPipelinesARM &&
      vkCmdDispatchDataGraphARM && vkCreateDataGraphPipelineSessionARM) {
    ET_LOG(Info, "VKML Extensions loaded");
    return VK_SUCCESS;
  }
  ET_LOG(Error, "Failed to load VKML extensions");
  return VK_ERROR_UNKNOWN;
}

// Runtime configuration and helper functions for VGF execution.
constexpr const char* kVgfZeroCopyIoEnv = "ET_VGF_ZERO_COPY";
constexpr const char* kVgfZeroCopyBuildOption = "EXECUTORCH_VGF_ZERO_COPY_IO";
constexpr const char* kVgfDumpInputsDirEnv = "EXECUTORCH_VGF_DUMP_INPUTS_DIR";
constexpr const char* kVgfDumpInputsAndExitEnv =
    "EXECUTORCH_VGF_DUMP_INPUTS_AND_EXIT";
#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
constexpr const char* kVgfSkipNeuralStatisticsFeatureCheckEnv =
    "EXECUTORCH_VGF_SKIP_NEURAL_STATISTICS_FEATURE_CHECK";
#endif

// Ensures caller-owned EValue storage is never retained by a Vulkan host import
// after VGFBackend::execute() returns, including early/error returns after a
// previous boundary argument has already been imported.
class VgfZeroCopyExecutionCleanup final {
 public:
  explicit VgfZeroCopyExecutionCleanup(VgfRepr* repr) : repr_(repr) {}

  ~VgfZeroCopyExecutionCleanup() {
    if (!armed_ || repr_ == nullptr) {
      return;
    }

    // release_execution_zero_copy_imports() has a strong lifetime contract:
    // every normal return has ended all caller-backed imports. false means the
    // representation was torn down and is no longer reusable; an unsafe
    // unknown-completion state fail-stops inside the cleanup helper.
    armed_ = false;
    const bool representation_reusable =
        repr_->release_execution_zero_copy_imports();
    if (!representation_reusable) {
      ET_LOG(
          Error,
          "VGF representation was torn down during zero-copy error-path "
          "cleanup");
    }
  }

  bool finish() {
    if (!armed_ || repr_ == nullptr) {
      return true;
    }

    // Do not retry cleanup in the destructor. A false return already means
    // terminal free_vgf() completed and no caller-owned import remains live.
    armed_ = false;
    return repr_->release_execution_zero_copy_imports();
  }

 private:
  VgfRepr* repr_ = nullptr;
  bool armed_ = true;
};
std::atomic<uint64_t> g_vgf_dump_invocation{0};

bool env_flag_enabled(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return false;
  }

  return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
      std::strcmp(value, "False") != 0 && std::strcmp(value, "FALSE") != 0 &&
      std::strcmp(value, "off") != 0 && std::strcmp(value, "Off") != 0 &&
      std::strcmp(value, "OFF") != 0;
}

const char* descriptor_type_to_string(VkDescriptorType type) {
  switch (type) {
    case VK_DESCRIPTOR_TYPE_TENSOR_ARM:
      return "VK_DESCRIPTOR_TYPE_TENSOR_ARM";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      return "VK_DESCRIPTOR_TYPE_STORAGE_BUFFER";
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      return "VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE";
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      return "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE";
    default:
      return "VK_DESCRIPTOR_TYPE_UNKNOWN";
  }
}

template <typename T>
std::string array_ref_to_json(ArrayRef<T> values) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out << ", ";
    }
    out << static_cast<int64_t>(values[i]);
  }
  out << "]";
  return out.str();
}

template <typename T>
std::string vector_to_json(const std::vector<T>& values) {
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out << ", ";
    }
    out << static_cast<int64_t>(values[i]);
  }
  out << "]";
  return out.str();
}

bool write_binary_file(
    const std::filesystem::path& path,
    const void* data,
    size_t nbytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file) {
    return false;
  }

  file.write(
      static_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
  return file.good();
}

std::string make_vgf_call_dir_name(uint64_t invocation) {
  std::ostringstream call_name;
  call_name << "call_" << std::setw(6) << std::setfill('0') << invocation;
  return call_name.str();
}

std::filesystem::path make_vgf_tmp_call_dir(
    const std::filesystem::path& dump_root,
    const std::string& call_dir_name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();

  std::ostringstream tmp_name;
  tmp_name << "." << call_dir_name << ".tmp." << nonce;

  return dump_root / tmp_name.str();
}

class ScopedTmpDir {
 public:
  explicit ScopedTmpDir(std::filesystem::path path)
      : path_(std::move(path)), active_(true) {}

  ~ScopedTmpDir() {
    if (active_) {
      std::error_code ec;
      std::filesystem::remove_all(path_, ec);
    }
  }

  ScopedTmpDir(const ScopedTmpDir&) = delete;
  ScopedTmpDir& operator=(const ScopedTmpDir&) = delete;

  void release() {
    active_ = false;
  }

 private:
  std::filesystem::path path_;
  bool active_;
};

Error dump_vgf_delegate_inputs(
    const VgfRepr& repr,
    Span<EValue*> args,
    const char* dump_root) {
  const uint64_t invocation = g_vgf_dump_invocation.fetch_add(1);

  const std::filesystem::path dump_root_path(dump_root);
  const std::string call_dir_name = make_vgf_call_dir_name(invocation);
  const std::filesystem::path final_call_dir = dump_root_path / call_dir_name;
  const std::filesystem::path tmp_call_dir =
      make_vgf_tmp_call_dir(dump_root_path, call_dir_name);

  std::error_code ec;

  std::filesystem::create_directories(dump_root_path, ec);
  if (ec) {
    ET_LOG(
        Error,
        "Failed to create VGF dump root %s: %s",
        dump_root_path.string().c_str(),
        ec.message().c_str());
    return Error::Internal;
  }

  if (std::filesystem::exists(final_call_dir, ec)) {
    ET_LOG(
        Error,
        "VGF dump output directory already exists: %s",
        final_call_dir.string().c_str());
    return Error::Internal;
  }

  std::filesystem::create_directory(tmp_call_dir, ec);
  if (ec) {
    ET_LOG(
        Error,
        "Failed to create temporary VGF dump directory %s: %s",
        tmp_call_dir.string().c_str(),
        ec.message().c_str());
    return Error::Internal;
  }

  ScopedTmpDir tmp_dir_guard(tmp_call_dir);

  std::vector<std::string> input_file_names;
  input_file_names.reserve(repr.model_input_count);

  for (size_t input_arg_idx = 0; input_arg_idx < repr.model_input_count;
       ++input_arg_idx) {
    const int io_idx = repr.model_input_io_index[input_arg_idx];

    if (io_idx < 0 || static_cast<size_t>(io_idx) >= repr.IOs.size()) {
      ET_LOG(
          Error,
          "Invalid VGF input IO index %d for input arg %zu",
          io_idx,
          input_arg_idx);
      return Error::InvalidArgument;
    }

    if (args[input_arg_idx] == nullptr || !args[input_arg_idx]->isTensor()) {
      ET_LOG(Error, "VGF input arg %zu is not a tensor", input_arg_idx);
      return Error::InvalidArgument;
    }

    const Tensor& tensor = args[input_arg_idx]->toTensor();
    const IO& io = repr.IOs[io_idx];

    if (tensor.nbytes() != io.allocation_size) {
      ET_LOG(
          Error,
          "VGF input arg %zu size mismatch: tensor nbytes=%zu, IO allocation_size=%zu",
          input_arg_idx,
          tensor.nbytes(),
          io.allocation_size);
      return Error::InvalidArgument;
    }

    std::ostringstream file_name;
    file_name << "input_" << std::setw(3) << std::setfill('0') << input_arg_idx
              << "_io_" << io_idx << ".bin";

    input_file_names.push_back(file_name.str());

    const std::filesystem::path input_path = tmp_call_dir / file_name.str();

    if (!write_binary_file(
            input_path, tensor.const_data_ptr(), tensor.nbytes())) {
      ET_LOG(
          Error,
          "Failed to write VGF input dump file %s",
          input_path.string().c_str());
      return Error::Internal;
    }
  }

  const std::filesystem::path metadata_path = tmp_call_dir / "metadata.json";
  {
    std::ofstream metadata(metadata_path, std::ios::out | std::ios::trunc);
    if (!metadata) {
      ET_LOG(
          Error,
          "Failed to open VGF metadata file %s",
          metadata_path.string().c_str());
      return Error::Internal;
    }

    metadata << "{\n";
    metadata << "  \"format_version\": 1,\n";
    metadata << "  \"invocation\": " << invocation << ",\n";
    metadata << "  \"input_count\": " << repr.model_input_count << ",\n";
    metadata << "  \"inputs\": [\n";

    for (size_t input_arg_idx = 0; input_arg_idx < repr.model_input_count;
         ++input_arg_idx) {
      const int io_idx = repr.model_input_io_index[input_arg_idx];
      const Tensor& tensor = args[input_arg_idx]->toTensor();
      const IO& io = repr.IOs[io_idx];

      metadata << "    {\n";
      metadata << "      \"arg_index\": " << input_arg_idx << ",\n";
      metadata << "      \"io_index\": " << io_idx << ",\n";
      metadata << "      \"file\": \"" << input_file_names[input_arg_idx]
               << "\",\n";
      metadata << "      \"nbytes\": " << tensor.nbytes() << ",\n";
      metadata << "      \"scalar_type\": \"" << toString(tensor.scalar_type())
               << "\",\n";
      metadata << "      \"tensor_shape\": "
               << array_ref_to_json(tensor.sizes()) << ",\n";
      metadata << "      \"tensor_strides\": "
               << array_ref_to_json(tensor.strides()) << ",\n";
      metadata << "      \"io_shape\": " << vector_to_json(io.size) << ",\n";
      metadata << "      \"io_strides\": " << vector_to_json(io.stride)
               << ",\n";
      metadata << "      \"io_element_size\": " << io.elt_size << ",\n";
      metadata << "      \"io_allocation_size\": " << io.allocation_size
               << ",\n";
      metadata << "      \"io_descriptor_type\": \""
               << descriptor_type_to_string(io.descriptor_type) << "\"\n";
      metadata << "    }";

      if (input_arg_idx + 1 < repr.model_input_count) {
        metadata << ",";
      }
      metadata << "\n";
    }

    metadata << "  ]\n";
    metadata << "}\n";

    metadata.close();
    if (!metadata) {
      ET_LOG(
          Error,
          "Failed to write VGF metadata file %s",
          metadata_path.string().c_str());
      return Error::Internal;
    }
  }

  std::filesystem::rename(tmp_call_dir, final_call_dir, ec);
  if (ec) {
    ET_LOG(
        Error,
        "Failed to publish VGF dump directory %s -> %s: %s",
        tmp_call_dir.string().c_str(),
        final_call_dir.string().c_str(),
        ec.message().c_str());
    return Error::Internal;
  }

  tmp_dir_guard.release();

  ET_LOG(
      Info,
      "Wrote VGF delegate input dump to %s",
      final_call_dir.string().c_str());

  return Error::Ok;
}

namespace gpu_io::detail {
namespace {
thread_local const BorrowedLoad* pending_load = nullptr;
} // namespace

BorrowedLoad::BorrowedLoad(
    Binding& binding,
    vulkan_shared::SharedVulkanDevicePtr requested,
    RecordViews record,
    void* user) noexcept
    : device(std::move(requested)), io{&binding, record, user, {}} {
  if (!pending_load && !CallbackScope::active() && device && record) {
    pending_load = this;
  }
}

bool BorrowedLoad::active() const noexcept {
  return pending_load == this;
}

BorrowedLoad::~BorrowedLoad() {
  if (active()) {
    pending_load = nullptr;
  }
}

static Context identity(const vulkan_shared::SharedVulkanDevice& device) {
  return {&device, device.device(), device.queue_family_index()};
}

static Error bind_views(
    BackendInitContext& context,
    const BorrowedLoad& load,
    const vulkan_shared::SharedVulkanDevice& device,
    VgfRepr& repr) {
  if (repr.model_input_io_index.size() != 1 ||
      repr.model_output_io_index.size() != 1 ||
      repr.IOs.size() != repr.zero_copy_io_metadata.size()) {
    return Error::NotSupported;
  }
  const int indices[] = {
      repr.model_input_io_index[0], repr.model_output_io_index[0]};
  Slot slots[2]{};
  BoundSlot bound[2]{};
  for (size_t i = 0; i < 2; ++i) {
    const int index = indices[i];
    if (index < 0 || static_cast<size_t>(index) >= repr.IOs.size()) {
      return Error::NotSupported;
    }
    const auto& io = repr.IOs[index];
    if (!io.owns_memory || io.is_input != (i == 0) ||
        io.descriptor_type != VK_DESCRIPTOR_TYPE_TENSOR_ARM ||
        repr.is_import_active(index)) {
      return Error::NotSupported;
    }
    slots[i] = {index, io.allocation_size};
    bound[i] = {io.memory, io.tensor, io.tensor_view};
  }
  const auto storage = check_storage(Storage::BorrowedViews, bound);
  if (storage.error != Error::Ok) {
    return storage.error;
  }
  const auto& metadata = repr.zero_copy_io_metadata;
  const auto claim = load.io.binding->claim(
      context,
      &repr,
      identity(device),
      identity(*load.device),
      slots,
      {metadata.data(), metadata.size()});
  if (claim.error != Error::Ok) {
    return claim.error;
  }
  // No imports or descriptor switches are allowed on this representation.
  // Copy only handles and shape metadata, never the graph payload.
  repr.borrowed = load.io;
  for (size_t i = 0; i < 2; ++i) {
    auto& tensor = repr.borrowed.tensors[i];
    tensor.tensor = bound[i].tensor;
    tensor.view = bound[i].view;
    tensor.logical_nbytes = slots[i].logical_bytes;
    const auto& dimensions = metadata[indices[i]].dimensions;
    std::copy_n(dimensions.begin(), 4, tensor.dimensions.begin());
  }
  return Error::Ok;
}

static bool record_views(
    void* user,
    const VgfFusedDeviceContext& device,
    VkCommandBuffer* producer,
    VkCommandBuffer* consumer) noexcept {
  const auto& io = *static_cast<BorrowedIO*>(user);
  CallbackScope scope;
  return scope.entered() &&
      io.record(
          io.user, device, io.tensors[0], io.tensors[1], producer, consumer);
}
} // namespace gpu_io::detail

class VGFBackend final : public ::executorch::runtime::BackendInterface {
 public:
  VGFBackend() = default;

  Error get_mapped_boundary_buffer(
      const executorch::runtime::MemoryAllocator* method_allocator,
      bool input,
      size_t argument_index,
      VgfMappedBoundaryBuffer* buffer) const noexcept {
    if (gpu_io::CallbackScope::active()) {
      return Error::InvalidState;
    }
    if (method_allocator == nullptr || buffer == nullptr) {
      return Error::InvalidArgument;
    }
    *buffer = {};
    if (!vgf_zero_copy_io_build_enabled() ||
        !vgf_zero_copy_io_runtime_enabled(std::getenv(kVgfZeroCopyIoEnv))) {
      return Error::NotSupported;
    }

    // The same mutex covers registration, execute() (including terminal
    // VgfRepr invalidation), and destroy(). Never dereference an unregistered
    // representation or an unsynchronized IO allocation.
    const std::lock_guard<std::mutex> lock(mutex_);
    const MappedBoundaryEntry* match = nullptr;
    for (const auto& entry : mapped_boundary_reprs_) {
      if (entry.method_allocator != method_allocator) {
        continue;
      }
      if (match != nullptr) {
        // Two delegates sharing an allocator cannot be differentiated by this
        // key; in particular a Method containing two VGF partitions is unsafe.
        return Error::NotSupported;
      }
      match = &entry;
    }
    if (match == nullptr) {
      return Error::NotFound;
    }
    if (!match->repr->is_execution_valid()) {
      return Error::InvalidState;
    }
    const Error status = match->repr->get_owned_mapped_boundary_buffer(
        input, argument_index, buffer);
    if (status == Error::Ok) {
      buffer->generation = match->generation;
    }
    return status;
  }

  // Lazy Vulkan init. All callers hold mutex_; no Vulkan work is done
  // from the process-global backend's constructor or destructor.
  void ensure_initialized() {
    if (is_initialized_) {
      return;
    }

    VkResult result;
    neural_statistics_config_ = get_vgf_neural_statistics_runtime_config();
    // Enabling the extension is a device-creation decision, so it is
    // controlled by the build gate. The runtime kill switch is evaluated in
    // execute() and can disable imports without recreating the VkDevice.
    const bool request_host_memory_import = vgf_zero_copy_io_build_enabled();

    // Fetch basic Vulkan objects once. Device extensions must be selected here,
    // before vkCreateDevice; VgfRepr only receives already-created handles.
    result = vkml_allocate_basics(
        &vk_instance,
        &vk_physical_device,
        &vk_device,
        &vk_queue,
        &vk_command_pool,
        &vk_queue_family_index,
        neural_statistics_config_.requested,
        &neural_statistics_device_enabled_,
        request_host_memory_import,
        &host_memory_import_capabilities_,
        &instance_lifetime_,
        nullptr);
    if (result != VK_SUCCESS) {
      ET_LOG(
          Error, "Failed to initialize the Vulkan device error 0x%08X", result);
      release_basics_if_unused();
      return;
    }

    // Query the device to ensure it has needed extensions
    result = vkml_load_extensions(&vk_device);
    if (result != VK_SUCCESS) {
      ET_LOG(
          Error,
          "Failed to verify VKML extensions needed, error 0x%08X",
          result);
      release_basics_if_unused();
      return;
    }

    is_initialized_ = true;

#if defined(EXECUTORCH_VGF_IO_STATS) && EXECUTORCH_VGF_IO_STATS
    // Selected device, queried once at initialization, not per
    // execute.
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(vk_physical_device, &properties);
    VgfDeviceInfo info{};
    info.valid = true;
    info.vendor_id = properties.vendorID;
    info.device_id = properties.deviceID;
    info.api_version = properties.apiVersion;
    info.driver_version = properties.driverVersion;
    std::memcpy(
        info.device_name, properties.deviceName, sizeof(info.device_name));
    if (vkGetPhysicalDeviceProperties2 != nullptr &&
        properties.apiVersion >= VK_MAKE_VERSION(1, 2, 0)) {
      VkPhysicalDeviceDriverProperties driver{};
      driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
      VkPhysicalDeviceProperties2 properties2{};
      properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      properties2.pNext = &driver;
      vkGetPhysicalDeviceProperties2(vk_physical_device, &properties2);
      std::memcpy(
          info.driver_name, driver.driverName, sizeof(info.driver_name));
      std::memcpy(
          info.driver_info, driver.driverInfo, sizeof(info.driver_info));
    }
    set_vgf_device_info(info);
#endif
  }

  // Vulkan teardown belongs to destroy(), not static destruction: the
  // loader and layers may already have torn down their dispatch state.
  ~VGFBackend() override = default;

  bool is_available() const override {
    if (gpu_io::CallbackScope::active()) {
      return false;
    }
    // Preserve the real VGF capability probe in combined builds too.
    auto* self = const_cast<VGFBackend*>(this);
    const std::lock_guard<std::mutex> lock(mutex_);
    ET_LOG(Debug, "Checking VGFBackend is available");
    self->ensure_initialized();
    const bool available =
        is_initialized_ && vkml_load_extensions(&vk_device) == VK_SUCCESS;
    self->release_basics_if_unused();
    return available;
  }

  Result<DelegateHandle*> init(
      BackendInitContext& context,
      FreeableBuffer* processed,
      ArrayRef<CompileSpec> compile_specs) const override {
    if (gpu_io::CallbackScope::active()) {
      return Error::InvalidState;
    }

    const gpu_io::detail::BorrowedLoad* load = nullptr;
    gpu_io::detail::ApplicationLoad* app = nullptr;
    const auto key =
        context.get_runtime_spec<const char*>(gpu_io::kExternalIOOption);

    if (!key.ok() && key.error() != Error::NotFound) {
      return key.error();
    }

    if (key.ok() && context.runtime_specs().size() == 1 &&
        std::strcmp(key.get(), gpu_io::detail::kBorrowedKey) == 0) {
      load = gpu_io::detail::pending_load;
      if (!load || !load->io.binding->matches_pending(context)) {
        return Error::InvalidState;
      }
    } else {
      auto selected = gpu_io::detail::ApplicationLoad::select(context);
      if (!selected.ok()) {
        return selected.error();
      }
      app = selected.get();
    }

    auto* self = const_cast<VGFBackend*>(this);
    std::unique_lock<std::mutex> lock(mutex_);
    ET_LOG(Debug, "Entered VGF init");

    auto resolved = resolve_vgf_shared_device_state(
        context, load ? load->device.get() : nullptr);
    if (!resolved.ok()) {
      return resolved.error();
    }
    const auto shared_state = resolved.get();
    if ((load || app) && !shared_state) {
      return Error::NotSupported;
    }

#ifdef ET_EVENT_TRACER_ENABLED
    EventTracer* event_tracer = context.event_tracer();

    EventTracerEntry init_total_event = event_tracer_start_profiling_delegate(
        event_tracer,
        "VGF_INIT_TOTAL",
        /*delegate_debug_id=*/-1);

    EventTracerEntry ensure_initialized_event =
        event_tracer_start_profiling_delegate(
            event_tracer,
            "VGF_INIT_ENSURE_INITIALIZED",
            /*delegate_debug_id=*/-1);
#endif

    if (!shared_state) {
      self->ensure_initialized();
    }

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, ensure_initialized_event);
#endif

    if (!shared_state && !is_initialized_) {
#ifdef ET_EVENT_TRACER_ENABLED
      event_tracer_end_profiling_delegate(event_tracer, init_total_event);
#endif
      ET_LOG(
          Error,
          "VGF backend is unavailable because Vulkan initialization failed");
      return Error::NotSupported;
    }

    const char* vgf_data = reinterpret_cast<const char*>(processed->data());

#ifdef ET_EVENT_TRACER_ENABLED
    EventTracerEntry allocate_repr_event =
        event_tracer_start_profiling_delegate(
            event_tracer,
            "VGF_INIT_ALLOCATE_REPR",
            /*delegate_debug_id=*/-1);
#endif

    MemoryAllocator* allocator = context.get_runtime_allocator();
    VgfRepr* repr = allocator->allocateInstance<VgfRepr>();
    if (repr == nullptr) {
#ifdef ET_EVENT_TRACER_ENABLED
      event_tracer_end_profiling_delegate(event_tracer, allocate_repr_event);
      event_tracer_end_profiling_delegate(event_tracer, init_total_event);
#endif
      self->release_basics_if_unused();
      return Error::MemoryAllocationFailed;
    }
    const auto statistics_config = shared_state
        ? get_vgf_neural_statistics_runtime_config()
        : neural_statistics_config_;
    new (repr) VgfRepr(
        shared_state ? shared_state->device->instance() : vk_instance,
        shared_state ? shared_state->device->physical_device()
                     : vk_physical_device,
        shared_state ? shared_state->device->device() : vk_device,
        shared_state ? VK_NULL_HANDLE : vk_queue,
        shared_state ? shared_state->command_pool : vk_command_pool,
        shared_state ? shared_state->device->queue_family_index()
                     : vk_queue_family_index,
        statistics_config.requested,
        shared_state ? shared_state->neural_statistics_device_enabled
                     : neural_statistics_device_enabled_,
        statistics_config.mode_index,
        shared_state ? shared_state->host_memory_import_capabilities
                     : host_memory_import_capabilities_,
        shared_state);

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, allocate_repr_event);

    EventTracerEntry process_vgf_event = event_tracer_start_profiling_delegate(
        event_tracer,
        "VGF_INIT_PROCESS_VGF_BACKEND",
        /*delegate_debug_id=*/-1);
#endif

    VgfExternalIoPlan plan;
    gpu_io::Decision decision{Error::Ok};
    if (app) {
      repr->application = app;
      plan.prepare = [&]() {
        const auto& device = shared_state->device;
        decision = app->claim(
            context,
            repr,
            {device.get(), device->device(), device->queue_family_index()},
            {plan.metadata.data(), plan.metadata.size()});
        if (decision.error == Error::Ok) {
          decision.error = repr->query_external_io(plan);
        }
        if (decision.error == Error::Ok) {
          // Private, unpublished representation. Device and claim stay pinned
          // while the provider is running outside the backend and queue locks.
          lock.unlock();
          decision = app->provide(plan.requirements, plan.dedicated);
          lock.lock();
        }
        return decision.error == Error::Ok;
      };
    }
    const bool valid_vgf = repr->process_vgf(
        vgf_data,
        processed->size(),
        compile_specs,
        context.event_tracer(),
        app ? &plan : nullptr);

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, process_vgf_event);
#endif

    if (!valid_vgf) {
#ifdef ET_EVENT_TRACER_ENABLED
      event_tracer_end_profiling_delegate(event_tracer, init_total_event);
#endif
      ET_LOG(Error, "Failed to process VGF blob.");
      // The runtime never receives this handle, so it cannot destroy it.
      repr->~VgfRepr();
      self->release_basics_if_unused();
      if (decision.error != Error::Ok) {
        return decision.error;
      }
      return app ? app->process_error() : Error::Internal;
    }

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, init_total_event);
#endif

    if (load) {
      const auto status = gpu_io::detail::bind_views(
          context, *load, *shared_state->device, *repr);
      if (status != Error::Ok) {
        repr->~VgfRepr();
        self->release_basics_if_unused();
        return status;
      }
    } else if (!app) {
      // Only ordinary CPU Methods may access the mapped-buffer API.
      self->mapped_boundary_reprs_.push_back(MappedBoundaryEntry{
          context.get_runtime_allocator(),
          repr,
          self->next_mapped_boundary_generation_++});
    }

    ++self->live_delegates_;
    if (!shared_state) {
      ++self->live_legacy_delegates_;
    }
    return repr;
  }

  Error execute(
      BackendExecutionContext& context,
      DelegateHandle* handle,
      Span<EValue*> args) const override {
    if (gpu_io::CallbackScope::active()) {
      return Error::InvalidState;
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    if (handle == nullptr) {
      return Error::InvalidArgument;
    }
    return execute_locked(context.event_tracer(), handle, args);
  }

  Error execute_locked(
      executorch::runtime::EventTracer* event_tracer,
      DelegateHandle* handle,
      Span<EValue*> args) const {
    // mutex_ protects delegate state and legacy command-pool access.
    // Lock order: mutex_ -> shared queue mutex, never the reverse.
    // VgfRepr takes the queue mutex only for VkQueue operations.
    VgfRepr* repr = static_cast<VgfRepr*>(handle);
    if (!repr->is_execution_valid()) {
      ET_LOG(
          Error,
          "VGF representation is no longer executable after terminal teardown");
      return Error::Internal;
    }
    if (repr->application || repr->borrowed.binding) {
      auto& io = repr->borrowed;
      auto* app = repr->application;
      auto* binding = app ? &app->binding() : io.binding;
      const auto status = binding->check_execution(handle, args);
      if (status != Error::Ok) {
        return status;
      }
      VgfFusedCommandStreamRequest request{};
      if (app) {
        request.prepare = gpu_io::detail::ApplicationLoad::record;
        request.user_data = app;
      } else {
        request.prepare = gpu_io::detail::record_views;
        request.user_data = &io;
      }
      VgfFusedCommandStreamScope stream(request);
      if (!stream.active()) {
        return Error::InvalidState;
      }
      VGF_STATS_EXECUTION(handle);
      if (!dispatch(*repr, event_tracer)) {
        if (!repr->is_execution_valid()) {
          binding->invalidate();
        }
        return Error::Internal;
      }
      if (!request.attempted || !request.submitted || !request.completed) {
        return Error::Internal;
      }
      VGF_STATS_ZERO_COPY_IN(
          app ? repr->application_input_bytes : io.tensors[0].logical_nbytes);
      VGF_STATS_ZERO_COPY_OUT(
          app ? repr->application_output_bytes : io.tensors[1].logical_nbytes);
      VGF_STATS_SUCCESS();
      return Error::Ok;
    }
    const size_t input_count = repr->model_input_count;
    const size_t output_count = repr->model_output_count;
    ET_LOG(
        Debug,
        "VGF execute: args=%zu IOs=%zu inputs=%zu outputs=%zu",
        args.size(),
        repr->IOs.size(),
        input_count,
        output_count);
    if (args.size() < input_count + output_count) {
      ET_LOG(Error, "Insufficient args for IOs");
      return Error::InvalidArgument;
    }

    // Helper block to dump VGF delegate boundary inputs for testing
    // with scenari0 runner.
    const char* dump_inputs_dir = std::getenv(kVgfDumpInputsDirEnv);
    if (dump_inputs_dir != nullptr && dump_inputs_dir[0] != '\0') {
      Error dump_status =
          dump_vgf_delegate_inputs(*repr, args, dump_inputs_dir);
      if (dump_status != Error::Ok) {
        return dump_status;
      }

      if (env_flag_enabled(kVgfDumpInputsAndExitEnv)) {
        ET_LOG(
            Info,
            "Exiting after VGF delegate input dump because %s is set",
            kVgfDumpInputsAndExitEnv);
        return Error::EndOfMethod;
      }
    }

    VGF_STATS_EXECUTION(handle);

#ifdef ET_EVENT_TRACER_ENABLED

    EventTracerEntry vgf_execute_event = event_tracer_start_profiling_delegate(
        event_tracer,
        "VGF_EXECUTE",
        /*delegate_debug_id=*/-1);

    EventTracerEntry copy_inputs_event = event_tracer_start_profiling_delegate(
        event_tracer,
        "VGF_COPY_INPUTS",
        /*delegate_debug_id=*/-1);
#else
    (void)event_tracer;
#endif

    const bool zero_copy_requested = vgf_zero_copy_io_build_enabled() &&
        vgf_zero_copy_io_runtime_enabled(std::getenv(kVgfZeroCopyIoEnv));
    const bool host_import_enabled =
        zero_copy_requested && repr->host_memory_import_enabled();

    enum class BoundaryIoMode : uint8_t {
      kCopy,
      kImportedHost,
      kOwnedMapped,
    };

    VgfZeroCopyExecutionCleanup zero_copy_cleanup(repr);
    std::vector<BoundaryIoMode> output_modes(
        output_count, BoundaryIoMode::kCopy);

    // Prepare one model-boundary tensor. Normal eligibility/import rejection
    // returns imported=false and leaves/selects the unconditional owned path.
    // Only an internal inability to restore a previously active owned binding
    // is treated as a runtime error.
    auto prepare_zero_copy = [&](size_t io_idx,
                                 Tensor* tensor,
                                 bool input,
                                 BoundaryIoMode* mode) -> bool {
      *mode = BoundaryIoMode::kCopy;
      const size_t logical_nbytes = tensor->nbytes();

      // Preferred path: the Method tensor is already backed by the VGF-owned
      // persistent mapping. No external-memory import, descriptor replacement,
      // command-buffer rerecord, or boundary memcpy is needed.
      if (repr->is_owned_mapped_io_pointer(
              io_idx, tensor->mutable_data_ptr(), logical_nbytes)) {
        if (repr->is_import_active(io_idx) &&
            !repr->activate_owned_binding(io_idx)) {
          ET_LOG(
              Error,
              "Failed to restore owned VGF boundary binding for IO %zu",
              io_idx);
          return false;
        }
        if (input && !repr->flush_io_host_writes(io_idx)) {
          return false;
        }
        *mode = BoundaryIoMode::kOwnedMapped;
        if (input) {
          VGF_STATS_ZERO_COPY_IN(logical_nbytes);
        } else {
          VGF_STATS_ZERO_COPY_OUT(logical_nbytes);
        }
        return true;
      }

      if (!host_import_enabled) {
        if (repr->is_import_active(io_idx) &&
            !repr->activate_owned_binding(io_idx)) {
          ET_LOG(
              Error,
              "Failed to restore owned VGF boundary binding for IO %zu",
              io_idx);
          return false;
        }
        return true;
      }

      const auto import_result = repr->try_import_zero_copy_candidate(
          io_idx, tensor->mutable_data_ptr(), logical_nbytes);

      if (import_result.accepted && repr->is_import_active(io_idx)) {
        *mode = BoundaryIoMode::kImportedHost;
        if (input) {
          VGF_STATS_ZERO_COPY_IN(logical_nbytes);
        } else {
          VGF_STATS_ZERO_COPY_OUT(logical_nbytes);
        }
        return true;
      }

      // try_import_zero_copy_candidate() restores the owned selection on
      // normal rejection. Guard against any inconsistent state before dispatch.
      if (repr->is_import_active(io_idx) &&
          !repr->activate_owned_binding(io_idx)) {
        ET_LOG(
            Error,
            "Failed to restore owned VGF boundary binding after import "
            "fallback for IO %zu",
            io_idx);
        return false;
      }

      if (!import_result.accepted) {
        ET_LOG(
            Debug,
            "VGF zero-copy fallback: io=%zu reason=%s vk_result=%d",
            io_idx,
            vgf_zero_copy_import_rejection_reason_string(import_result.reason),
            static_cast<int>(import_result.vk_result));
      } else {
        ET_LOG(
            Debug,
            "VGF zero-copy import for IO %zu was accepted but no imported "
            "binding is active; using owned fallback",
            io_idx);
      }
      return true;
    };

    // Prepare/copy model inputs using the ExecuTorch argument mapping. Never
    // assume IO vector order matches argument order; converter-eliminated
    // inputs remain represented by a negative mapping and are skipped.
    for (size_t input_arg_idx = 0; input_arg_idx < input_count;
         ++input_arg_idx) {
      const int io_idx = repr->model_input_io_index[input_arg_idx];
      if (io_idx < 0) {
        ET_LOG(Debug, "Skipping eliminated VGF input %zu", input_arg_idx);
        // See test_addmm_vgf_no_quant[beta_only].
        continue;
      }
      if (static_cast<size_t>(io_idx) >= repr->IOs.size()) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(event_tracer, copy_inputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(
            Error,
            "Invalid VGF input IO index %d for input arg %zu",
            io_idx,
            input_arg_idx);
        return Error::InvalidArgument;
      }
      if (args[input_arg_idx] == nullptr || !args[input_arg_idx]->isTensor()) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(event_tracer, copy_inputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(Error, "Expected input EValue %zu to be tensor", input_arg_idx);
        return Error::InvalidArgument;
      }

      Tensor* tensor = &args[input_arg_idx]->toTensor();
      IO* io = &repr->IOs[static_cast<size_t>(io_idx)];
      const size_t io_size = tensor->nbytes();
      if (io_size != io->allocation_size) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(event_tracer, copy_inputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(
            Error,
            "Input tensor byte size %zu does not match IO allocation %zu",
            io_size,
            io->allocation_size);
        return Error::InvalidArgument;
      }

      BoundaryIoMode mode = BoundaryIoMode::kCopy;
      if (!prepare_zero_copy(
              static_cast<size_t>(io_idx), tensor, /*input=*/true, &mode)) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(event_tracer, copy_inputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        return Error::Internal;
      }
      if (mode != BoundaryIoMode::kCopy) {
        ET_LOG(
            Debug,
            "%s input IO[%d] <- args[%zu]",
            mode == BoundaryIoMode::kOwnedMapped ? "Owned-mapped" : "Imported",
            io_idx,
            input_arg_idx);
        continue;
      }

      ET_LOG(Debug, "Copy input IO[%d] <- args[%zu]", io_idx, input_arg_idx);
      void* data = nullptr;
      if (!repr->map_io(io, &data)) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(event_tracer, copy_inputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(Error, "Failed to map Vulkan input IO memory");
        return Error::Internal;
      }
      VGF_STATS_MEMCPY_IN(data, tensor->mutable_data_ptr(), io_size);
      if (!repr->flush_io_host_writes(static_cast<size_t>(io_idx))) {
        ET_LOG(Error, "Failed to flush VGF input IO %d", io_idx);
        return Error::Internal;
      }
      repr->unmap_io(io);
    }

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, copy_inputs_event);

    EventTracerEntry prepare_outputs_event =
        event_tracer_start_profiling_delegate(
            event_tracer,
            "VGF_PREPARE_OUTPUTS",
            /*delegate_debug_id=*/-1);
#endif

    // Output imports must be selected before the command buffer is dispatched
    // so the graph writes directly into imported EValue storage when possible.
    for (size_t output_rel_idx = 0; output_rel_idx < output_count;
         ++output_rel_idx) {
      const size_t output_arg_idx = input_count + output_rel_idx;
      const int io_idx = repr->model_output_io_index[output_rel_idx];
      if (io_idx < 0 || static_cast<size_t>(io_idx) >= repr->IOs.size()) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(
            event_tracer, prepare_outputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(Error, "Missing IO mapping for output %zu", output_rel_idx);
        return Error::InvalidArgument;
      }
      if (args[output_arg_idx] == nullptr ||
          !args[output_arg_idx]->isTensor()) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(
            event_tracer, prepare_outputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(
            Error, "Expected output EValue %zu to be tensor", output_arg_idx);
        return Error::InvalidArgument;
      }

      Tensor* tensor = &args[output_arg_idx]->toTensor();
      IO* io = &repr->IOs[static_cast<size_t>(io_idx)];
      const size_t io_size = tensor->nbytes();
      if (io_size != io->allocation_size) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(
            event_tracer, prepare_outputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(
            Error,
            "Output tensor byte size %zu does not match IO allocation %zu",
            io_size,
            io->allocation_size);
        return Error::InvalidArgument;
      }

      BoundaryIoMode mode = BoundaryIoMode::kCopy;
      if (!prepare_zero_copy(
              static_cast<size_t>(io_idx),
              tensor,
              /*input=*/false,
              &mode)) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(
            event_tracer, prepare_outputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        return Error::Internal;
      }

      output_modes[output_rel_idx] = mode;
      const char* mode_name = mode == BoundaryIoMode::kOwnedMapped
          ? "Owned-mapped"
          : (mode == BoundaryIoMode::kImportedHost ? "Imported"
                                                   : "Copy fallback");
      ET_LOG(
          Debug,
          "%s output IO[%d] -> args[%zu]",
          mode_name,
          io_idx,
          output_arg_idx);
    }

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, prepare_outputs_event);

    EventTracerEntry dispatch_event = event_tracer_start_profiling_delegate(
        event_tracer,
        "VGF_DISPATCH_AND_WAIT",
        /*delegate_debug_id=*/-1);
#endif

    // execute_vgf() flushes all dirty boundary selections once immediately
    // before submission, then dispatches the existing command buffer path.
    if (!dispatch(*repr, event_tracer)) {
#ifdef ET_EVENT_TRACER_ENABLED
      event_tracer_end_profiling_delegate(event_tracer, dispatch_event);
      event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
      return Error::Internal;
    }

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, dispatch_event);
#endif

#ifdef ET_EVENT_TRACER_ENABLED
    if (event_tracer != nullptr && repr->neural_statistics_requested()) {
      // We attach the neural statistics JSON blob to ETDump as delegate
      // metadata, when event tracer is active.
      EventTracerEntry neural_statistics_event =
          event_tracer_start_profiling_delegate(
              event_tracer,
              kVgfNeuralStatisticsDelegateEventName,
              /*delegate_debug_id=*/-1);

      std::string neural_statistics_metadata =
          repr->collect_neural_statistics_metadata();

      event_tracer_end_profiling_delegate(
          event_tracer,
          neural_statistics_event,
          neural_statistics_metadata.data(),
          neural_statistics_metadata.size());
    }

    EventTracerEntry copy_outputs_event = event_tracer_start_profiling_delegate(
        event_tracer,
        "VGF_COPY_OUTPUTS",
        /*delegate_debug_id=*/-1);
#endif

    // Only owned/fallback outputs require a host copy. Imported output views
    // were active during dispatch and already refer to the EValue storage.
    for (size_t output_rel_idx = 0; output_rel_idx < output_count;
         ++output_rel_idx) {
      const size_t output_arg_idx = input_count + output_rel_idx;
      const int io_idx = repr->model_output_io_index[output_rel_idx];
      const BoundaryIoMode mode = output_modes[output_rel_idx];
      if (mode == BoundaryIoMode::kImportedHost) {
        continue;
      }
      if (!repr->invalidate_io_host_reads(static_cast<size_t>(io_idx))) {
        ET_LOG(Error, "Failed to invalidate VGF output IO %d", io_idx);
        return Error::Internal;
      }
      if (mode == BoundaryIoMode::kOwnedMapped) {
        continue;
      }

      Tensor* tensor = &args[output_arg_idx]->toTensor();
      IO* io = &repr->IOs[static_cast<size_t>(io_idx)];
      const size_t io_size = tensor->nbytes();

      ET_LOG(Debug, "Copy output IO[%d] -> args[%zu]", io_idx, output_arg_idx);
      void* data = nullptr;
      if (!repr->map_io(io, &data)) {
#ifdef ET_EVENT_TRACER_ENABLED
        event_tracer_end_profiling_delegate(event_tracer, copy_outputs_event);
        event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
        ET_LOG(Error, "Failed to map Vulkan output IO memory");
        return Error::Internal;
      }
      VGF_STATS_MEMCPY_OUT(tensor->mutable_data_ptr(), data, io_size);
      repr->unmap_io(io);
    }

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, copy_outputs_event);
#endif

    // Imported host memory is execution-scoped: restore all owned tensor
    // descriptors and destroy imported Vulkan objects before the EValue caller
    // regains control and may free or reuse its tensor storage.
    if (!zero_copy_cleanup.finish()) {
#ifdef ET_EVENT_TRACER_ENABLED
      event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif
      ET_LOG(Error, "Failed to release execution-scoped VGF zero-copy imports");
      return Error::Internal;
    }

#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_end_profiling_delegate(event_tracer, vgf_execute_event);
#endif

    VGF_STATS_SUCCESS();
    return Error::Ok;
  }

  void destroy(DelegateHandle* handle) const override {
    if (handle == nullptr) {
      return;
    }
    auto* self = const_cast<VGFBackend*>(this);
    const std::lock_guard<std::mutex> lock(mutex_);
    ET_CHECK_MSG(live_delegates_ > 0, "Unbalanced VGF delegate destruction");
    VgfRepr* repr = static_cast<VgfRepr*>(handle);
    const bool legacy_device = !repr->uses_shared_device();
    // destroy() already holds mutex_; unregister before freeing the IO.
    self->mapped_boundary_reprs_.erase(
        std::remove_if(
            self->mapped_boundary_reprs_.begin(),
            self->mapped_boundary_reprs_.end(),
            [repr](const MappedBoundaryEntry& entry) {
              return entry.repr == repr;
            }),
        self->mapped_boundary_reprs_.end());
    // A failed execution may have submitted work without completing its
    // fence wait. Drain it before freeing any per-delegate resources.
    repr->~VgfRepr();
    --self->live_delegates_;
    if (legacy_device) {
      ET_CHECK_MSG(
          live_legacy_delegates_ > 0, "Unbalanced legacy VGF destruction");
      --self->live_legacy_delegates_;
    }
    self->release_basics_if_unused();
  }

 private:
  static bool dispatch(
      VgfRepr& repr,
      executorch::runtime::EventTracer* tracer) {
    if (repr.execute_vgf(tracer)) {
      return true;
    }
    ET_LOG(Error, "Failed to execute the VGF representation");
    // A failed fence wait can leave work referencing caller resources.
    if (repr.is_execution_valid() &&
        repr.wait_for_completion_locked() == VK_ERROR_DEVICE_LOST) {
      ET_LOG(
          Error,
          "VGF device lost during execution; tearing down the VGF "
          "representation before returning");
      repr.invalidate_execution_state();
    }
    return false;
  }

  // Call only with mutex_ held, after destroying the last VgfRepr (or
  // when a probe/initialization failed without publishing a handle).
  // Any submitted work must have been drained before freeing the repr.
  void release_basics_if_unused() {
    if (live_legacy_delegates_ != 0) {
      return;
    }
    if (vk_command_pool != VK_NULL_HANDLE) {
      vkDestroyCommandPool(vk_device, vk_command_pool, nullptr);
      vk_command_pool = VK_NULL_HANDLE;
    }
    if (vk_device != VK_NULL_HANDLE) {
      vkDestroyDevice(vk_device, nullptr);
      vk_device = VK_NULL_HANDLE;
    }
    if (vk_instance != VK_NULL_HANDLE) {
      if (!instance_lifetime_) {
        vkDestroyInstance(vk_instance, nullptr);
      }
      vk_instance = VK_NULL_HANDLE;
    }
    instance_lifetime_.reset();
    vk_physical_device = VK_NULL_HANDLE;
    vk_queue = VK_NULL_HANDLE;
    vk_queue_family_index = UINT32_MAX;
    neural_statistics_config_ = {};
    neural_statistics_device_enabled_ = false;
    host_memory_import_capabilities_ = {};
    is_initialized_ = false;
    // Do not call volkFinalize(): the Vulkan backend shares the loader.
  }

  struct MappedBoundaryEntry {
    const executorch::runtime::MemoryAllocator* method_allocator = nullptr;
    VgfRepr* repr = nullptr;
    uint64_t generation = 0;
  };

  mutable std::mutex mutex_;
  // The registry and sequence counter are protected by mutex_.
  std::vector<MappedBoundaryEntry> mapped_boundary_reprs_;
  uint64_t next_mapped_boundary_generation_ = 1;
  size_t live_delegates_ = 0;
  size_t live_legacy_delegates_ = 0;
  VkInstance vk_instance = VK_NULL_HANDLE;
  VkPhysicalDevice vk_physical_device = VK_NULL_HANDLE;
  VkDevice vk_device = VK_NULL_HANDLE;
  VkQueue vk_queue = VK_NULL_HANDLE;
  VkCommandPool vk_command_pool = VK_NULL_HANDLE;
  uint32_t vk_queue_family_index = UINT32_MAX;
  VgfNeuralStatisticsRuntimeConfig neural_statistics_config_{};
  bool neural_statistics_device_enabled_ = false;
  VgfHostMemoryImportCapabilities host_memory_import_capabilities_{};
  std::shared_ptr<void> instance_lifetime_;
  bool is_initialized_ = false;
};

// cppcheck-suppress unusedFunction
executorch::runtime::Error get_vgf_mapped_boundary_buffer(
    const executorch::runtime::MemoryAllocator* method_allocator,
    bool input,
    size_t argument_index,
    VgfMappedBoundaryBuffer* buffer) noexcept {
  if (method_allocator == nullptr || buffer == nullptr) {
    return Error::InvalidArgument;
  }
  *buffer = {};
  const auto* backend = static_cast<const VGFBackend*>(
      executorch::runtime::get_backend_class("VgfBackend"));
  if (backend == nullptr) {
    return Error::NotFound;
  }
  return backend->get_mapped_boundary_buffer(
      method_allocator, input, argument_index, buffer);
}

namespace {
auto cls = VGFBackend();
Backend backend{"VgfBackend", &cls};
static auto success_with_compiler = register_backend(backend);
} // namespace

VkResult vkml_allocate_basics(
    VkInstance* instance,
    VkPhysicalDevice* physical_device,
    VkDevice* device,
    VkQueue* queue,
    VkCommandPool* command_pool,
    uint32_t* queue_family_index,
    bool request_neural_statistics,
    bool* neural_statistics_device_enabled,
    bool request_host_memory_import,
    VgfHostMemoryImportCapabilities* host_memory_import_capabilities,
    std::shared_ptr<void>* instance_lifetime,
    vulkan_shared::SharedVulkanDeviceCreateInfo* shared_info) {
  VkResult result;

  if (neural_statistics_device_enabled != nullptr) {
    *neural_statistics_device_enabled = false;
  }
  if (host_memory_import_capabilities != nullptr) {
    *host_memory_import_capabilities = {};
  }

#if defined(EXECUTORCH_VGF_SHARED_DEVICE) && EXECUTORCH_VGF_SHARED_DEVICE
  // One instance-loaded Volk dispatch domain, including availability probes and
  // non-shared VGF execution in a combined build. Never switch global dispatch
  // to a private instance or a single logical device.
  if (instance_lifetime == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  try {
    auto owner = vkcompute::vkapi::runtime_owner();
    if (owner->instance_api_version() < VK_API_VERSION_1_3) {
      ET_LOG(Error, "VGF requires a loader supporting Vulkan 1.3");
      return VK_ERROR_INCOMPATIBLE_DRIVER;
    }
    *instance = owner->instance();
    *instance_lifetime = std::move(owner);
  } catch (const std::exception& error) {
    ET_LOG(Error, "VGF canonical instance creation failed: %s", error.what());
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (!vkCreateTensorARM) {
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }
#else
  if (VK_SUCCESS != volkInitialize()) {
    ET_LOG(Error, "Volk failed to initialize");
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  VkApplicationInfo app_info{
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pNext = nullptr,
      .pApplicationName = "VGF",
      .applicationVersion = 0,
      .pEngineName = "executorch",
      .engineVersion = 0,
      .apiVersion = VK_API_VERSION_1_3,
  };

  std::vector<const char*> requested_extensions;
  VkInstanceCreateFlags instance_flags = 0;

#ifdef __APPLE__
  instance_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;

  uint32_t extension_count = 0;
  result = vkEnumerateInstanceExtensionProperties(
      nullptr, &extension_count, nullptr);

  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to enumerate instance extensions");
    return result;
  }

  std::vector<VkExtensionProperties> extension_properties(extension_count);
  result = vkEnumerateInstanceExtensionProperties(
      nullptr, &extension_count, extension_properties.data());

  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to enumerate instance extensions");
    return result;
  }

  if (std::any_of(
          extension_properties.begin(),
          extension_properties.end(),
          [](const auto& extension) {
            return strcmp(
                       VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
                       extension.extensionName) == 0;
          })) {
    requested_extensions.push_back(
        VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
  }

  if (requested_extensions.empty()) {
    ET_LOG(Error, "VK_KHR_portability_enumeration not found");
  }

#endif

  VkInstanceCreateInfo instance_info{
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pNext = nullptr,
      .flags = instance_flags,
      .pApplicationInfo = &app_info,
      .enabledLayerCount = 0,
      .ppEnabledLayerNames = nullptr,
      .enabledExtensionCount =
          static_cast<uint32_t>(requested_extensions.size()),
      .ppEnabledExtensionNames = requested_extensions.data(),
  };
  result = vkCreateInstance(&instance_info, nullptr, instance);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to create VkInstance");
    // Failed creation leaves the output undefined; do not destroy it.
    *instance = VK_NULL_HANDLE;
    return result;
  }
  volkLoadInstance(*instance);

  // Bail out if the driver lacks ARM tensor/datagraph extensions.
  if (!vkCreateTensorARM) {
    ET_LOG(
        Error,
        "Vulkan driver does not support ARM tensor extensions (VK_ARM_tensors)");
    vkDestroyInstance(*instance, nullptr);
    *instance = VK_NULL_HANDLE;
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

#endif

  // Pick first GPU
  uint32_t gpu_count = 0;
  vkEnumeratePhysicalDevices(*instance, &gpu_count, nullptr);
  if (gpu_count == 0) {
    ET_LOG(Error, "Found no suitable devices");
    return VK_ERROR_UNKNOWN;
  }
  vector<VkPhysicalDevice> gpus(gpu_count);
  result = vkEnumeratePhysicalDevices(*instance, &gpu_count, gpus.data());
  *physical_device = gpus[0];
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to select physical device");
    return result;
  }

  VkPhysicalDeviceProperties device_properties{};
  vkGetPhysicalDeviceProperties(*physical_device, &device_properties);
  if (device_properties.apiVersion < VK_API_VERSION_1_3) {
    ET_LOG(Error, "VGF requires Vulkan 1.3");
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  }

  // VGF_FUSED_GRAPHICS_QUEUE_BEGIN: optional strict queue selection.
  const char* graphics_env =
      std::getenv("EXECUTORCH_VGF_FUSED_REQUIRE_GRAPHICS_QUEUE");
  const bool require_graphics_queue = graphics_env != nullptr &&
      graphics_env[0] == '1' && graphics_env[1] == '\0';
  // Find suitable queue family
  uint32_t qf_count;
  vkGetPhysicalDeviceQueueFamilyProperties(
      *physical_device, &qf_count, nullptr);
  vector<VkQueueFamilyProperties> qps(qf_count);
  vkGetPhysicalDeviceQueueFamilyProperties(
      *physical_device, &qf_count, qps.data());
  uint32_t qf = UINT32_MAX;
  for (uint32_t i = 0; i < qf_count; ++i) {
    constexpr VkQueueFlags compute_and_graph =
        VK_QUEUE_COMPUTE_BIT | VK_QUEUE_DATA_GRAPH_BIT_ARM;
    const VkQueueFlags flags = qps[i].queueFlags;
    const VkQueueFlags fused_required =
        VK_QUEUE_GRAPHICS_BIT | compute_and_graph;

    // Fused work needs graphics + compute + data-graph on one queue.
    // Shared VGF/Vulkan needs compute + data-graph.
    // Standalone VGF retains its historical either-flag policy.
    const bool suitable = require_graphics_queue
        ? (flags & fused_required) == fused_required
        : (shared_info != nullptr
               ? (flags & compute_and_graph) == compute_and_graph
               : (flags & compute_and_graph) != 0);

    if (qps[i].queueCount > 0 && suitable) {
      qf = i;
      break;
    }
  }
  if (qf == UINT32_MAX) {
    ET_LOG(
        Error,
        "%s",
        require_graphics_queue
            ? "No queue family supports graphics + compute + data graph"
            : "Failed to find suitable queue");
    return VK_ERROR_UNKNOWN;
  }
  if (queue_family_index != nullptr) {
    *queue_family_index = qf;
  }

  // Device with ML tensor extension
  float qp = 1.0f;
  VkDeviceQueueCreateInfo queue_info{
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .queueFamilyIndex = qf,
      .queueCount = 1,
      .pQueuePriorities = &qp,
  };

  // Query features
  VkPhysicalDeviceTensorFeaturesARM available_tensor{};
  available_tensor.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM;
  VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT available_replicated{};
  available_replicated.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
  available_replicated.pNext = &available_tensor;
  VkPhysicalDeviceVulkan13Features available_13{};
  available_13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  available_13.pNext = &available_replicated;
  VkPhysicalDeviceShaderBfloat16FeaturesKHR available_bfloat16{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
      .pNext = &available_13,
  };
  VkPhysicalDeviceVulkan12Features available_12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &available_bfloat16,
  };
  VkPhysicalDeviceVulkan11Features available_11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &available_12,
  };
  VkPhysicalDeviceDataGraphFeaturesARM available_graph{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM, &available_11};
  VkPhysicalDeviceFeatures2 available_2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &available_graph,
  };
#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
  const bool skip_neural_statistics_feature_check =
      env_flag_enabled(kVgfSkipNeuralStatisticsFeatureCheckEnv);
  VkPhysicalDeviceDataGraphNeuralAcceleratorStatisticsFeaturesARM
      available_neural_statistics{
          .sType =
              VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_FEATURES_ARM,
          .pNext = &available_graph,
          .dataGraphNeuralAcceleratorStatistics = VK_FALSE,
      };
  if (!skip_neural_statistics_feature_check) {
    available_2.pNext = &available_neural_statistics;
  } else {
    ET_LOG(
        Info,
        "Skipping checking whether neural statistics is supported since EXECUTORCH_VGF_SKIP_NEURAL_STATISTICS_FEATURE_CHECK is enabled");
  }
#endif
  vkGetPhysicalDeviceFeatures2(*physical_device, &available_2);

  if (!vgf_data_graph_features_supported(available_graph)) {
    ET_LOG(
        Error,
        "VGF requires VK_ARM_data_graph features dataGraph and "
        "dataGraphShaderModule (reported dataGraph=%u, "
        "dataGraphShaderModule=%u)",
        available_graph.dataGraph,
        available_graph.dataGraphShaderModule);
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  if (!available_tensor.tensors || !available_tensor.shaderTensorAccess ||
      !available_13.synchronization2 || !available_13.maintenance4 ||
      !available_13.pipelineCreationCacheControl ||
      !available_12.hostQueryReset || !available_12.storageBuffer8BitAccess ||
      !available_12.shaderInt8 || !available_12.vulkanMemoryModel ||
      !available_2.features.shaderInt16 || !available_2.features.shaderInt64) {
    ET_LOG(Error, "Required VGF device features are unavailable");
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  // Select features
  VkPhysicalDeviceShaderBfloat16FeaturesKHR features_bfloat16{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
      .pNext = nullptr,
      .shaderBFloat16Type = VK_FALSE,
  };
  VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT features_c{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
      nullptr};
  features_c.shaderReplicatedComposites = VK_FALSE;
  VkPhysicalDeviceVulkan13Features features_13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, nullptr};
  features_13.synchronization2 = true;
  features_13.maintenance4 = true;
  features_13.pipelineCreationCacheControl = true;
  if (shared_info != nullptr) {
    // Optional ET-VK fast paths; do not change standalone VGF policy.
    features_13.shaderIntegerDotProduct = available_13.shaderIntegerDotProduct;
    features_13.subgroupSizeControl = available_13.subgroupSizeControl;
    features_13.computeFullSubgroups =
        available_13.subgroupSizeControl && available_13.computeFullSubgroups;
  }
  features_13.pNext = nullptr;
  VkPhysicalDeviceVulkan12Features features_12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, nullptr};
  features_12.hostQueryReset = true;
  features_12.storageBuffer8BitAccess = true;
  features_12.uniformAndStorageBuffer8BitAccess =
      available_12.uniformAndStorageBuffer8BitAccess;
  features_12.shaderInt8 = true;
  features_12.shaderFloat16 = available_12.shaderFloat16;
  features_12.vulkanMemoryModel = true;
  features_12.vulkanMemoryModelDeviceScope =
      available_12.vulkanMemoryModelDeviceScope;
  features_12.pNext = &features_13;
  VkPhysicalDeviceVulkan11Features features_11{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, nullptr};
  features_11.storageBuffer16BitAccess = available_11.storageBuffer16BitAccess;
  features_11.uniformAndStorageBuffer16BitAccess =
      available_11.uniformAndStorageBuffer16BitAccess;
  features_11.pNext = &features_12;
  VkPhysicalDeviceTensorFeaturesARM features_tensor{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM, nullptr};
  features_tensor.shaderTensorAccess = true;
  features_tensor.tensors = true;
  features_tensor.pNext = &features_11;
  VkPhysicalDeviceDataGraphFeaturesARM features_graph =
      make_vgf_data_graph_features(&features_tensor);
#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
  VkPhysicalDeviceDataGraphNeuralAcceleratorStatisticsFeaturesARM
      features_neural_statistics{
          .sType =
              VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_FEATURES_ARM,
          .pNext = &features_tensor,
          .dataGraphNeuralAcceleratorStatistics = VK_FALSE,
      };
#endif

  VkPhysicalDeviceFeatures device_features = {};
  device_features.shaderInt16 = VK_TRUE;
  device_features.shaderInt64 = VK_TRUE;
  if (shared_info != nullptr) {
    device_features.shaderFloat64 = available_2.features.shaderFloat64;
  }

  // Extension strings to enable
  auto dev_exts = {
      "VK_ARM_tensors",
      "VK_ARM_data_graph",
      "VK_KHR_maintenance4",
      "VK_KHR_maintenance5",
      "VK_KHR_deferred_host_operations",
      "VK_EXT_shader_replicated_composites"};

  uint32_t exts = 0;
  vkEnumerateDeviceExtensionProperties(
      *physical_device, nullptr, &exts, nullptr);
  vector<VkExtensionProperties> available(exts);
  vkEnumerateDeviceExtensionProperties(
      *physical_device, nullptr, &exts, available.data());

  vector<const char*> requested_exts;

  bool enable_host_memory_import_device = false;
#if defined(VK_EXT_external_memory_host)
  const bool host_memory_import_advertised = std::any_of(
      available.begin(), available.end(), [](const auto& ext_avail) {
        return std::strcmp(
                   VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
                   ext_avail.extensionName) == 0;
      });

  VkDeviceSize min_imported_host_pointer_alignment = 0;
  if (host_memory_import_advertised) {
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_memory_properties{
        .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
        .pNext = nullptr,
    };
    VkPhysicalDeviceProperties2 properties_2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &host_memory_properties,
    };
    vkGetPhysicalDeviceProperties2(*physical_device, &properties_2);
    min_imported_host_pointer_alignment =
        host_memory_properties.minImportedHostPointerAlignment;
  }

  if (host_memory_import_capabilities != nullptr) {
    host_memory_import_capabilities->physical_device_advertised =
        host_memory_import_advertised;
    host_memory_import_capabilities->min_imported_host_pointer_alignment =
        min_imported_host_pointer_alignment;
  }

  enable_host_memory_import_device = vgf_host_memory_import_should_be_enabled(
      request_host_memory_import, host_memory_import_advertised);
  if (enable_host_memory_import_device) {
    requested_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
  } else if (request_host_memory_import) {
    ET_LOG(
        Debug,
        "%s was requested but the Vulkan physical device does not expose %s",
        kVgfZeroCopyBuildOption,
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
  }
#else
  if (request_host_memory_import) {
    ET_LOG(
        Debug,
        "%s was requested but Vulkan headers do not expose "
        "VK_EXT_external_memory_host",
        kVgfZeroCopyBuildOption);
  }
#endif

  const bool bfloat16_extension_available = std::any_of(
      available.begin(), available.end(), [](const auto& ext_avail) {
        return std::strcmp(
                   VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME,
                   ext_avail.extensionName) == 0;
      });
  const bool bfloat16_feature_available =
      available_bfloat16.shaderBFloat16Type == VK_TRUE;

  if (bfloat16_extension_available && bfloat16_feature_available) {
    requested_exts.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
    features_bfloat16.shaderBFloat16Type = VK_TRUE;
    features_13.pNext = &features_bfloat16;
    ET_LOG(
        Info,
        "Enabled %s with shaderBFloat16Type",
        VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  } else if (!bfloat16_extension_available) {
    ET_LOG(
        Info,
        "VGF BF16 shaders are unavailable: Vulkan device does not expose %s",
        VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  } else {
    ET_LOG(
        Info,
        "VGF BF16 shaders are unavailable: shaderBFloat16Type is not supported");
  }

#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
  const bool neural_statistics_extension_available = std::any_of(
      available.begin(), available.end(), [](const auto& ext_avail) {
        return std::strcmp(
                   VK_ARM_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_EXTENSION_NAME,
                   ext_avail.extensionName) == 0;
      });
  const bool neural_statistics_feature_available =
      available_neural_statistics.dataGraphNeuralAcceleratorStatistics ==
      VK_TRUE;
  const bool enable_neural_statistics_device = request_neural_statistics &&
      neural_statistics_extension_available &&
      (skip_neural_statistics_feature_check ||
       neural_statistics_feature_available);

  if (request_neural_statistics && !neural_statistics_extension_available) {
    ET_LOG(
        Info,
        "%s was requested but the Vulkan device does not expose %s",
        kVgfNeuralStatisticsEnableEnv,
        VK_ARM_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_EXTENSION_NAME);
  } else if (
      request_neural_statistics && !skip_neural_statistics_feature_check &&
      !neural_statistics_feature_available) {
    ET_LOG(
        Info,
        "%s was requested but dataGraphNeuralAcceleratorStatistics is not supported",
        kVgfNeuralStatisticsEnableEnv);
  }

  if (enable_neural_statistics_device) {
    requested_exts.push_back(
        VK_ARM_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_EXTENSION_NAME);
    features_neural_statistics.dataGraphNeuralAcceleratorStatistics = VK_TRUE;
    features_graph.pNext = &features_neural_statistics;
    if (neural_statistics_device_enabled != nullptr) {
      *neural_statistics_device_enabled = true;
    }
  }
#else
  if (request_neural_statistics) {
    ET_LOG(
        Info,
        "%s was requested but Vulkan headers do not expose "
        "VK_ARM_data_graph_neural_accelerator_statistics",
        kVgfNeuralStatisticsEnableEnv);
  }
#endif

  // This extension enables the optional SPIR-V ReplicatedCompositesEXT
  // capability. Models that actually use it still need device support.
  const bool replicated_composites_extension_available = std::any_of(
      available.begin(), available.end(), [](const auto& extension) {
        return std::strcmp(
                   extension.extensionName,
                   VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME) == 0;
      });
  if (replicated_composites_extension_available &&
      available_replicated.shaderReplicatedComposites == VK_TRUE) {
    features_c.shaderReplicatedComposites = VK_TRUE;
    // Chain on top of BF16, if BF16 was independently selected above.
    features_c.pNext = features_13.pNext;
    features_13.pNext = &features_c;
  } else {
    ET_LOG(
        Info,
        "Optional VK_EXT_shader_replicated_composites is unsupported; "
        "VGF shaders using ReplicatedCompositesEXT will require a "
        "different driver or shader recompilation");
  }

#if defined(VK_KHR_cooperative_matrix)
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR features_cooperative_matrix{};
  features_cooperative_matrix.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  const bool cooperative_matrix_extension_available = std::any_of(
      available.begin(), available.end(), [](const auto& extension) {
        return std::strcmp(
                   extension.extensionName,
                   VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
      });
  if (shared_info != nullptr && cooperative_matrix_extension_available) {
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR available_cooperative_matrix{};
    available_cooperative_matrix.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 available_cooperative_features{};
    available_cooperative_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    available_cooperative_features.pNext = &available_cooperative_matrix;
    vkGetPhysicalDeviceFeatures2(
        *physical_device, &available_cooperative_features);
    if (available_cooperative_matrix.cooperativeMatrix == VK_TRUE) {
      features_cooperative_matrix.cooperativeMatrix = VK_TRUE;
      // Preserve the independently enabled BF16/replicated-composites chain.
      features_cooperative_matrix.pNext = features_13.pNext;
      features_13.pNext = &features_cooperative_matrix;
      requested_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
  }
#endif

  for (auto& ext : dev_exts) {
    bool found = false;
    for (auto const& ext_avail : available) {
      if (strcmp(ext, ext_avail.extensionName) == 0) {
        found = true;
        requested_exts.push_back(ext);
      }
    }
    if (found == false) {
      // maintenance4 is enabled through core Vulkan 1.3 above.
      if (std::strcmp(ext, "VK_KHR_maintenance4") == 0 ||
          std::strcmp(
              ext, VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME) == 0) {
        continue;
      }
      // Legacy VGF tolerated these optional extensions; shared devices
      // require them because the registered Vulkan contract does.
      if (shared_info == nullptr &&
          (std::strcmp(ext, "VK_KHR_maintenance5") == 0 ||
           std::strcmp(ext, "VK_KHR_deferred_host_operations") == 0)) {
        ET_LOG(Info, "Optional VGF extension unavailable: %s", ext);
        continue;
      }
      ET_LOG(Error, "Required VGF extension is missing: %s", ext);
      return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
  }

  // Create the device with our subset of features
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &queue_info;
  dci.enabledExtensionCount = requested_exts.size();
  dci.ppEnabledExtensionNames = requested_exts.data();
  ;
  dci.pEnabledFeatures = &device_features;
  dci.pNext = &features_graph;
  result = vkCreateDevice(*physical_device, &dci, nullptr, device);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to create VkDevice");
    // Failed creation leaves the output undefined; do not destroy it.
    *device = VK_NULL_HANDLE;
    return result;
  }
#if defined(EXECUTORCH_VGF_SHARED_DEVICE) && EXECUTORCH_VGF_SHARED_DEVICE
  // Combined build: multiple VkDevices share Volk's instance dispatch.
  // Do not overwrite it with a per-device function-pointer table.
#else
  // VGF-only builds preserve their historical device-level dispatch.
  volkLoadDevice(*device);
#endif

  if (host_memory_import_capabilities != nullptr) {
    // Only a successful vkCreateDevice makes extension enablement
    // authoritative. Physical-device advertisement alone is insufficient for
    // later zero-copy code to use VK_EXT_external_memory_host device
    // functionality.
    host_memory_import_capabilities->logical_device_enabled =
        enable_host_memory_import_device;
    ET_LOG(
        Info,
        "VGF host memory import: requested=%d advertised=%d enabled=%d "
        "minImportedHostPointerAlignment=%llu",
        static_cast<int>(request_host_memory_import),
        static_cast<int>(
            host_memory_import_capabilities->physical_device_advertised),
        static_cast<int>(
            host_memory_import_capabilities->logical_device_enabled),
        static_cast<unsigned long long>(
            host_memory_import_capabilities
                ->min_imported_host_pointer_alignment));
  }

  vkGetDeviceQueue(*device, qf, 0, queue);

  if (shared_info != nullptr) {
    shared_info->instance = *instance;
    shared_info->physical_device = *physical_device;
    shared_info->device = *device;
    shared_info->queue = *queue;
    shared_info->queue_family_index = qf;
    shared_info->enabled_device_extensions.clear();
    for (const char* extension : requested_exts) {
      shared_info->enabled_device_extensions.emplace_back(extension);
    }
    auto& f = shared_info->enabled_device_features;
    f = {};
    f.shader_int16 = device_features.shaderInt16 == VK_TRUE;
    f.shader_int64 = device_features.shaderInt64 == VK_TRUE;
    f.shader_float64 = device_features.shaderFloat64 == VK_TRUE;
    f.storage_buffer_16bit_access =
        features_11.storageBuffer16BitAccess == VK_TRUE;
    f.uniform_and_storage_buffer_16bit_access =
        features_11.uniformAndStorageBuffer16BitAccess == VK_TRUE;
    f.storage_push_constant_16 = features_11.storagePushConstant16 == VK_TRUE;
    f.storage_input_output_16 = features_11.storageInputOutput16 == VK_TRUE;
    f.storage_buffer_8bit_access =
        features_12.storageBuffer8BitAccess == VK_TRUE;
    f.uniform_and_storage_buffer_8bit_access =
        features_12.uniformAndStorageBuffer8BitAccess == VK_TRUE;
    f.storage_push_constant_8 = features_12.storagePushConstant8 == VK_TRUE;
    f.shader_float16 = features_12.shaderFloat16 == VK_TRUE;
    f.shader_int8 = features_12.shaderInt8 == VK_TRUE;
    f.shader_integer_dot_product =
        features_13.shaderIntegerDotProduct == VK_TRUE;
    f.subgroup_size_control = features_13.subgroupSizeControl == VK_TRUE;
    f.compute_full_subgroups = features_13.computeFullSubgroups == VK_TRUE;
#if defined(VK_KHR_cooperative_matrix)
    f.cooperative_matrix =
        features_cooperative_matrix.cooperativeMatrix == VK_TRUE;
#endif
    f.arm_tensors = features_tensor.tensors == VK_TRUE;
    f.arm_shader_tensor_access = features_tensor.shaderTensorAccess == VK_TRUE;
    f.arm_data_graph = features_graph.dataGraph == VK_TRUE;
    f.arm_data_graph_shader_module =
        features_graph.dataGraphShaderModule == VK_TRUE;
    f.synchronization2 = features_13.synchronization2 == VK_TRUE;
    f.maintenance4 = features_13.maintenance4 == VK_TRUE;
    f.pipeline_creation_cache_control =
        features_13.pipelineCreationCacheControl == VK_TRUE;
    f.host_query_reset = features_12.hostQueryReset == VK_TRUE;
    f.vulkan_memory_model = features_12.vulkanMemoryModel == VK_TRUE;
    f.vulkan_memory_model_device_scope =
        features_12.vulkanMemoryModelDeviceScope == VK_TRUE;
    f.shader_replicated_composites =
        features_c.shaderReplicatedComposites == VK_TRUE;
    f.shader_bfloat16 = features_bfloat16.shaderBFloat16Type == VK_TRUE;
#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
    f.arm_data_graph_neural_statistics =
        features_neural_statistics.dataGraphNeuralAcceleratorStatistics ==
        VK_TRUE;
#endif
  }
  if (command_pool == nullptr) {
    return VK_SUCCESS;
  }

  VkCommandPoolCreateInfo poolInfo{
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .pNext = nullptr,
      // VGF records a persistent per-repr command buffer. Host-memory import
      // may later rebind descriptors and re-record only that command buffer.
      // Keep the legacy flags=0 behavior unless the extension is truly enabled.
      .flags = vgf_command_pool_flags(enable_host_memory_import_device),
      .queueFamilyIndex = qf,
  };
  result = vkCreateCommandPool(*device, &poolInfo, nullptr, command_pool);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to create VkCommandPool");
    // Failed creation leaves the output undefined; do not destroy it.
    *command_pool = VK_NULL_HANDLE;
    return result;
  }

  return result;
}

} // namespace vgf
} // namespace backends
} // namespace executorch
