/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2024-2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file
 *
 * This tool can run ExecuTorch model files that only use operators that
 * are covered by the portable kernels, with possible delegate to the
 * test_backend_compiler_lib.
 *
 * It sets all input tensor data to ones, and assumes that the outputs are
 * all fp32 tensors.
 */

#include <cstdint>
#ifdef ET_BUNDLE_IO_ENABLED
#include <filesystem>
#endif // ET_BUNDLE_IO_ENABLED
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <unordered_map>

#include <gflags/gflags.h>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/evalue_util/print_evalue.h>
#include <executorch/extension/flat_tensor/flat_tensor_data_map.h>
#include <executorch/extension/runner_util/inputs.h>
#include <executorch/runtime/core/device_memory_buffer.h>
#include <executorch/runtime/core/event_tracer.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/log.h>
#include <executorch/runtime/platform/platform.h>
#include <executorch/runtime/platform/runtime.h>
#ifdef ET_EVENT_TRACER_ENABLED
#include <executorch/devtools/etdump/etdump_flatcc.h>
#endif // ET_EVENT_TRACER_ENABLED

#if defined(ET_USE_THREADPOOL)
#include <executorch/extension/threadpool/cpuinfo_utils.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/extension/threadpool/threadpool_guard.h>
#endif

#ifdef ET_BUNDLE_IO_ENABLED
#include <executorch/devtools/bundled_program/bundled_program.h>
#endif

static uint8_t method_allocator_pool[4 * 1024U * 1024U]; // 4 MB

static uint8_t temp_allocator_pool[1024U * 1024U];

DEFINE_string(
    model_path,
    "model.pte",
    "Model serialized in flatbuffer format.");
DEFINE_string(data_path, "", "Path to data file (.ptd).");
DEFINE_string(inputs, "", "Comma-separated list of input files");
DEFINE_string(
    input_shapes,
    "",
    "Per-input shapes, one comma-separated entry per method input, dims joined "
    "by 'x' (e.g. \"1x98,1x50x256,1x1x98\"). Inputs are resized to these "
    "shapes before execute. An empty entry leaves that input alone, which is "
    "how a non-tensor input, or a tensor to keep at its bound, is skipped (e.g. "
    "\"1x98,,1x1x98\"). The entry count has to match the input count exactly. "
    "This is the only way to run a model with dynamic shapes below its upper "
    "bound from this runner; without it every execution uses the bound. Input "
    "files are still upper-bound sized, the surplus is ignored. Not supported "
    "for bundled programs, whose inputs and reference outputs are recorded "
    "together.");
DEFINE_string(
    output_file,
    "",
    "Base name of output file. If not empty output will be written to the file(s).");
DEFINE_bool(
    server_mode,
    false,
    "Run continuously, executing one inference per line read from stdin. "
    "In server mode, input files specified by --inputs are re-read before each "
    "execution and outputs are overwritten under --output_file.");
DEFINE_string(
    server_methods,
    "",
    "Comma-separated list of methods to load together in --server_mode. "
    "Requires at least two distinct names and cannot be combined with "
    "--method_name. Send a method name followed by a newline for every "
    "execution.");

DEFINE_string(
    print_output,
    "summary",
    "Output printing mode: 'none' to suppress, 'summary' for first/last 100 elements, 'all' for everything.");
DEFINE_uint32(num_executions, 1, "Number of times to run the model.");
DEFINE_string(
    method_name,
    "",
    "Name of the method to run. If empty, uses the first method in the program. "
    "Cannot be combined with --server_methods.");
#ifdef ET_EVENT_TRACER_ENABLED
DEFINE_string(etdump_path, "model.etdump", "Write ETDump data to this path.");
#endif // ET_EVENT_TRACER_ENABLED
DEFINE_int32(
    cpu_threads,
    -1,
    "Number of CPU threads for inference. Defaults to -1, which implies we'll use a heuristic to derive the # of performant cores for a specific device.");
#if defined(ET_ENABLE_VGF_INPUT_DUMP)
DEFINE_string(
    vgf_input_dump_dir,
    "",
    "Directory for Arm VGF delegate-boundary input dumps. Empty disables dumping.");

DEFINE_bool(
    dump_vgf_inputs_and_exit,
    false,
    "Dump Arm VGF delegate-boundary inputs from the first VGFBackend::execute() "
    "call and stop before VGF dispatch. Requires --vgf_input_dump_dir.");
#endif

#ifdef ET_BUNDLE_IO_ENABLED
DEFINE_double(bundleio_rtol, 0.01, "Relative tolerance for bundled IO.");
DEFINE_double(bundleio_atol, 0.01, "Absolute tolerance for bundled IO.");
#endif

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
#ifdef ET_BUNDLE_IO_ENABLED
using executorch::bundled_program::compute_method_output_error_stats;
using executorch::bundled_program::ErrorStats;
using executorch::bundled_program::verify_method_outputs;
#endif
using executorch::extension::BufferDataLoader;
using executorch::extension::FileDataLoader;
using executorch::extension::FlatTensorDataMap;
using executorch::runtime::DataLoader;
using executorch::runtime::DeviceMemoryBuffer;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::EventTracer;
using executorch::runtime::HierarchicalAllocator;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::MemoryManager;
using executorch::runtime::Method;
using executorch::runtime::MethodMeta;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::etensor::Device;

enum class PrintOutputMode { None, Summary, All };

namespace {

Error load_input_files(
    const std::vector<std::string>& file_paths,
    std::vector<std::string>& inputs_storage,
    std::vector<std::pair<char*, size_t>>& input_buffers) {
  inputs_storage.clear();
  input_buffers.clear();
  inputs_storage.reserve(file_paths.size());

  for (const auto& file_path : file_paths) {
    std::ifstream input_file_handle(
        file_path, std::ios::binary | std::ios::ate);

    if (!input_file_handle) {
      ET_LOG(Error, "Failed to open input file: %s", file_path.c_str());
      return Error::AccessFailed;
    }

    std::streamsize file_size = input_file_handle.tellg();
    input_file_handle.seekg(0, std::ios::beg);
    if (file_size < 0) {
      ET_LOG(Error, "Failed to read input file size: %s", file_path.c_str());
      return Error::Internal;
    }

    // Reserve memory for actual file contents.
    inputs_storage.emplace_back(static_cast<size_t>(file_size), '\0');

    if (!input_file_handle.read(inputs_storage.back().data(), file_size)) {
      ET_LOG(Error, "Failed to read input file: %s", file_path.c_str());
      return Error::AccessFailed;
    }

    input_buffers.emplace_back(
        inputs_storage.back().data(), static_cast<size_t>(file_size));
  }

  return Error::Ok;
}

#if defined(ET_ENABLE_VGF_INPUT_DUMP)
constexpr const char* kVgfDumpInputsDirEnv = "EXECUTORCH_VGF_DUMP_INPUTS_DIR";
constexpr const char* kVgfDumpInputsAndExitEnv =
    "EXECUTORCH_VGF_DUMP_INPUTS_AND_EXIT";
Error set_env_var(const char* name, const std::string& value) {
#if defined(_WIN32)
  return _putenv_s(name, value.c_str()) == 0 ? Error::Ok : Error::Internal;
#else
  return setenv(name, value.c_str(), 1) == 0 ? Error::Ok : Error::Internal;
#endif
}
#endif

bool configure_vgf_input_dump_flags() {
#if defined(ET_ENABLE_VGF_INPUT_DUMP)
  if (FLAGS_dump_vgf_inputs_and_exit && FLAGS_vgf_input_dump_dir.empty()) {
    ET_LOG(
        Error,
        "--dump_vgf_inputs_and_exit requires --vgf_input_dump_dir to be set.");
    return false;
  }

  if (!FLAGS_vgf_input_dump_dir.empty()) {
    Error status = set_env_var(kVgfDumpInputsDirEnv, FLAGS_vgf_input_dump_dir);
    if (status != Error::Ok) {
      ET_LOG(Error, "Failed to set %s.", kVgfDumpInputsDirEnv);
      return false;
    }

    status = set_env_var(
        kVgfDumpInputsAndExitEnv, FLAGS_dump_vgf_inputs_and_exit ? "1" : "0");
    if (status != Error::Ok) {
      ET_LOG(Error, "Failed to set %s.", kVgfDumpInputsAndExitEnv);
      return false;
    }
  }
#endif

  return true;
}

} // namespace

/// Helper to manage resources for ETDump generation
class EventTraceManager {
 public:
  EventTraceManager() : event_tracer_ptr_(nullptr) {
#ifdef ET_EVENT_TRACER_ENABLED
    event_tracer_ptr_ = std::make_shared<executorch::etdump::ETDumpGen>();
#endif // ET_EVENT_TRACER_ENABLED
  }

  EventTracer* get_event_tracer() const {
    return event_tracer_ptr_.get();
  };

  Error write_etdump_to_file() const {
    EventTracer* const event_tracer_ptr = get_event_tracer();
    if (!event_tracer_ptr) {
      return Error::NotSupported;
    }

#ifdef ET_EVENT_TRACER_ENABLED
    executorch::etdump::ETDumpGen* const etdump_ptr =
        static_cast<executorch::etdump::ETDumpGen*>(event_tracer_ptr);

    const char* filename = FLAGS_etdump_path.c_str();

    std::unique_ptr<FILE, decltype(&fclose)> etdump_file(
        fopen(filename, "w+"), fclose);
    if (!etdump_file) {
      ET_LOG(Error, "Failed to open ETDump file at %s.", filename);
      return Error::AccessFailed;
    }

    executorch::etdump::ETDumpResult result = etdump_ptr->get_etdump_data();
    if (result.buf != nullptr && result.size > 0) {
      fwrite((uint8_t*)result.buf, 1, result.size, etdump_file.get());
      free(result.buf);
      ET_LOG(Info, "ETDump written to file '%s'.", filename);
    } else {
      ET_LOG(Error, "No ETDump data available!");
      return Error::NotFound;
    }
#endif // ET_EVENT_TRACER_ENABLED

    return Error::Ok;
  }

 private:
  std::shared_ptr<EventTracer> event_tracer_ptr_;
};

#ifdef ET_BUNDLE_IO_ENABLED
std::vector<uint8_t> try_load_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  ET_CHECK_MSG(
      file.is_open(), "Could not open file '%s'", path.string().c_str());

  const std::size_t nbytes = static_cast<std::size_t>(file.tellg());
  file.seekg(0, std::ios::beg);

  std::vector<uint8_t> file_data(nbytes);
  ET_CHECK_MSG(
      file.read(reinterpret_cast<char*>(file_data.data()), nbytes),
      "Could not load contents of file '%s'",
      path.string().c_str());

  return file_data;
}
#endif

bool is_expected_vgf_dump_stop(Error status) {
#if defined(ET_ENABLE_VGF_INPUT_DUMP)
  return FLAGS_dump_vgf_inputs_and_exit && status == Error::EndOfMethod;
#else
  (void)status;
  return false;
#endif
}

namespace {

/**
 * Resize the method's inputs to the shapes given by --input_shapes.
 *
 * Without this, a model exported with dynamic shapes can only ever be run at
 * its upper bound, because prepare_input_tensors() sizes every input from the
 * bound recorded in the method metadata. Several classes of backend bug are
 * invisible at the bound and only appear below it, so being able to ask for a
 * smaller shape matters for debugging.
 *
 * The spec carries one entry per method input so that position is unambiguous.
 * An empty entry leaves that input untouched, which is how a non-tensor input
 * or a tensor to keep at its bound is skipped.
 */
void resize_inputs_to(Method& method, const std::string& shapes_spec) {
  std::vector<std::string> specs;
  std::stringstream shape_list(shapes_spec);
  std::string spec;
  while (std::getline(shape_list, spec, ',')) {
    specs.push_back(spec);
  }
  // getline drops a trailing empty field, which is a legitimate "skip the last
  // input" entry, so put it back.
  if (!shapes_spec.empty() && shapes_spec.back() == ',') {
    specs.emplace_back();
  }

  ET_CHECK_MSG(
      specs.size() == method.inputs_size(),
      "--input_shapes has %zu entries but the method has %zu inputs; pass one "
      "entry per input and leave an entry empty to skip it",
      specs.size(),
      method.inputs_size());

  for (size_t input_idx = 0; input_idx < specs.size(); ++input_idx) {
    if (specs[input_idx].empty()) {
      continue;
    }
    std::vector<executorch::aten::SizesType> sizes;
    std::stringstream dim_list(specs[input_idx]);
    std::string dim;
    while (std::getline(dim_list, dim, 'x')) {
      sizes.push_back(static_cast<executorch::aten::SizesType>(std::stoi(dim)));
    }
    const auto& input = method.get_input(input_idx);
    ET_CHECK_MSG(
        input.isTensor(),
        "--input_shapes gives a shape for input %zu, which is not a tensor; "
        "leave its entry empty to skip it",
        input_idx);
    auto tensor = input.toTensor();
    const Error status = executorch::ET_RUNTIME_NAMESPACE::resize_tensor(
        tensor,
        executorch::aten::ArrayRef<executorch::aten::SizesType>(
            sizes.data(), sizes.size()));
    ET_CHECK_MSG(
        status == Error::Ok,
        "Resizing input %zu to %s failed with 0x%" PRIx32,
        input_idx,
        specs[input_idx].c_str(),
        static_cast<uint32_t>(status));
  }
  ET_LOG(Info, "Inputs resized to %s", shapes_spec.c_str());
}

} // namespace

int main(int argc, char** argv) {
  executorch::runtime::runtime_init();

  gflags::ParseCommandLineFlags(&argc, &argv, true);
  if (argc != 1) {
    std::string msg = "Extra commandline args:";
    for (int i = 1 /* skip argv[0] (program name) */; i < argc; i++) {
      msg += std::string(" ") + argv[i];
    }
    ET_LOG(Error, "%s", msg.c_str());
    return 1;
  }

  PrintOutputMode print_output_mode;
  if (FLAGS_print_output == "none") {
    print_output_mode = PrintOutputMode::None;
  } else if (FLAGS_print_output == "summary") {
    print_output_mode = PrintOutputMode::Summary;
  } else if (FLAGS_print_output == "all") {
    print_output_mode = PrintOutputMode::All;
  } else {
    ET_LOG(
        Error,
        "Unknown --print_output mode '%s'. Expected 'none', 'summary', or 'all'.",
        FLAGS_print_output.c_str());
    return 1;
  }

  if (!configure_vgf_input_dump_flags()) {
    return 1;
  }

#if defined(ET_USE_THREADPOOL)
  auto cpu_threads = FLAGS_cpu_threads;
  uint32_t num_performant_cores = cpu_threads == -1
      ? ::executorch::extension::cpuinfo::get_num_performant_cores()
      : static_cast<uint32_t>(cpu_threads);
  ET_LOG(
      Info, "Resetting threadpool with num threads = %d", num_performant_cores);
  if (num_performant_cores > 0) {
    ::executorch::extension::threadpool::get_threadpool()
        ->_unsafe_reset_threadpool(num_performant_cores);
  }
  std::optional<::executorch::extension::threadpool::NoThreadPoolGuard>
      opt_guard;
  if (cpu_threads == 1) {
    opt_guard.emplace();
  }
#endif // ET_USE_THREADPOOL

  bool bundle_io = false;
  size_t program_data_len = 0;
  const void* program_data = nullptr;

#ifdef ET_BUNDLE_IO_ENABLED
  std::vector<uint8_t> model_file_data = try_load_file(FLAGS_model_path);
  uint8_t* model_pte = model_file_data.data();
  size_t pte_size = model_file_data.size();
  constexpr size_t testset_idx = 0;

  // Check for bundled IO provided model.
  bundle_io = executorch::bundled_program::is_bundled_program(
      reinterpret_cast<void*>(model_pte), pte_size);

  if (bundle_io) {
    // BundleIO bpte file is provided - dig out the actual model from the data
    // area.
    ET_LOG(Debug, "PTE Model with bundle io detected.");
    Error status = executorch::bundled_program::get_program_data(
        reinterpret_cast<void*>(model_pte),
        pte_size,
        &program_data,
        &program_data_len);

    ET_CHECK_MSG(
        status == Error::Ok,
        "get_program_data() from bundle PTE failed: 0x%x" PRIx32,
        static_cast<uint32_t>(status));
  } else {
    ET_LOG(Debug, "PTE Model has no bundled IO");
  }
#endif

  // Inputs can come from bundleio, as optional input file(s), or
  // everything hardcoded to ones.
  // A bundled program carries its inputs and the reference outputs recorded
  // for them, so resizing an input would leave the references describing a
  // shape that was never run. Say so rather than ignoring the flag.
  ET_CHECK_MSG(
      !bundle_io || FLAGS_input_shapes.empty(),
      "--input_shapes is not supported for bundled programs");

  std::vector<std::string> inputs_storage;
  std::vector<std::pair<char*, size_t>> input_buffers;
  std::vector<std::string> file_paths;
  if (!bundle_io) {
    if (!FLAGS_inputs.empty()) {
      ET_LOG(Info, "Loading inputs from input file(s).");
      std::stringstream list_of_input_files(FLAGS_inputs);
      std::string path;

      while (std::getline(list_of_input_files, path, ',')) {
        file_paths.push_back(std::move(path));
      }

      // In server mode, input files are re-read before each execution.
      if (!FLAGS_server_mode) {
        const Error load_status =
            load_input_files(file_paths, inputs_storage, input_buffers);
        ET_CHECK_MSG(
            load_status == Error::Ok,
            "Could not load inputs: 0x%" PRIx32,
            (uint32_t)load_status);
      }
    }
  }

  std::unique_ptr<FileDataLoader> ptd_loader;
  std::unique_ptr<FlatTensorDataMap> ptd_data_map;
  if (!FLAGS_data_path.empty()) {
    ET_LOG(Info, "Loading tensor data from .ptd file.");
    const char* data_path = FLAGS_data_path.c_str();
    Result<FileDataLoader> ptd_loader_result = FileDataLoader::from(data_path);
    ET_CHECK_MSG(
        ptd_loader_result.ok(),
        "FileDataLoader::from() failed for PTD file: 0x%" PRIx32,
        (uint32_t)ptd_loader_result.error());
    ptd_loader =
        std::make_unique<FileDataLoader>(std::move(ptd_loader_result.get()));
    ET_LOG(Info, "PTD file %s is loaded.", data_path);

    Result<FlatTensorDataMap> ptd_data_map_result =
        FlatTensorDataMap::load(ptd_loader.get());
    ET_CHECK_MSG(
        ptd_data_map_result.ok(),
        "FlatTensorDataMap::load() failed for PTD file: 0x%" PRIx32,
        (uint32_t)ptd_data_map_result.error());
    ptd_data_map = std::make_unique<FlatTensorDataMap>(
        std::move(ptd_data_map_result.get()));
    ET_LOG(
        Info,
        "PTD data map created with %" PRIu64 " keys.",
        static_cast<uint64_t>(ptd_data_map->get_num_keys().get()));
  }

  // Create a loader to get the data of the program file. There are other
  // DataLoaders that use mmap() or point to data that's already in memory, and
  // users can create their own DataLoaders to load from arbitrary sources.
  std::unique_ptr<DataLoader> loader;

  if (bundle_io) {
    Result<BufferDataLoader> buffer_loader =
        BufferDataLoader(program_data, program_data_len);
    ET_CHECK_MSG(
        buffer_loader.ok(),
        "BufferDataLoader failed: 0x%" PRIx32,
        static_cast<uint32_t>(buffer_loader.error()));
    ET_LOG(
        Debug,
        "Bundled IO PTE Model data loaded. Size: %zu bytes.",
        program_data_len);
    loader = std::make_unique<BufferDataLoader>(std::move(buffer_loader.get()));
  } else {
    Result<FileDataLoader> file_loader =
        FileDataLoader::from(FLAGS_model_path.c_str());
    ET_CHECK_MSG(
        file_loader.ok(),
        "FileDataLoader::from() failed: 0x%" PRIx32,
        static_cast<uint32_t>(file_loader.error()));
    loader = std::make_unique<FileDataLoader>(std::move(file_loader.get()));
  }

  // Parse the program file. This is immutable, and can also be reused between
  // multiple execution invocations across multiple threads.
  const et_timestamp_t before_load = executorch::runtime::pal_current_ticks();
  Result<Program> program = Program::load(loader.get());
  if (!program.ok()) {
    ET_LOG(Error, "Failed to parse model file %s", FLAGS_model_path.c_str());
    return 1;
  }
  ET_LOG(Info, "Model file %s is loaded.", FLAGS_model_path.c_str());

  std::vector<std::string> server_method_names;
  if (!FLAGS_server_methods.empty()) {
    ET_CHECK_MSG(FLAGS_server_mode, "--server_methods requires --server_mode");
    ET_CHECK_MSG(
        FLAGS_method_name.empty(),
        "--server_methods cannot be combined with --method_name");
    size_t begin = 0;
    while (begin <= FLAGS_server_methods.size()) {
      const size_t end = FLAGS_server_methods.find(',', begin);
      const std::string name = FLAGS_server_methods.substr(begin, end - begin);
      ET_CHECK_MSG(!name.empty(), "--server_methods contains an empty name");
      ET_CHECK_MSG(
          std::find(
              server_method_names.begin(), server_method_names.end(), name) ==
              server_method_names.end(),
          "--server_methods contains duplicate method '%s'",
          name.c_str());
      server_method_names.push_back(name);
      if (end == std::string::npos) {
        break;
      }
      begin = end + 1;
    }
    ET_CHECK_MSG(
        server_method_names.size() >= 2,
        "--server_methods requires at least two distinct methods");
  }

  const char* method_name = nullptr;
  if (!server_method_names.empty()) {
    method_name = server_method_names.front().c_str();
  } else if (!FLAGS_method_name.empty()) {
    method_name = FLAGS_method_name.c_str();
  } else {
    const auto method_name_result = program->get_method_name(0);
    ET_CHECK_MSG(method_name_result.ok(), "Program has no methods");
    method_name = *method_name_result;
  }
  ET_LOG(Info, "Loading method %s", method_name);

  // MethodMeta describes the memory requirements of the method.
  Result<MethodMeta> method_meta = program->method_meta(method_name);
  ET_CHECK_MSG(
      method_meta.ok(),
      "Failed to get method_meta for %s: 0x%" PRIx32,
      method_name,
      (uint32_t)method_meta.error());

  //
  // The runtime does not use malloc/new; it allocates all memory using the
  // MemoryManger provided by the client. Clients are responsible for allocating
  // the memory ahead of time, or providing MemoryAllocator subclasses that can
  // do it dynamically.
  //

  // The method allocator is used to allocate all dynamic C++ metadata/objects
  // used to represent the loaded method. This allocator is only used during
  // loading a method of the program, which will return an error if there was
  // not enough memory.
  //
  // The amount of memory required depends on the loaded method and the runtime
  // code itself. The amount of memory here is usually determined by running the
  // method and seeing how much memory is actually used, though it's possible to
  // subclass MemoryAllocator so that it calls malloc() under the hood (see
  // MallocMemoryAllocator).
  //
  // In this example we use a statically allocated memory pool.
  MemoryAllocator method_allocator{
      MemoryAllocator(sizeof(method_allocator_pool), method_allocator_pool)};

  // Temporary memory required by kernels
  MemoryAllocator temp_allocator{
      MemoryAllocator(sizeof(temp_allocator_pool), temp_allocator_pool)};

  // The memory-planned buffers will back the mutable tensors used by the
  // method. The sizes of these buffers were determined ahead of time during the
  // memory-planning pasees.
  //
  // Each buffer typically corresponds to a different hardware memory bank. Most
  // mobile environments will only have a single buffer. Some embedded
  // environments may have more than one for, e.g., slow/large DRAM and
  // fast/small SRAM, or for memory associated with particular cores.
  std::vector<std::unique_ptr<uint8_t[]>> planned_buffers; // Owns CPU memory
  std::vector<DeviceMemoryBuffer> planned_device_buffers; // Owns device memory
  std::vector<Span<uint8_t>> planned_spans; // Passed to the allocator
  std::vector<Device> planned_devices; // One entry per planned buffer
  size_t num_memory_planned_buffers = method_meta->num_memory_planned_buffers();
  for (const auto& name : server_method_names) {
    auto meta = program->method_meta(name.c_str());
    ET_CHECK_MSG(meta.ok(), "Failed to get method_meta for %s", name.c_str());
    num_memory_planned_buffers = std::max(
        num_memory_planned_buffers, meta->num_memory_planned_buffers());
  }
  planned_spans.reserve(num_memory_planned_buffers);
  planned_devices.reserve(num_memory_planned_buffers);
  // Under device memory planning, some planned buffers are resident on an
  // accelerator (e.g. CUDA) rather than CPU. Those must be backed by real
  // device memory: backing them with host memory would make delegate IO
  // tensors device-typed but host-backed, which the backend rejects at runtime.
  bool has_device_buffers = false;
  for (size_t id = 0; id < num_memory_planned_buffers; ++id) {
    // .get() will always succeed because id < num_memory_planned_buffers.
    size_t buffer_size = 0;
    std::optional<Device> buffer_device;
    auto update_buffer_requirements = [&](const MethodMeta& meta) {
      if (id >= meta.num_memory_planned_buffers()) {
        return;
      }
      buffer_size = std::max(
          buffer_size,
          static_cast<size_t>(meta.memory_planned_buffer_size(id).get()));
      auto device = meta.memory_planned_buffer_device(id);
      ET_CHECK_MSG(
          device.ok(), "Failed to get device for planned buffer %zu", id);
      if (buffer_device.has_value()) {
        ET_CHECK_MSG(
            buffer_device->type() == device->type() &&
                buffer_device->index() == device->index(),
            "Methods use different devices for planned buffer %zu",
            id);
      } else {
        buffer_device = device.get();
      }
    };
    update_buffer_requirements(method_meta.get());
    for (const auto& name : server_method_names) {
      auto meta = program->method_meta(name.c_str());
      ET_CHECK(meta.ok());
      update_buffer_requirements(meta.get());
    }
    ET_CHECK_MSG(
        buffer_device.has_value(), "No method uses planned buffer %zu", id);
    planned_devices.push_back(*buffer_device);

    if (buffer_device->is_cpu()) {
      ET_LOG(
          Info,
          "Setting up CPU planned buffer %zu, size %zu.",
          id,
          buffer_size);
      planned_buffers.push_back(std::make_unique<uint8_t[]>(buffer_size));
      planned_spans.push_back({planned_buffers.back().get(), buffer_size});
    } else {
      has_device_buffers = true;
      // Allocate via the DeviceAllocator registered by the backend library
      // (e.g. the CUDA backend registers a CudaAllocator when linked).
      Result<DeviceMemoryBuffer> device_buffer = DeviceMemoryBuffer::create(
          buffer_size, buffer_device->type(), buffer_device->index());
      ET_CHECK_MSG(
          device_buffer.ok(),
          "Failed to allocate device memory for planned buffer %zu "
          "(device_type=%d): 0x%" PRIx32,
          id,
          (int)buffer_device->type(),
          (uint32_t)device_buffer.error());
      ET_LOG(
          Info,
          "Setting up device planned buffer %zu, size %zu, device_type %d.",
          id,
          buffer_size,
          (int)buffer_device->type());
      planned_spans.push_back(device_buffer->as_span());
      planned_device_buffers.push_back(std::move(device_buffer.get()));
    }
  }

  // For CPU-only programs keep the legacy single-arg allocator so behavior is
  // unchanged. When the program plans device buffers, pass the per-buffer
  // device metadata so the runtime can place tensors on the right device.
  std::optional<HierarchicalAllocator> planned_memory;
  if (has_device_buffers) {
    planned_memory.emplace(
        Span<Span<uint8_t>>(planned_spans.data(), planned_spans.size()),
        Span<const Device>(planned_devices.data(), planned_devices.size()));
  } else {
    planned_memory.emplace(
        Span<Span<uint8_t>>(planned_spans.data(), planned_spans.size()));
  }

  // Assemble all of the allocators into the MemoryManager that the Executor
  // will use.
  MemoryManager memory_manager(
      &method_allocator, &planned_memory.value(), &temp_allocator);

  //
  // Load the method from the program, using the provided allocators. Running
  // the method can mutate the memory-planned buffers, so the method should only
  // be used by a single thread at at time, but it can be reused.
  //
  EventTraceManager tracer;
  Result<Method> method = program->load_method(
      method_name,
      &memory_manager,
      tracer.get_event_tracer(),
      ptd_data_map.get());
  const et_timestamp_t after_load = executorch::runtime::pal_current_ticks();
  ET_CHECK_MSG(
      method.ok(),
      "Loading of method %s failed with status 0x%" PRIx32,
      method_name,
      (uint32_t)method.error());
  std::vector<std::unique_ptr<Method>> additional_methods;
  std::unordered_map<std::string, Method*> server_method_map;
  server_method_map.emplace(method_name, method.operator->());
  for (const auto& name : server_method_names) {
    if (name == method_name) {
      continue;
    }
    auto loaded = program->load_method(
        name.c_str(),
        &memory_manager,
        tracer.get_event_tracer(),
        ptd_data_map.get());
    ET_CHECK_MSG(
        loaded.ok(),
        "Loading of method %s failed with status 0x%" PRIx32,
        name.c_str(),
        (uint32_t)loaded.error());
    additional_methods.push_back(
        std::make_unique<Method>(std::move(loaded.get())));
    server_method_map.emplace(name, additional_methods.back().get());
  }
  {
    const auto load_tick_ratio = et_pal_ticks_to_ns_multiplier();
    ET_LOG(
        Info,
        "Model loaded in %f ms.",
        static_cast<double>(after_load - before_load) *
            load_tick_ratio.numerator / load_tick_ratio.denominator /
            1000000.0);
  }

  if (FLAGS_server_mode) {
    ET_CHECK_MSG(
        !FLAGS_output_file.empty(),
        "--output_file must be set in --server_mode so outputs can be retrieved.");
    ET_LOG(Info, "Running in server mode; waiting for stdin triggers.");

    std::string line;
    while (std::getline(std::cin, line)) {
      Method* active_method = method.operator->();
      const char* active_method_name = method_name;
      if (!server_method_names.empty()) {
        auto selected = server_method_map.find(line);
        ET_CHECK_MSG(
            selected != server_method_map.end(),
            "Server method '%s' was not loaded",
            line.c_str());
        active_method = selected->second;
        active_method_name = selected->first.c_str();
      }
      std::vector<EValue> outputs(active_method->outputs_size());

      if (!bundle_io && !file_paths.empty()) {
        const Error load_status =
            load_input_files(file_paths, inputs_storage, input_buffers);
        ET_CHECK_MSG(
            load_status == Error::Ok,
            "Could not load inputs: 0x%" PRIx32,
            (uint32_t)load_status);
      }

      std::optional<executorch::extension::BufferCleanup> inputs;

#ifdef ET_BUNDLE_IO_ENABLED
      if (bundle_io) {
        ET_LOG(Debug, "Getting inputs from bundled IO");
        Error status = executorch::bundled_program::load_bundled_input(
            *active_method, model_pte, testset_idx);
        ET_CHECK_MSG(
            status == Error::Ok,
            "load_bundled_input failed with status 0x%" PRIx32,
            static_cast<uint32_t>(status));
      } else
#endif
      {
        ET_LOG(Debug, "Preparing inputs.");
        auto res = executorch::extension::prepare_input_tensors(
            *active_method, {}, input_buffers);
        ET_CHECK_MSG(
            res.ok(),
            "Could not prepare inputs: 0x%" PRIx32,
            (uint32_t)res.error());
        inputs.emplace(std::move(res.get()));
        ET_LOG(Debug, "Inputs prepared.");
        if (!FLAGS_input_shapes.empty()) {
          resize_inputs_to(*active_method, FLAGS_input_shapes);
        }
      }

      Error status = active_method->execute();

      if (is_expected_vgf_dump_stop(status)) {
        ET_LOG(
            Info,
            "VGF delegate inputs dumped successfully; exiting before delegate dispatch.");
        return 0;
      }

      ET_CHECK_MSG(
          status == Error::Ok,
          "Execution of method %s failed with status 0x%" PRIx32,
          active_method_name,
          static_cast<uint32_t>(status));

      status = active_method->get_outputs(outputs.data(), outputs.size());
      ET_CHECK(status == Error::Ok);

      if (FLAGS_output_file.size() > 0) {
        for (int i = 0; i < outputs.size(); ++i) {
          if (outputs[i].isTensor()) {
            Tensor tensor = outputs[i].toTensor();

            char out_filename[255];
            snprintf(
                out_filename, 255, "%s-%d.bin", FLAGS_output_file.c_str(), i);
            ET_LOG(Info, "Writing output to file: %s", out_filename);
            FILE* out_file = fopen(out_filename, "wb");
            ET_CHECK_MSG(
                out_file != nullptr,
                "Failed to open output file: %s",
                out_filename);
            fwrite(tensor.const_data_ptr<char>(), 1, tensor.nbytes(), out_file);
            fclose(out_file);
          }
        }
      }

      ET_LOG(Info, "SERVER MODE DONE");
    }

    if (tracer.get_event_tracer()) {
      const Error status = tracer.write_etdump_to_file();
      ET_CHECK_MSG(status == Error::Ok, "Failed to save ETDump file.");
    }

    return 0;
  }

  et_timestamp_t time_spent_executing = 0;
  // Run the model.
  for (uint32_t i = 0; i < FLAGS_num_executions; i++) {
    // Allocate input tensors and set all of their elements to 1 or to the
    // contents of input_buffers if available. For non bundled IO, the `inputs`
    // variable owns the allocated memory and must live past the last call to
    // `execute()`.
    //
    // NOTE: we have to re-prepare input tensors on every execution
    // because inputs whose space gets reused by memory planning (if
    // any such inputs exist) will not be preserved for the next
    // execution.
    std::optional<executorch::extension::BufferCleanup> inputs;

#ifdef ET_BUNDLE_IO_ENABLED
    if (bundle_io) {
      ET_LOG(Debug, "Getting inputs from bundled IO");
      Error status = executorch::bundled_program::load_bundled_input(
          *method, model_pte, testset_idx);
      ET_CHECK_MSG(
          status == Error::Ok,
          "load_bundled_input failed with status 0x%" PRIx32,
          static_cast<uint32_t>(status));
    } else
#endif
    {
      ET_LOG(Debug, "Preparing inputs.");
      auto res = executorch::extension::prepare_input_tensors(
          *method, {}, input_buffers);
      ET_CHECK_MSG(
          res.ok(),
          "Could not prepare inputs: 0x%" PRIx32,
          (uint32_t)res.error());
      inputs.emplace(std::move(res.get()));
      ET_LOG(Debug, "Inputs prepared.");
      if (!FLAGS_input_shapes.empty()) {
        resize_inputs_to(*method, FLAGS_input_shapes);
      }
    }

    const et_timestamp_t before_execute =
        executorch::runtime::pal_current_ticks();
    Error status = method->execute();

    if (is_expected_vgf_dump_stop(status)) {
      ET_LOG(
          Info,
          "Arm/VGF delegate inputs dumped successfully; stopping before delegate dispatch.");
      return 0;
    }
    const et_timestamp_t after_execute =
        executorch::runtime::pal_current_ticks();
    const et_timestamp_t iter_elapsed = after_execute - before_execute;
    time_spent_executing += iter_elapsed;
    ET_CHECK_MSG(
        status == Error::Ok,
        "Execution of method %s failed with status 0x%" PRIx32,
        method_name,
        static_cast<uint32_t>(status));
    const auto iter_tick_ratio = et_pal_ticks_to_ns_multiplier();
    ET_LOG(
        Info,
        "Iteration %" PRIu32 " of %" PRIu32 ": %f ms",
        i + 1,
        FLAGS_num_executions,
        static_cast<double>(iter_elapsed) * iter_tick_ratio.numerator /
            iter_tick_ratio.denominator / 1000000.0);
  }
  const auto tick_ratio = et_pal_ticks_to_ns_multiplier();
  constexpr auto NANOSECONDS_PER_MILLISECOND = 1000000;
  ET_LOG(
      Info,
      "Model executed successfully %" PRIu32 " time(s) in %f ms.",
      FLAGS_num_executions,
      static_cast<double>(time_spent_executing) * tick_ratio.numerator /
          tick_ratio.denominator / NANOSECONDS_PER_MILLISECOND);

  // Print the outputs.
  std::vector<EValue> outputs(method->outputs_size());
  ET_LOG(Info, "%zu outputs: ", outputs.size());
  Error status = method->get_outputs(outputs.data(), outputs.size());
  ET_CHECK(status == Error::Ok);

  if (FLAGS_output_file.size() > 0) {
    for (int i = 0; i < outputs.size(); ++i) {
      if (outputs[i].isTensor()) {
        Tensor tensor = outputs[i].toTensor();

        char out_filename[255];
        snprintf(out_filename, 255, "%s-%d.bin", FLAGS_output_file.c_str(), i);
        ET_LOG(Info, "Writing output to file: %s", out_filename);
        FILE* out_file = fopen(out_filename, "wb");
        ET_CHECK_MSG(
            out_file != nullptr,
            "Failed to open output file: %s",
            out_filename);
        fwrite(tensor.const_data_ptr<char>(), 1, tensor.nbytes(), out_file);
        fclose(out_file);
      }
    }
  }

  if (print_output_mode == PrintOutputMode::All) {
    for (int i = 0; i < outputs.size(); ++i) {
      if (outputs[i].isTensor()) {
        Tensor tensor = outputs[i].toTensor();

        for (int j = 0; j < tensor.numel(); ++j) {
          if (tensor.scalar_type() == ScalarType::Int) {
            printf(
                "Output[%d][%d]: (int) %d\n",
                i,
                j,
                tensor.const_data_ptr<int>()[j]);
          } else if (tensor.scalar_type() == ScalarType::Float) {
            printf(
                "Output[%d][%d]: (float) %f\n",
                i,
                j,
                tensor.const_data_ptr<float>()[j]);
          } else if (tensor.scalar_type() == ScalarType::Char) {
            printf(
                "Output[%d][%d]: (char) %d\n",
                i,
                j,
                tensor.const_data_ptr<int8_t>()[j]);
          } else if (tensor.scalar_type() == ScalarType::Bool) {
            printf(
                "Output[%d][%d]: (bool) %s (0x%x)\n",
                i,
                j,
                tensor.const_data_ptr<int8_t>()[j] ? "true " : "false",
                tensor.const_data_ptr<int8_t>()[j]);
          }
        }
      } else {
        printf("Output[%d]: Not Tensor\n", i);
      }
    }
  } else if (print_output_mode == PrintOutputMode::Summary) {
    // Print the first and last 100 elements of long lists of scalars.
    std::cout << executorch::extension::evalue_edge_items(100);

    for (int i = 0; i < outputs.size(); ++i) {
      std::cout << "OutputX " << i << ": " << outputs[i] << std::endl;
    }
  }

  if (tracer.get_event_tracer()) {
    // Dump ETDump data containing profiling/debugging data to file specified in
    // command line flag.
    status = tracer.write_etdump_to_file();
    ET_CHECK_MSG(status == Error::Ok, "Failed to save ETDump file.");
  }

#ifdef ET_BUNDLE_IO_ENABLED
  if (bundle_io) {
    // With bundled io we can check the result.
    bool model_ok = false;

    ErrorStats stats =
        compute_method_output_error_stats(*method, model_pte, testset_idx);

    if (stats.status == Error::Ok) {
      ET_LOG(Info, "=== Error stats for testset %zu ===", testset_idx);
      ET_LOG(Info, " mean_absolute_error: %f", stats.mean_abs_error);
      ET_LOG(Info, " max_absolute_error:  %f", stats.max_abs_error);
      ET_LOG(Info, " mean_relative_error: %f", stats.mean_relative_error);
      ET_LOG(Info, " max_relative_error:  %f", stats.max_relative_error);
    } else {
      ET_LOG(
          Info,
          "=== Error calculating stats for testset %zu ERROR: 0x%x" PRIx32
          "===",
          testset_idx,
          static_cast<uint32_t>(stats.status));
    }

    Error status = verify_method_outputs(
        *method,
        model_pte,
        testset_idx,
        FLAGS_bundleio_rtol,
        FLAGS_bundleio_atol);
    if (status == Error::Ok) {
      ET_LOG(Info, "Model output match expected BundleIO bpte ref data.");
      ET_LOG(Info, "TEST: BundleIO index[%zu] Test_result: PASS", testset_idx);
      model_ok = true;
    } else {
      ET_LOG(
          Error,
          "Model output don't match expected BundleIO bpte ref data. rtol=%f atol=%f",
          FLAGS_bundleio_rtol,
          FLAGS_bundleio_atol);
      ET_LOG(Error, "TEST: BundleIO index[%zu] Test_result: FAIL", testset_idx);
      ET_LOG(
          Error,
          "Bundle verification failed with status 0x%" PRIx32,
          static_cast<uint32_t>(status));
      model_ok = false;
    }

    if (!model_ok) {
      return 1;
    }
  }
#endif

  return 0;
}
