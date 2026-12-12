/*  Copyright (c) Intel Corporation
 *
 *  Licensed under the BSD License (the "License"); you may not use this file
 *  except in compliance with the License. See the license file found in the
 *  LICENSE file in the root directory of this source tree.
 */

#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>

#include "OpenvinoBackend.h"

namespace executorch {
namespace backends {
namespace openvino {

namespace {

#ifdef _WIN32
constexpr const wchar_t* kDefaultLibName = L"openvino_c.dll";
constexpr const char* kLibrarySearchPathHint =
    "set OPENVINO_LIB_PATH to its full path, with its dependencies such as "
    "tbb12.dll beside it or in a folder added with AddDllDirectory";

// A path with a character outside the active code page has no faithful narrow
// form, so read and load through the wide APIs and convert to UTF-8 only for
// logging. Unlike _wgetenv, which reads the C runtime's copy of the
// environment, GetEnvironmentVariableW also sees a value set with
// SetEnvironmentVariableW after startup.
std::wstring configured_lib_path() {
  DWORD length = GetEnvironmentVariableW(L"OPENVINO_LIB_PATH", nullptr, 0);
  if (length == 0) {
    return std::wstring(kDefaultLibName);
  }
  std::wstring lib_path;
  // Loop, since the value may grow between asking for its size and reading it.
  while (length > lib_path.size()) {
    lib_path.resize(length);
    length =
        GetEnvironmentVariableW(L"OPENVINO_LIB_PATH", lib_path.data(), length);
  }
  lib_path.resize(length);
  return lib_path;
}

// The standard search order includes the current folder, so a bare name would
// load an openvino_c.dll planted there. The LOAD_LIBRARY_SEARCH_* flags leave
// out the current folder and PATH. For a path they also search the library's
// own folder for its dependencies, such as openvino.dll and tbb12.dll, and
// they need the path to be absolute.
void* open_library(const std::wstring& path) {
  if (path.find_first_of(L"\\/") == std::wstring::npos) {
    return LoadLibraryExW(
        path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  }
  const DWORD size = GetFullPathNameW(path.c_str(), 0, nullptr, nullptr);
  std::wstring full(size, L'\0');
  const DWORD length =
      GetFullPathNameW(path.c_str(), size, full.data(), nullptr);
  if (length == 0 || length >= size) {
    return nullptr;
  }
  full.resize(length);
  return LoadLibraryExW(
      full.c_str(),
      nullptr,
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}

std::string to_utf8(const std::wstring& wide) {
  if (wide.empty()) {
    return std::string();
  }
  int size = WideCharToMultiByte(
      CP_UTF8, 0, wide.data(), (int)wide.size(), nullptr, 0, nullptr, nullptr);
  std::string out(size, '\0');
  WideCharToMultiByte(
      CP_UTF8,
      0,
      wide.data(),
      (int)wide.size(),
      out.data(),
      size,
      nullptr,
      nullptr);
  return out;
}

// The system's message for the calling thread's last error, with its code,
// since a code alone is hard to act on. Call it right after the failing call:
// later calls, logging included, may overwrite the last error.
std::string last_error() {
  const DWORD err = GetLastError();
  LPSTR buffer = nullptr;
  const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER |
      FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
  const DWORD size = FormatMessageA(
      flags,
      nullptr,
      err,
      MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
      reinterpret_cast<LPSTR>(&buffer),
      0,
      nullptr);
  if (size == 0 || buffer == nullptr) {
    return "error " + std::to_string(err);
  }
  std::string message(buffer, size);
  LocalFree(buffer);
  while (!message.empty() &&
         (message.back() == '\n' || message.back() == '\r')) {
    message.pop_back();
  }
  return message + " (error " + std::to_string(err) + ")";
}

template <typename FuncPtr>
FuncPtr load_symbol(void* handle, const char* name) {
  FARPROC sym = GetProcAddress(static_cast<HMODULE>(handle), name);
  if (!sym) {
    const std::string error = last_error();
    ET_LOG(
        Error,
        "OpenVINO: failed to resolve symbol '%s': %s",
        name,
        error.c_str());
    return nullptr;
  }
  return reinterpret_cast<FuncPtr>(sym);
}
#else
constexpr const char* kDefaultLibName = "libopenvino_c.so";
constexpr const char* kLibrarySearchPathHint =
    "set OPENVINO_LIB_PATH or LD_LIBRARY_PATH";

std::string configured_lib_path() {
  const char* lib_path = std::getenv("OPENVINO_LIB_PATH");
  return lib_path ? std::string(lib_path) : std::string(kDefaultLibName);
}

void* open_library(const std::string& path) {
  return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
}

std::string to_utf8(const std::string& path) {
  return path;
}

std::string last_error() {
  const char* err = dlerror();
  return err ? err : "unknown error";
}

template <typename FuncPtr>
FuncPtr load_symbol(void* handle, const char* name) {
  dlerror(); // Clear any stale error state.
  void* sym = dlsym(handle, name);
  const char* err = dlerror();
  if (err) {
    ET_LOG(Error, "OpenVINO: failed to resolve symbol '%s': %s", name, err);
    return nullptr;
  }
  return reinterpret_cast<FuncPtr>(sym);
}
#endif

// See _HEADER_MAGIC in preprocess.py.
constexpr char kHeaderMagic[] = "ETOVHDR1";
constexpr size_t kHeaderMagicSize = sizeof(kHeaderMagic) - 1;
constexpr size_t kHeaderMinLength = kHeaderMagicSize + sizeof(uint32_t);

constexpr char kLocationPrefix[] = "Exception from ";
constexpr size_t kLocationPrefixSize = sizeof(kLocationPrefix) - 1;
constexpr size_t kMaxMessageLines = 32;
constexpr size_t kMaxErrorBytes = 704;
// ET_LOG keeps at most 255 bytes of an entry, so 245 after "OpenVINO: ".
constexpr size_t kMaxLoggedLineBytes = 245;
// The "OpenVINO: " prefix and the "; " that the Python bindings put between
// error lines.
constexpr size_t kErrorLineOverhead = 12;

} // namespace

void DlCloser::operator()(void* handle) {
  if (!handle) {
    return;
  }
#ifdef _WIN32
  FreeLibrary(static_cast<HMODULE>(handle));
#else
  dlclose(handle);
#endif
}

OpenvinoBackend::~OpenvinoBackend() {
#ifdef _WIN32
  // The backend is a global, so in a DLL this runs inside DllMain when the DLL
  // unloads, where FreeLibrary is not safe to call. Keep the runtime loaded.
  (void)lib_handle_.release();
#endif
}

// Loading is attempted exactly once via std::call_once.  If the first attempt
// fails (e.g. library not on the search path), subsequent calls return false
// without retrying.  Users must fix their environment and restart the process.
bool OpenvinoBackend::ensure_loaded() const {
  std::call_once(load_flag_, [this]() {
    auto effective_path = configured_lib_path();

    void* handle = open_library(effective_path);
    if (!handle) {
      const std::string error = last_error();
      ET_LOG(
          Error,
          "OpenVINO runtime not found (loading '%s' failed: %s). "
          "Ensure '%s' can be found (%s), or install with: "
          "pip install \"openvino>=2025.4.0,<2027.0.0\"",
          to_utf8(effective_path).c_str(),
          error.c_str(),
          to_utf8(kDefaultLibName).c_str(),
          kLibrarySearchPathHint);
      return;
    }
    lib_handle_.reset(handle);

#define LOAD_SYM(field, symbol_name)                                  \
  ov_.field = load_symbol<decltype(ov_.field)>(handle, #symbol_name); \
  if (!ov_.field) {                                                   \
    ov_ = OpenvinoFunctions{};                                        \
    lib_handle_.reset(); /* handle is stale after this */             \
    return;                                                           \
  }

    LOAD_SYM(get_openvino_version, ov_get_openvino_version)
    LOAD_SYM(version_free, ov_version_free)
    LOAD_SYM(core_create, ov_core_create)
    LOAD_SYM(core_free, ov_core_free)
    LOAD_SYM(core_get_available_devices, ov_core_get_available_devices)
    LOAD_SYM(available_devices_free, ov_available_devices_free)
    LOAD_SYM(core_set_property, ov_core_set_property)
    LOAD_SYM(core_import_model, ov_core_import_model)
    LOAD_SYM(
        compiled_model_create_infer_request,
        ov_compiled_model_create_infer_request)
    LOAD_SYM(compiled_model_inputs_size, ov_compiled_model_inputs_size)
    LOAD_SYM(compiled_model_outputs_size, ov_compiled_model_outputs_size)
    LOAD_SYM(compiled_model_output_by_index, ov_compiled_model_output_by_index)
    LOAD_SYM(port_get_partial_shape, ov_port_get_partial_shape)
    LOAD_SYM(output_const_port_free, ov_output_const_port_free)
    LOAD_SYM(compiled_model_free, ov_compiled_model_free)
    LOAD_SYM(
        infer_request_set_input_tensor_by_index,
        ov_infer_request_set_input_tensor_by_index)
    LOAD_SYM(
        infer_request_set_output_tensor_by_index,
        ov_infer_request_set_output_tensor_by_index)
    LOAD_SYM(infer_request_infer, ov_infer_request_infer)
    LOAD_SYM(
        infer_request_get_output_tensor_by_index,
        ov_infer_request_get_output_tensor_by_index)
    LOAD_SYM(infer_request_free, ov_infer_request_free)
    LOAD_SYM(tensor_create_from_host_ptr, ov_tensor_create_from_host_ptr)
    LOAD_SYM(tensor_create, ov_tensor_create)
    LOAD_SYM(tensor_free, ov_tensor_free)
    LOAD_SYM(tensor_get_shape, ov_tensor_get_shape)
    LOAD_SYM(tensor_get_byte_size, ov_tensor_get_byte_size)
    LOAD_SYM(tensor_data, ov_tensor_data)
    LOAD_SYM(shape_create, ov_shape_create)
    LOAD_SYM(shape_free, ov_shape_free)
    LOAD_SYM(partial_shape_free, ov_partial_shape_free)
    LOAD_SYM(get_last_err_msg, ov_get_last_err_msg)
    LOAD_SYM(free_string, ov_free)

#undef LOAD_SYM

    // Before 2026.4, ov_core_import_model reads the blob through a stream, so
    // the compiled model holds its own copy.
    ov_version_t version = {};
    int major = 0;
    int minor = 0;
    if (ov_.get_openvino_version(&version) == OV_STATUS_OK) {
      if (version.buildNumber &&
          std::sscanf(version.buildNumber, "%d.%d", &major, &minor) == 2) {
        import_copies_blob_ = major < 2026 || (major == 2026 && minor < 4);
      }
      ov_.version_free(&version);
    }

    loaded_ = true;
    ET_LOG(
        Info,
        "OpenVINO: runtime loaded successfully from '%s'",
        to_utf8(effective_path).c_str());
  });
  return loaded_;
}

void OpenvinoBackend::log_openvino_message(ov_status_e status) const {
  // OpenVINO sets no message for OV_STATUS_INVALID_C_PARAM, so any message
  // then belongs to an earlier call.
  if (status == OV_STATUS_OK || status == OV_STATUS_INVALID_C_PARAM) {
    return;
  }
  const char* message = ov_.get_last_err_msg();
  if (!message) {
    return;
  }
  // OpenVINO can repeat text from the compile specs, such as the device name,
  // line breaks included. So only the last kMaxMessageLines non-blank lines of
  // the message are logged. ExecuTorch's Python bindings copy only the first
  // 1024 bytes of error lines into the RuntimeError (kRuntimeErrorsCapacity).
  // So only the last lines that fit in kMaxErrorBytes, each counted as the
  // bytes it takes there, are logged at Error, and the lines above them at
  // Info. This leaves room there for the backend's own line, at most 255
  // bytes, and the runtime's "Init failed" line that follow.
  const char* end = message + std::strlen(message);
  while (end > message && end[-1] == '\n') {
    --end;
  }
  const char* start = end;
  const char* error_start = end;
  size_t kept_lines = 0;
  size_t error_bytes = 0;
  while (start > message && kept_lines < kMaxMessageLines) {
    const char* line = start - 1;
    while (line > message && line[-1] != '\n') {
      --line;
    }
    start = line;
    const size_t length = std::strcspn(line, "\n");
    if (length == 0) {
      continue;
    }
    if (std::strncmp(line, kLocationPrefix, kLocationPrefixSize) != 0) {
      error_bytes += std::min(length, kMaxLoggedLineBytes) + kErrorLineOverhead;
    }
    ++kept_lines;
    if (error_bytes <= kMaxErrorBytes) {
      error_start = start;
    }
  }
  if (start > message) {
    ET_LOG(
        Info,
        "OpenVINO: skipped the first %zu lines of the message",
        static_cast<size_t>(std::count(message, start, '\n')));
  }
  // ET_LOG cuts an entry at 255 bytes, so each line is logged on its own. With
  // the "OpenVINO: " prefix, a line longer than 245 bytes is still cut. The
  // "Exception from" lines name source locations and go to Info, so they stay
  // out of the RuntimeError. A "Check '...' failed at" line names the failed
  // check, so it is part of the reason and goes to Error if it fits.
  const char* line = start;
  while (line < end) {
    const size_t length = std::strcspn(line, "\n");
    if (length > 0) {
      if (line < error_start ||
          std::strncmp(line, kLocationPrefix, kLocationPrefixSize) == 0) {
        ET_LOG(Info, "OpenVINO: %.*s", static_cast<int>(length), line);
      } else {
        ET_LOG(Error, "OpenVINO: %.*s", static_cast<int>(length), line);
      }
    }
    line += length;
    if (*line == '\n') {
      line++;
    }
  }
  ov_.free_string(message);
}

bool OpenvinoBackend::is_available() const {
  if (!ensure_loaded()) {
    return false;
  }

  ov_core_t* core = nullptr;
  ov_status_e status = ov_.core_create(&core);
  log_openvino_message(status);
  if (status != OV_STATUS_OK || !core) {
    ET_LOG(Error, "OpenVINO: failed to create core (status=%d)", status);
    return false;
  }

  ov_available_devices_t devices = {};
  status = ov_.core_get_available_devices(core, &devices);
  log_openvino_message(status);
  if (status != OV_STATUS_OK) {
    ET_LOG(Error, "OpenVINO: failed to list devices (status=%d)", status);
  } else if (devices.size == 0) {
    ET_LOG(Error, "OpenVINO: found no devices");
  }
  bool available = (status == OV_STATUS_OK && devices.size > 0);

  if (devices.devices) {
    ov_.available_devices_free(&devices);
  }
  ov_.core_free(core);
  return available;
}

exr::Result<exr::DelegateHandle*> OpenvinoBackend::init(
    exr::BackendInitContext& context,
    exr::FreeableBuffer* processed,
    exr::ArrayRef<exr::CompileSpec> compile_specs) const {
  if (!ensure_loaded()) {
    return exr::Error::NotFound;
  }

  const char* data_ptr = static_cast<const char*>(processed->data());
  size_t data_size = processed->size();
  // A blob without the header was lowered before the transposes for other dim
  // orders, so its tensors keep their sizes in logical order.
  bool sizes_in_memory_order = false;
  if (data_size >= kHeaderMinLength &&
      std::memcmp(data_ptr, kHeaderMagic, kHeaderMagicSize) == 0) {
    uint32_t header_length = 0;
    for (size_t b = 0; b < sizeof(uint32_t); b++) {
      header_length |= static_cast<uint32_t>(
                           static_cast<uint8_t>(data_ptr[kHeaderMagicSize + b]))
          << (8 * b);
    }
    ET_CHECK_OR_RETURN_ERROR(
        header_length >= kHeaderMinLength && header_length <= data_size,
        InvalidProgram,
        "OpenVINO: invalid header length %" PRIu32 " in a %zu-byte blob",
        header_length,
        data_size);
    data_ptr += header_length;
    data_size -= header_length;
    sizes_in_memory_order = true;
  }

  ov_core_t* core = nullptr;
  ov_status_e status = ov_.core_create(&core);
  log_openvino_message(status);
  if (status != OV_STATUS_OK || !core) {
    ET_LOG(Error, "OpenVINO: failed to create core (status=%d)", status);
    return exr::Error::Internal;
  }

  std::string device = "CPU";
  std::string precision;
  for (auto& compile_spec : compile_specs) {
    const bool is_device = std::strcmp(compile_spec.key, "device") == 0;
    if (!is_device &&
        std::strcmp(compile_spec.key, "inference_precision") != 0) {
      continue;
    }
    const char* buf = static_cast<const char*>(compile_spec.value.buffer);
    size_t len = compile_spec.value.nbytes;
    // Strip trailing null bytes that may be included in nbytes.
    while (len > 0 && buf[len - 1] == '\0') {
      --len;
    }
    (is_device ? device : precision).assign(buf, len);
  }

  // The same rule as preprocess.py, because on x86 CPUs OpenVINO applies the
  // precision here, on import.
  if (precision.empty() && device.rfind("CPU", 0) == 0) {
    precision = "f32";
  }
  // The same values as in preprocess.py. Some OpenVINO releases accept an
  // unknown value, and others only reject it on import, with a generic
  // error.
  if (!precision.empty() && precision != "f32" && precision != "f16" &&
      precision != "bf16") {
    ET_LOG(
        Error,
        "OpenVINO: unsupported inference_precision '%s', expected one of "
        "f32, f16, bf16",
        precision.c_str());
    ov_.core_free(core);
    return exr::Error::InvalidArgument;
  }
  if (!precision.empty()) {
    status = ov_.core_set_property(
        core, device.c_str(), "INFERENCE_PRECISION_HINT", precision.c_str());
    log_openvino_message(status);
    if (status != OV_STATUS_OK) {
      ET_LOG(
          Error,
          "OpenVINO: failed to set inference precision '%s' for device '%s' "
          "(status=%d)",
          precision.c_str(),
          device.c_str(),
          status);
      ov_.core_free(core);
      return exr::Error::InvalidArgument;
    }
  }

  ov_compiled_model_t* compiled_model = nullptr;
  status = ov_.core_import_model(
      core, data_ptr, data_size, device.c_str(), &compiled_model);
  log_openvino_message(status);
  ov_.core_free(core);

  if (status != OV_STATUS_OK || !compiled_model) {
    ET_LOG(
        Error,
        "OpenVINO: failed to import model for device '%s' (status=%d)",
        device.c_str(),
        status);
    return exr::Error::Internal;
  }

  // Since OpenVINO 2026.4 the compiled model can keep reading the blob, so it
  // is then kept until ExecuTorch frees it after destroy().
  if (import_copies_blob_) {
    processed->Free();
  }

  ov_infer_request_t* infer_request = nullptr;
  status =
      ov_.compiled_model_create_infer_request(compiled_model, &infer_request);
  log_openvino_message(status);
  if (status != OV_STATUS_OK || !infer_request) {
    ET_LOG(
        Error, "OpenVINO: failed to create infer request (status=%d)", status);
    ov_.compiled_model_free(compiled_model);
    return exr::Error::Internal;
  }

  exr::MemoryAllocator* allocator = context.get_runtime_allocator();
  if (!allocator) {
    ET_LOG(Error, "OpenVINO: runtime allocator is null");
    ov_.infer_request_free(infer_request);
    ov_.compiled_model_free(compiled_model);
    return exr::Error::Internal;
  }
  ExecutionHandle* handle = allocator->allocateInstance<ExecutionHandle>();
  if (!handle) {
    ET_LOG(Error, "OpenVINO: failed to allocate ExecutionHandle");
    ov_.infer_request_free(infer_request);
    ov_.compiled_model_free(compiled_model);
    return exr::Error::MemoryAllocationFailed;
  }
  size_t num_outputs = 0;
  status = ov_.compiled_model_outputs_size(compiled_model, &num_outputs);
  ov_tensor_t** owned_outputs = nullptr;
  if (status == OV_STATUS_OK && num_outputs > 0) {
    owned_outputs = allocator->allocateList<ov_tensor_t*>(num_outputs);
  }
  log_openvino_message(status);
  if (status != OV_STATUS_OK || (num_outputs > 0 && !owned_outputs)) {
    ET_LOG(Error, "OpenVINO: failed to set up outputs (status=%d)", status);
    ov_.infer_request_free(infer_request);
    ov_.compiled_model_free(compiled_model);
    return exr::Error::Internal;
  }
  for (size_t i = 0; i < num_outputs; i++) {
    owned_outputs[i] = nullptr;
  }
  new (handle) ExecutionHandle;
  handle->compiled_model = compiled_model;
  handle->infer_request = infer_request;
  handle->owned_outputs = owned_outputs;
  handle->num_outputs = num_outputs;
  handle->sizes_in_memory_order = sizes_in_memory_order;

  return handle;
}

exr::Error OpenvinoBackend::execute(
    exr::BackendExecutionContext& context,
    exr::DelegateHandle* input_handle,
    exr::Span<exr::EValue*> args) const {
  (void)context;
  ExecutionHandle* execution_handle =
      static_cast<ExecutionHandle*>(input_handle);

  size_t num_inputs = 0;
  size_t num_outputs = 0;
  ov_status_e status = ov_.compiled_model_inputs_size(
      execution_handle->compiled_model, &num_inputs);
  if (status == OV_STATUS_OK) {
    status = ov_.compiled_model_outputs_size(
        execution_handle->compiled_model, &num_outputs);
  }
  log_openvino_message(status);
  if (status != OV_STATUS_OK) {
    ET_LOG(
        Error,
        "OpenVINO: failed to count inputs and outputs (status=%d)",
        status);
    return exr::Error::Internal;
  }

  // Bounds check must come after querying num_inputs/num_outputs from the
  // compiled model — those values are only known at runtime.  If either
  // query above fails, we return Internal before reaching this point.
  ET_CHECK_OR_RETURN_ERROR(
      num_inputs + num_outputs == args.size(),
      InvalidArgument,
      "OpenVINO: expected %zu args (inputs=%zu + outputs=%zu), got %zu",
      num_inputs + num_outputs,
      num_inputs,
      num_outputs,
      args.size());

  // A blob without the header reads and writes every tensor in the default dim
  // order, so a tensor whose data is in another order goes through a buffer.
  std::vector<std::vector<uint8_t>> reordered(
      execution_handle->sizes_in_memory_order ? 0 : args.size());
  const auto needs_reorder = [&](const exa::Tensor& t) {
    return !execution_handle->sizes_in_memory_order &&
        !exr::tensor_data_is_in_default_dim_order(t);
  };

  for (size_t i = 0; i < num_inputs; i++) {
    ov_tensor_t* tensor = nullptr;

    if (args[i]->isInt()) {
      int64_t* val = &(args[i]->payload.copyable_union.as_int);
      int64_t dims[] = {1};
      ov_shape_t shape = {};
      status = ov_.shape_create(1, dims, &shape);
      if (status == OV_STATUS_OK) {
        status = ov_.tensor_create_from_host_ptr(
            OV_ELEMENT_I64, shape, val, &tensor);
        ov_.shape_free(&shape);
      }
      log_openvino_message(status);
      if (status != OV_STATUS_OK || !tensor) {
        ET_LOG(
            Error,
            "OpenVINO: failed to create a tensor for int input %zu (status=%d)",
            i,
            status);
        return exr::Error::Internal;
      }
    } else if (args[i]->isTensor()) {
      auto input_tensor = args[i]->toTensor();
      void* data = input_tensor.mutable_data_ptr();
      if (needs_reorder(input_tensor)) {
        reordered[i].resize(input_tensor.nbytes());
        ET_CHECK_OK_OR_RETURN_ERROR(
            exr::copy_to_default_dim_order(input_tensor, reordered[i].data()));
        data = reordered[i].data();
      }
      auto result = create_ov_tensor(
          input_tensor, data, execution_handle->sizes_in_memory_order);
      if (!result.ok()) {
        return result.error();
      }
      tensor = result.get();
    } else {
      ET_LOG(Error, "OpenVINO: unsupported input arg type at index %zu", i);
      return exr::Error::InvalidArgument;
    }

    status = ov_.infer_request_set_input_tensor_by_index(
        execution_handle->infer_request, i, tensor);
    // Safe to free: the OpenVINO C API wraps ov::Tensor in a shared_ptr
    // (see ov_tensor struct in openvino/src/bindings/c/src/common.h).
    // set_input_tensor dereferences the shared_ptr and passes by value to the
    // C++ InferRequest, which stores its own shared_ptr copy.  Freeing the
    // C wrapper here only decrements the refcount; the tensor stays alive
    // inside the infer_request until it is freed or overwritten.
    ov_.tensor_free(tensor);
    log_openvino_message(status);
    if (status != OV_STATUS_OK) {
      ET_LOG(
          Error, "OpenVINO: failed to bind input %zu (status=%d)", i, status);
      return exr::Error::Internal;
    }
  }

  for (size_t i = 0; i < num_outputs; i++) {
    ET_CHECK_OR_RETURN_ERROR(
        args[num_inputs + i]->isTensor(),
        InvalidArgument,
        "OpenVINO: expected tensor for output %zu",
        i);
    auto output_tensor = args[num_inputs + i]->toTensor();
    ov_tensor_t*& owned = execution_handle->owned_outputs[i];
    ov_tensor_t* tensor = nullptr;
    if (output_tensor.shape_dynamism() == exa::TensorShapeDynamism::STATIC) {
      void* data = output_tensor.mutable_data_ptr();
      if (needs_reorder(output_tensor)) {
        reordered[num_inputs + i].resize(output_tensor.nbytes());
        data = reordered[num_inputs + i].data();
      }
      auto result = create_ov_tensor(
          output_tensor, data, execution_handle->sizes_in_memory_order);
      if (!result.ok()) {
        return result.error();
      }
      tensor = result.get();
    } else {
      // OpenVINO cannot write more than a borrowed buffer's shape holds, and
      // an earlier call may have shrunk that shape. So an output whose size
      // can change goes to a buffer OpenVINO owns and grows, and is copied
      // out after inference.
      if (!owned) {
        auto result = create_owned_output(
            execution_handle->compiled_model, i, output_tensor.scalar_type());
        if (!result.ok()) {
          return result.error();
        }
        owned = result.get();
      }
      tensor = owned;
    }

    status = ov_.infer_request_set_output_tensor_by_index(
        execution_handle->infer_request, i, tensor);
    // Safe to free: see shared_ptr ownership comment on input tensor above.
    if (tensor != owned) {
      ov_.tensor_free(tensor);
    }
    log_openvino_message(status);
    if (status != OV_STATUS_OK) {
      ET_LOG(
          Error, "OpenVINO: failed to bind output %zu (status=%d)", i, status);
      return exr::Error::Internal;
    }
  }

  status = ov_.infer_request_infer(execution_handle->infer_request);
  log_openvino_message(status);
  if (status != OV_STATUS_OK) {
    ET_LOG(Error, "OpenVINO: inference failed (status=%d)", status);
    return exr::Error::Internal;
  }

  for (size_t i = 0; i < num_outputs; i++) {
    auto output_tensor = args[num_inputs + i]->toTensor();
    if (output_tensor.shape_dynamism() == exa::TensorShapeDynamism::STATIC) {
      if (needs_reorder(output_tensor)) {
        ET_CHECK_OK_OR_RETURN_ERROR(exr::copy_from_default_dim_order(
            reordered[num_inputs + i].data(), output_tensor));
      }
      continue;
    }
    ov_tensor_t* ov_output = nullptr;
    status = ov_.infer_request_get_output_tensor_by_index(
        execution_handle->infer_request, i, &ov_output);
    log_openvino_message(status);
    if (status != OV_STATUS_OK) {
      ET_LOG(
          Error, "OpenVINO: failed to get output %zu (status=%d)", i, status);
      return exr::Error::Internal;
    }
    exr::Error error = copy_output(
        ov_output, output_tensor, execution_handle->sizes_in_memory_order);
    ov_.tensor_free(ov_output);
    if (error != exr::Error::Ok) {
      ET_LOG(Error, "OpenVINO: failed to copy output %zu", i);
      return error;
    }
  }

  return exr::Error::Ok;
}

// Lifecycle note: destroy() is only called for handles returned by a
// successful init(), which requires ensure_loaded() to have succeeded.
// The function-pointer null checks below are an extra safety net in case
// the library was torn down out of order (e.g. process exit).
void OpenvinoBackend::destroy(exr::DelegateHandle* handle) const {
  if (!handle) {
    return;
  }

  ExecutionHandle* execution_handle = static_cast<ExecutionHandle*>(handle);

  for (size_t i = 0; i < execution_handle->num_outputs; i++) {
    if (execution_handle->owned_outputs[i] && ov_.tensor_free) {
      ov_.tensor_free(execution_handle->owned_outputs[i]);
      execution_handle->owned_outputs[i] = nullptr;
    }
  }

  if (execution_handle->infer_request && ov_.infer_request_free) {
    ov_.infer_request_free(execution_handle->infer_request);
    execution_handle->infer_request = nullptr;
  }

  if (execution_handle->compiled_model && ov_.compiled_model_free) {
    ov_.compiled_model_free(execution_handle->compiled_model);
    execution_handle->compiled_model = nullptr;
  }
}

exr::Error OpenvinoBackend::copy_output(
    const ov_tensor_t* ov_output,
    const exa::Tensor& output,
    bool sizes_in_memory_order) const {
  ov_shape_t shape = {};
  ov_status_e status = ov_.tensor_get_shape(ov_output, &shape);
  log_openvino_message(status);
  if (status != OV_STATUS_OK) {
    ET_LOG(
        Error, "OpenVINO: failed to get an output shape (status=%d)", status);
    return exr::Error::Internal;
  }
  if (shape.rank != static_cast<int64_t>(output.dim())) {
    ET_LOG(
        Error,
        "OpenVINO: output has rank %" PRId64 ", expected %zd",
        shape.rank,
        output.dim());
    ov_.shape_free(&shape);
    return exr::Error::Internal;
  }
  auto dim_order = output.dim_order();
  const bool permute = sizes_in_memory_order &&
      dim_order.size() == static_cast<size_t>(shape.rank);
  std::array<exa::SizesType, exr::kTensorDimensionLimit> sizes{};
  for (int64_t d = 0; d < shape.rank; d++) {
    sizes[permute ? dim_order[d] : d] =
        static_cast<exa::SizesType>(shape.dims[d]);
  }
  exr::Error error = exr::resize_tensor(
      output,
      exa::ArrayRef<exa::SizesType>(
          sizes.data(), static_cast<size_t>(shape.rank)));
  ov_.shape_free(&shape);
  if (error != exr::Error::Ok) {
    return error;
  }
  size_t nbytes = 0;
  void* data = nullptr;
  status = ov_.tensor_get_byte_size(ov_output, &nbytes);
  if (status == OV_STATUS_OK) {
    status = ov_.tensor_data(ov_output, &data);
  }
  log_openvino_message(status);
  if (status != OV_STATUS_OK) {
    ET_LOG(Error, "OpenVINO: failed to read an output (status=%d)", status);
    return exr::Error::Internal;
  }
  ET_CHECK_OR_RETURN_ERROR(
      nbytes == output.nbytes(),
      Internal,
      "OpenVINO: output has %zu bytes, expected %zu",
      nbytes,
      output.nbytes());
  if (!sizes_in_memory_order) {
    // A blob without the header writes the default dim order.
    return exr::copy_from_default_dim_order(data, output);
  }
  if (nbytes > 0) {
    std::memcpy(output.mutable_data_ptr(), data, nbytes);
  }
  return exr::Error::Ok;
}

exr::Result<ov_tensor_t*> OpenvinoBackend::create_owned_output(
    const ov_compiled_model_t* compiled_model,
    size_t index,
    exa::ScalarType scalar_type) const {
  ov_element_type_e ov_type = convert_to_openvino_type(scalar_type);
  if (ov_type == OV_ELEMENT_UNDEFINED) {
    return exr::Error::NotSupported;
  }
  // The shape comes from the compiled model, not the request: on a handle
  // shared by several calls, the request's output can be an earlier call's
  // buffer.
  ov_output_const_port_t* port = nullptr;
  ov_partial_shape_t compiled = {};
  ov_status_e status =
      ov_.compiled_model_output_by_index(compiled_model, index, &port);
  if (status == OV_STATUS_OK) {
    status = ov_.port_get_partial_shape(port, &compiled);
    ov_.output_const_port_free(port);
  }
  log_openvino_message(status);
  if (status != OV_STATUS_OK) {
    ET_LOG(
        Error,
        "OpenVINO: failed to read the shape of output %zu (status=%d)",
        index,
        status);
    return exr::Error::Internal;
  }
  const int64_t rank = compiled.rank.max;
  if (compiled.rank.min != rank) {
    ov_.partial_shape_free(&compiled);
    ET_LOG(
        Error,
        "OpenVINO: output %zu was compiled with a dynamic rank, which "
        "ExecuTorch does not support. Export the model with static sizes for "
        "the inputs this output depends on.",
        index);
    return exr::Error::NotSupported;
  }
  // OpenVINO refuses any other shape for an output it compiled with a fixed
  // shape, even when ExecuTorch planned it with a dynamic size. Along each
  // dynamic dimension the buffer starts empty.
  std::unique_ptr<int64_t[]> dims(new int64_t[rank]);
  for (int64_t d = 0; d < rank; d++) {
    const ov_dimension_t& dim = compiled.dims[d];
    dims[d] = dim.min == dim.max ? dim.max : 0;
  }
  ov_.partial_shape_free(&compiled);
  ov_tensor_t* owned = nullptr;
  status = ov_.tensor_create(ov_type, {rank, dims.get()}, &owned);
  log_openvino_message(status);
  if (status != OV_STATUS_OK || !owned) {
    ET_LOG(
        Error,
        "OpenVINO: failed to create a buffer for output %zu (status=%d)",
        index,
        status);
    return exr::Error::Internal;
  }
  return owned;
}

exr::Result<ov_tensor_t*> OpenvinoBackend::create_ov_tensor(
    const exa::Tensor& tensor,
    void* data,
    bool sizes_in_memory_order) const {
  ov_element_type_e ov_type = convert_to_openvino_type(tensor.scalar_type());
  if (ov_type == OV_ELEMENT_UNDEFINED) {
    return exr::Error::NotSupported;
  }
  auto sizes = tensor.sizes();
  int64_t rank = sizes.size();
  ET_CHECK_OR_RETURN_ERROR(
      rank >= 0 && rank <= 1024,
      InvalidArgument,
      "OpenVINO: unreasonable tensor rank %" PRId64,
      rank);
  // Stack buffer for common ranks; heap-allocate via unique_ptr for larger.
  int64_t dims_buf[8];
  std::unique_ptr<int64_t[]> dims_heap;
  int64_t* dims = dims_buf;
  if (rank > 8) {
    dims_heap.reset(new int64_t[rank]);
    dims = dims_heap.get();
  }
  auto dim_order = tensor.dim_order();
  const bool permute =
      sizes_in_memory_order && dim_order.size() == static_cast<size_t>(rank);
  for (int64_t d = 0; d < rank; d++) {
    dims[d] = sizes[permute ? dim_order[d] : d];
  }
  // shape_create refuses rank 0, so a 0-d tensor keeps the zero-initialized
  // shape, which describes a scalar.
  ov_shape_t shape = {};
  ov_status_e status = OV_STATUS_OK;
  if (rank > 0) {
    status = ov_.shape_create(rank, dims, &shape);
  }
  dims_heap.reset(); // Release heap dims (no-op if stack was used).
  log_openvino_message(status);
  if (status != OV_STATUS_OK) {
    ET_LOG(
        Error,
        "OpenVINO: failed to create a shape of rank %" PRId64 " (status=%d)",
        rank,
        status);
    return exr::Error::Internal;
  }

  ov_tensor_t* ov_tensor = nullptr;
  status = ov_.tensor_create_from_host_ptr(ov_type, shape, data, &ov_tensor);
  ov_.shape_free(&shape);
  log_openvino_message(status);
  if (status != OV_STATUS_OK || !ov_tensor) {
    ET_LOG(Error, "OpenVINO: failed to create a tensor (status=%d)", status);
    return exr::Error::Internal;
  }
  return ov_tensor;
}

ov_element_type_e OpenvinoBackend::convert_to_openvino_type(
    exa::ScalarType scalar_type) const {
  switch (scalar_type) {
    case exa::ScalarType::Float:
      return OV_ELEMENT_F32;
    case exa::ScalarType::Half:
      return OV_ELEMENT_F16;
    case exa::ScalarType::Int:
      return OV_ELEMENT_I32;
    case exa::ScalarType::Char:
      return OV_ELEMENT_I8;
    case exa::ScalarType::Byte:
      return OV_ELEMENT_U8;
    case exa::ScalarType::Long:
      return OV_ELEMENT_I64;
    case exa::ScalarType::Bool:
      return OV_ELEMENT_BOOLEAN;
    case exa::ScalarType::BFloat16:
      return OV_ELEMENT_BF16;
    case exa::ScalarType::Double:
      return OV_ELEMENT_F64;
    case exa::ScalarType::Short:
      return OV_ELEMENT_I16;
    default:
      ET_LOG(
          Error,
          "OpenVINO: unsupported scalar type %d",
          static_cast<int>(scalar_type));
      return OV_ELEMENT_UNDEFINED;
  }
}

} // namespace openvino
} // namespace backends
} // namespace executorch

namespace {
auto backend = executorch::backends::openvino::OpenvinoBackend();
executorch::runtime::Backend backend_id{"OpenvinoBackend", &backend};
static auto registered = executorch::runtime::register_backend(backend_id);
} // namespace
