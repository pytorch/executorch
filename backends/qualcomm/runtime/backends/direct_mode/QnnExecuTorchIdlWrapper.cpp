/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/backends/qualcomm/runtime/backends/direct_mode/QnnExecuTorchIdlWrapper.h>
#include <fcntl.h>
#include <flatcc/flatcc_builder.h>
#include <unistd.h>
#include <cstdlib>
#include <fstream>

using executorch::aten::Tensor;
using executorch::aten::TensorImpl;
using executorch::etdump::ETDumpResult;
using executorch::extension::FileDataLoader;
using executorch::runtime::Error;
using executorch::runtime::EventTracerDebugLogLevel;
using executorch::runtime::HierarchicalAllocator;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::MemoryManager;
using executorch::runtime::Method;
using executorch::runtime::MethodMeta;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::TensorInfo;

using Clock = std::chrono::high_resolution_clock;
using TimePoint = std::chrono::time_point<Clock>;

namespace executorch {
namespace backends {
namespace qnn {

QnnExecuTorchIdlWrapper::QnnExecuTorchIdlWrapper(
    const char* pte_path,
    const int method_index) {
#ifdef QNN_LPAI_DIRECT_MODE
  lpai_mem_type_ = QNN_LPAI_MEM_TYPE_DDR;
  FARF(
      RUNTIME_HIGH,
      "Setting runtime LPAI memory type: %d",
      QNN_LPAI_MEM_TYPE_DDR);
#endif
  if (load(pte_path, method_index) != Error::Ok) {
    method_ = nullptr;
  }
}

QnnExecuTorchIdlWrapper::QnnExecuTorchIdlWrapper(
    const char* pte_path,
    const int method_index,
    const int lpai_mem_type) {
  Error status = Error::Ok;
#ifdef QNN_LPAI_DIRECT_MODE
  if (lpai_mem_type != 1 && lpai_mem_type != 3) {
    FARF(
        RUNTIME_ERROR,
        "lpai_mem_type=%d is not supported in ADSP Direct Mode. "
        "Only 1 (kDdr) and 3 (kTcm) are supported.",
        lpai_mem_type);
    status = Error::InvalidArgument;
  } else {
    const int valid_lpai_mem_type = lpai_mem_type;
    FARF(
        RUNTIME_HIGH,
        "Setting runtime LPAI memory type: %d",
        valid_lpai_mem_type);
    lpai_mem_type_ = static_cast<QnnLpaiMem_MemType_t>(valid_lpai_mem_type);
    executorch::runtime::BackendOptions<1> backend_options;
    if (backend_options.set_option(
            QNN_RUNTIME_LPAI_MEM_TYPE, valid_lpai_mem_type) != Error::Ok ||
        executorch::runtime::set_option(QNN_BACKEND, backend_options.view()) !=
            Error::Ok) {
      FARF(
          RUNTIME_ERROR,
          "Failed to set backend option: %s",
          QNN_RUNTIME_LPAI_MEM_TYPE);
      status = Error::Internal;
    } else {
      status = load(pte_path, method_index);
    }
  }
#else
  FARF(
      RUNTIME_ERROR,
      "lpai_mem_type override (%d) is supported only in ADSP Direct Mode. "
      "Please ensure that ADSP Direct Mode is built on your system.",
      lpai_mem_type);
  status = Error::InvalidArgument;
#endif
  if (status != Error::Ok) {
    method_ = nullptr;
  }
}

QnnExecuTorchIdlWrapper::~QnnExecuTorchIdlWrapper() {
  for (auto buffer : input_tensors_) {
    if (buffer != nullptr) {
      free_tensor_buffer(buffer);
    }
  }
  for (auto buffer : output_tensors_) {
    if (buffer != nullptr) {
      free_tensor_buffer(buffer);
    }
  }
}

void* QnnExecuTorchIdlWrapper::allocate_tensor_buffer(size_t size) {
#ifdef QNN_LPAI_DIRECT_MODE
  FARF(
      RUNTIME_HIGH,
      "Allocating IO tensor buffer of size %zu from LPAI memory type %d",
      size,
      lpai_mem_type_);
  return AllocateLpaiBuffer(size, lpai_mem_type_);
#else
  // Allocate the memory and return the unaligned address
  FARF(RUNTIME_HIGH, "Allocating IO tensor buffer of size %zu from DDR", size);
  size_t paddedSize = GetSizeWithAlignmentPadding(size);
  FARF(RUNTIME_HIGH, "Aligning size from %zu to %zu", size, paddedSize);
  return malloc(paddedSize);
#endif
}

void QnnExecuTorchIdlWrapper::free_tensor_buffer(void* buffer) {
#ifdef QNN_LPAI_DIRECT_MODE
  FARF(
      RUNTIME_HIGH,
      "Freeing IO tensor buffer %p from LPAI memory type %d",
      static_cast<void*>(buffer),
      lpai_mem_type_);
  FreeLpaiBuffer(buffer, lpai_mem_type_);
#else
  // Free the memory from the unaligned address
  FARF(
      RUNTIME_HIGH,
      "Freeing IO tensor buffer %p from DDR",
      static_cast<void*>(buffer));
  free(buffer);
#endif
}

// Code logic below is similar to qnn_executor_runner to load pte file.
executorch::runtime::Error QnnExecuTorchIdlWrapper::load(
    const char* pte_path,
    const int method_index) {
  Result<FileDataLoader> loader =
      FileDataLoader::from(pte_path, QNN_CTX_BIN_ALIGNMENT);
  FARF(RUNTIME_HIGH, "Loading file %s.", pte_path);
  if (!loader.ok()) {
    FARF(
        RUNTIME_ERROR,
        "FileDataLoader::from() failed: 0x%x",
        (int)loader.error());
    return Error::Internal;
  }
  loader_ = std::make_unique<FileDataLoader>(std::move(loader.get()));

  Result<Program> program = Program::load(loader_.get());
  if (!program.ok()) {
    FARF(RUNTIME_ERROR, "Failed to parse model file %s", pte_path);
    return Error::Internal;
  }
  program_ = std::make_unique<Program>(std::move(program.get()));

  FARF(RUNTIME_HIGH, "Model file %s is loaded.", pte_path);
  auto method_name = program_->get_method_name(method_index);
  if (!method_name.ok()) {
    FARF(RUNTIME_ERROR, "Program has no methods.");
    return Error::Internal;
  } else {
    FARF(RUNTIME_HIGH, "Using method %s", method_name.get());
  }

  Result<MethodMeta> method_meta = program_->method_meta(method_name.get());
  if (!method_meta.ok()) {
    FARF(
        RUNTIME_ERROR,
        "Failed to get method_meta for %s: 0x%x",
        method_name.get(),
        (unsigned int)method_meta.error());
    return Error::Internal;
  }
  method_meta_ = std::make_unique<MethodMeta>(std::move(method_meta.get()));

  memory_allocator_ = std::make_unique<MemoryAllocator>(
      sizeof(method_allocator_pool_), method_allocator_pool_);
  size_t num_memory_planned_buffers =
      method_meta_->num_memory_planned_buffers();
  for (size_t id = 0; id < num_memory_planned_buffers; ++id) {
    size_t buffer_size =
        static_cast<size_t>(method_meta_->memory_planned_buffer_size(id).get());
    FARF(
        RUNTIME_HIGH,
        "Setting up planned buffer %zu, size %zu.",
        id,
        buffer_size);
    planned_buffers_.push_back(std::make_unique<uint8_t[]>(buffer_size));
    planned_spans_.push_back({planned_buffers_.back().get(), buffer_size});
    planned_memory_ = std::make_unique<HierarchicalAllocator>(
        Span<Span<uint8_t>>{planned_spans_.data(), planned_spans_.size()});
    memory_manager_ = std::make_unique<MemoryManager>(
        memory_allocator_.get(), planned_memory_.get());
  }

  Result<Method> method =
      program_->load_method(*method_name, memory_manager_.get(), &etdump_gen_);
  if (!method.ok()) {
    FARF(
        RUNTIME_ERROR,
        "Loading of method %s failed with status 0x%" PRIx32,
        *method_name,
        (int)method.error());
    return Error::Internal;
  } else {
    FARF(RUNTIME_HIGH, "Method loaded.");
  }
  method_ = std::make_unique<Method>(std::move(method.get()));

  input_tensors_.resize(method_->inputs_size());
  for (int i = 0; i < input_tensors_.size(); i++) {
    Result<TensorInfo> tensor_info = method_meta_->input_tensor_meta(i);
    void* buffer = allocate_tensor_buffer(tensor_info->nbytes());
    if (buffer == nullptr) {
      FARF(
          RUNTIME_ERROR,
          "Failed to allocate input tensor buffer of size %zu",
          tensor_info->nbytes());
      return Error::MemoryAllocationFailed;
    }
    input_tensors_[i] = buffer;
    void* aligned_input_buffer = AlignStartAddress(buffer);
    FARF(
        RUNTIME_HIGH,
        "Aligning input buffer start address from %p to %p",
        buffer,
        aligned_input_buffer);
    input_tensor_impls_.emplace_back(TensorImpl(
        tensor_info->scalar_type(),
        tensor_info->sizes().size(),
        const_cast<TensorImpl::SizesType*>(tensor_info->sizes().data()),
        aligned_input_buffer,
        const_cast<TensorImpl::DimOrderType*>(
            tensor_info->dim_order().data())));
    Error ret = method_->set_input(Tensor(&input_tensor_impls_.back()), i);
    if (ret != Error::Ok) {
      FARF(RUNTIME_ERROR, "Failed to set input tensor: %d", (int)ret);
      return Error::Internal;
    }
  }

  output_tensors_.resize(method_->outputs_size());
  output_is_preallocated_.assign(method_->outputs_size(), false);
  for (int i = 0; i < output_tensors_.size(); ++i) {
    Result<TensorInfo> tensor_info = method_meta_->output_tensor_meta(i);
    void* buffer = allocate_tensor_buffer(tensor_info->nbytes());
    if (buffer == nullptr) {
      FARF(
          RUNTIME_ERROR,
          "Failed to allocate output tensor buffer of size %zu",
          tensor_info->nbytes());
      return Error::MemoryAllocationFailed;
    }
    output_tensors_[i] = buffer;
    void* aligned_output_buffer = AlignStartAddress(buffer);
    FARF(
        RUNTIME_HIGH,
        "Aligning output buffer start address from %p to %p",
        buffer,
        aligned_output_buffer);
    Error ret = method_->set_output_data_ptr(
        aligned_output_buffer, tensor_info->nbytes(), i);
    if (ret != Error::Ok) {
      // This fails when the output is memory planned or is a constant, in which
      // case the data pointer cannot be overridden. That is not an error: the
      // method already owns a buffer for this output, so remember to read the
      // result back from the method instead of from output_tensors_[i].
      FARF(
          RUNTIME_HIGH,
          "Output %d is pre-allocated, reading it back from the method: 0x%x",
          i,
          (int)ret);
      output_is_preallocated_[i] = true;
    }
  }
  return Error::Ok;
}

Error QnnExecuTorchIdlWrapper::execute_all(
    const char* input_list_path,
    const char* output_folder_path,
    int& num_inferences_performed,
    double& total_execute_interval,
    double& total_read_file_interval,
    double& total_save_file_interval) {
  Error status = Error::Ok;
  // The constructor bails out early on any failure, which leaves method_ unset.
  // Dereferencing it here would fault on the DSP and mask the original error,
  // so report the bad state instead.
  if (method_ == nullptr) {
    FARF(
        RUNTIME_ERROR,
        "Model was not loaded successfully, unable to execute. "
        "Please check the earlier errors reported during load.");
    return Error::InvalidState;
  }
  TimePoint execute_start, execute_end, read_start, read_end, save_start,
      save_end;
  std::ifstream input_list(input_list_path);
  int inference_index = 0;
  if (input_list.is_open()) {
    auto split = [](std::string s, std::string delimiter) {
      size_t pos_start = 0, pos_end, delim_len = delimiter.length();
      std::string token;
      std::vector<std::string> res;
      while ((pos_end = s.find(delimiter, pos_start)) != std::string::npos) {
        token = s.substr(pos_start, pos_end - pos_start);
        pos_start = pos_end + delim_len;
        res.push_back(token);
      }
      res.push_back(s.substr(pos_start));
      return res;
    };

    std::string file_path;
    while (std::getline(input_list, file_path)) {
      auto input_files = split(file_path, " ");
      if (input_files.size() == 0) {
        break;
      }
      if (input_files.size() != method_->inputs_size()) {
        FARF(
            RUNTIME_ERROR,
            "Input file provides %d inputs while model has %d inputs",
            input_files.size(),
            method_->inputs_size());
        status = Error::Internal;
        return status;
      }
      for (int i = 0; i < method_->inputs_size(); i++) {
        read_start = Clock::now();
        int fd = open(input_files[i].c_str(), O_RDONLY);
        if (fd == -1) {
          FARF(RUNTIME_ERROR, "Failed to open input file.");
          status = Error::Internal;
          return status;
        }
        ssize_t bytes = read(
            fd,
            AlignStartAddress(input_tensors_[i]),
            method_meta_->input_tensor_meta(i)->nbytes());
        if (bytes < 0) {
          FARF(RUNTIME_ERROR, "Failed to read data from file to input_tensor.");
          status = Error::Internal;
          return status;
        }
        close(fd);
        read_end = Clock::now();
        total_read_file_interval +=
            std::chrono::duration_cast<std::chrono::microseconds>(
                read_end - read_start)
                .count() /
            1000.0;
      }

      execute_start = Clock::now();
      status = method_->execute();
      execute_end = Clock::now();
      total_execute_interval +=
          std::chrono::duration_cast<std::chrono::microseconds>(
              execute_end - execute_start)
              .count() /
          1000.0;
      if (status != Error::Ok) {
        FARF(RUNTIME_ERROR, "Execution failed with status 0x%x", (int)status);
        return status;
      }

      save_start = Clock::now();
      for (size_t i = 0; i < method_->outputs_size(); i++) {
        auto output_file_name = std::string(output_folder_path) + "/output_" +
            std::to_string(inference_index) + "_" + std::to_string(i) + ".raw";
        int fd = open(output_file_name.c_str(), O_WRONLY | O_CREAT, 0644);
        if (fd == -1) {
          FARF(RUNTIME_ERROR, "Failed to open output file.");
          status = Error::Internal;
          return status;
        }

        size_t expected_bytes = method_meta_->output_tensor_meta(i)->nbytes();
        // Outputs whose data pointer could not be overridden live in the
        // method's own memory, so read those back through get_output().
        const void* output_data = AlignStartAddress(output_tensors_[i]);
        if (output_is_preallocated_[i]) {
          const auto& evalue = method_->get_output(i);
          if (!evalue.isTensor()) {
            FARF(RUNTIME_ERROR, "Output %zu is not a tensor.", i);
            close(fd);
            status = Error::Internal;
            return status;
          }
          output_data = evalue.toTensor().const_data_ptr();
        }
        ssize_t bytes = write(fd, output_data, expected_bytes);
        if (bytes < 0) {
          FARF(RUNTIME_ERROR, "Failed to write data to output file.");
          close(fd);
          status = Error::Internal;
          return status;
        }
        if (static_cast<size_t>(bytes) != expected_bytes) {
          FARF(
              RUNTIME_ERROR,
              "Output %zu: wrote %zd bytes, expected %zu bytes",
              i,
              bytes,
              expected_bytes);
          close(fd);
          status = Error::Internal;
          return status;
        }
        close(fd);
      }
      save_end = Clock::now();
      total_save_file_interval +=
          std::chrono::duration_cast<std::chrono::microseconds>(
              save_end - save_start)
              .count() /
          1000.0;
      ++inference_index;
    }
  }
  num_inferences_performed = inference_index;
  return status;
}

Error QnnExecuTorchIdlWrapper::enable_intermediate_tensor_dump(
    const int debug_buffer_size) {
  debug_buffer_ = malloc(debug_buffer_size);
  debug_buffer_size_ = debug_buffer_size;
  Span<uint8_t> buffer((uint8_t*)debug_buffer_, debug_buffer_size_);
  etdump_gen_.set_debug_buffer(buffer);
  etdump_gen_.set_event_tracer_debug_level(
      EventTracerDebugLogLevel::kIntermediateOutputs);
  return Error::Ok;
}

Error QnnExecuTorchIdlWrapper::dump_etdp(const char* etdump_path) {
  Error status = Error::Ok;
  ETDumpResult result = etdump_gen_.get_etdump_data();
  if (result.buf != nullptr && result.size > 0) {
    FARF(
        RUNTIME_HIGH,
        "Write etdump to %s, size = %zu",
        etdump_path,
        result.size);
    FILE* f = fopen(etdump_path, "w+");
    fwrite((uint8_t*)result.buf, 1, result.size, f);
    fclose(f);
    flatcc_builder_aligned_free(result.buf);
  } else {
    FARF(RUNTIME_ERROR, "Unable to generate etdump to %s", etdump_path);
    status = Error::Internal;
  }
  return status;
}

Error QnnExecuTorchIdlWrapper::dump_intermediate_tensor(
    const char* debug_output_path) {
  Error status = Error::Ok;
  if (debug_buffer_ != nullptr) {
    FARF(
        RUNTIME_HIGH,
        "Write debug output binary to %s, Size = %zu",
        debug_output_path,
        debug_buffer_size_);
    FILE* f = fopen(debug_output_path, "w+");
    fwrite((uint8_t*)debug_buffer_, 1, debug_buffer_size_, f);
    fclose(f);
    free(debug_buffer_);
  } else {
    FARF(
        RUNTIME_ERROR,
        "Unable to dump intermediate tensor, please ensure intermediate_tensor_dump is enabled prior to execution.");
    status = Error::Internal;
  }
  return status;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
