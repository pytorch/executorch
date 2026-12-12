/*  Copyright (c) Intel Corporation
 *
 *  Licensed under the BSD License (the "License"); you may not use this file
 *  except in compliance with the License. See the license file found in the
 *  LICENSE file in the root directory of this source tree.
 */

#ifndef OPENVINO_BACKEND_H
#define OPENVINO_BACKEND_H

#include <memory>
#include <mutex>

#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

#include "OpenvinoApi.h"

namespace exr = executorch::runtime;
namespace exa = executorch::aten;

namespace executorch {
namespace backends {
namespace openvino {

struct ExecutionHandle {
  ov_compiled_model_t* compiled_model = nullptr;
  ov_infer_request_t* infer_request = nullptr;
  // A buffer OpenVINO owns for each output whose size can change, made on
  // first use and reused by every call; null for the others.
  ov_tensor_t** owned_outputs = nullptr;
  size_t num_outputs = 0;
  // Whether the lowering added a transpose to each input and output in another
  // dim order, so OpenVINO takes their sizes in memory order.
  bool sizes_in_memory_order = false;
};

class OpenvinoBackend final : public ::exr::BackendInterface {
 public:
  OpenvinoBackend() = default;
  ~OpenvinoBackend() override;

  bool is_available() const override;
  exr::Result<exr::DelegateHandle*> init(
      exr::BackendInitContext& context,
      exr::FreeableBuffer* processed,
      exr::ArrayRef<exr::CompileSpec> compile_specs) const override;
  exr::Error execute(
      exr::BackendExecutionContext& context,
      exr::DelegateHandle* input_handle,
      exr::Span<exr::EValue*> args) const override;
  void destroy(exr::DelegateHandle* handle) const override;

 private:
  bool ensure_loaded() const;
  // Logs OpenVINO's last error message, if status comes with one. OpenVINO
  // keeps one message for the whole process: another failed call, also on
  // another thread, replaces it, and any ov_core_free clears it. So call it
  // before the next OpenVINO call that can fail and before any ov_core_free.
  void log_openvino_message(ov_status_e status) const;
  ov_element_type_e convert_to_openvino_type(exa::ScalarType scalar_type) const;
  // Wraps data, which holds the elements of tensor, without copying it.
  exr::Result<ov_tensor_t*> create_ov_tensor(
      const exa::Tensor& tensor,
      void* data,
      bool sizes_in_memory_order) const;
  // Creates a buffer OpenVINO owns and grows for an output whose size can
  // change. It starts with the shape OpenVINO compiled for that output.
  exr::Result<ov_tensor_t*> create_owned_output(
      const ov_compiled_model_t* compiled_model,
      size_t index,
      exa::ScalarType scalar_type) const;
  exr::Error copy_output(
      const ov_tensor_t* ov_output,
      const exa::Tensor& output,
      bool sizes_in_memory_order) const;

  mutable DlHandle lib_handle_;
  mutable OpenvinoFunctions ov_;
  mutable std::once_flag load_flag_;
  mutable bool loaded_ = false;
  // Whether core_import_model copies the blob, so init can free it.
  mutable bool import_copies_blob_ = false;
};

} // namespace openvino
} // namespace backends
} // namespace executorch

#endif // OPENVINO_BACKEND_H
