/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/backends/qualcomm/runtime/Logging.h>
#include <executorch/backends/qualcomm/runtime/QnnBackendOptions.h>
#include <executorch/backends/qualcomm/runtime/backends/QnnBackendFactory.h>
#include <executorch/backends/qualcomm/runtime/backends/QnnDlcManager.h>
namespace executorch {
namespace backends {
namespace qnn {

std::unique_ptr<BackendConfigParameters> QnnBackendFactory::Create(
    QnnImplementation* implementation_ptr,
    QnnSystemImplementation* system_implementation_ptr,
    QnnBackend* qnn_backend_ptr,
    QnnDevice* qnn_device_ptr,
    const QnnExecuTorchContextBinary& qnn_context_blob,
    const QnnExecuTorchOptions* options,
    QnnDlcManager* qnn_dlc_manager,
    Qnn_ContextHandle_t spill_fill_handle,
    const QnnRuntimeSpecs& runtime_specs) {
  auto backend_params = std::make_unique<BackendConfigParameters>();

  executorch::runtime::BackendOption priority_option;
  if (options->backend_options()->backend_type() !=
          QnnExecuTorchBackendType::kLpaiBackend &&
      get_runtime_option(QNN_RUNTIME_LPAI_PRIORITY, priority_option) ==
          executorch::runtime::Error::Ok) {
    QNN_EXECUTORCH_LOG_WARN(
        "%s is only used by the LPAI backend; %s ignores it.",
        QNN_RUNTIME_LPAI_PRIORITY,
        EnumNameQnnExecuTorchBackendType(
            options->backend_options()->backend_type()));
  }

  switch (options->backend_options()->backend_type()) {
    case QnnExecuTorchBackendType::kHtpBackend: {
      auto htp_options = options->backend_options()->htp_options();
      if (get_option(options->log_level(), QNN_RUNTIME_LOG_LEVEL) >=
          QnnExecuTorchLogLevel::kLogLevelInfo) {
        QNN_EXECUTORCH_LOG_INFO(
            "htp_arch in htp_info: %s",
            EnumNameHtpArch(options->soc_info()->htp_info()->htp_arch()));
        QNN_EXECUTORCH_LOG_INFO(
            "vtcm_size_in_mb in htp_info: %d",
            options->soc_info()->htp_info()->vtcm_size_in_mb());
        QNN_EXECUTORCH_LOG_INFO(
            "performance_mode in htp_options: %s",
            EnumNameQnnExecuTorchHtpPerformanceMode(get_option(
                htp_options->performance_mode(),
                QNN_RUNTIME_HTP_PERFORMANCE_MODE)));
        QNN_EXECUTORCH_LOG_INFO(
            "precision in htp_options: %s",
            EnumNameQnnExecuTorchHtpPrecision(htp_options->precision()));
        QNN_EXECUTORCH_LOG_INFO(
            "pd_session in htp_options: %s",
            EnumNameQnnExecuTorchHtpPdSession(htp_options->pd_session()));
        QNN_EXECUTORCH_LOG_INFO(
            "use_conv_hmx in htp_options: %d", htp_options->use_conv_hmx());
        QNN_EXECUTORCH_LOG_INFO(
            "use_dlbc in htp_options: %d", htp_options->use_dlbc());
        QNN_EXECUTORCH_LOG_INFO(
            "use_fold_relu in htp_options: %d", htp_options->use_fold_relu());
        QNN_EXECUTORCH_LOG_INFO(
            "use_slc_allocator in htp_options: %d",
            htp_options->use_slc_allocator());
        QNN_EXECUTORCH_LOG_INFO(
            "use_multi_contexts in htp_options: %d",
            htp_options->use_multi_contexts());
        QNN_EXECUTORCH_LOG_INFO(
            "use_weight_sharing in htp_options: %d",
            htp_options->use_weight_sharing());
        QNN_EXECUTORCH_LOG_INFO(
            "use_graph_splitting in htp_options: %d",
            htp_options->use_graph_splitting());
      }
      backend_params->qnn_backend_cache_ptr_ =
          std::make_unique<HtpBackendCache>(
              qnn_context_blob,
              system_implementation_ptr,
              options->target_options() != nullptr);

      backend_params->qnn_context_ptr_ = std::make_unique<HtpContext>(
          implementation_ptr,
          system_implementation_ptr,
          qnn_backend_ptr,
          qnn_device_ptr,
          backend_params->qnn_backend_cache_ptr_.get(),
          htp_options,
          options->target_options(),
          qnn_dlc_manager,
          get_option(options->profile_level(), QNN_RUNTIME_PROFILE_LEVEL),
          spill_fill_handle);

      backend_params->qnn_graph_ptr_ = std::make_unique<HtpGraph>(
          implementation_ptr,
          qnn_backend_ptr,
          backend_params->qnn_context_ptr_.get(),
          get_option(options->profile_level(), QNN_RUNTIME_PROFILE_LEVEL),
          options->soc_info(),
          htp_options);
    } break;
    case QnnExecuTorchBackendType::kGpuBackend: {
      auto gpu_options = options->backend_options()->gpu_options();
      if (options->log_level() >= QnnExecuTorchLogLevel::kLogLevelInfo) {
        QNN_EXECUTORCH_LOG_INFO(
            "performance_mode in gpu_options: %s",
            EnumNameQnnExecuTorchGpuPerformanceMode(
                gpu_options->performance_mode()));
        QNN_EXECUTORCH_LOG_INFO(
            "precision in gpu_options: %s",
            EnumNameQnnExecuTorchGpuPrecision(gpu_options->precision()));
        QNN_EXECUTORCH_LOG_INFO(
            "use_memory_optimizations in gpu_options: %d",
            gpu_options->use_memory_optimizations());
        QNN_EXECUTORCH_LOG_INFO(
            "use_node_optimizations in gpu_options: %d",
            gpu_options->use_node_optimizations());
        QNN_EXECUTORCH_LOG_INFO(
            "use_queue_recording in gpu_options: %d",
            gpu_options->use_queue_recording());
        QNN_EXECUTORCH_LOG_INFO(
            "use_weight_sharing in gpu_options: %d",
            gpu_options->use_weight_sharing());
      }

      backend_params->qnn_backend_cache_ptr_ =
          std::make_unique<QnnBackendCache>(
              qnn_context_blob, system_implementation_ptr);

      backend_params->qnn_context_ptr_ = std::make_unique<GpuContext>(
          implementation_ptr,
          system_implementation_ptr,
          qnn_backend_ptr,
          qnn_device_ptr,
          backend_params->qnn_backend_cache_ptr_.get(),
          qnn_dlc_manager,
          gpu_options);

      backend_params->qnn_graph_ptr_ = std::make_unique<GpuGraph>(
          implementation_ptr,
          qnn_backend_ptr,
          backend_params->qnn_context_ptr_.get(),
          get_option(options->profile_level(), QNN_RUNTIME_PROFILE_LEVEL),
          gpu_options);
    } break;
    case QnnExecuTorchBackendType::kLpaiBackend: {
      auto lpai_options = options->backend_options()->lpai_options();
      if (options->log_level() >= QnnExecuTorchLogLevel::kLogLevelInfo) {
        QNN_EXECUTORCH_LOG_INFO(
            "fps in lpai_options: %d",
            get_option(lpai_options->fps(), QNN_RUNTIME_LPAI_FPS));
        QNN_EXECUTORCH_LOG_INFO(
            "ftrt_ratio in lpai_options: %d",
            get_option(
                lpai_options->ftrt_ratio(), QNN_RUNTIME_LPAI_FTRT_RATIO));
        QNN_EXECUTORCH_LOG_INFO(
            "client_perf_type in lpai_options: %s",
            EnumNameQnnExecuTorchLpaiClientPerf(get_option(
                lpai_options->client_perf_type(),
                QNN_RUNTIME_LPAI_CLIENT_PERF_TYPE)));
        QNN_EXECUTORCH_LOG_INFO(
            "affinity in lpai_options: %d",
            get_option(lpai_options->affinity(), QNN_RUNTIME_LPAI_AFFINITY));
        QNN_EXECUTORCH_LOG_INFO(
            "core_selection in lpai_options: %d",
            get_option(
                lpai_options->core_selection(),
                QNN_RUNTIME_LPAI_CORE_SELECTION));
        QNN_EXECUTORCH_LOG_INFO(
            "target_env in lpai_options: %d", lpai_options->target_env());
        QNN_EXECUTORCH_LOG_INFO(
            "enable_island in runtime_specs: %d",
            runtime_specs.lpai_enable_island);
      }
      backend_params->qnn_backend_cache_ptr_ =
          std::make_unique<QnnBackendCache>(
              qnn_context_blob, system_implementation_ptr);

      backend_params->qnn_context_ptr_ = std::make_unique<LpaiContext>(
          implementation_ptr,
          system_implementation_ptr,
          qnn_backend_ptr,
          qnn_device_ptr,
          backend_params->qnn_backend_cache_ptr_.get(),
          qnn_dlc_manager,
          runtime_specs.lpai_enable_island);

      backend_params->qnn_graph_ptr_ = std::make_unique<LpaiGraph>(
          implementation_ptr,
          qnn_backend_ptr,
          backend_params->qnn_context_ptr_.get(),
          get_option(options->profile_level(), QNN_RUNTIME_PROFILE_LEVEL),
          lpai_options);
    } break;
    case QnnExecuTorchBackendType::kDspBackend:
    case QnnExecuTorchBackendType::kUndefinedBackend:
    default:
      return nullptr;
  }

  backend_params->qnn_mem_manager_ptr_ = std::make_unique<QnnMemManager>(
      implementation_ptr,
      backend_params->qnn_context_ptr_.get(),
      options->log_level());

  backend_params->backend_init_state_ = BackendInitializeState::INITIALIZED;
  return backend_params;
}
} // namespace qnn
} // namespace backends
} // namespace executorch
