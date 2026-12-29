/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/qualcomm/runtime/backends/QnnContextCommon.h>

namespace executorch {
namespace backends {
namespace qnn {
class IrContext : public QnnContext {
 public:
  IrContext(
      QnnImplementation* implementation,
      QnnSystemImplementation* system_implementation,
      QnnBackend* backend,
      QnnDevice* device,
      QnnBackendCache* cache,
      QnnDlcManager* qnn_dlc_manager,
      const QnnExecuTorchProfileLevel& profile_level,
      std::string dump_qnn_graph_path,
      uint32_t partition_index)
      : QnnContext(
            implementation,
            system_implementation,
            backend,
            device,
            cache,
            qnn_dlc_manager,
            profile_level),
        dump_qnn_graph_path_(std::move(dump_qnn_graph_path)),
        partition_index_(partition_index) {}

  executorch::runtime::Error GetContextBinary(
      QnnExecuTorchContextBinary& qnn_executorch_context_binary) override;

  // The single source of truth for where the Ir backend serializes
  // graph_name's DLC to, or empty if dump_qnn_graph_path wasn't set.
  std::string GetDlcPath(const std::string& graph_name) {
    return dump_qnn_graph_path_.empty() ? ""
                                        : dump_qnn_graph_path_ + "/" +
            graph_name + "_" + std::to_string(partition_index_) + ".dlc";
  }

 private:
  std::vector<char> buffer_;
  std::string dump_qnn_graph_path_;
  uint32_t partition_index_;
};
} // namespace qnn
} // namespace backends
} // namespace executorch
