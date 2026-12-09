/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiMemManager.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiTcmAllocator.h>
#ifdef __hexagon__
#include "qurt_memory.h"
#include "qurt_mmap.h"
#include "qurt_mutex.h"
#include "qurt_qdi.h"
#endif

using executorch::runtime::Error;

namespace executorch {
namespace backends {
namespace qnn {

#ifdef __hexagon__

namespace {

// TCM MEM QDI driver opcodes.
#define TCM_MEM_MALLOC_QDI (0 + QDI_PRIVATE)
#define TCM_MEM_FREE_QDI (1 + TCM_MEM_MALLOC_QDI)
#define TCM_MEM_REGISTER_MEM_POOL_QDI (2 + TCM_MEM_MALLOC_QDI)
#define TCM_MEM_USAGE_QDI (3 + TCM_MEM_MALLOC_QDI)
#define TCM_MEM_MAX_USAGE_QDI (4 + TCM_MEM_MALLOC_QDI)

#define TCM_MEM_MGR_DRV_NAME "/dev/tcm_mem"
#define LPI_TCM_MEMORY_POOL_NAME "AUDIO_ISLAND_LPASS_TCM_POOL"

typedef unsigned int qurt_mem_pool_t; // QuRT memory pool type.

enum TCM_MEM_MGR_RESULT {
  TCM_MEM_MGR_QDI_SUCCESS = 0,
  TCM_MEM_MGR_QDI_FAIL,
  TCM_MEM_MGR_QDI_INVALID_PARAMETERS,
  TCM_MEM_MGR_QDI_NOT_INITIALIZED
};

enum TCM_MEM_TYPE { TCM_MEM_TYPE_LPI_TCM = 0, TCM_MEM_TYPE_COUNT };

struct tcm_memory_pool_data_t {
  qurt_mem_pool_t tcmMemPoolHandle;
  bool tcmMemPoolRegistered;
};

char* tcm_mem_pool_name[TCM_MEM_TYPE_COUNT] = {(char*)LPI_TCM_MEMORY_POOL_NAME};

int tcm_mem_mgr_qdi_client_handle = -1;
qurt_mutex_t tcm_memory_pool_lock = QURT_MUTEX_INIT;
tcm_memory_pool_data_t tcm_memory_pool_data[TCM_MEM_TYPE_COUNT] = {{0, false}};

TCM_MEM_MGR_RESULT tcm_register_mem_pool(
    qurt_mem_pool_t* handle,
    char* pool_name,
    size_t pool_name_len) {
  if (tcm_mem_mgr_qdi_client_handle < 0) {
    tcm_mem_mgr_qdi_client_handle = qurt_qdi_open(TCM_MEM_MGR_DRV_NAME);
    if (tcm_mem_mgr_qdi_client_handle < 0) {
      return TCM_MEM_MGR_QDI_FAIL;
    }
  }
  return (TCM_MEM_MGR_RESULT)qurt_qdi_handle_invoke(
      tcm_mem_mgr_qdi_client_handle,
      TCM_MEM_REGISTER_MEM_POOL_QDI,
      handle,
      pool_name,
      pool_name_len);
}

void* tcm_mem_malloc(qurt_mem_pool_t* pool_handle_ptr, size_t size) {
  void* retPtr = nullptr;
  uint32_t ptr = 0;
  TCM_MEM_MGR_RESULT ret = (TCM_MEM_MGR_RESULT)qurt_qdi_handle_invoke(
      tcm_mem_mgr_qdi_client_handle,
      TCM_MEM_MALLOC_QDI,
      pool_handle_ptr,
      size,
      &ptr);
  if (ret == TCM_MEM_MGR_QDI_SUCCESS) {
    retPtr = (void*)(ptr);
    QNN_EXECUTORCH_LOG_INFO(
        "Allocated %zu bytes of TCM memory at %p from pool %u",
        size,
        retPtr,
        *pool_handle_ptr);
  } else {
    QNN_EXECUTORCH_LOG_ERROR(
        "TCM memory allocation failure: required size: %zu, status: %d",
        size,
        ret);
  }
  return retPtr;
}

void tcm_mem_get_info(
    TCM_MEM_TYPE memType,
    qurt_mem_pool_t* pool_handle_ptr,
    unsigned long& max_usage,
    unsigned long& cur_usage) {
  TCM_MEM_MGR_RESULT max_usage_ret = (TCM_MEM_MGR_RESULT)qurt_qdi_handle_invoke(
      tcm_mem_mgr_qdi_client_handle,
      TCM_MEM_MAX_USAGE_QDI,
      &max_usage,
      pool_handle_ptr);
  TCM_MEM_MGR_RESULT cur_usage_ret = (TCM_MEM_MGR_RESULT)qurt_qdi_handle_invoke(
      tcm_mem_mgr_qdi_client_handle,
      TCM_MEM_USAGE_QDI,
      &cur_usage,
      pool_handle_ptr);

  if (max_usage_ret == TCM_MEM_MGR_QDI_SUCCESS &&
      cur_usage_ret == TCM_MEM_MGR_QDI_SUCCESS) {
    QNN_EXECUTORCH_LOG_INFO(
        "TCM memory pool name: %s. Max size: %lu. Current used size: %lu",
        tcm_mem_pool_name[memType],
        max_usage,
        cur_usage);
  } else {
    QNN_EXECUTORCH_LOG_ERROR(
        "Failed to query TCM info for pool: %s. Max size query status: %d. Current used size query status: %d",
        tcm_mem_pool_name[memType],
        max_usage_ret,
        cur_usage_ret);
  }
}

void* malloc_tcm_by_memtype(TCM_MEM_TYPE memType, size_t size) {
  void* retPtr = nullptr;
  if (memType >= TCM_MEM_TYPE_COUNT) {
    QNN_EXECUTORCH_LOG_ERROR(
        "TCM memory allocation: memType:%d is not supported", memType);
    return retPtr;
  }

  qurt_mutex_lock(&tcm_memory_pool_lock);
  tcm_memory_pool_data_t* pPoolData = &tcm_memory_pool_data[memType];
  if (!pPoolData->tcmMemPoolRegistered) {
    TCM_MEM_MGR_RESULT reg_ret = tcm_register_mem_pool(
        &pPoolData->tcmMemPoolHandle,
        tcm_mem_pool_name[memType],
        strlen(tcm_mem_pool_name[memType]));
    if (reg_ret == TCM_MEM_MGR_QDI_SUCCESS) {
      pPoolData->tcmMemPoolRegistered = true;
    } else {
      QNN_EXECUTORCH_LOG_ERROR(
          "Failed to register TCM memory pool %s, status: %d",
          tcm_mem_pool_name[memType],
          reg_ret);
      // Reset qdi handle
      tcm_mem_mgr_qdi_client_handle = -1;
    }
  }
  if (pPoolData->tcmMemPoolRegistered) {
    unsigned long cur_usage = 0, max_usage = 0;
    tcm_mem_get_info(
        memType, &pPoolData->tcmMemPoolHandle, max_usage, cur_usage);
    if (cur_usage + size > max_usage) {
      QNN_EXECUTORCH_LOG_ERROR(
          "Requested TCM memory allocation of size %zu would exceed pool capacity. "
          "Max size: %lu, Current used size: %lu",
          size,
          max_usage,
          cur_usage);
    } else {
      retPtr = tcm_mem_malloc(&pPoolData->tcmMemPoolHandle, size);
    }
  }
  qurt_mutex_unlock(&tcm_memory_pool_lock);
  return retPtr;
}

Error free_tcm_by_memtype(TCM_MEM_TYPE memType, void* ptr) {
  size_t size = 0;
  if (memType >= TCM_MEM_TYPE_COUNT) {
    QNN_EXECUTORCH_LOG_ERROR(
        "TCM memory free: memType:%d is not supported", memType);
    return Error::InvalidArgument;
  }

  qurt_mutex_lock(&tcm_memory_pool_lock);
  tcm_memory_pool_data_t* pPoolData = &tcm_memory_pool_data[memType];
  qurt_mem_pool_t* handle = &pPoolData->tcmMemPoolHandle;
  TCM_MEM_MGR_RESULT qdi_ret = (TCM_MEM_MGR_RESULT)qurt_qdi_handle_invoke(
      tcm_mem_mgr_qdi_client_handle, TCM_MEM_FREE_QDI, handle, ptr, &size);
  Error ret = Error::Ok;
  if (qdi_ret == TCM_MEM_MGR_QDI_SUCCESS) {
    // The size is used to determine whether `munmap` should be invoked;
    // it is not interpreted as a failure here.
    if (size) {
      int unmap_ret = qurt_mem_munmap(ptr, size);
      if (unmap_ret != QURT_EOK) {
        QNN_EXECUTORCH_LOG_ERROR(
            "qurt_mem_munmap failed ptr = %p, size = %zu, unmap_ret = %d",
            ptr,
            size,
            unmap_ret);
        ret = Error::Internal;
      }
    }
  } else {
    QNN_EXECUTORCH_LOG_ERROR(
        "TCM memory free failure: ptr = %p, qdi status: %d", ptr, qdi_ret);
    ret = Error::Internal;
  }
  qurt_mutex_unlock(&tcm_memory_pool_lock);
  return ret;
}

} // namespace

void* malloc_lpi_tcm(size_t size) {
  return malloc_tcm_by_memtype(TCM_MEM_TYPE_LPI_TCM, size);
}

Error free_lpi_tcm(void* ptr) {
  return free_tcm_by_memtype(TCM_MEM_TYPE_LPI_TCM, ptr);
}

#else // !__hexagon__

void* malloc_lpi_tcm(size_t size) {
  (void)size;
  QNN_EXECUTORCH_LOG_ERROR("This platform only supports DDR");
  return nullptr;
}

Error free_lpi_tcm(void* ptr) {
  (void)ptr;
  QNN_EXECUTORCH_LOG_ERROR("This platform only supports DDR");
  return Error::NotSupported;
}

#endif // __hexagon__

} // namespace qnn
} // namespace backends
} // namespace executorch
