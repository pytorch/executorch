# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# The native ggml engine's dependencies, for find_package(executorch).

find_dependency(ggml 1.0 CONFIG)
# A static ggml loads backends with dlopen, which glibc before 2.34 keeps in
# libdl, but ggml's package config does not link it.
if(NOT GGML_SHARED_LIB)
  set_property(
    TARGET ggml::ggml
    APPEND
    PROPERTY INTERFACE_LINK_LIBRARIES ${CMAKE_DL_LIBS}
  )
endif()
# ggml's package config links a static ggml-cuda to the CUDA driver alone unless
# ggml was built with GGML_STATIC, but ggml-cuda then also links the shared CUDA
# runtime and cuBLAS.
if(TARGET ggml::ggml-cuda
   AND NOT GGML_SHARED_LIB
   AND NOT GGML_STATIC
)
  get_target_property(_cuda_links ggml::ggml-cuda INTERFACE_LINK_LIBRARIES)
  if(NOT "CUDA::cudart" IN_LIST _cuda_links)
    set_property(
      TARGET ggml::ggml-cuda
      APPEND
      PROPERTY INTERFACE_LINK_LIBRARIES CUDA::cudart CUDA::cublas
               CUDA::cublasLt ${CMAKE_DL_LIBS}
    )
  endif()
  unset(_cuda_links)
endif()
if(NOT TARGET executorch_ggml)
  add_library(executorch_ggml ALIAS ggml::ggml)
endif()
