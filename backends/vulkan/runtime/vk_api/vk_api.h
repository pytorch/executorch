/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#ifdef USE_VULKAN_WRAPPER
#ifdef USE_VULKAN_VOLK
#ifdef VK_ANDROID_external_memory_android_hardware_buffer
#include <android/hardware_buffer.h>
#endif /* VK_ANDROID_external_memory_android_hardware_buffer */

#include <volk.h>

#ifdef VK_ANDROID_external_memory_android_hardware_buffer
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>
#endif /* VK_ANDROID_external_memory_android_hardware_buffer */
#else
#include <vulkan_wrapper.h>
#endif /* USE_VULKAN_VOLK */
#else
#include <vulkan/vulkan.h>
#endif /* USE_VULKAN_WRAPPER */

#ifndef VK_API_VERSION_1_3
#define VK_API_VERSION_1_3 VK_MAKE_VERSION(1, 3, 0)
#endif
