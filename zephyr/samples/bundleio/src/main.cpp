/* Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
// Run models for repeatable bring-up, comparison, and debugging.
// BundleIO supplies test inputs and optional references with each model;
// fixed-model samples keep their example inputs in the application.
// Models can be embedded in the ELF or staged separately for firmware reuse.
#include <executorch/devtools/bundled_program/bundled_program.h>
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/runner_util/inputs.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>
#include <zephyr/devicetree.h>
#include <zephyr/kernel.h>
#include <zephyr/linker/devicetree_regions.h>
#include <zephyr/linker/section_tags.h>
#include <zephyr/sys/printk.h>
#include <zephyr/sys/util.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(CONFIG_SAMPLE_BUNDLE_ETDUMP)
#include <executorch/devtools/etdump/etdump_flatcc.h>
#endif
#if defined(CONFIG_SAMPLE_BUNDLE_SEMIHOST)
extern "C" {
#include <zephyr/arch/common/semihost.h>
}
#endif

using namespace executorch::runtime;
namespace bundle = executorch::bundled_program;

// Debugger ABI v1: all fields are little-endian uint32_t. Status is written
// last.
struct Control {
  uint32_t version;
  uint32_t status; // 0 booting, 1 ready, 2 staged, 3 running, 4 done, 5 failed
  uint32_t error;
  uint32_t bundle_size;
  uint32_t testset;
  uint32_t output_count;
  uint32_t output_bytes;
  uint32_t verify;
};
struct Output {
  uint32_t scalar_type;
  uint32_t rank;
  uint32_t nbytes;
  uint32_t offset;
  uint32_t sizes[8];
  uint32_t dim_order[8];
};
#if defined(CONFIG_SAMPLE_BUNDLE_ETDUMP)
struct TraceCapture {
  uint32_t address;
  uint32_t size;
};
static_assert(sizeof(TraceCapture) == 8);
static_assert(sizeof(uintptr_t) <= sizeof(uint32_t));
static_assert(sizeof(size_t) <= sizeof(uint32_t));
#endif
extern "C" {
volatile Control bundle_control =
    {1, 0, 0, 0, 0, 0, 0, IS_ENABLED(CONFIG_SAMPLE_BUNDLE_VERIFY)};
#if defined(CONFIG_SAMPLE_BUNDLE_EXTERNAL) || \
    defined(CONFIG_SAMPLE_BUNDLE_PRELOADED)
uint32_t bundle_address = DT_REG_ADDR(DT_NODELABEL(bundle_memory));
uint32_t bundle_capacity = DT_REG_SIZE(DT_NODELABEL(bundle_memory));
#endif
Output bundle_outputs[16];
#if defined(CONFIG_SAMPLE_BUNDLE_REUSE_MEMORY)
// Temporary memory is no longer in use when outputs are captured.
__attribute__((
    section(LINKER_DT_NODE_REGION_NAME(DT_NODELABEL(scratch_memory)))))
#elif defined(CONFIG_SAMPLE_BUNDLE_OUTPUT_DTCM)
__dtcm_noinit_section
#endif
alignas(16) uint8_t bundle_output_data[CONFIG_SAMPLE_BUNDLE_OUTPUT_SIZE];
#if defined(CONFIG_SAMPLE_BUNDLE_ETDUMP)
// J-Link reads this descriptor after the firmware publishes completion.
volatile TraceCapture bundle_etdump = {};
#endif
}
static_assert(sizeof(Control) == 32 && sizeof(Output) == 80);
#if !defined(CONFIG_SAMPLE_BUNDLE_REUSE_MEMORY)
alignas(16) static uint8_t arena[CONFIG_SAMPLE_BUNDLE_ARENA_SIZE];
#if defined(CONFIG_SAMPLE_BUNDLE_ETDUMP)
alignas(64) static uint8_t trace_buffer[CONFIG_SAMPLE_BUNDLE_ETDUMP_SIZE];
#endif
#else
static_assert(
    CONFIG_SAMPLE_BUNDLE_OUTPUT_SIZE <=
    DT_REG_SIZE(DT_NODELABEL(scratch_memory)));
#endif
#if DT_NODE_EXISTS(DT_NODELABEL(scratch_memory))
static uint8_t* const scratch =
    reinterpret_cast<uint8_t*>(DT_REG_ADDR(DT_NODELABEL(scratch_memory)));
static constexpr size_t scratch_size =
    DT_REG_SIZE(DT_NODELABEL(scratch_memory));
#else
alignas(16) static uint8_t scratch[CONFIG_SAMPLE_BUNDLE_SCRATCH_SIZE];
static constexpr size_t scratch_size = sizeof(scratch);
#endif

#if defined(CONFIG_SAMPLE_BUNDLE_EMBEDDED)
#if DT_NODE_EXISTS(DT_NODELABEL(bundle_memory)) && \
    !defined(CONFIG_SAMPLE_BUNDLE_COPY_TO_RAM)
__attribute__((section("bundle_data")))
#endif
alignas(16) static const uint8_t embedded_bundle[] = {
#include "bundle.inc"
};
#endif

#if defined(CONFIG_SAMPLE_BUNDLE_SEMIHOST)
static bool save_buffer(const char* name, const void* data, size_t size) {
  const long fd = semihost_open(name, SEMIHOST_OPEN_WB);
  if (fd < 0) {
    return false;
  }
  const bool written = semihost_write(fd, data, size) == 0;
  return semihost_close(fd) == 0 && written;
}

static bool capture_results() {
  // Status is the completion marker; publish it after the output files close.
#if defined(CONFIG_SAMPLE_BUNDLE_ETDUMP)
  if (bundle_etdump.size != 0 &&
      !save_buffer(
          "etdump.bin",
          reinterpret_cast<const void*>(bundle_etdump.address),
          bundle_etdump.size)) {
    return false;
  }
#endif
  return save_buffer(
             "bundle_outputs.bin", bundle_outputs, sizeof(bundle_outputs)) &&
      save_buffer(
             "bundle_output_data.bin",
             bundle_output_data,
             bundle_control.output_bytes) &&
      save_buffer(
             "bundle_control.bin",
             const_cast<const Control*>(&bundle_control),
             sizeof(bundle_control));
}
#endif

static Error execute(void* data, size_t size) {
  const bool is_bundle = size >= 8 && bundle::is_bundled_program(data, size);
  const void* program_data = data;
  size_t program_size = size;
  if (is_bundle) {
    const auto error =
        bundle::get_program_data(data, size, &program_data, &program_size);
    if (error != Error::Ok) {
      return error;
    }
  } else if (Program::check_header(data, size) != Program::CompatibleVersion) {
    return Error::InvalidProgram;
  }
  executorch::extension::BufferDataLoader loader(program_data, program_size);
  auto program = Program::load(&loader);
  if (!program.ok()) {
    return program.error();
  }
  auto meta = program->method_meta(CONFIG_SAMPLE_BUNDLE_METHOD);
  if (!meta.ok()) {
    return meta.error();
  }
#if defined(CONFIG_SAMPLE_BUNDLE_REUSE_MEMORY)
  const size_t offset = ROUND_UP(size, 16);
  const size_t capacity = DT_REG_SIZE(DT_NODELABEL(bundle_memory));
  if (offset >= capacity) {
    return Error::MemoryAllocationFailed;
  }
  MemoryAllocator allocator(
      capacity - offset, static_cast<uint8_t*>(data) + offset);
#else
  MemoryAllocator allocator(sizeof(arena), arena);
#endif
  MemoryAllocator temporary(scratch_size, scratch);
  std::vector<Span<uint8_t>> buffers;
  for (size_t i = 0; i < meta->num_memory_planned_buffers(); ++i) {
    auto bytes = meta->memory_planned_buffer_size(i);
    if (!bytes.ok()) {
      return bytes.error();
    }
    auto* buffer = static_cast<uint8_t*>(allocator.allocate(bytes.get(), 16));
    if (buffer == nullptr) {
      return Error::MemoryAllocationFailed;
    }
    buffers.emplace_back(buffer, bytes.get());
  }
  HierarchicalAllocator planned({buffers.data(), buffers.size()});
  MemoryManager memory(&allocator, &planned, &temporary);
  EventTracer* event_tracer = nullptr;
#if defined(CONFIG_SAMPLE_BUNDLE_ETDUMP)
  constexpr size_t trace_capacity = CONFIG_SAMPLE_BUNDLE_ETDUMP_SIZE;
#if defined(CONFIG_SAMPLE_BUNDLE_REUSE_MEMORY)
  auto* trace_buffer =
      static_cast<uint8_t*>(allocator.allocate(trace_capacity, 64));
  if (trace_buffer == nullptr) {
    return Error::MemoryAllocationFailed;
  }
#endif
  executorch::etdump::ETDumpGen etdump({trace_buffer, trace_capacity});
  event_tracer = &etdump;
#endif
  auto method =
      program->load_method(CONFIG_SAMPLE_BUNDLE_METHOD, &memory, event_tracer);
  if (!method.ok()) {
    return method.error();
  }
  if (is_bundle) {
    const auto error =
        bundle::load_bundled_input(*method, data, bundle_control.testset);
    if (error != Error::Ok) {
      return error;
    }
  } else {
    for (size_t i = 0; i < meta->num_inputs(); ++i) {
      auto tag = meta->input_tag(i);
      if (!tag.ok()) {
        return tag.error();
      }
      Error error = Error::Ok;
      if (tag.get() == Tag::Tensor) {
        auto tensor = meta->input_tensor_meta(i);
        if (!tensor.ok()) {
          return tensor.error();
        }
        void* input = allocator.allocate(tensor->nbytes(), 16);
        if (input == nullptr) {
          return Error::MemoryAllocationFailed;
        }
        error = executorch::extension::internal::fill_and_set_input(
            *method, tensor.get(), i, input);
      } else if (tag.get() == Tag::None) {
        error = method->set_input(EValue(), i);
      } else {
        printk(
            "PTE: unsupported input %zu (tag %u); expected Tensor or None\n",
            i,
            static_cast<unsigned>(tag.get()));
        return Error::NotSupported;
      }
      if (error != Error::Ok) {
        return error;
      }
    }
    bundle_control.verify = 0;
    printk(
        "PTE: inputs filled with ones; reference verification unavailable\n");
  }
  auto error = method->execute();
#if defined(CONFIG_SAMPLE_BUNDLE_ETDUMP)
  // The sample runs once per reset, so the trace stays intact for capture.
  const auto trace = etdump.get_etdump_data();
  bundle_etdump.address =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(trace.buf));
  bundle_etdump.size = static_cast<uint32_t>(trace.size);
#endif
  if (error != Error::Ok) {
    return error;
  }
  if (method->outputs_size() > 16) {
    return Error::NotSupported;
  }
  for (size_t i = 0; i < method->outputs_size(); ++i) {
    const auto& value = method->get_output(i);
    if (!value.isTensor()) {
      return Error::NotSupported;
    }
    auto tensor = value.toTensor();
    if (tensor.dim() > 8 ||
        tensor.nbytes() >
            sizeof(bundle_output_data) - bundle_control.output_bytes) {
      ET_LOG(
          Error,
          "Output %zu exceeds sample capture limits: rank %zd/8, bytes %zu/%zu",
          i,
          tensor.dim(),
          tensor.nbytes(),
          sizeof(bundle_output_data) - bundle_control.output_bytes);
      return Error::NotSupported;
    }
    auto& output = bundle_outputs[i];
    output.scalar_type = static_cast<uint32_t>(tensor.scalar_type());
    output.rank = tensor.dim();
    output.nbytes = tensor.nbytes();
    output.offset = bundle_control.output_bytes;
    for (size_t d = 0; d < static_cast<size_t>(tensor.dim()); ++d) {
      output.sizes[d] = tensor.size(d);
      output.dim_order[d] = tensor.dim_order()[d];
    }
    std::memcpy(
        bundle_output_data + output.offset,
        tensor.const_data_ptr(),
        output.nbytes);
    bundle_control.output_bytes += output.nbytes;
    bundle_control.output_count = i + 1;
  }
  if (bundle_control.verify) {
    error = bundle::verify_method_outputs(
        *method,
        data,
        bundle_control.testset,
        std::strtod(CONFIG_SAMPLE_BUNDLE_RTOL, nullptr),
        std::strtod(CONFIG_SAMPLE_BUNDLE_ATOL, nullptr));
    printk("BundleIO verification %s\n", error == Error::Ok ? "PASS" : "FAIL");
    return error;
  }
  return Error::Ok;
}

int main() {
  runtime_init();
#if defined(CONFIG_SAMPLE_BUNDLE_SEMIHOST)
  uint32_t options[2];
  const long fd = semihost_open("options.bin", SEMIHOST_OPEN_RB);
  const bool loaded = fd >= 0 &&
      semihost_read(fd, options, sizeof(options)) ==
          static_cast<long>(sizeof(options));
  if (fd >= 0) {
    semihost_close(fd);
  }
  if (!loaded) {
    bundle_control.error = static_cast<uint32_t>(Error::InvalidArgument);
    bundle_control.status = 5;
    capture_results();
    return 1;
  }
  bundle_control.testset = options[0];
  bundle_control.verify = options[1];
#endif
  void* data;
  size_t size;
#if defined(CONFIG_SAMPLE_BUNDLE_EXTERNAL)
  data = reinterpret_cast<void*>(bundle_address);
  bundle_control.status = 1;
  printk("BundleIO ready for debugger staging\n");
  while (bundle_control.status != 2) {
    k_sleep(K_MSEC(10));
  }
  size = bundle_control.bundle_size;
  if (size == 0 || size > bundle_capacity) {
    bundle_control.error = static_cast<uint32_t>(Error::InvalidArgument);
    bundle_control.status = 5;
    return 1;
  }
#elif defined(CONFIG_SAMPLE_BUNDLE_PRELOADED)
  data = reinterpret_cast<void*>(bundle_address);
  size = bundle_capacity;
  bundle_control.bundle_size = size;
#else
  size = sizeof(embedded_bundle);
#if defined(CONFIG_SAMPLE_BUNDLE_COPY_TO_RAM)
  static_assert(
      sizeof(embedded_bundle) <= DT_REG_SIZE(DT_NODELABEL(bundle_memory)));
  data = reinterpret_cast<void*>(DT_REG_ADDR(DT_NODELABEL(bundle_memory)));
  std::memcpy(data, embedded_bundle, size);
#else
  // BundleIO's loading API takes a mutable pointer but only reads the bundle.
  data = const_cast<uint8_t*>(embedded_bundle);
#endif
  bundle_control.bundle_size = size;
#endif
  bundle_control.status = 3;
  const auto error = execute(data, size);
  bundle_control.error = static_cast<uint32_t>(error);
  bundle_control.status = error == Error::Ok ? 4 : 5;
  printk(
      "Model run %s: error=0x%x outputs=%u bytes=%u\n",
      error == Error::Ok ? "PASS" : "FAIL",
      static_cast<unsigned>(error),
      bundle_control.output_count,
      bundle_control.output_bytes);
#if defined(CONFIG_SAMPLE_BUNDLE_SEMIHOST)
  if (!capture_results()) {
    printk("BundleIO capture failed\n");
    return 1;
  }
#endif
  return error == Error::Ok ? 0 : 1;
}
