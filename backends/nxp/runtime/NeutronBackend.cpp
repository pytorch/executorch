/*
 * Copyright 2024-2026 NXP
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * Implementation of the backend for the NXP Neutron NPU.
 */

#ifdef ET_EVENT_TRACER_ENABLED
#include <algorithm>
#include <iterator>
#include <string_view>
#endif

#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/event_tracer_hooks_delegate.h>
#include <executorch/runtime/core/exec_aten/util/dim_order_util.h>

#include "NeutronDriver.h"
#include "NeutronErrors.h"

using namespace std;

namespace torch {
namespace executor {
namespace neutron {
// All the memory need to be aligned with 16
#define BUFFER_ALIGNMENT 16
#define ALIGN_SIZE(size) \
  ((size + BUFFER_ALIGNMENT - 1) & (~(BUFFER_ALIGNMENT - 1)))

#define KOPC_CALLARGS 6 // The operation for TileIR

// clang-format off
/* Header schema:
     +----------------------------+-----------------------------+------------------------+
     | Neutron inputs length (1B) | Neutron outputs length (1B) | Input args length (1B) |
     +----------------------------+-----------+-----------------+------------------------+
     | 1st input tensor format (1B)           | [nth* input tensor format (1B)]          |
     +----------------------------------------+------------------------------------------+
     | 1st output tensor format (1B)          | [nth* output tensor format (1B)]         |
     +----------------------------------------+------------------------------------------+
     | 1st input map (1B)                     | [nth* input map (1B)]                    |
     +----------------------------------------+------------------------------------------+
     | 1st output map (1B)                    | [nth* output map (1B)]                   |
     +----------------------------------------+------------------------------------------+
     | Payload version (1B)                                                              |
     +-----------------------------------------------------------------------------------+
*/
// clang-format on
#define ITEM_SIZE 1U // 1 Byte
#define INPUT_TENSOR_FORMAT_LEN_POS 0U
#define OUTPUT_TENSOR_FORMAT_LEN_POS 1U
#define INPUT_ARGS_LEN_POS 2U
#define INPUT_TENSOR_FORMAT_ARRAY_ADDR(base) (base + 3U * ITEM_SIZE)
#define OUTPUT_TENSOR_FORMAT_ARRAY_ADDR(base) \
  (base + 3U * ITEM_SIZE + base[INPUT_TENSOR_FORMAT_LEN_POS])
#define INPUT_TENSOR_MAP_ARRAY_ADDR(base)                           \
  (base + 3U * ITEM_SIZE + 1U * base[INPUT_TENSOR_FORMAT_LEN_POS] + \
   1U * base[OUTPUT_TENSOR_FORMAT_LEN_POS])
#define OUTPUT_TENSOR_MAP_ARRAY_ADDR(base)                          \
  (base + 3U * ITEM_SIZE + 2U * base[INPUT_TENSOR_FORMAT_LEN_POS] + \
   1U * base[OUTPUT_TENSOR_FORMAT_LEN_POS])
#define PAYLOAD_VERSION_ADDR(base)                                  \
  (base + 3U * ITEM_SIZE + 2U * base[INPUT_TENSOR_FORMAT_LEN_POS] + \
   2U * base[OUTPUT_TENSOR_FORMAT_LEN_POS])
#define PAYLOAD_ADDR(base)                                       \
  (base +                                                        \
   ALIGN_SIZE(                                                   \
       4U * ITEM_SIZE + 2U * base[INPUT_TENSOR_FORMAT_LEN_POS] + \
       2U * base[OUTPUT_TENSOR_FORMAT_LEN_POS]))

// Aggregate neutron model handle and data structures into one.
typedef struct {
  int numInputs = 0;
  int numOutputs = 0;
  int numInputArgs = 0;
  uint32_t scratchSize = 0;
#ifdef EXTERNAL_MEM
  uint32_t sramScratchSize = 0;
#endif
  uint32_t profileSize = 0;
  uint32_t debugSize = 0;
#ifdef ET_EVENT_TRACER_ENABLED
  uint32_t npuFreqMhz;
#endif
  NeutronModelConfig mcfg;
  NeutronDataConfig dcfg;
  NeutronModelHandle nmh = NULL;
  const uint8_t* inputTranspositionFlags;
  const uint8_t* outputTranspositionFlags;
  const uint8_t* inputMap;
  const uint8_t* outputMap;
} NeutronExecutorchConfig;

typedef struct {
  uint8_t eventCode;
  uint8_t opCode;
  uint8_t functionCode;
  uint8_t timestampCode;
  uint32_t time;
} NeutronSingleProfilingEvent;

typedef struct {
  NeutronSingleProfilingEvent startEvent;
  NeutronSingleProfilingEvent stopEvent;
} NeutronFullProfilingEvent;

#ifdef EXTERNAL_MEM
// Neutron compute has no access to FLASH.
// Prefetch weights from FLASH to SRAM using memcpy.
// For a model converted with --fetch_constants_to_sram.
// cppcheck-suppress constParameterCallback
void copy(void* dst, void* src, uint32_t size, uint32_t channel) {
  memcpy(dst, src, size);
}
void wait(uint32_t channel) {}
static NeutronConfig neutronMemCopyConfig = {copy, wait};
#endif

#ifdef ET_EVENT_TRACER_ENABLED
// Returns the NPU clock frequency (MHz) of the target stored in the compile
// specs. It converts nanosecond timestamps to NPU cycles in the profiling dump.
// Returns 0 if the target is missing or not supported.
static uint32_t getNpuFreqMhz(const ArrayRef<CompileSpec>& compile_specs) {
// The "target" entry is at this index in the compile specs, see
// NeutronCompileSpecBuilder.build().
#define TARGET_COMPILE_SPEC_IDX 2U
  static const struct {
    string_view name;
    uint32_t freqMhz;
  } targetFreqs[] = {
      {"imxrt700", 324U},
      {"imx95", 1000U},
      {"imx943", 1000U},
  };

  if (compile_specs.size() <= TARGET_COMPILE_SPEC_IDX) {
    return 0;
  }
  const auto& value = compile_specs[TARGET_COMPILE_SPEC_IDX].value;
  const string_view target(
      static_cast<const char*>(value.buffer), value.nbytes);
  const auto* entry = std::find_if(
      std::begin(targetFreqs), std::end(targetFreqs), [&target](const auto& e) {
        return e.name == target;
      });
  return entry != std::end(targetFreqs) ? entry->freqMhz : 0;
}
#endif

// Applied on outputs.
template <typename T>
void transposeToChannelFirst(
    const T* src,
    T* dest,
    size_t N,
    size_t C,
    size_t H,
    size_t W) {
  for (size_t n = 0; n < N; n++) {
    for (size_t c = 0; c < C; c++) {
      for (size_t h = 0; h < H; h++) {
        for (size_t w = 0; w < W; w++) {
          dest[n * C * H * W + c * H * W + h * W + w] =
              src[n * H * W * C + h * W * C + w * C + c];
        }
      }
    }
  }
}

// Applied on inputs.
template <typename T>
void transposeToChannelLast(
    const T* src,
    T* dest,
    size_t N,
    size_t C,
    size_t H,
    size_t W) {
  for (size_t n = 0; n < N; n++) {
    for (size_t c = 0; c < C; c++) {
      for (size_t h = 0; h < H; h++) {
        for (size_t w = 0; w < W; w++) {
          dest[n * H * W * C + h * W * C + w * C + c] =
              src[n * C * H * W + c * H * W + h * W + w];
        }
      }
    }
  }
}

// Transpose src buffer in channel first format into dest buffer in channel last
// format, sizes correspond to src dimensions in the Executorch defined tensor
// (which is NCHW), element_size is in Bytes.
void transposeInput(
    const void* src,
    void* dest,
    const ArrayRef<exec_aten::SizesType>& sizes,
    size_t element_size) {
  size_t length = sizes.size();
  if (length < 3) {
    return;
  }
  size_t N = 1;
  size_t C = sizes[length - 3];
  size_t H = sizes[length - 2];
  size_t W = sizes[length - 1];
  for (size_t i = 0; i < length - 3; i++) {
    N *= sizes[i];
  }
  switch (element_size) {
    case 1:
      return transposeToChannelLast<uint8_t>(
          static_cast<const uint8_t*>(src),
          static_cast<uint8_t*>(dest),
          N,
          C,
          H,
          W);
    case 2:
      return transposeToChannelLast<uint16_t>(
          static_cast<const uint16_t*>(src),
          static_cast<uint16_t*>(dest),
          N,
          C,
          H,
          W);
    case 4:
      return transposeToChannelLast<uint32_t>(
          static_cast<const uint32_t*>(src),
          static_cast<uint32_t*>(dest),
          N,
          C,
          H,
          W);
    case 8:
      return transposeToChannelLast<uint64_t>(
          static_cast<const uint64_t*>(src),
          static_cast<uint64_t*>(dest),
          N,
          C,
          H,
          W);
  }
}

// Transpose src buffer in channel last format into dest buffer in channel first
// format, sizes correspond to dest dimensions in the Executorch defined tensor
// (which is NCHW), element_size is in Bytes.
void transposeOutput(
    const void* src,
    void* dest,
    const ArrayRef<exec_aten::SizesType>& sizes,
    size_t element_size) {
  size_t length = sizes.size();
  if (length < 3) {
    return;
  }
  size_t N = 1;
  size_t C = sizes[length - 3];
  size_t H = sizes[length - 2];
  size_t W = sizes[length - 1];
  for (size_t i = 0; i < length - 3; i++) {
    N *= sizes[i];
  }
  switch (element_size) {
    case 1:
      return transposeToChannelFirst<uint8_t>(
          static_cast<const uint8_t*>(src),
          static_cast<uint8_t*>(dest),
          N,
          C,
          H,
          W);
    case 2:
      return transposeToChannelFirst<uint16_t>(
          static_cast<const uint16_t*>(src),
          static_cast<uint16_t*>(dest),
          N,
          C,
          H,
          W);
    case 4:
      return transposeToChannelFirst<uint32_t>(
          static_cast<const uint32_t*>(src),
          static_cast<uint32_t*>(dest),
          N,
          C,
          H,
          W);
    case 8:
      return transposeToChannelFirst<uint64_t>(
          static_cast<const uint64_t*>(src),
          static_cast<uint64_t*>(dest),
          N,
          C,
          H,
          W);
  }
}

bool multipleChannelsPresent(const ArrayRef<exec_aten::SizesType>& sizes) {
  size_t length = sizes.size();
  if (length < 3) {
    return true;
  }
  exec_aten::SizesType C = sizes[length - 3];
  return C != 1;
}

class NeutronBackend final : public PyTorchBackendInterface {
 public:
  NeutronBackend() {}

  ~NeutronBackend() = default;

  virtual bool is_available() const override {
    return true;
  }

  Result<DelegateHandle*> init(
      BackendInitContext& context,
      FreeableBuffer* processed,
      ArrayRef<CompileSpec> compile_specs) const override {
    MemoryAllocator* allocator = context.get_runtime_allocator();

    auto* cfg = allocator->allocateInstance<NeutronExecutorchConfig>();

    // allocateInstance returns raw, uninitialized memory (no constructor runs),
    // so set the driver-config timeout explicitly.
    cfg->mcfg.timeoutSeconds = 60;
#ifdef ET_EVENT_TRACER_ENABLED
    cfg->npuFreqMhz = getNpuFreqMhz(compile_specs);
    if (cfg->npuFreqMhz == 0) {
      ET_LOG(Error, "Unsupported target in the compile specs.");
      return Error::InvalidProgram;
    }
#endif

    // The following data is read from the "processed" data blob.
    //    cfg->numInputs
    //    cfg->numoutputs
    //    cfg->mcfg.microcode
    //    cfg->mcfg.weights
    //    cfg->mcfg.kernels
    const uint8_t* payloadFlags =
        static_cast<const uint8_t*>(processed->data());
    uint32_t numInputs = payloadFlags[INPUT_TENSOR_FORMAT_LEN_POS];
    uint32_t numOutputs = payloadFlags[OUTPUT_TENSOR_FORMAT_LEN_POS];
    cfg->numInputArgs = payloadFlags[INPUT_ARGS_LEN_POS];
    cfg->inputTranspositionFlags = INPUT_TENSOR_FORMAT_ARRAY_ADDR(payloadFlags);
    cfg->outputTranspositionFlags =
        OUTPUT_TENSOR_FORMAT_ARRAY_ADDR(payloadFlags);
    cfg->inputMap = INPUT_TENSOR_MAP_ARRAY_ADDR(payloadFlags);
    cfg->outputMap = OUTPUT_TENSOR_MAP_ARRAY_ADDR(payloadFlags);
    uint8_t payloadVersion = *PAYLOAD_VERSION_ADDR(payloadFlags);

    const uint32_t* buffer = static_cast<const uint32_t*>(
        static_cast<const void*> PAYLOAD_ADDR(payloadFlags));
    uint32_t magicWord = buffer[0];
    // Check valid microcode.
    if (magicWord != 0x64434D6E) {
      ET_LOG(
          Error,
          "Preprocessed buffer does not contain a valid Neutron microcode");
      return Error::InvalidProgram;
    }
    uint32_t microcodeSize = buffer[6];
    uint32_t weightsSize = buffer[7];
    switch (payloadVersion) {
      case 0:
        cfg->scratchSize = buffer[9];
#ifdef EXTERNAL_MEM
        cfg->sramScratchSize = buffer[10];
#endif
        cfg->profileSize = 0;
        cfg->debugSize = 0;
        cfg->numInputs = buffer[11];
        cfg->numOutputs = buffer[12];
        break;
      case 1:
        cfg->scratchSize = buffer[9];
        // The highest bit has special meaning in NS >= 2.2.3
        cfg->profileSize = buffer[10] & 0x7FFFFFFF;
        cfg->debugSize = buffer[11];
#ifdef EXTERNAL_MEM
        cfg->sramScratchSize = buffer[12];
#endif
        cfg->numInputs = buffer[13];
        cfg->numOutputs = buffer[14];
        break;
      default:
        ET_LOG(
            Error,
            "Unknown payload version %d. Please update the backend",
            payloadVersion);
        return Error::InvalidProgram;
    }
    if (cfg->numInputs != numInputs) {
      ET_LOG(
          Error,
          "Preprocessed buffer does not contain a valid number of inputs");
      return Error::InvalidProgram;
    }
    if (cfg->numOutputs != numOutputs) {
      ET_LOG(
          Error,
          "Preprocessed buffer does not contain a valid number of outputs");
      return Error::InvalidProgram;
    }
    cfg->mcfg.microcode =
        static_cast<const uint8_t*>(static_cast<const void*>(buffer));
    cfg->mcfg.weights = static_cast<const uint8_t*>(cfg->mcfg.microcode) +
        ALIGN_SIZE(microcodeSize);
    cfg->mcfg.kernels = static_cast<const uint8_t*>(cfg->mcfg.weights) +
        ALIGN_SIZE(weightsSize);

#if (NO_HEAP_USAGE == 0)
    // The driver allocates and deallocates place for NeutronModelHandle.
    cfg->nmh = NULL;
#else
    // Allocate place for NeutronModelHandle.
    cfg->nmh = static_cast<NeutronModelHandle>(
        allocator->allocate(neutronGetModelContextSize()));
#endif

    // Prepare data for through neutron driver.
    NeutronError neutronRC = neutronModelPrepare(&cfg->mcfg, &cfg->nmh);
    if (neutronRC != ENONE) {
      ET_LOG(
          Error,
          "Neutron model preparation failed with error code %ld",
          neutronRC);
      return Error::InvalidProgram;
    }

#ifdef EXTERNAL_MEM
    neutronRC = neutronSetConfig(&neutronMemCopyConfig);
    if (neutronRC != ENONE) {
      ET_LOG(Error, "Neutron set config failed with error code %ld", neutronRC);
      return Error::InvalidProgram;
    }
#endif

    return cfg;
  }

  static void print_dim_order(const uint8_t* dim_order, const unsigned size) {
    ET_LOG(Error, "dim_order values:");
    for (size_t d = 0; d < size; d++) {
      ET_LOG(Error, "  [%zu] = %d", d, dim_order[d]);
    }
  }

  Error execute(
      BackendExecutionContext& context,
      DelegateHandle* input_handle,
      Span<EValue*> args) const override {
    NeutronExecutorchConfig* cfg =
        static_cast<NeutronExecutorchConfig*>(input_handle);

    // Allocate place for input and output pointers.
    cfg->dcfg.inputs = static_cast<const void**>(
        context.allocate(cfg->numInputs * sizeof(void*)));
    // There are 3 extra entries: scratch, profile and debug. The scratch
    // pointer was allocated implicitly in the previous versions.
    cfg->dcfg.outputs = static_cast<void**>(
        context.allocate((cfg->numOutputs + 3) * sizeof(void*)));
    cfg->dcfg.outputs[cfg->numOutputs] =
        static_cast<void*>(context.allocate(cfg->scratchSize, 16));
    cfg->dcfg.outputs[cfg->numOutputs + 1] =
        static_cast<void*>(context.allocate(cfg->profileSize, 16));
    cfg->dcfg.outputs[cfg->numOutputs + 2] =
        static_cast<void*>(context.allocate(cfg->debugSize, 16));

#ifdef EXTERNAL_MEM
    // Allocate the space in SRAM to prefetch weights from FLASH.
    cfg->dcfg.scratchWeights =
        static_cast<void*>(context.allocate(cfg->sramScratchSize, 16));
#endif

    // Set inputs from args.
    // Transpose inputs if needed.
    for (int i = 0; i < cfg->numInputs; i++) {
      auto arg = args[cfg->inputMap[i]]->toTensor();
      auto dim_order = arg.dim_order().data();

      if (cfg->inputTranspositionFlags[i]) {
        if (!multipleChannelsPresent(arg.sizes())) {
          // The input has only 1 channel, so NCHW and NHWC data is equivalent
          // and no transposition is needed.
          if (!is_channels_last_dim_order(dim_order, arg.dim()) &&
              !is_contiguous_dim_order(dim_order, arg.dim())) {
            ET_LOG(Error, "Input %d uses unsupported dim-order.", i);
            print_dim_order(dim_order, arg.dim());
            return Error::InvalidProgram;
          }

          cfg->dcfg.inputs[i] = arg.const_data_ptr();
          continue;
        }
        // The input must be transposed.
        if (arg.sizes().size() < 3) {
          ET_LOG(Error, "Unable to transpose 1D and 2D input to channel last");
          return Error::InvalidProgram;
        }

        if (is_channels_last_dim_order(dim_order, arg.dim())) {
          // The tensor is already permuted.
          ET_LOG(Debug, "Using channels last dim order for input %d.\n", i);
          cfg->dcfg.inputs[i] = arg.const_data_ptr();
        } else if (is_contiguous_dim_order(dim_order, arg.dim())) {
          // Transpose the data to channels last.

          ET_LOG(Debug, "Transposing input %d to channels last.\n", i);

          // Allocate buffer, the allocator is reset after each PTE instruction.
          void* buffer = context.allocate(arg.nbytes(), 16);
          transposeInput(
              arg.const_data_ptr(), buffer, arg.sizes(), arg.element_size());
          cfg->dcfg.inputs[i] = buffer;
        } else {
          // Unexpected dim-order.
          ET_LOG(Error, "Input %d uses unsupported dim-order.", i);
          print_dim_order(dim_order, arg.dim());

          return Error::InvalidProgram;
        }
      } else {
        // The input matches the ExecuTorch format, so no transposition is
        //  needed.

        if (!is_contiguous_dim_order(dim_order, arg.dim())) {
          // Unexpected dim-order.
          ET_LOG(
              Error,
              "Expected input %d to use contiguous dim-order, but found a different one.",
              i);
          print_dim_order(dim_order, arg.dim());

          return Error::InvalidProgram;
        }

        cfg->dcfg.inputs[i] = arg.const_data_ptr();
      }
    }

    // Set outputs from args.
    // Redirect outputs if needed before transposition.
    for (int i = 0; i < cfg->numOutputs; i++) {
      auto arg = args[cfg->numInputArgs + cfg->outputMap[i]]->toTensor();
      auto dim_order = arg.dim_order().data();

      if (cfg->outputTranspositionFlags[i]) {
        if (!multipleChannelsPresent(arg.sizes())) {
          // The output has only 1 channel, so NCHW and NHWC data is equivalent
          // and no transposition is needed.
          if (!is_channels_last_dim_order(dim_order, arg.dim()) &&
              !is_contiguous_dim_order(dim_order, arg.dim())) {
            ET_LOG(Error, "Output %d uses unsupported dim-order.", i);
            print_dim_order(dim_order, arg.dim());
            return Error::InvalidProgram;
          }

          cfg->dcfg.outputs[i] = arg.mutable_data_ptr();
          continue;
        }
        // The output will have to be transposed.
        if (is_channels_last_dim_order(dim_order, arg.dim())) {
          // The tensor will already be correctly permuted. No transposition
          //  needed.
          cfg->dcfg.outputs[i] = arg.mutable_data_ptr();
        } else if (is_contiguous_dim_order(dim_order, arg.dim())) {
          // Allocate buffer, the allocator is reset after each PTE instruction.
          void* buffer = context.allocate(arg.nbytes(), 16);
          cfg->dcfg.outputs[i] = buffer;
        } else {
          // Unexpected dim-order.
          ET_LOG(Error, "Output %d uses unsupported dim-order.", i);
          return Error::InvalidProgram;
        }
      } else {
        // The tensor should match the ExecuTorch required format, so no
        //  transposition is needed.

        if (!is_contiguous_dim_order(dim_order, arg.dim())) {
          // Unexpected dim-order.
          ET_LOG(Error, "Output %d uses unsupported dim-order.", i);
          return Error::InvalidProgram;
        }

        cfg->dcfg.outputs[i] = arg.mutable_data_ptr();
      }
    }

    // Resume (clock-ungate) the NPU immediately before inference and suspend it
    // again immediately after, so its clock only runs during compute
#ifdef NEUTRON_NPU_POWER_GATING
    NeutronError resumeRC = neutronResume();
    if (resumeRC != ENONE) {
      ET_LOG(Error, "neutronResume failed with error code %ld", resumeRC);
      return Error::InvalidProgram;
    }
#endif

#ifdef ET_EVENT_TRACER_ENABLED
    // Save ticks before neutron compute to measure how much time profiling dump
    // takes
    et_timestamp_t start_ticks = ::executorch::runtime::pal_current_ticks();
#endif
    // Run neutron compute.
    NeutronError neutronRC = neutronRunBlocking(cfg->nmh, &cfg->dcfg);
#ifdef ET_EVENT_TRACER_ENABLED
    // Save ticks after neutron compute to measure how much time profiling dump
    // takes
    et_timestamp_t stop_ticks = ::executorch::runtime::pal_current_ticks();
#endif

#ifdef NEUTRON_NPU_POWER_GATING
    // Suspend (clock-gate) the NPU again regardless of the run result; a failed
    // suspend only wastes power, so it must not fail the inference.
    NeutronError suspendRC = neutronSuspend();
    if (suspendRC != ENONE) {
      ET_LOG(Error, "neutronSuspend failed with error code %ld", suspendRC);
    }
#endif

    if (neutronRC != ENONE) {
      ET_LOG(
          Error,
          "Neutron model evaluation failed with error code %ld",
          neutronRC);
      return Error::InvalidProgram;
    }

    // Transpose outputs.
    for (int i = 0; i < cfg->numOutputs; i++) {
      auto arg = args[cfg->numInputArgs + cfg->outputMap[i]]->toTensor();

      if (cfg->outputTranspositionFlags[i] &&
          multipleChannelsPresent(arg.sizes())) {
        // The output must be transposed.

        if (arg.sizes().size() < 3) {
          ET_LOG(
              Error, "Unable to transpose 1D and 2D output to channel first");
          return Error::InvalidProgram;
        }

        auto dim_order = arg.dim_order().data();
        if (is_channels_last_dim_order(dim_order, arg.dim())) {
          // The rest of the model expects the `channels_last` dim order, which
          //  the data already matches.
          ET_LOG(Debug, "Using channels last dim order for output %d.\n", i);
        } else if (is_contiguous_dim_order(dim_order, arg.dim())) {
          // Transpose the data to channels first.
          ET_LOG(Debug, "Transposing output %d to channels first.\n", i);
          transposeOutput(
              cfg->dcfg.outputs[i],
              arg.mutable_data_ptr(),
              arg.sizes(),
              arg.element_size());
        } else {
          // Unexpected dim-order.
          ET_LOG(Error, "Output %d uses unsupported dim-order.", i);
          return Error::InvalidProgram;
        }
      }
    }
#ifdef ET_EVENT_TRACER_ENABLED
    // Add traced evens only if model has profiling info.
    auto profile_size = cfg->profileSize;
    if (profile_size > 0) {
      int events_num = static_cast<int>(profile_size / 16);
      auto profiling_index = cfg->numOutputs + 1;
      char* profile_info =
          static_cast<char*>(cfg->dcfg.outputs[profiling_index]);
      NeutronFullProfilingEvent* neutron_events =
          reinterpret_cast<NeutronFullProfilingEvent*>(profile_info);
      executorch::runtime::EventTracer* tracer = context.event_tracer();
      uint32_t start_time = 0;
      int index = 0;
      // Post log neutron events from profiling output.
      for (int i = 0; i < events_num; i++) {
        if (start_time == 0) {
          start_time = neutron_events[i].startEvent.time;
        }
        if (neutron_events[i].stopEvent.opCode != KOPC_CALLARGS) {
          // Only KOPC_CALLARGS events can be mapped to original .pte model.
          continue;
        } else {
          event_tracer_log_profiling_delegate(
              tracer,
              nullptr,
              index,
              start_time,
              neutron_events[i].stopEvent.time,
              static_cast<const void*>(
                  &neutron_events[i].startEvent.functionCode),
              sizeof(uint8_t));
          start_time = 0;
          index++;
        }
      }
      if (events_num > 0) {
        // The neutronGetSdkVersion() function is available starting with
        // Neutron Software 3.2.1. The code below is not backward compatible
        // with earlier Neutron Software versions.
        NeutronSdkVersion neutron_sdk_version = neutronGetSdkVersion();
        // Metadata of the profiling dump event: SDK version and NPU frequency
        // in MHz, 2 bytes each, little-endian.
        uint16_t neutron_dump_metadata[2] = {
            static_cast<uint16_t>(
                (neutron_sdk_version.major << 8) |
                (neutron_sdk_version.minor << 4) | neutron_sdk_version.patch),
            static_cast<uint16_t>(cfg->npuFreqMhz)};
        et_timestamp_t neutron_dump_cycles =
            (stop_ticks - start_ticks) * cfg->npuFreqMhz / 1000U +
            neutron_events[events_num - 1].stopEvent.time -
            neutron_events[0].startEvent.time;
        event_tracer_log_profiling_delegate(
            tracer,
            nullptr,
            index,
            neutron_events[events_num - 1].stopEvent.time,
            neutron_events[events_num - 1].stopEvent.time + neutron_dump_cycles,
            static_cast<const void*>(neutron_dump_metadata),
            sizeof(neutron_dump_metadata));
      }
    }
#endif

    return Error::Ok;
  }

  void destroy(DelegateHandle* handle) const override {
    NeutronExecutorchConfig* cfg =
        reinterpret_cast<NeutronExecutorchConfig*>(handle);

    // Unprepare to free resources in neutron driver.
    NeutronError neutronRC = neutronModelUnprepare(cfg->nmh);
    (void)neutronRC;

    // Deallocation is done automatically.
    /*
    delete[] cfg->dcfg.inputs;
    delete[] cfg->dcfg.outputs;
    delete cfg;
    */
    return;
  }
};

namespace {
auto backend = NeutronBackend();
Backend backend_id{"NeutronBackend", &backend};
static auto registered = register_backend(backend_id);
} // namespace
} // namespace neutron
} // namespace executor
} // namespace torch
