# Register application-owned VGF I/O

Use the Arm&reg; `gpu_io::DirectMethod` loader with a pre-registered shared
Vulkan device. Build with both VGF and Vulkan enabled. Link the application
to the same VGF backend and shared runtime as the delegate, and include
`program_schema` for the loader. This interface is experimental.

This change implements registration and allocation requests at Method load.
The backend creates unbound tensors to query the device, retains the returned
allocations, and stops there. Execution returns `Error::NotSupported` before
recording or submission until memory validation and binding are implemented.
Loading without `external_io` keeps the normal CPU I/O path.

## Selecting a registration

The first supported signature has one static INT8 input and two static INT8
outputs. Use Method ordinals within each direction. Pair each slot with the
resource index from the compiled VGF model resource table and its logical
byte count. The example uses resource indices 4, 0 and 2. Replace them with
the indices from your graph.

```cpp
#include <executorch/backends/arm/runtime/VGFGpuIOLoader.h>

namespace io = executorch::backends::vgf::gpu_io;
using executorch::runtime::Error;

Error prepare(
    executorch::backends::vulkan_shared::SharedVulkanDevicePtr device,
    std::shared_ptr<void> state,
    io::AllocationProvider provider,
    executorch::runtime::Span<const uint8_t> pte,
    executorch::runtime::MemoryManager& manager) {
  const io::ExternalIO registration{
      device,
      {{
          {io::SlotType::Input, 0, {4, 6266880}},
          {io::SlotType::Output, 0, {0, 1175040}},
          {io::SlotType::Output, 1, {2, 2088960}},
      }},
      state,
      provider};
  auto status = io::register_external_io("frame", registration);
  if (status != Error::Ok) {
    return status;
  }
  {
    io::DirectMethod method;
    int failed_argument = -1;
    auto loaded = method.load(
        pte, "forward", manager, "frame",
        io::Storage::ApplicationMemory, nullptr, &failed_argument);
    status = loaded.error();
    // Inspect failed_argument on error. Keep method alive to hold the claim.
  }
  const auto released = io::unregister_external_io("frame");
  return status == Error::Ok ? released : status;
}
```

Keep the PTE bytes immutable and the memory manager alive until Method
destruction. The loader verifies the serialized delegate call and supplies
`external_io` plus the registered device name, group and `lookup_only` mode.
A plain options map with the same strings cannot authorize another load.
VGF uses the serialized output slot order. Descriptor binding IDs and compact
I/O indices have different meanings.

## Callbacks and lifetime

The registry copies the slot descriptions and retains the shared device and
callback state. Its mutex protects insertion, reservation, selection and
release. The loader reserves the name before delegate initialization. The
delegate consumes that reservation once, checks the device identity and all
three slots, and queries all tensor requirements before the first callback.

The provider runs synchronously on the loading thread in input 0, output 0,
output 1 order. It receives the state pointer, the slot, the resolved device,
memory requirements and the dedicated allocation flag. Return an error or
supply a non-null memory handle and a shared owner for the allocation. The
provider must be `noexcept`. Keep the request and result references local
to the callback.

The provider runs without the registry, backend or queue mutex. Do not call
back into VGF or wait on another operation on the same Method. The callback
guard rejects same-thread re-entry. A competing thread cannot take or remove
the reserved name. On failure, the loader releases partial allocations after
delegate cleanup and makes the registration reusable. On success, the Method
holds it exclusively until destruction. Unregister after teardown to drop
the registry's device and callback-state references.

## Errors

| Result | Meaning |
| --- | --- |
| `InvalidArgument` | Invalid name, slot, provider or allocation result |
| `NotFound` | Unknown registration or Method |
| `InvalidState` | Duplicate name, competing load, copied options, active unregister or callback re-entry |
| `NotSupported` | Unsupported plan, device identity, layout or boundary mapping, or attempted execution before binding |

The loader propagates provider errors. For a preflight or provider failure
on a specific argument, `failed_argument` is 0 for the input and 1 or 2 for
the outputs. It is -1 when no argument was identified. After a failed load,
use a fresh or reset Method arena when required by the allocator.
