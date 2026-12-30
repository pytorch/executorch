# Register application-owned VGF I/O

Use the Arm&reg; `gpu_io::DirectMethod` loader with a pre-registered shared
Vulkan device. Build with both VGF and Vulkan enabled. Link the application
to the same VGF backend and shared runtime as the delegate, and include
`program_schema` for the loader. This interface is experimental.

The provider supplies one buffer allocation per tensor during Method load.
The backend binds each queried tensor at its buffer offset and records the
graph against those views. A successful token enables synchronous execution.
Loading without `external_io` keeps the normal CPU I/O path.

## Selecting a registration

The first supported signature has one static INT8 input and two static INT8
outputs. Use Method ordinals within each direction. Pair each slot with the
resource index from the compiled VGF model resource table and its logical
byte count. The example uses resource indices 43, 44 and 45. Replace them with
the indices from your graph.

```cpp
#include <executorch/backends/arm/runtime/VGFGpuIOLoader.h>

namespace io = executorch::backends::vgf::gpu_io;
using executorch::runtime::Error;

Error prepare(
    executorch::backends::vulkan_shared::SharedVulkanDevicePtr device,
    std::shared_ptr<void> state,
    io::AllocationProvider provider,
    executorch::backends::vgf::VgfPrepareFrameCommands record,
    const executorch::runtime::EValue& input,
    executorch::runtime::Span<const uint8_t> pte,
    executorch::runtime::MemoryManager& manager) {
  const io::ExternalIO registration{
      device,
      {{
          {io::SlotType::Input, 0, {43, 6266880}},
          {io::SlotType::Output, 0, {44, 1175040}},
          {io::SlotType::Output, 1, {45, 2088960}},
      }},
      state,
      provider,
      record};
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
    status = loaded.ok() ? method.execute(loaded.get(), input) : loaded.error();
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
return the allocation metadata, buffer, memory and shared owner described
below. The provider must be `noexcept`. Keep the request and result
references local to the callback.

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
| `NotSupported` | Unsupported plan, device identity, layout or boundary mapping |

VGF checks all tensor requirements before any provider call.
The loader propagates provider errors. For a preflight or provider failure
on a specific argument, `failed_argument` is 0 for the input and 1 or 2 for
the outputs. It is -1 when no argument was identified. After a failed load,
use a fresh or reset Method arena when required by the allocator.

## Storage and recording contract

All three buffers require storage usage. The temporal buffer also needs
transfer-source usage for the explicit copy to the recurrent image. Report the
creating device, buffer, creation usage and logical size, allocation size
including any leading padding, selected memory type and actual bind offset.
The provider must bind the buffer and report its binding truthfully. There
is no Vulkan query for that binding. The runtime re-queries the buffer and
checks both sets of memory requirements. A dedicated allocation, a repeated
memory or buffer handle, or an unaligned or undersized range fails the load.
Align a nonzero offset to both resources. Device and allocation ownership
must be independent of the Method to avoid cycles.

VGF does not map the external allocation. An application can map the
input once and pass a non-null pointer to the mapped range for ExecuTorch
input metadata handling. The delegate bypasses host import and CPU copies.
Write a noncoherent host test input before submission and flush the aligned
mapped range. For diagnostics, issue a host-read dependency, wait for the
fence and invalidate noncoherent memory before reading. Align the
ranges to the device's noncoherent atom size.

Provide both callbacks at registration. The recording callback receives
the same state object as the provider. It runs under the backend mutex.
Do not re-enter VGF or release the last owner of another VGF Method from
inside the callback.

Return distinct, executable primary command buffers for the supplied
device and queue family. Keep the command pool, descriptors and resources alive
through synchronous return. A global memory barrier covers aliases across
the buffer and tensor handles. Order all previous writes before reuse,
fragment writes before data-graph reads and graph writes before transfer
and fragment reads. Keep the temporal transfer and its read dependency
explicit. The runtime submits producer, graph and consumer together under
the shared queue lease. It waits on its own fence outside that lease.

A rejected recording or recoverable reset or submit error allows a new
frame. A failed completion wait must first drain pending work. If completion
cannot be established, the runtime fails closed. Device loss invalidates
the token and requires teardown. Serialize destruction with execution.
Release application command resources first, then the Method, then the
registration. The Method destroys tensor views and tensors before provider
owners can free their backing memory.
