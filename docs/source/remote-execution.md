# Remote execution on Linux

Use the experimental `executorch.extension.remote` API to run an exported program on a trusted Linux target. The workstation owns the PyTorch reference and receives independent CPU tensors. A loaded program keeps its mutable state across calls in a live session. Closing the program, losing the connection or reaching the worker's idle timeout ends access to that state.

## Start a target

Install matching ExecuTorch revisions on the workstation and target. The workstation needs PyTorch and EXIR. The target needs the Python runtime, the remote extension and the kernels and delegates used by the PTE. Portable bindings can run the FP32 example below without PyTorch or NumPy.

```bash
python -m executorch.extension.remote serve --bind 127.0.0.1:8791 --threads 1
```

This example uses loopback. For two machines, substitute a private address on a trusted network in both commands and Python code. Anyone who can reach the endpoint can submit a model. There is no authentication, encryption or sandbox. Use trusted clients, inputs and artifacts.

The Linux endpoint accepts one session by default. Use `--max-sessions` to allow more. Use each session from one thread at a time. Each session processes calls in order in its own worker process. At capacity, `connect()` raises `RemoteError` with `remote_type="BusyError"`. If worker initialization fails, check the error from `connect()` for the cause, such as a missing delegate package.

Stopping the listener alone stops new connections. Existing workers keep their files and can finish their sessions independently. Closing a session releases its programs. An interrupt sent to the entire process group can also stop the workers.

The target applies three independent limits, each in seconds and defaulting to 300.

| Target option | Applies to |
| --- | --- |
| `--idle-timeout` | Time waiting for the next request or for progress on a socket operation, including an upload |
| `--load-timeout` | Worker initialization, cache verification, program load, method load and unload, timed separately |
| `--execution-timeout` | Each method execution |

An expired target limit ends the worker. For example, leaving a notebook idle for more than five minutes with the defaults loses the session's programs and state. The client detects a disconnected worker on the next request. Reconnect and reload the programs to start fresh. Increase `--idle-timeout` if you expect longer pauses.

During `load_program()`, the client sends a ping at half the advertised idle interval if it is still hashing files or reading the PTE signature. Pings stop when local preparation finishes. If the worker does not advertise an idle limit, `session.capabilities.idle_timeout` is `None` and the client sends no pings.

On the workstation, `connect(target)` defaults to 330 seconds per control or execution request, allowing 30 seconds beyond the default worker limit. Uploads and cache verification use `transfer_timeout`. It limits each socket operation, including a whole write or the wait for a checksum response, and defaults to `timeout`. For example, `connect(target, timeout=330, transfer_timeout=600)` allows ten minutes for a checksum response.

For large cached files, allow enough time for a full checksum in both `--load-timeout` and `transfer_timeout`. Uploads have no total duration limit. Allow extra time on the client for communication beyond the target's load and execution limits.

The client reports `client deadline exceeded` for a control or execution timeout and `transfer timed out` for a transfer timeout. Both invalidate the session. The worker can still be running and hold its slot until it finishes or reaches its own limit. A disconnect alone cannot tell you whether a target limit expired. An interrupted call may already have changed state.

## Compare local and remote execution

Export a portable program once on the workstation.

```python
import torch
from executorch.exir import to_edge

class AddOne(torch.nn.Module):
    def forward(self, x):
        return x + 1

model = AddOne().eval()
x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
exported = torch.export.export(model, (x,), strict=True)
artifact = to_edge(exported).to_executorch()
with open("add.pte", "wb") as f:
    artifact.write_to_file(f)
```

Load the program once and pass its method to the same evaluation loop. The remote API supports workstation file paths and by-value execution. Arguments such as `backend_options` and `clone_outputs` are local only.

```python
from executorch.runtime import Runtime
from executorch.extension.remote import connect

def evaluate(method):
    for i in range(5):
        (result,) = method.execute([x + i])
        torch.testing.assert_close(result, model(x + i))
    return result

local_program = Runtime.get().load_program("add.pte")
local = evaluate(local_program.load_method("forward"))
target = "127.0.0.1:8791"
with connect(target) as session:
    with session.runtime.load_program("add.pte") as program:
        remote = evaluate(program.load_method("forward"))

torch.testing.assert_close(remote, local)
```

Pass `data_path="weights.ptd"` for external weights. Each load starts fresh program state. Use the program context manager or call `program.close()` to release its slot before the session ends. The worker allows eight live programs per session by default. Dropping the Python reference does not unload a remote program.

### Model cache

Keep the PTE and any PTD unchanged during a load. Publish new versions by atomically replacing completed files. The client reads from the original open files and sends at most the announced byte count. If it detects a size change during a PUT, it aborts the upload and closes the session. The worker verifies the digest before publishing a complete upload.

The worker verifies file sizes and SHA-256 digests, requests missing files and keeps files in use pinned. Set `--cache-dir` to choose a cache on a local filesystem supporting hard links and file locks. The default is `$XDG_CACHE_HOME/executorch/remote` or `~/.cache/executorch/remote`. On restart, the endpoint reclaims abandoned session directories while preserving files used by surviving workers.

`--max-staged-bytes` limits the combined size of pending uploads. `--max-cache-bytes` counts both published files and pending uploads. The worker reserves the full size of missing files against both limits before transfer and can evict unused entries. Use the same limits for endpoints sharing a cache. These quotas track logical file sizes. The filesystem must also have enough free space.

The peers negotiate a protocol and exchange ExecuTorch revisions before uploading files. The client ignores additional capability and limit fields within the negotiated protocol. A different revision produces a warning unless the pair is known to be incompatible. An incompatible pair or missing common protocol fails the connection. Use matching builds for reproducible results.

### Values

Pass a flat sequence and expect a list in method order. Use strided CPU PyTorch tensors, Python `bool`, signed 64-bit `int`, `float` and explicit `None` slots. The export may constrain primitive values.

Tensor inputs and outputs support `torch.bool`, `torch.uint8`, `torch.int8`, `torch.int16`, `torch.int32`, `torch.int64`, `torch.float16`, `torch.float32` and `torch.float64`. Check `session.capabilities.dtypes` for the connected worker's supported types. Without NumPy, the worker omits FP16 and the client rejects any method with an FP16 input or output at `load_method()`. Empty tensor inputs also require NumPy on the worker.

The client checks the PTE signature, slot counts, dtypes and shapes. The runtime checks native constraints. Each tensor is limited to 512 MiB. Each request and response allows up to 1 GiB of binary values, including scalars. Check `max_tensor_bytes` and `max_payload_bytes` in `session.capabilities.limits` for the worker's limits.

The JSON header describing the values has a separate 1 MiB limit, including the final newline. A method with many small outputs can reach this limit even with a small binary payload. `program.load_method()` rejects results that cannot fit before running the method. For bounded dynamic outputs the client checks the minimum possible header size. The worker checks actual sizes after execution. An oversized dynamic result raises `RemoteError` with `outcome="result_unavailable"` and the program state may already have changed.

Each input is a snapshot in logical row-major order. A write on the target leaves the workstation tensor unchanged. A result is a fresh contiguous CPU tensor that survives later calls and session close. The transport uses one persistent HTTP connection. Each execution request and response has a bounded JSON descriptor line followed by the binary values in order.

Use a compatible lowered PTE for XNNPACK, CUDA or TensorRT. TensorRT requires separate delegate registration before load. Pass `--tensorrt` when the target has the `torch_tensorrt_executorch_runtime` package installed. Method inputs and outputs must be CPU-visible. A missing delegate raises an error.

## Recover from a failed call

Inspect `RemoteError.operation`, `method` and `outcome`. For errors tied to a single value, `slot_direction` identifies `"input"` or `"output"` and `slot` gives the zero-based index within that list. Both are `None` for errors affecting the whole message. Check `session.closed` separately. A failed load creates no usable handle. An open session may still have uncertain model state.

| Execution outcome | What to do |
| --- | --- |
| `rejected` | Correct the request. The method did not run. |
| `execution_failed` | The native call raised. Reload if you need a known initial state. |
| `result_unavailable` | The call returned. Discard partial results and recover from a known state. |
| `unknown` | The call may have run. Reconnect and reload. |

The client never automatically retries an invocation. A worker crash or lost response invalidates its session. The endpoint releases the remaining worker resources after exit.
