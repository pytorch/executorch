# Moving from TorchScript to ExecuTorch

PyTorch 2.16 removed `torch.jit.script`, `torch.jit.trace`, `torch.jit.save`, `torch.jit.load`
and other TorchScript functions. This page shows how to move a model that runs on devices to
ExecuTorch. If you used TorchScript only to make a model faster in Python, use `torch.compile`. For a
C++ program on a server, use
[AOTInductor](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor.html).

| Task | TorchScript | ExecuTorch |
| --- | --- | --- |
| Capture the model | `torch.jit.script(model)`, `torch.jit.trace(model, x)` | `torch.export.export(model, (x,))` |
| Write the file | `.save("model.pt")` | `to_edge_transform_and_lower(...).to_executorch().save("model.pte")` |
| Run it in Python | `torch.jit.load("model.pt")(x)` | `Runtime.get().load_program("model.pte").load_method("forward").execute([x])[0]` |
| Run it in C++ | `torch::jit::load("model.pt")` | `Module("model.pte")`, see [Module](extension-module.md) |
| Run it on Android | `LiteModuleLoader.load(path)` | `org.pytorch.executorch.Module.load(path)`, see [Android](using-executorch-android.md) |
| Run it on iOS | `torch::jit::_load_for_mobile(path)` | `Module(filePath: path)` or the C++ `Module`, see [iOS](using-executorch-ios.md) |

## What do you have?

ExecuTorch does not read TorchScript files. You need the Python class of the model and its weights, or a
converted file.

| You have | What to do |
| --- | --- |
| The class and a checkpoint | Go to [step 2](#step-2-export-the-model-and-check-it). If you still have the TorchScript file, do [step 1](#step-1-save-the-weights-and-some-results) first, to compare with it |
| The class, and the weights only in a TorchScript file (`.pt` or `.ptl`) | Start with [step 1](#step-1-save-the-weights-and-some-results) |
| Only the TorchScript file, including one from `torch.jit.freeze` | Do step 1, and [convert the file](#no-python-class) |
| A file from `optimize_for_mobile`, or a quantized model | Do step 1 first. Then take the original checkpoint, and go to step 2. If the checkpoint is lost, [write the class again](#write-the-class-again). [Quantize](quantization-overview.md) the model again if needed |

For a model with an LSTM or a GRU, or with a state that it keeps between calls, read
[Recurrent models](#recurrent-models) first.

## Step 1: Save the weights and some results

Use your old environment with PyTorch 2.15 or older, or a new one with Python 3.11 to 3.14 and
`pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu`. Use `torch==2.12.0` for a
file from `optimize_for_mobile`, or if the load stops with `Unknown type name`. If the file uses operators
of torchvision, such as `nms`, add `torchvision` to this command, and import it before you load the file.
ExecuTorch has no kernels for them: run them in your app on the outputs of the new model, and in step 2
before you compare. If layers follow, export the parts before and after as 2 methods. Before you load a
quantized file, set `torch.backends.quantized.engine = "qnnpack"`, the engine that phones use (not on
Windows). Load only files that you trust:

```python
import torch

old = torch.jit.load("model.pt", map_location="cpu").eval()
# Here, call old.reset() if your app does, and save plain attributes, see below.
torch.save(old.state_dict(), "weights.pt")

inputs = [torch.randn(1, 4) for _ in range(3)]
with torch.no_grad():
    torch.save([(x.clone(), old(x).clone()) for x in inputs], "reference.pt")
```

Take real inputs of your model, including the smallest and the largest size, and inputs for each branch of
an `if`. For several inputs, make `x` a list, call `old(*x)`, and clone each tensor. For several outputs,
save one flat list of tensors. If your app calls other methods, save their results too, for example from
`old.encode(x)`.

Also save what is not in `state_dict()`, before the first call: plain attributes, such as `old.scale`, and
`_extra_files`. In a traced file, plain attributes are constants in the code, see
[Write the class again](#write-the-class-again). `torch.jit.load("model.pt", _extra_files=extra)` fills in
only the names that you put into the dict `extra`, for example `{"labels.txt": ""}`. To see the names, run
`python -m zipfile -l model.pt`: they are listed under `extra/`.

### No Python class

PyTorch 2.6 to 2.15 have an experimental converter that needs no class. Use 2.15 if you can: files that
2.6 converts have fixed sizes, and some of them do not load in PyTorch 2.16. For a file from
`optimize_for_mobile`, a quantized file, or a file with operators of torchvision,
[write the class again](#write-the-class-again).

```python
import torch
from torch._export.converter import TS2EPConverter

old = torch.jit.load("model.pt", map_location="cpu").eval()
frozen = torch.jit.freeze(old, optimize_numerics=False)
converter = TS2EPConverter(frozen, (torch.zeros(1, 4),))  # your largest input
torch.export.save(converter.convert(), "model.pt2")
```

Use the largest sizes in the example, not 1 for a size that changes. The converter takes only `forward`. For
another method, or if an argument is not a tensor or has a default value, script a wrapper that takes only
tensors, for example with `def forward(self, x): return self.old(x, 0.5, "fast")`, and use `wrapper.eval()`
in place of `old`, also to save the results.

In step 2, replace the 2 lines that start with `model` with
`model = torch.export.load("model.pt2").module()`, and `model.eval()` with `model`. If the export or the
check stops for a size that changes, convert the file once for each size, and export one method for each.
Keep the old file: a later PyTorch may not load `model.pt2`.

### Write the class again

Do this if the converter stops, for example for a scripted LSTM that takes a state, if step 2 fails and the
[table](#if-the-export-stops-or-the-check-fails) does not help, or if you want to quantize the model.
`code, constants = torch.jit.freeze(old, optimize_numerics=False).code_with_constants` gives the code of the
whole `forward` and its weights: `constants.c0` is `CONSTANTS.c0` in the code. If `weights.pt` is not empty,
you can rename its keys for your class instead, as the
[Silero VAD example](https://github.com/pytorch/executorch/blob/v1.6.0/examples/models/silero_vad/export_silero_vad.py)
does.

For a file from `optimize_for_mobile`, use `old.code_with_constants`: `constants.c0.__getstate__()[0]` holds
the weight, the bias and the settings of a packed layer. A BatchNorm is already merged into them, and the
last 2 settings can be the limits of a ReLU that the code does not show. For a quantized file, freeze it as
above: `constants.c0.unpack()` gives the quantized weight and the bias. Call `dequantize()` on the weight.
For an LSTM or a GRU, `constants.c0.__getstate__()[0][4]` holds the packed weights, and each has `unpack()`.

In the old environment, copy these values into your class, and save its `state_dict()` as `weights.pt`.

## Step 2: Export the model and check it

[Install ExecuTorch](getting-started.md#installation) in a new virtual environment. Keep the old one:
PyTorch 2.16 has no `torch.jit.load`. Use your own class in place of the `Sequential`. If you have the
original checkpoint of a file from `optimize_for_mobile` or of a quantized file, load it in place of
`weights.pt`. If you skipped step 1, load your own checkpoint, and in the last 3 lines take inputs `x` of
your own and compare with `[model(x)]`. This checks the export, but not the weights and attributes.

If the sizes of your inputs change, mark them as
[dynamic](using-executorch-export.md#supporting-varying-input-sizes-dynamic-shapes), and use the largest
sizes in the example, not 1. For a quantized model, mark them in both exports. Without `max=`, the program
can refuse a larger size than the example. A size below `min=` gives no error, but it can give wrong
numbers. If you use a real input `x` as the example, pass `x.clone(memory_format=torch.contiguous_format)`.
Otherwise, after a `permute` or `transpose`, the check can pass while C++ gives wrong numbers. For the
example, `x.contiguous()` is not enough: it can return `x` unchanged if a dimension has size 1.

```python
import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime

model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ELU(), torch.nn.Linear(16, 2))
model.load_state_dict(torch.load("weights.pt"))
exported_program = torch.export.export(model.eval(), (torch.zeros(1, 4),))
to_edge_transform_and_lower(
    exported_program, partitioner=[XnnpackPartitioner()]
).to_executorch().save("model.pte")

method = Runtime.get().load_program("model.pte").load_method("forward")
for x, y in torch.load("reference.pt"):
    torch.testing.assert_close(method.execute([x]), [y], rtol=1e-3, atol=1e-4)
```

Do not skip the check in the last 3 lines: some mistakes give wrong numbers without an error. Differences
within `rtol` and `atol` pass, so choose them for your outputs. Compare integers, such as token ids,
separately, with `rtol=0` and `atol=0`. If your values are small, use an `atol` far below them. If the
old or the new model is quantized, use a larger `rtol` and `atol`.

`execute` takes one flat list with all inputs and returns one flat list with all outputs. If `x` or `y`
is already a list, remove the brackets around it. Replace each tuple or dict by its values, in the same
order. An output that is `None` passes the check, but it throws on Android and ends the app on iOS:
export a wrapper that leaves it out.

`torch.export` exports only `forward`. For several methods, see
[Multi-method Models](using-executorch-export.md#multi-method-models). Keep the `partitioner`, and check each
method by its name. With `Module` in C++, Android and iOS, methods do not share buffers by default, so a
`reset` method can be right in Python and wrong in your app. See [Recurrent models](#recurrent-models).

`XnnpackPartitioner` uses XNNPACK, a backend for Arm and x86 CPUs. For other hardware, see
[Backends](backends-overview.md).

## If the export stops or the check fails

These are common causes that come from the move. For other errors, see
[Model Export and Lowering](using-executorch-export.md) and the [FAQ](using-executorch-faqs.md).

| What you see | Why | What to do |
| --- | --- | --- |
| `module 'torch.jit' has no attribute ...` | The code of the model still uses TorchScript | Remove the TorchScript code, such as `@torch.jit.script` |
| `Missing key(s) in state_dict` | A frozen, mobile or quantized file has no weights in `state_dict()`. Or the file was saved from a wrapper, and all names start with its attribute, such as `model.` | Take the original checkpoint, [convert](#no-python-class) a frozen file, or [copy the weights](#write-the-class-again) from the file. Remove the prefix from the names |
| `Unexpected key(s) in state_dict` | TorchScript also saves buffers with `persistent=False` | Copy their values into the model, then delete the keys |
| `GuardOnDataDependentSymNode`, or wrong results only for some sizes | The code has an `if` or a loop that depends on a tensor or its size. `torch.export` records only one way through the code | Export one method for each branch, or run both branches and choose with `torch.where`. For a loop, export its body, and run the loop in your app, see [Dynamic Control Flow](using-executorch-export.md#dynamic-control-flow) |
| `was not decomposed or delegated` | A converted file keeps an `if` as `torch.cond`, and XNNPACK does not take a layer in a branch | Leave out the `partitioner` (can be much slower), or [write the class again](#write-the-class-again) with `torch.where` |
| `Attempted to resize a static tensor`, `Propagating input shapes failed`, `but its upper bound is`, or an output with a wrong shape | TorchScript accepted any size. Now a size is fixed to the example if you do not mark it as dynamic | If the size of the example fails too, see the last row. Otherwise, mark each changing size as dynamic, see [step 2](#step-2-export-the-model-and-check-it). If only the largest size runs, add 1 to `max=` ([issue 27445](https://github.com/pytorch/executorch/issues/27445)). If this does not help, export one method for each size |
| `Constraints violated` | The code depends on the size, or a stride or pooling can make it 1 | Set a larger `min=`, such as 33 for ResNet-18. If this does not help, export one method for each size |
| An error for an input that is not a tensor, or for more or fewer tensors | The example fixes the values of these inputs, and the number of tensors. A `str` is stored as `None`. A `float` close to the example gives no error, but the model uses the value of the example | For each kind of call, export a wrapper that passes the value itself, for example with `def forward(self, x): return self.model(x, "fast")`. If a number must change, make it a tensor in the example |
| `The length of the sequences mismatch`, or `Could not find ... in either buffer or input nodes` | `y` does not hold every output, or it is a list and still has brackets around it. Or `forward` changes an input in place | Save every output, and remove the brackets. Write `x = x - mean`, not `x -= mean`, or export a wrapper that calls the model with `x.clone()` |
| `Tensor-likes are not close!` | The weights are not loaded, or `model.eval()` is missing. A plain attribute, such as `self.scale`, is not in `state_dict()`. Or 2 inputs of the example are the same tensor | Load the weights, and call `model.eval()`. Set the attribute in the new model. Give each input its own tensor |
| `a leaf Variable that requires grad`, or `Tensor-likes are not close!` for a model with a state | The model writes into a buffer with `copy_`. Or the export loses the state: a change of a plain attribute (`self.step += 1`), an assignment to a buffer of a submodule (`self.h = h`, also behind a wrapper), and by default the starting value of a buffer that changes | Make the state an input and an output, see [Recurrent models](#recurrent-models). Start with its value in the old file |
| `ChannelsLastTaggedReshapePass`, an error about shapes also with the size of the example, or right in Python and wrong in C++ | The model, an example input or an output is `channels_last`. Or an example input comes from `permute` or `transpose` | Call `model.to(memory_format=torch.contiguous_format)` before the export, and return `output.contiguous()`. For a converted file, replace each tensor in `exported_program.constants` by its `clone(memory_format=torch.contiguous_format)`, and return `self.old(x).contiguous()` from a wrapper. Copy the example input as in [step 2](#step-2-export-the-model-and-check-it) |

## Step 3: Run the model in C++

```cpp
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

#include <cstdio>
#include <vector>

using namespace executorch::extension;

int main() {
  Module module("model.pte");
  std::vector<float> input = {0.1f, 0.2f, 0.3f, 0.4f};
  auto result = module.forward(from_blob(input.data(), {1, 4}));
  if (!result.ok()) {
    std::printf("forward failed: 0x%x\n", static_cast<unsigned>(result.error()));
    return 1;
  }
  auto output = result->at(0).toTensor().const_data_ptr<float>();
  std::printf("%f %f\n", output[0], output[1]);
}
```

[Using ExecuTorch with C++](using-executorch-cpp.md) shows how to build it with CMake. This model also
needs the [component](using-executorch-cpp.md#adding-kernels-and-backends) `backend_xnnpack`. If a component
that the model needs is missing, the program prints 0x14 (kernels) or 0x20 (backend), see
[When something does not work](using-executorch-cpp.md#when-something-does-not-work). Compare the output
with the saved result for the same input, and again on the device.

What is different from LibTorch (the rules for threads, inputs and outputs also hold on Android and iOS):

- A `Module` is not thread-safe. If threads share it, hold a mutex until the output is copied.
- Errors come back in a `Result` or an `Error`, not as an exception. Check `ok()` of a `Result` first: `->`
  on a failed one ends the program. Compare an `Error`, such as the one from `load_forward()`, with
  `executorch::runtime::Error::Ok`.
- Inputs and outputs are flat lists: each value in a tuple or a dict has its own index. Pass every input
  in every call, in the order of the example.
- Keep the `TensorPtr` of each input until `forward` returns. With a `std::vector<EValue>`,
  `inputs.push_back(from_blob(...))` leaves a pointer to freed memory.
- The first call loads the method, so it is slow. Call `module.load_forward()` before a loop with a time
  limit. The first run after it is still slower than the next ones.
- The output points into memory that `module` owns. Copy it before you use `module` again.
- `const_data_ptr<float>()` does not check the type of the values. Check `scalar_type()` first.

## Recurrent models

TorchScript models often keep the state of an LSTM or GRU in a buffer, and reset it in an extra method.
With ExecuTorch, make the state an input and an output, and delete its keys from the loaded weights. The
number of steps of an LSTM, GRU or RNN cannot be dynamic. Use the first of these that fits:

- If the model has one direction, and no other layer combines steps, export one step, as below. Call it once
  for each step.
- If the number of steps never changes, export all steps in one method, with all steps in the example. With
  many steps, the export is slow, and the model needs a lot of memory.
- If the model has `bidirectional=True`, export one method for each number of steps.
- If another layer combines steps (attention, a convolution over time), split the model: the recurrent
  layers become a method for one step, and the other layers become methods with a dynamic number of steps.
  Or export one method for each number of steps.

Do not pad a shorter sequence: the results can change. `pack_padded_sequence` does not export. A GRU or an
RNN has only the state `h`: leave out `c` in the code below, and write `h = example[1]`.

```python
import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower

class RecurrentModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(4, 16)
        self.head = torch.nn.Linear(16, 2)

    def forward(self, x, h, c):
        y, (h, c) = self.lstm(x, (h, c))
        return self.head(y), h, c

example = (torch.zeros(1, 1, 4), torch.zeros(1, 1, 16), torch.zeros(1, 1, 16))
model = RecurrentModel().eval()  # load your weights here, without the keys of the state
exported_program = torch.export.export(model, example)
to_edge_transform_and_lower(
    exported_program, partitioner=[XnnpackPartitioner()]
).to_executorch().save("recurrent.pte")
```

You can ignore the warning about `_flat_weights`. Check several steps in a row, because the first step can
be right even when the state is not. In place of the check in step 2, add this to the end of the script:

```python
from executorch.runtime import Runtime

method = Runtime.get().load_program("recurrent.pte").load_method("forward")
h, c = example[1:]  # or the state from weights.pt
for x, y in torch.load("reference.pt"):
    outputs = []
    for x_step in x.split(1, dim=0):
        output, h, c = method.execute([x_step.contiguous(), h, c])
        outputs.append(output)
    torch.testing.assert_close(torch.cat(outputs, dim=0), y, rtol=1e-3, atol=1e-4)
```

Change this check if your model needs it:

- With `batch_first=True`, replace each `dim=0`, also the one in the last bullet, by `dim=1`.
- If you export all steps in one method, call `output, h, c = method.execute([x, h, c])`, and compare
  `output` with `y`.
- If the old file returns only the last step, compare `output.view_as(y)` with `y`, not `torch.cat(...)`.
- If the old file does not keep its state between calls, move the line `h, c =` into the outer loop.
- If the old file takes the state as inputs, write `h, c = x[1:]` in the outer loop (`h, c = x[1]` if the
  state is one tuple), and split `x[0]`.
- If the old file returns the state, compare `[torch.cat(outputs, dim=0), h, c]` with `y`.

For the C++ program, add `#include <algorithm>` to the one in step 3, and use this `main`:

```cpp
int main() {
  Module module("recurrent.pte");
  std::vector<float> x = {0.1f, 0.2f, 0.3f, 0.4f}, h(16), c(16);
  auto x_t = from_blob(x.data(), {1, 1, 4});
  auto h_t = from_blob(h.data(), {1, 1, 16});
  auto c_t = from_blob(c.data(), {1, 1, 16});
  for (int step = 0; step < 3; ++step) {
    auto result = module.forward({x_t, h_t, c_t});
    if (!result.ok()) {
      std::printf("forward failed: 0x%x\n", static_cast<unsigned>(result.error()));
      return 1;
    }
    auto output = result->at(0).toTensor().const_data_ptr<float>();
    std::printf("%f %f\n", output[0], output[1]);
    std::copy_n(result->at(1).toTensor().const_data_ptr<float>(), h.size(), h.begin());
    std::copy_n(result->at(2).toTensor().const_data_ptr<float>(), c.size(), c.begin());
  }
}
```

`x_t`, `h_t` and `c_t` point to `x`, `h` and `c`: write new values into these vectors, but do not assign
or grow them. To start or reset the state, write its starting value into `h` and `c`.

## Extra values in the file

TorchScript stores values that an app reads, such as names and scales, as attributes or `_extra_files`. In
ExecuTorch, pass them as constant methods: add `constant_methods` to your call of
`to_edge_transform_and_lower`, as below. Call `.decode()` on the `bytes` of `_extra_files` first.

```python
to_edge_transform_and_lower(
    exported_program,
    partitioner=[XnnpackPartitioner()],
    constant_methods={"scale": 0.5, "joint_names": ["hip", "knee"]},
).to_executorch().save("model.pte")
```

In C++, read them after the line `Module module("model.pte");`:

```cpp
  auto scale = module.get("scale");
  auto joint_names = module.execute("joint_names");
  if (scale.ok() && joint_names.ok()) {
    std::printf("%f\n", scale->toDouble());
    std::printf("%s\n", std::string(joint_names->at(1).toString()).c_str());
  } else {
    std::printf("cannot read scale or joint_names\n");
  }
```

On Android and iOS, call them like any other method, for example `module.execute("scale")` in Kotlin. A
value can be a `bool`, `int`, `float`, `str` or tensor, or a list of these. The type must match: in C++,
`toDouble()` on an `int` ends the program, so write `1.0` for a scale. `get` is only in C++, and returns only
the first value of a list.
