# Recipe based export for the eIQ Neutron backend

This tutorial shows how to lower a PyTorch model to the eIQ Neutron NPU with the
*recipe based* export API. A recipe describes the whole ahead-of-time flow
(quantization, delegation, conversion to ExecuTorch) declaratively, so a complete
export is a single `export()` call.

## Background

Recipe based export is a thin, declarative layer on top of the standard ExecuTorch
export flow. Before continuing, it is worth being familiar with the general
documentation:

* {doc}`../../../export-overview` and {doc}`../../../using-executorch-export` -
  the export API, export recipes and the export session.
* {doc}`../../../quantization-overview` - how PT2E quantization relates to the
  ExecuTorch conversion.
* {doc}`../../../backends-overview` - backend delegation in general.
* {doc}`../../../using-complex-qat-flows-with-recipe-based-lowering` - splitting a
  custom QAT flow around a recipe (used in the third example below).
* {doc}`../../../visualize` - model visualization with Model Explorer.

NXP backend specifics are described in {doc}`../nxp-overview`,
{doc}`../nxp-quantization`, {doc}`../nxp-partitioner` and {doc}`../nxp-dim-order`.

Internally the recipe drives the usual stages: PT2E quantization, `torch.export`,
`to_edge_transform_and_lower()` with the `NeutronPartitioner`, the NXP edge passes
and finally `to_executorch()`. The recipe only decides *what* is configured in each
of these stages; nothing is hidden or replaced.

## The NXP recipes

Recipes are created by `NXPRecipeProvider` and selected by an `NXPRecipeType`:

* `NXPRecipeType.INT8_PTQ_NEUTRON` - int8 post-training quantization and
  delegation to Neutron.
* `NXPRecipeType.INT8_QAT_NEUTRON` - int8 quantization aware training and
  delegation to Neutron.

All NXP specific settings are passed in a single `NeutronRecipeConfig` object.
The fields used in this tutorial are:

| Field | Meaning                                                                                                                           |
| --- |-----------------------------------------------------------------------------------------------------------------------------------|
| `input_spec` | Model input description: a shape tuple, a list of shape tuples, or `ModelInputSpec` objects (which can also carry a `dim_order`). |
| `target` | Neutron hardware target, for example `"imxrt700"`.                                                                                |
| `remove_quant_io_ops` | Remove the quantize/dequantize ops at the model I/O, so the program has integer I/O.                                              |
| `calibration_inputs_fn` | Callable receiving the input spec and yielding input tuples used for PTQ calibration.                                             |
| `train_fn` | Training loop for the QAT recipe. Receives the prepared `GraphModule`.                                                            |
| `operators_not_to_delegate` | Ops excluded from delegation, for example `["aten::convolution"]`.                                                                |
| `intermediates_dir` | Directory for the intermediate compilation artifacts (see [Visualizing the export](#visualizing-the-export)).                     |
| `use_profiling` | Enable Neutron execution profiling; see {doc}`../nxp-profiling`.                                                                  |

The remaining fields are documented in the `NeutronRecipeConfig` docstring in
`backends/nxp/recipes/nxp_recipe_provider.py`.

## Example 1: post-training quantization

The simplest flow: create the PTQ recipe, attach a calibration data source and
call `export()` once. The example model is a ResNet8 image classifier with a
channels last int8 input and an int8 output.

```python
import torch
from executorch.backends.nxp.recipes.nxp_recipe_provider import (
    NeutronRecipeConfig,
    NXPRecipeProvider,
)
from executorch.backends.nxp.recipes.nxp_recipe_types import NXPRecipeType
from executorch.backends.nxp.export.export_utils import ModelInputSpec
from executorch.export import export
from executorch.export.types import StageType

INPUT_SPEC = (ModelInputSpec((1, 3, 32, 32), dim_order=torch.channels_last),)


def get_calibration_inputs_fn(input_spec):
    # Yield one input tuple per calibration sample.
    for image in <calibration_images()>:
        yield (image.unsqueeze(0).to(memory_format=torch.channels_last),)


model = <load_model()>  # Trained float model in eval mode.
example_input = (torch.ones(1, 3, 32, 32).to(memory_format=torch.channels_last),)

# Create the recipe. `remove_quant_io_ops=True` gives the program int8 IO.
config = NeutronRecipeConfig(
    INPUT_SPEC,
    target="imxrt700",
    remove_quant_io_ops=True,
)
recipe = NXPRecipeProvider().create_recipe(
    NXPRecipeType.INT8_PTQ_NEUTRON, neutron_recipe_config=config
)
recipe.quantization_recipe.calibration_inputs_fn = get_calibration_inputs_fn

# Quantize, delegate to Neutron and convert to ExecuTorch.
session = export(model, example_inputs=[example_input], export_recipe=recipe)

# The quantized eager module is available as a stage artifact and can be evaluated.
quantized_model = session.get_stage_artifacts()[StageType.QUANTIZE].data["forward"]

# Inspect the final program and serialize it.
executorch_program = session.get_executorch_program_manager()
session.save_to_pte("resnet8_ptq")
```

`calibration_inputs_fn` can also be passed directly in `NeutronRecipeConfig`. When
it is not provided at all, the example inputs are used for calibration, which is
usually enough only for smoke tests.

The export session gives access to every stage of the flow, which is useful for
debugging and for coarse timing:

```python
for stage, artifact in session.get_stage_artifacts().items():
    print(stage, artifact.context.get("duration_ms", 0))
```

The stages are `SOURCE_TRANSFORM`, `QUANTIZE`, `TORCH_EXPORT`,
`TO_EDGE_TRANSFORM_AND_LOWER`, `EDGE_PROGRAM_MANAGER_TRANSFORM` and
`TO_EXECUTORCH`.

## Example 2: quantization aware training with `train_fn`

For QAT the recipe needs a training loop. It is passed as `train_fn` and is
executed inside the single `export()` call, after `prepare_qat_pt2e()` and the NXP
QAT passes have been applied, with the model already in train mode.

```python
from executorch.backends.nxp.recipes.nxp_recipe_provider import (
    NeutronRecipeConfig,
    NXPRecipeProvider,
)
from executorch.backends.nxp.recipes.nxp_recipe_types import NXPRecipeType
from executorch.export import export
from executorch.export.types import StageType


def train_fn(prepared_model):
    # The recipe captures the model with the batch 1 example input, so the graph
    # has a static batch size of 1 and samples must be fed one by one.
    <train_qat(prepared_model, epochs=..., static_batch_1=True)>


config = NeutronRecipeConfig(
    INPUT_SPEC,
    target="imxrt700",
    train_fn=train_fn,
    remove_quant_io_ops=True,
)
recipe = NXPRecipeProvider().create_recipe(
    NXPRecipeType.INT8_QAT_NEUTRON, neutron_recipe_config=config
)

session = export(model, example_inputs=[example_input], export_recipe=recipe)
quantized_model = session.get_stage_artifacts()[StageType.QUANTIZE].data["forward"]
session.save_to_pte("resnet8_qat")
```

The static batch size of the captured graph is the main practical limitation of
this flow. If the training loop needs a larger batch size, or if training must run
in a separate process or on a different machine, split the flow as shown next.

## Example 3: custom QAT flow split around the recipe

Here the recipe is used only as a provider of the NXP quantizer and the NXP
specific QAT passes, and for the final lowering. The flow follows
{doc}`../../../using-complex-qat-flows-with-recipe-based-lowering`:

1. Export the float model in train mode with a dynamic batch size and store it.
2. Run your own QAT flow (prepare, train, convert) and store the quantized
   `ExportedProgram`.
3. Lower the quantized program with the recipe. The quantization stages are
   skipped automatically, because the loaded program is already quantized.

```python
import torch
from executorch.backends.nxp.recipes.nxp_recipe_provider import (
    NeutronRecipeConfig,
    NXPRecipeProvider,
)
from executorch.backends.nxp.recipes.nxp_recipe_types import NXPRecipeType
from executorch.export import export
from torch.export import Dim
from torchao.quantization.pt2e import (
    allow_exported_model_train_eval,
    move_exported_model_to_eval,
    move_exported_model_to_train,
)
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e


def apply(model, passes):
    for p in passes or []:
        model = p(model)
    return model


# `train_fn` is not used in this flow, but the QAT recipe requires it to be set.
config = NeutronRecipeConfig(
    INPUT_SPEC,
    target="imxrt700",
    train_fn=lambda m: None,
    remove_quant_io_ops=True,
)
recipe = NXPRecipeProvider().create_recipe(
    NXPRecipeType.INT8_QAT_NEUTRON, neutron_recipe_config=config
)
qr = recipe.quantization_recipe

# 1. Pre-QAT: export the float model in train mode with a dynamic batch size.
# A batch 2 example is used, batch 1 would specialize the batch dimension.
model = <load_model()>
model.<train()>
training_example = (torch.cat([example_input[0]] * 2).to(memory_format=torch.channels_last),)
pre_qat = torch.export.export(
    model, training_example, dynamic_shapes=({0: Dim("batch", min=1)},), strict=True
)
torch.export.save(pre_qat, "pre_qat.pt2")

# 2. Own QAT flow. Can run in a separate process or on a separate machine.
captured = torch.export.load("pre_qat.pt2").module()
prepared = prepare_qat_pt2e(captured, qr.quantizers[0])
prepared = apply(prepared, qr.post_prepare_passes)

allow_exported_model_train_eval(prepared)
move_exported_model_to_train(prepared)
# Train and optimize the model further in withing the QAT flow
<train_qat(prepared, epochs=2)>   
move_exported_model_to_eval(prepared)

prepared = apply(prepared, qr.pre_convert_passes)
quantized = apply(convert_pt2e(prepared), qr.post_convert_passes)

post_qat = torch.export.export(quantized, example_input, strict=True)
torch.export.save(post_qat, "post_qat.pt2")

# 3. Post-QAT: lower the quantized program with the recipe.
session = export(torch.export.load("post_qat.pt2"), export_recipe=recipe)
session.save_to_pte("resnet8_qat_split")
```

Applying the pass lists from `recipe.quantization_recipe` (`post_prepare_passes`,
`pre_convert_passes`, `post_convert_passes`) in the right order is important. They
implement the simulated batch norm fusion required by the Neutron quantization
scheme, so a custom flow that skips them will produce a different, usually worse,
quantized model.

## Visualizing the export

### Artifacts produced by `intermediates_dir`

Setting `intermediates_dir` in `NeutronRecipeConfig` makes the backend dump the
intermediate representations of the delegated parts of the model:

```python
config = NeutronRecipeConfig(
    INPUT_SPEC,
    target="imxrt700",
    remove_quant_io_ops=True,
    intermediates_dir="outputs/neutron_ir",
)
```

The directory is created if needed and after the export it contains:

| File | Content                                                                                                                                                                                                   |
| --- |-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `neutron_partitioned.json` | Model Explorer visualization of the partitioned graph, written by the `NeutronPartitioner`. Shows which nodes were tagged for Neutron. For programs with several methods, a suffix keeps the dumps apart. |
| `<tag>_pure.et.tflite` | Neutron IR of one delegated partition, as passed to the Neutron Compiler.                                                                                                                                 |
| `<tag>_neutron.et.tflite` | The same partition after the Neutron Compiler, with the Neutron NPU node.                                                                                                                                 |

`<tag>` is the partition tag, for example `tag1` for a model that is delegated as
a single partition. The two TFLite files can be opened with
[Netron](https://netron.app) or Model Explorer; comparing them shows how the Neutron Compiler behaved on the particular 
sub-graph. Useful if the Neutron backend raises a `RuntimeError` during the Neutron Compiler output parsing, such as:
- _Model converted with neutron-converter has 0 operators instead of 1._, or
- _Model converted with neutron-converter has X operators instead of 1_.
See `extract_artifacts_from_neutron_node()` in `executorch/backends/nxp/neutron_node_extraction.py`

The JSON dump requires Model Explorer to be installed. If it is missing, the
export only logs a warning and continues.

### Visualizing other stages

The partitioner dump covers the partitioned graph only. Any other
`ExportedProgram` can be visualized explicitly with `visualize_with_clusters()`:

```python
from executorch.devtools.visualization.visualization_utils import (
    visualize_with_clusters,
)

# Non-blocking: only writes the Model Explorer JSON file.
visualize_with_clusters(exported_program, json_file_name="1_input.json")

# Blocking: starts a Model Explorer server and opens a browser tab.
visualize_with_clusters(exported_program)
```

Useful stages to dump this way are:

* the input float program (`torch.export.export(model, example_input, strict=True)`),
* the quantized program, to check the placement of the quantize/dequantize
  ops, that is the QDQ clusters
* the final program, `session.get_executorch_program_manager().exported_program()`,
  to see the delegate call and the program IO.

### Viewing the files

Install Model Explorer with:

```bash
./devtools/install_requirements.sh
```

and open a dumped file with:

```bash
model-explorer neutron_partitioned.json
```

To get the NXP colour scheme, click the palette icon in the top right corner,
choose "Import rules" and load
`devtools/visualization/model_explorer_styles/cluster_highlight_style.json`. It
highlights the quantize/dequantize clusters and the delegated partitions, which
makes the partitioning decisions easy to read.

### What to look for

* **Quantized program** - every supported operator is surrounded by a
  quantize/dequantize operator, forming a QDQ cluster. A missing cluster means the operator stays in
  float and will not be delegated.
* **Partitioned program** - the nodes highlighted as a partition are the ones
  going to Neutron. Unexpected gaps usually point to an unsupported operator or
  to `operators_not_to_delegate`; see {doc}`../nxp-partitioner`.
* **Final program** - a single delegate call for a fully delegated model, and,
  with `remove_quant_io_ops=True`, int8 IO with a channels last dim order (see
  {doc}`../nxp-dim-order`).
* **Neutron IR pair** - `<tag>_pure.et.tflite` versus `<tag>_neutron.et.tflite`
  shows what the Neutron Compiler accepted and if it mapped the whole partition to the NPU.

For execution time measurements on the target rather than graph inspection, use the
profiling flow described in {doc}`../nxp-profiling`.
