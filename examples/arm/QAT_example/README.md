# Practical-RIFE Accuracy Flow

`qat_loop.py` measures Practical-RIFE eager, PTQ, and QAT accuracy on real
frame triples. It is intended as the accuracy companion to VGF performance
measurements, so each reported artifact can be tied back to a reproducible
model, ExecuTorch revision, and export command.

## Inputs

Use a standard Practical-RIFE checkout with this layout:

```text
<model-root>/train_log/IFNet_HDv3.py
```

Pass `--checkpoint /path/to/flownet.pkl` to load trained weights. The
checkpoint is optional; omitting it uses the model's initial weights.

The triples file must identify frame interpolation samples in this order:

```text
name,input0,input1,target
sample_00000,/path/frame_0.png,/path/frame_2.png,/path/frame_1.png
```

The script treats `input0` and `input1` as the two model inputs and `target`
as the expected middle frame.

## Real Accuracy Run

Use real frame triples for accuracy reporting. This example compares eager,
PTQ, and QAT at the default 768x384 shape while preserving uint8 image IO:

```bash
python examples/arm/QAT_example/qat_loop.py \
  --triples-list <path-to-real-triples.csv> \
  --model-root <path-to-Practical-RIFE> \
  --checkpoint <path-to-Practical-RIFE>/train_log/flownet.pkl \
  --height 768 \
  --width 384 \
  --max-triples 10 \
  --calibration-samples 8 \
  --mode all \
  --io-quantization uint8 \
  --qat-samples 8 \
  --qat-steps 50 \
  --qat-lr 1e-5 \
  --output-dir out/rife_accuracy_10_real_triples_qat50
```

The output directory contains:

- `report.md`: human-readable aggregate metrics.
- `metrics.json`: aggregate and per-sample metrics.
- `metrics.csv`: tabular per-sample metrics.
- `quantization_coverage/`: PTQ and QAT graph coverage details.

The flow uses the VGF SNORM-safe activation range `[-127, 127]`. Keeping this
range consistent across the graph avoids requantization boundaries around the
fused flow-offset samplers while ensuring sampled images never use the
ambiguous SNORM value `-128`.

QAT first calibrates on the selected training inputs with fake quantization
disabled. Histogram observers accumulate the combined distribution of tensors
that share quantization parameters. Moving-average observers can instead
narrow the shared range toward individual tensors and cause clipping. After
calibration, observers are frozen and fake quantization is enabled for weight
training. Unless activation-scale learning is enabled below, the calibrated
ranges remain fixed throughout QAT.

## Smoke Runs

Small random or short QAT runs are useful only for checking that the flow runs.
Do not use them as model-quality evidence. For example, two samples and three
QAT steps can produce very low PSNR while still proving that eager, PTQ, and
QAT execution is wired correctly.

## Model Selection

Use `--model-class` to select a compatible model class from
`train_log/IFNet_HDv3.py` in your Practical-RIFE checkout. For example,
add `--model-class IFNetTwoBlock` to the command above.

### Packed Intermediate Warps

Add `--log-level DEBUG` when exporting with `--export-vgf` to see whether
flow normalization is fused into the sampling shaders and retained in the
packed and final warp shaders. Fusion diagnostics are emitted during export,
not during device execution. The default logging level is `WARNING`.

The RIFE VGF extension runs `PackRifeWarpsAndConcatPass` after TOSA lowering.
For the supported integer pattern, one shader samples both images and both
feature tensors and writes the second block's CONCAT input directly as C32.
It copies the existing full-resolution mask, features and flow, inserts the
constant timestep, and adds four dummy channels. Four zero weight columns
make the following convolution ignore those channels.

The pass checks shader identities, descriptors, matching sampling qparams,
private warp consumers, and symmetric convolution weights before rewriting.
Unsupported graphs are left unchanged. When the original block0 tail matches,
PixelShuffle, slicing, state resizing and rescaling run inside the packed shader.
The shader writes only C32, including the original INT8 previous-flow codes in
channels 24–27. The final warp shader reads those channels directly for block1's
flow update. No separate flow output is written.
The final block0 transpose-convolution weights, bias and per-channel rescale
parameters are reordered during export from channel-major to phase-major order,
so each PixelShuffle lookup reads 13 contiguous channels from C52. No runtime weight
reorder is added. Resize bounds come from the tensor dimensions; C32 stores
remain loop-based.

`FuseRifeFinalWarpsPass` fuses block1's PixelShuffle, flow update, sigmoid mask
lookup and both final image warps into one shader. It reorders block1's final
transpose-convolution weights, bias and rescale parameters at export time so
each PixelShuffle phase reads five contiguous channels from C20. Integer flow
rescales preserve TOSA's single-round behavior, and each warp retains its own
sampling quantization parameters. A compatible final image blend is fused into
the same shader, which writes only the final NCHW RGB image. With uint8 IO,
the shader also fuses the unsigned output rescale and writes a UINT8 tensor,
so scenario-runner saves a uint8 NumPy array. Int8 IO keeps an INT8 output.
Intermediate warped images and masks stay in registers. The complement mask uses an exact
lookup table. Blend rescales use TOSA's integer multipliers, shifts and
single-round behavior. The original blend quantization boundaries are retained.
When the blend does not match, the shader outputs both warped RGBA images and
the quantized NCHW mask for blending in TOSA. Unsupported tail patterns and
tails with additional consumers are left unchanged.

`PadRifeBlock0ConcatPass` pads the two RGB image branches to C4 before their
half-resolution RESIZE operations. Image0 carries the constant timestep in
its fourth channel; image1 carries a dummy channel. The CONCAT joins four C4
branches without separate constant inputs. The pass reorders the convolution's
input weight columns and adds a zero column for the dummy channel, preserving
the convolution result. Existing image PADs are shared with the warp shaders
when their fourth channel is unused. Unsupported resize or quantization patterns
are skipped.

`glslc` must be available when exporting a matching graph.

## Reference Samples

Keep reference images outside this repository and pass them through
`--triples-list`. For internal comparisons, use a fixed triples list and keep
the image bundle unchanged across graph and quantization experiments.

The triples list is the reproducibility contract. It should use repository- or
bundle-relative paths where possible, so another user can unpack the same image
bundle and run the same command without editing absolute paths.

## 2:4 Weight Sparsity

Add `--prune-2-4` with a quoted module-name pattern to prune selected `Conv2d`
layers for eager FP32 evaluation, PTQ, or QAT. Repeat the argument to select
multiple patterns.
For the two-block model, this selects the 16 residual convolutions used in
the sparsity experiments:

```sh
--model-class IFNetTwoBlock \
--prune-2-4 'flownet.block[01].convblock.*.conv'
```

Within each group of four input channels, pruning retains the two weights
with largest absolute values, independently for every output channel and
kernel position. Selected layers must have a multiple of four input channels
per convolution group. Unmatched patterns and unsupported layers are errors;
unselected layers remain unchanged. The pattern above keeps the encoder,
stems, and output heads dense.

Use `--mode eager` with `--prune-2-4` to evaluate pruning without quantization.
Reports keep the original dense FP32 reference and include a pruned FP32 copy
under `eager_pruned` metrics whenever pruning is requested. Both copies use
the same input frames. Comparing them measures the effect of pruning alone.

PTQ calibrates the pruned weights. QAT selects masks once before preparation
and restores masked zeros after every optimizer update. Reports also compare
quantized outputs against the initial pruned FP32 copy using
`ptq_vs_eager_pruned` and `qat_vs_eager_pruned` metrics.
The QAT comparison includes training-induced weight changes. Differences
against the dense eager reference include both pruning and quantization.
The run report records the requested patterns, and the console lists the
selected modules.

`TwoOfFourPruner` is a helper in this example that stores fixed masks outside
the model and zeros masked weights in place. For PyTorch's general pruning
API, see the [pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)
and [`custom_from_mask`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.prune.custom_from_mask.html).
That API attaches a mask and a forward hook to the module;
[`remove`](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.prune.remove.html)
removes the pruning reparameterization while preserving the pruned weights.

The exported graph contains ordinary sparse weight constants and no runtime
masking operations. VGF conversion can recognize supported 2:4 weight patterns;
the speedup depends on the target and graph. Later input-channel reordering
can break a pruning pattern, so verify sparse constant recognition in the
converted artifact when selecting layers beyond the example above. Evaluate
accuracy on representative data; magnitude pruning alone can reduce quality.

## Reporting Checklist

When sharing accuracy or performance data, include:

- Practical-RIFE commit hash.
- ExecuTorch commit hash.
- `qat_loop.py` command line and flags.
- Dataset or triples-list identity.
- Input shape and preprocessing mode.
- IO quantization mode.
- PTQ calibration sample count.
- QAT sample count, step count, and learning rate.
- Reference image bundle identity.
- Whether a VGF or PTE was exported from the same run.

This keeps accuracy numbers comparable with board performance results and
avoids mixing smoke-test numbers with real-data validation.

## Accuracy recipe

Use `--accuracy-recipe --io-quantization int8` for the trained, uncached
`IFNetTwoBlock`: full-range image codes and FP32 final warps, blending and
flow sums inside the existing shader. Use `--io-quantization uint8` for UINT8
IO instead; inputs and output use scale `1/255` and zero point `0` for images
in `[0, 1]`. The UINT8 output contains standard 8-bit pixel values, so an
application does not need to rescale it for display. Internal image tensors
remain signed INT8. Unsupported fusion fails.
QAT uses log-MSE, shuffled epochs and warmup/cosine decay. Adam learns
activation scales; weight ranges and zero points stay fixed. Tested settings:
`--qat-lr 1e-4 --qat-steps 8 --random-seed 2029 --max-triples 512
--qat-samples 512 --calibration-samples 96`. Use the same flag for matched PTQ.
Score exports on held-out data; the script reports on its supplied triples.
Defaults retain the original precision and training recipe.

### Deploy flow and mask outputs

Add `--output-kind flow-mask --accuracy-recipe` to the `qat_loop.py` command
to export the trained, uncached `IFNetTwoBlock` with flow and mask outputs
instead of an interpolated image:

| Output | NHWC shape | Meaning |
|--------|------------|---------|
| 0: flow | `[1, H, W, 4]` | Backward sampling displacements in pixels: input 0 x/y, input 1 x/y. |
| 1: mask | `[1, H, W, 1]` | Input 0 blend probability; input 1 uses `1 - mask`. |

Flow and mask outputs are always signed INT8, including when
`--io-quantization uint8` selects UINT8 image inputs. Both outputs retain
NHWC layout. Decode each output using its own entry in
`rife_<mode>_vgf_io_qparams.json`: `value = (code - zero_point) * scale`.
Flow uses calibrated/learned scales and zero points; mask uses scale
`1/254` and zero point `-127`. Full-image export continues to use the
selected IO dtype for its image output.

QAT still optimizes reconstructed RGB against the real middle frame. Its
reconstruction consumes the same quantized flow and mask exported for
deployment, with shared weights and qparams; no second calibration is needed.
Unlike the image accuracy recipe's floating final flow sum, this mode
quantizes the final flow and mask, so accuracy must be evaluated for this mode.
The script's image metrics include those quantization effects.

The deployment graph returns the quantized flow sum and sigmoid mask directly.
Final RGB warping and blending are removed; earlier image and feature warps
remain. An application reconstructing RGB should use bilinear sampling with
border padding and `align_corners=True`.
For normalized sampling coordinates, multiply x/y displacements by
`2/(W-1)` and `2/(H-1)` respectively before adding the base pixel grid.
