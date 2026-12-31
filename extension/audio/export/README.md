# Export an audio model

Pass a local checkpoint directory or a Hugging Face repository ID to
`--model`. The exporter writes the program and its runtime assets together in
`--out-dir`. For example, to export Phonon for XNNPACK, run

```sh
python -m executorch.extension.audio.export \
  --model gradium/phonon-31m-en --backend xnnpack --out-dir phonon
```

This writes `phonon/phonon.pte` and a `phonon/phonon.json` manifest listing the
methods and runtime files. The default backend is `native`, which writes a
`.ptn` with embedded metadata. Use `--revision` to select a Hub checkpoint
revision and `--family phonon --help` to see Phonon's options.

## Python

`export_audio` returns the path to the exported program. The Python equivalent
of the command above is

```python
from pathlib import Path

from executorch.extension.audio.export.export import export_audio

program = export_audio(
    "gradium/phonon-31m-en", backend="xnnpack", out_dir=Path("phonon")
)
```

You can also pass an eager model to `export_audio`. Set `family` to its model
family and `assets_dir` to the directory containing its tokenizer and other
required files.

## Model-specific options

See [Phonon](../../../examples/models/phonon/README.md),
[Pocket TTS](../../../examples/models/pocket_tts/README.md),
[Qwen3-TTS CustomVoice](qwen3_tts/README.md), and
[Supertonic](../../../examples/models/supertonic/README.md#export-for-the-audio-runtime)
for their voice and language options.

## Quantization

Weight quantization can shrink an export by storing weights at lower precision.
Pass a `QuantPlan` to `export_audio` to choose a scheme for linear layers,
embeddings, or both. By default, the model can restrict which linear layers
are quantized. Without a model filter, all compatible linear layers are
eligible. Embedding schemes and backend recipes use their own selection rules.

An explicit scope replaces the model's filter. Repeat `--quant-scope METHOD`
to select individual methods, or use `--quant-scope all` to include them all.
In Python, pass `methods={"decoder"}` or `scope=QuantScope.all` to `QuantPlan`.
The backend still checks layer shapes and supported schemes.

Whisper exports its encoder and decoder as separate methods. This example gives
only the `decoder` method 8-bit linear weights (`8w`) and 4-bit embedding
weights (`4w`).

```python
from pathlib import Path

from executorch.extension.audio.export.export import export_audio
from executorch.extension.audio.export.quantization import QuantPlan

program = export_audio(
    "openai/whisper-tiny",
    out_dir=Path("whisper"),
    quant_plan=QuantPlan(methods={"decoder"}, linear="8w", embedding="4w"),
)
```

The equivalent CLI flags are `--quantize 8w --qembedding 4w --quant-scope decoder`.
Use `--backend BACKEND --help` to see the schemes supported by that backend.

## PTE recipes

Pass a backend recipe to `export_audio(..., export_recipe=recipe)`. On the CLI,
`--recipe executorch.backends.xnnpack.recipes:XNNPackRecipeType.FP32` selects
the XNNPACK FP32 recipe. For a static PT2E recipe, pass `calibration_inputs`
to `export_audio` as a mapping from each selected method name to a function
that yields tuples of representative inputs.

## Test vectors and re-export

Set `with_test_vectors=True` in Python or pass `--with-test-vectors` on the CLI
to record example inputs and expected outputs. Native embeds them in the
`.ptn`. A PTE export writes a Bundled Program (`.bpte`) alongside the `.pte`.
The JSON manifest records the call order for each bundled sequence.

Replay each sequence on one program instance. Include calls with no outputs
because they can update buffers that later calls read. See the
[Whisper replay test](test_export_audio.py).

Use `overwrite=True` or `--overwrite` to replace changed assets in an existing
export directory. Choose a new directory when the set of output files changes.
