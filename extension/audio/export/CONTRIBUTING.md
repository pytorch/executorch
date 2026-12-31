# Contributing to the audio exporter

A **model** is a checkpoint or an eager PyTorch instance. A **family** is a
registered `ModelSpec` and adapter that can export compatible models. To
export a checkpoint with an existing family, see the [README](README.md).

## From checkpoint to program

```mermaid
flowchart TD
    checkpoint["Local checkpoint or Hugging Face repo"] --> resolve["Detect family from config and filenames"]
    resolve --> load["Resolve checkpoint files and call Adapter.load()"]
    eager["Eager nn.Module + family"] --> prepare["Adapter.prepare(model, target, options)"]
    load --> prepare
    prepare --> bundle["AudioExportBundle with named methods, constants, and assets"]
    bundle --> quant["Apply requested weight schemes or dtype"]
    quant --> vectors["Record eager test vectors if requested"]
    vectors -->|"Native (default)"| native["torch.export.export per method, then to_native"]
    vectors -->|"PTE (e.g. XNNPACK)"| pte["ExportSession with a built-in or supplied ExportRecipe"]
    native --> result["LoweredAudio holds the program and its package description"]
    pte --> result
    result --> publish["publish() writes the program and assets to out_dir"]
```

For an eager model, supply `assets_dir` when the family needs files such as a
tokenizer. Both runtimes publish declared assets alongside the program.
`export_audio()` returns the path to the program in that directory.

| Output | Runtime metadata | Optional files and test vectors |
| --- | --- | --- |
| Native `.ptn` | Embedded in the program | Test vectors are embedded in the same file. |
| ExecuTorch `.pte` | Constant methods in the program and a JSON manifest alongside it | External tensor data goes in `.ptd` files. A `.bpte` holds bundled test vectors, with replay order in the manifest. |

## Keep model code independent of the backend

Start with the same eager model and method wrappers for every target.
Declare supported backends in [`ModelSpec`](spec.py). Keep backend checks
and optimization flags out of the model, its wrappers and the family adapter.

Before adding a rewrite, check whether lowering already handles the
operation. If only one engine needs a transpose, put it in that engine's
lowering so other engines can run the same program with the original layout.

Have `prepare()` pass the target to the code that needs it. Keep these
decisions separate so a new backend can reuse an existing file format.

| File | Decision | Target fields |
| --- | --- | --- |
| `rewrites.py` | Which modules to replace before graph capture | `backend` |
| `lowering.py` | Which methods to delegate and how to lower them | `backend`, `runtime` |
| `package.py` | How to store constants and metadata | `runtime` |

Use the [shared recipes](../../export_util/recipes.py) for PTE defaults and
[audio lowering](lowering.py) for per-method delegation. The audio and LLM
exporters share [TorchAO presets](../../export_util/quantization.py). See the
[weight producers](../../export_util/weight_producers.py) for supported schemes
and packing constraints.

The [`AUDIOBACKEND` lint](backend_lint.py) checks imports, target access
and backend names in model code. The ExecuTorch pre-commit hook runs it
through Lintrunner. In fbsource, run
`buck2 test fbcode//executorch/extension/audio/export:test_backend_lint`.

## Adding a model family

First try the checkpoint with an existing family. If its detector recognizes
the checkpoint and its exported methods match what the runtime calls, the
existing registration covers it.

### 1. Describe the checkpoint

In `<family>/spec.py`, define `SPEC = ModelSpec(...)`. Implement
`detect(config, filenames)` using a distinctive config value or checkpoint
filename. Declare the adapter module, family options, supported backends,
checkpoint files, alternative weight layouts, and assets for each runtime.
The resolver uses these declarations before it downloads weights. The adapter
loads from the resolved local directory. [ModelSpec and Asset](spec.py)

For TTS families with preset voices, emit `voices.json` with
[`voice_catalog_asset`](spec.py), listing the default voice first.

### 2. Prepare the runtime methods

Start with the calls the runtime needs. For each method, identify its inputs
and outputs, which dimensions can vary, and who owns any state between calls.
Keep signatures and output order consistent across formats wherever possible
so the same caller can use both. If a signature relies on a convention such as
indexing a combined embedding table, document it in both the exporter and
the runner.

In `<family>/adapter.py`, implement `AudioAdapter.load()` to turn a resolved
checkpoint into an eager model. Put checkpoint-specific weight mapping with
the family. Both checkpoint and in-memory exports call `prepare()`. If
preparation rewrites modules or weights, isolate those changes from the
caller's model. Wrappers can share read-only parameters. Give each its
own copy of any buffer it updates, unless the methods share that state.

If a rewrite moves state into or out of the program, derive the method's
inputs, outputs and metadata from the rewritten module.

Return an `AudioExportBundle` with one `PreparedMethod` per exported name.
Set `AudioExportBundle.name` to the registered family name. Lowering writes
it as `model` metadata in both formats.
Keep the wrapper, example inputs, shape constraints and public I/O description
together. Use `dynamic_shapes=None` for a static method. If a later call
consumes state returned by the previous one, a `follow_up_calls` callable
can build its inputs from those outputs. [Adapter and method contract](adapter.py)

ASR families that take log-mel features should also emit
[`MelConfig`](mel_config.py) as `mel_config.json`.

To [share state](adapter.py), register the same tensor under the same fully
qualified buffer name in each method. List writers before readers in
`methods`. The exporter records their examples as one sequence in that order.

The export fails when the program would silently change a buffer that a method
updates:

- Another method has a different buffer with the same name. A `.ptn` always
  merges the two, and a `.pte` does when its methods share any buffer.
- The buffer doesn't start at zero. A `.pte` drops the starting value of every
  updated buffer, and a `.ptn` drops it for non-persistent ones.
- Methods share the buffer in a `.pte`, but a delegate would keep its own copy.

If only some linear layers should be quantized by default, set the bundle's
`default_linear_filter(method, path)`. The path is relative to the method
module. An explicit scope replaces this filter. A per-method linear override
replaces it for that method alone.

#### Sharing code across families

Keep checkpoint loading and assets in each family. When families share
method signatures and state conventions, put the shared layers, configuration
and export wrappers in a package named for the architecture.

For example, Phonon and Pocket TTS share the [FlowLM adapter](flow_lm/adapter.py)
and [method declarations](flow_lm/methods.py). The [FlowLM step](flow_lm/step.py)
uses the [flow network](flow_lm/flow_net.py) to produce a latent frame.
The [Mimi decoder](flow_lm/mimi.py) defines the codec layers, and the
[Mimi step](flow_lm/mimi_step.py) turns a latent frame into PCM and updates
the streaming state.

Put reusable operator replacements in [transforms.py](transforms.py).
Choose which replacements to apply in the architecture's rewrite function.

### 3. Register the family

Add the family directory name to `FAMILIES` in the [registry](registry.py).
Define a Buck library for the family's files and dependencies, then add it to
`export_audio_lib` so the CLI can import the adapter. [Buck targets](BUCK)

### 4. Test the runtime contract

Use a small checkpoint to test detection and missing required assets. Compare
exported outputs with eager execution on each supported runtime. Exercise
different sizes for dynamic dimensions. For a stateful method, replay at
least two calls on the same instance with inputs for which resetting the
state would change the second output. Use `with_test_vectors=True` to
package the reference calls. [Shared exporter tests](test_export_audio.py)
