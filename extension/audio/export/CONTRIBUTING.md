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
| ExecuTorch `.pte` | JSON manifest alongside the program | External tensor data goes in `.ptd` files. A `.bpte` holds bundled test vectors, with replay order in the manifest. |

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

### 2. Prepare the runtime methods

Start with the calls the runtime needs. For each method, identify its inputs
and outputs, which dimensions can vary, and who owns any state between calls.

In `<family>/adapter.py`, implement `AudioAdapter.load()` to turn a resolved
checkpoint into an eager model. Put checkpoint-specific weight mapping with
the family. Both checkpoint and in-memory exports call `prepare()`. If
preparation rewrites modules or weights, isolate those changes from the
caller's model. Wrappers can share read-only parameters and must own any
buffers they mutate.

Return an `AudioExportBundle` with one `PreparedMethod` per exported name.
Keep the wrapper, example inputs, shape constraints and public I/O description
together. Use `dynamic_shapes=None` for a static method. If a later call
consumes state returned by the previous one, a `follow_up_calls` callable
can build its inputs from those outputs. [Adapter and method contract](adapter.py)

#### Sharing code across families

- Put reusable model layers and their configuration in `components/`. An
  export wrapper for one component can live in its own module. Pass it the
  component and the tensors it needs so another family can use it directly.
  [Model components](components/) · [Example codec wrapper](mimi.py)
- Put reusable operator replacements in `transforms.py`. Keep the rules for
  selecting which layers to rewrite for a particular model and backend with
  the adapter. [Operator replacements](transforms.py)
- When families share method signatures and state conventions, their adapters
  can share `prepare()` and the method declarations in a package named for
  that architecture. Each family declares its own checkpoint formats and assets.

### 3. Register the family

Add the family directory name to `FAMILIES`. Define a Buck library for the
family's files and dependencies, then add it to `export_audio_lib` so the CLI
can import the adapter. [Registry](registry.py) · [Buck targets](BUCK)

### 4. Test the runtime contract

Use a small checkpoint to test detection and missing required assets. Compare
exported outputs with eager execution on each supported runtime. Exercise
different sizes for dynamic dimensions. For a stateful method, replay at
least two calls on the same instance with inputs for which resetting the
state would change the second output. Use `with_test_vectors=True` to
package the reference calls. [Shared exporter tests](test_export_audio.py)
