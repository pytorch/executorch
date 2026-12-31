## Summary
Qwen 3 is a family of large language models (LLMs) developed by Alibaba. Edge-sized Qwen 3 variants (0.6B, 1.7B, and 4B) are supported by this example.

## Instructions

Qwen 3 uses the same example code as our optimized Llama model, while the checkpoint, model params, and tokenizer are different. Please see the [Llama README page](../llama/README.md) for details.

All commands for exporting and running Llama on various backends should also be applicable to Qwen 3, by swapping the following args:
```
base.model_class=[qwen3_0_6b,qwen3_1_7b,qwen3_4b]
base.params=[examples/models/qwen3/config/0_6b_config.json,examples/models/qwen3/config/1_7b_config.json,examples/models/qwen3/config/4b_config.json]
```

### Example export
Here is a basic example for exporting Qwen 3, although please refer to the Llama README's [Step 2: Prepare model](../llama/README.md#step-2-prepare-model) for more advanced usage.

Export 0.6b to XNNPack, quantized with 8da4w:
```
python -m extension.llm.export.export_llm \
  --config examples/models/qwen3/config/qwen3_xnnpack_q8da4w.yaml \
  +base.model_class="qwen3_0_6b" \
  +base.params="examples/models/qwen3/config/0_6b_config.json" \
  +export.output_name="qwen3_0_6b.pte"

```

Export 1.7b to XNNPack, quantized with 8da4w:
```
python -m extension.llm.export.export_llm \
  --config examples/models/qwen3/config/qwen3_xnnpack_q8da4w.yaml \
  +base.model_class="qwen3_1_7b" \
  +base.params="examples/models/qwen3/config/1_7b_config.json" \
  +export.output_name="qwen3_1_7b.pte"
```

Export 4b to XNNPack, quantized with 8da4w:
```
python -m extension.llm.export.export_llm \
  --config examples/models/qwen3/config/qwen3_xnnpack_q8da4w.yaml \
  +base.model_class="qwen3_4b" \
  +base.params="examples/models/qwen3/config/4b_config.json" \
  +export.output_name="qwen3_4b.pte"
```

### Example run
With ExecuTorch pybindings:
```
python -m examples.models.llama.runner.native \
  --model qwen3_0_6b \
  --pte qwen3_0_6b.pte \
  --tokenizer ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/a9c98e602b9d36d2a2f7ba1eb0f5f31e4e8e5143/tokenizer.json \
  --tokenizer_config ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/a9c98e602b9d36d2a2f7ba1eb0f5f31e4e8e5143/tokenizer_config.json \
  --prompt "Who is the president of the US?" \
  --params examples/models/qwen3/config/0_6b_config.json \
  --max_len 128 \
  -kv \
  --temperature 0.6
```

With ExecuTorch's sample c++ runner (see the Llama README's [Step 3: Run on your computer to validate](../llama/README.md#step-3-run-on-your-computer-to-validate) to build the runner):
```
cmake-out/examples/models/llama/llama_main \
  --model_path qwen3_0_6b.pte \
  --tokenizer_path ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/a9c98e602b9d36d2a2f7ba1eb0f5f31e4e8e5143/tokenizer.json \
  --prompt="<|im_start|>user Who is the president of the US?<|im_end|><|im_start|>assistant"
```
Note that you have to apply the chat template manually for the C++ runner.

To run the model on an example iOS or Android app, see the Llama README's [Step 5: Build Mobile apps](../llama/README.md#step-5-build-mobile-apps) section.

### Compare base and LoRA generation in Python

Use this helper to inspect token IDs for your own prompts through the Python
runtime. The [multimethod CI test](../../../.ci/scripts/test_lora_multimethod.sh)
checks expected text prefixes with the C++ runner on a fixed prompt.

After exporting the multimethod XNNPACK program as described in
[the export example](https://github.com/pytorch/executorch/blob/ac3b7b99922b69080138f4fc194676f2945191cc/examples/models/qwen3/README.md#compare-base-and-lora-inference-on-cpu),
run this command in the same Bash session. `$out` holds the exported program
and `$base` is the Qwen3-0.6B snapshot directory.

```bash
python -m executorch.examples.models.qwen3.compare_lora_baseline \
  --pte "$out/multimethod.pte" \
  --tokenizer "$base/tokenizer.json" \
  --tokenizer_config "$base/tokenizer_config.json" \
  --prompt $'<|im_start|>user\nCalculate 15% of 80?<|im_end|>\n<|im_start|>assistant\n' \
  --max_len 100 -kv
```

The helper runs each method in a fresh Python runner and reports greedy
token IDs and decoded text. Use `--require_difference` to fail on identical
IDs for a known adapter-sensitive prompt. Changed logits can yield identical
tokens, and different tokens alone do not establish numerical correctness.

The runner supplies int64 tokens and positions. It reads KV-cache mode and
vocabulary size from the program when available. Floating-point logits must
match the vocabulary width. Padded projections are unsupported.

### FAQ
For more help with exporting or running this model, feel free to ask in our [discord channel](https://discord.gg/UEjkY9Zs).
