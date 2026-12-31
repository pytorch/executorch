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

### Compare base and LoRA inference on CPU

Use the [multimethod CI workflow](../../../.ci/scripts/test_lora_multimethod.sh)
to compare `base_forward` and `lora_forward` in one XNNPACK program. Both
methods use 8da4w quantization with group size 32. The standalone
`qwen3_xnnpack_lora.yaml` defaults to FP32, so comparing its output with
this program would also measure the effect of quantization.

From the repository root, run the following in Bash with the LLM export
dependencies and `huggingface_hub` installed. Use a fresh output directory.
The model and math adapter revisions match the CI example.

```bash
set -e
out=$(mktemp -d /tmp/qwen3-lora.XXXXXXXX)
echo "Output directory: $out"
base=$(python -m executorch.examples.models.llama.hf_download snapshot \
  Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca)
adapter=$(python -c 'from huggingface_hub import snapshot_download
print(snapshot_download("lucylq/qwen3_06B_lora_math",
    revision="0e6bc3a88a597c5abc4872734eec8db3a9fdd846",
    allow_patterns=["adapter_config.json", "adapter_model.safetensors"]))')
python -m executorch.examples.models.qwen3.convert_weights "$base" "$out/base.pth"
export LORA_ADAPTER_CHECKPOINT="$adapter/adapter_model.safetensors"
export LORA_ADAPTER_CONFIG="$adapter/adapter_config.json"
python -m extension.llm.export.export_llm \
  --config examples/models/qwen3/config/qwen3_multimethod.yaml \
  "+base.checkpoint=$out/base.pth" "export.output_name=$out/multimethod.pte"
```

With `llama_main` built, run both methods in the same shell using the
same prompt and greedy decoding. Each process starts with a fresh cache.

```bash
for method in base_forward lora_forward; do
  echo "$method"
  cmake-out/examples/models/llama/llama_main \
    --model_path="$out/multimethod.pte" --method_name="$method" \
    --tokenizer_path="$base/" --temperature=0 --seq_len=100 \
    --prompt=$'<|im_start|>user\nCalculate 15% of 80?<|im_end|>\n<|im_start|>assistant\n'
done
```

Compare the completions as a smoke test. A change in logits can leave
greedy tokens unchanged. For an Arm&reg; delegate comparison, compare each
method against its corresponding CPU result at the same precision.

### FAQ
For more help with exporting or running this model, feel free to ask in our [discord channel](https://discord.gg/UEjkY9Zs).
