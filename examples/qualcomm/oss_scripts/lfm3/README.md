# LFM3 on Qualcomm HTP

Static LFM3 models use the shared decoder in `examples/qualcomm/oss_scripts/llama/model/static_llama.py` and the converter/config in `examples/models/lfm3`. Model keys follow `lfm3-<size>[_variant]`.

| `--decoder_model` | Hugging Face | Modality |
|---|---|---|
| `lfm3-1_7b` | LiquidAI/LFM3-1.7B | text |
| `lfm3-1_7b_base` | LiquidAI/LFM3-1.7B-Base | text (base) |
| `lfm3-2b_vl` | LiquidAI/LFM3-VL-2B | image + text |
| `lfm3-2b_omni` | LiquidAI/LFM3-Omni-2B | text, images, and speech in; text and speech out |

Short-convolution layers carry their rolling state as graph IO after the V caches; the runners'
`ConvStateManager` keeps the last `conv_L_cache - 1` valid rows between steps. Lookahead decoding,
attention sink and sharding are not supported for these models.

Follow the [Qualcomm setup instructions](../llama/README.md#step-1-setup) first.
For offline `--calib_tasks wikitext`, populate the Hugging Face caches while
online: cache the GPT-2 config, tokenizer and weights used by `lm_eval`, and
cache the WikiText dataset and its processed data. Point `HF_HOME` (and
`HF_DATASETS_CACHE` if set separately) at those caches before enabling
`HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`.

## Text
```bash
python examples/qualcomm/oss_scripts/llama/llama.py --build_folder build-android --device "$SERIAL_NUM" --soc_model SM8750 \
  --decoder_model lfm3-1_7b --model_mode hybrid --prefill_ar_len 128 --max_seq_len 1024 \
  --temperature 0 --calib_tasks wikitext --calib_limit 1 \
  --prompt "What is the capital of France? Answer in one sentence."
```

## Image + text
The vision tower and projector run in fp16 on a fixed 448x448 input (196 image tokens); images are
resized to 448x448. Calibration samples must use the model's image markup,
`<|vision_start|><|image|><|vision_end|>`, so image embeddings are spliced in during calibration:
```json
[{"files": ["image.png"], "messages": [
  {"role": "user", "content": "<|vision_start|><|image|><|vision_end|>Describe this image."},
  {"role": "assistant", "content": "..."}]}]
```
```bash
python examples/qualcomm/oss_scripts/llama/llama.py --build_folder build-android --device "$SERIAL_NUM" --soc_model SM8750 \
  --decoder_model lfm3-2b_vl --model_mode hybrid --prefill_ar_len 128 --max_seq_len 1024 \
  --temperature 0 --calib_tasks wikitext --calib_limit 1 --calib_samples calib.json \
  --image_path image.png --prompt "<image>What shapes and colors are in this image?"
```

## Image and speech input; text and speech output (LFM3-Omni)
`lfm3-2b_omni` exports both encoders and one decoder. The decoder also returns its final hidden state
(right after the logits) for speech output. The speech encoder uses fp16 and a fixed 10.24 s window
of 1024 mel frames; the input's
last row marks the valid frames and the runner keeps `ceil(frames / 8)` audio tokens. Speech output
also needs the depth decoder, the speech-frame embedding and the codec (FP16).
For `capture_speech_calibration.py --audio`, install `transformers==5.26.0`,
`soundfile`, and `soxr` in the host environment (the tested setup). The script
runs the checkpoint's Hugging Face modeling code on the host and is not part
of CI. The compile-only
CLI still requires `--prompt`; it does not use that prompt for calibration.

```bash
python examples/qualcomm/oss_scripts/lfm3/capture_speech_calibration.py \
  --audio question.wav -o calib_embeds.pt   # HF remote code, see the script
python examples/qualcomm/oss_scripts/llama/llama.py --build_folder build-android --soc_model SM8750 \
  --decoder_model lfm3-2b_omni --model_mode hybrid --prefill_ar_len 128 --max_seq_len 1024 \
  --temperature 0 --calib_tasks wikitext --calib_limit 1 --calib_samples calib_omni.json \
  --calib_embeddings calib_embeds.pt --audio_path question.wav --prompt '<audio>' \
  --compile_only -a artifacts
python examples/qualcomm/oss_scripts/lfm3/export_speech_components.py --soc_model SM8750 -a artifacts
```
`--calib_embeddings` is required for a fresh quantized speech-output decoder export. It adds the decoder
input sequences HF feeds while speaking (summed codebook embeddings of generated frames), which
text and audio samples do not produce. `--pre_gen_pte` reuse and `--use_fp16` export do not
run PTQ and are exempt from this calibration gate. The existing speech runner still requires
quantized uint16 decoder outputs; the exemption does not add FP16 decoder support. Calibration samples
use a modality-keyed `files` object. Each list follows the order of that modality's placeholders.
Omit the key for an unused modality.
```json
[{"files": {"image": ["image.png"], "audio": ["question.wav"]}, "messages": [
  {"role": "user", "content": "<|vision_start|><|image|><|vision_end|>Look at this. <|vision_start|><|audio|><|vision_end|>Answer the spoken question."},
  {"role": "assistant", "content": "..."}]}]
```

For text output, reuse the bundle with the same SoC, mode, context length and
prefill length as the export. The Python wrapper takes media files directly:

```bash
python examples/qualcomm/oss_scripts/llama/llama.py \
  --build_folder build-android --device "$SERIAL_NUM" --soc_model SM8750 \
  --decoder_model lfm3-2b_omni --model_mode hybrid --prefill_ar_len 128 --max_seq_len 1024 \
  --temperature 0 --pre_gen_pte artifacts --audio_path question.wav --prompt '<audio>'
```

For the C++ CLI, select the same bundle with `--decoder_model_version lfm3_omni`,
`--vision_encoder_path vision_encoder_qnn.pte`, and `--audio_encoder_path audio_encoder_qnn.pte`.
Unlike the Python wrapper, `--image_path` and `--audio_path` each take a text
file listing preprocessed raw tensor filenames, not a PNG or WAV. Omit the list
for an absent modality. To enable speech output, also pass `--depth_path depth.pte`,
`--embed_frame_path embed_frame.pte`, `--codec_path codec.pte`, and `--speech_output_path answer.wav`.
`--generation_mode audio` opens the answer with speech (text to speech); otherwise the model
picks text, speech, or interleaved text and speech. If an older export aborts with
`Depth logits contain non-finite values` on HTP, re-export only `depth.pte`.
The other `.pte` files stay the same.
Speech text slots, including the first prefill slot, use the policy exported in `depth.pte` from
`generation_config.json`: `do_sample`, `temperature`, `top_k`, `top_p`, `min_p`,
`repetition_penalty`, and `text_repetition_window`. An explicit
`export_speech_components.py --generation_config settings.json` replaces that file; it does not
infer settings from a pipeline. The replacement JSON must explicitly set `do_sample`,
`temperature`, `top_k`, and `repetition_penalty`. The checkpoint at revision
`21d75123f86c1f7ffb4bef1ea202710c4e7ebe67` has greedy text and penalty **1.0**, not 1.1.
Its generated-only text history defaults to 32 tokens; audio history is 64 nonterminal frames
per codebook, not full history. A window of zero disables that history. The audio top-k and
history window also come from the exported policy; the existing runtime
`--audio_temperature 0.4 --audio_repetition_penalty 1.2` arguments override the exported audio
values only when those flags are explicitly supplied. Omitting them preserves the serialized
values; an explicit `--audio_temperature 0` selects greedy codes. `--temperature` is not a
speech-text override.

These policies follow that revision's `modeling_lfm3_omni.py::_sample` and `_generate`.
An EOS in **any** codebook canonicalizes the entire frame to EOS, feeds its embedding back,
excludes it from codec output/history, and returns to text. A later `<|audio_start|>` can open
another speech segment; history is not reset on reentry. This is reference behavior, not a
codebook-zero-only stop rule. Frames of successive segments are currently concatenated for
codec decoding without an explicit segment boundary.

The codec replays overlapping windows with enough left context for all temporal layers and right context for iSTFT synthesis. Its valid-frame input excludes final padding from both synthesis and normalization. Re-export `depth.pte`, `embed_frame.pte` and `codec.pte` together; older component contracts are rejected at load.


Known limitations: LFM3 multimodal generation is single-turn and accepts one iteration per
invocation. Speech text sampling does not report sampling-time/logits statistics. The supported
sampling fields above are not a complete implementation of every HF generation option (for
example, beam search, stop strings, and custom processors are not implemented). Re-export
`depth.pte` to supply sampling metadata; missing/obsolete policy metadata is rejected. Sampling
uses dequantized uint16 text logits and float speech logits, with a C++ RNG rather than PyTorch's
RNG: identical seeds do not imply identical frame orders or samples. Long speech outputs
(about 9 s and more) have been reported to drop words on HTP. Policy tests alone do not establish
the root cause or fix that observation; full-model fp32/QDQ/HTP replay and ASR checks remain
necessary. Codec continuity tests against the static host decoder do not establish long-output
parity with the HF codec or continuity across speech reentry.
