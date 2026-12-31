# Qwen3-TTS CustomVoice

Export either 12 Hz CustomVoice checkpoint. This family supports preset voices,
not voice cloning, voice design, or instructions.

```sh
python -m executorch.extension.audio.export \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --backend xnnpack --out-dir qwen3-tts-0.6b
```

For 1.7B, use `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` at revision
`0c0e3051f131929182e2c023b9537f8b1c68adfe`. Use `--backend native` for ggml-cpu.
Ryan is the default voice. The default language tag `und` lets the model infer
the language. Eric and Dylan use their dialects in `zh` or `und`.

```sh
et_audio --model_dir=qwen3-tts-0.6b --text='Hello, world!' \
  --language=en --voice=ryan --seed=42 --output=hello.f32
```

The runtime outputs mono 24 kHz PCM. It samples by default using the checkpoint's
settings. Use `--temperature=0` for greedy decoding. `--max-seq-len` bounds
both prompt prefill and generation at export. `--max-text-length` includes
prompt tokens and requires at least 12. `--max-new-tokens` also bounds
generation, so long requests can stop before the end-of-speech token.
