import copy
import itertools
import unittest
from collections import Counter, defaultdict

import torch
from executorch.examples.models.llama.attention import AttentionMHA
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.lora import LoRALinear
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import Rope
from executorch.examples.models.llama.static_attention import (
    StaticAttention,
    StaticAttentionIOManager,
    StaticAttentionMask,
    StaticKCache,
    StaticKVCache,
    transform_attention_mha_to_static_attention,
)


class StaticAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_sliding_window_cache_and_mask(self):
        def test(style):
            cache_len = 16

            # Cache initialized to -128, mask to 64, integers from 0 are added to cache,
            # check the set of positive values in cache + mask.
            cache = StaticKCache(0, 0)
            cache_data = torch.full((1, cache_len, 1), -128, dtype=torch.int64)
            mask = StaticAttentionMask(
                1, cache_len, style=style, mask_val=64, dtype=torch.int64
            )
            for i in range(0, 3 * cache_len, 3):
                update = torch.tensor([i, i + 1, i + 2], dtype=torch.int64).view(
                    1, 3, 1
                )
                cache_data = cache.apply_update(
                    cache_data,
                    update,
                    i % cache_len,
                    style,
                )
                mask.unmask(3)
                unmasked_cache_data = cache_data.flatten() + mask.tensor.flatten()[:-1]
                self.assertEqual(
                    Counter([x for x in unmasked_cache_data.tolist() if x >= 0]),
                    Counter(list(range(i + 2, -1, -1))[:cache_len]),
                )

        test("shift_pointer")
        test("smart_mask")

    def test_without_cache(self):
        def test(
            use_qk_norm, qk_norm_before_rope, split_mha, adopt_hf_rope, use_conv2d
        ):
            torch.manual_seed(42)

            # Redundant or unsupported configurations.
            if not use_qk_norm and qk_norm_before_rope:
                return
            if not split_mha and use_conv2d:
                return

            config = ModelArgs(
                dim=64,
                n_heads=4,
                n_kv_heads=2,
                max_seq_len=8,
                use_qk_norm=use_qk_norm,
                qk_norm_before_rope=qk_norm_before_rope,
                attention_type="static" if split_mha else "static_mha",
            )
            layer_id = 0
            rope = Rope(config)
            attn_mha = AttentionMHA(config, layer_id, rope).eval()
            if use_qk_norm:
                with torch.no_grad():
                    attn_mha.q_norm_fn.weight.copy_(
                        torch.rand(config.head_dim) * 0.2 + 0.9
                    )
                    attn_mha.k_norm_fn.weight.copy_(
                        torch.rand(config.head_dim) * 0.2 + 0.9
                    )
            static_attn = StaticAttention.from_attention_mha(
                attn_mha, split_mha=split_mha
            ).eval()
            if adopt_hf_rope:
                static_attn.adopt_hf_rope()
            if use_conv2d:
                static_attn.linear_to_conv2d()

            x = torch.rand(1, config.max_seq_len, config.dim)
            freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
            expected, _ = attn_mha(x, freqs_cos, freqs_sin)

            if adopt_hf_rope:
                config.use_hf_rope = True
                rope = Rope(config)
                freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
            mask = torch.triu(
                torch.full((1, config.max_seq_len, config.max_seq_len), float("-inf")),
                diagonal=1,
            )
            y, _ = static_attn(
                x,
                freqs_cos,
                freqs_sin,
                masks={0: mask},
            )
            self.assertTrue(
                torch.isclose(y, expected, rtol=1e-3).all(),
                f"Failed for use_qk_norm={use_qk_norm}, "
                f"qk_norm_before_rope={qk_norm_before_rope}, "
                f"split_mha={split_mha}, "
                f"adopt_hf_rope={adopt_hf_rope}, "
                f"use_conv2d={use_conv2d}",
            )

        for args in itertools.product([False, True], repeat=5):
            test(*args)

    def test_output_gate_and_norm(self):
        def test(
            use_attn_o_norm, use_attn_o_gate, split_mha, adopt_hf_rope, use_conv2d
        ):
            torch.manual_seed(42)
            if not (use_attn_o_norm or use_attn_o_gate):
                return
            if not split_mha and use_conv2d:
                return

            config = ModelArgs(
                dim=64,
                n_heads=4,
                n_kv_heads=2,
                max_seq_len=8,
                use_qk_norm=True,
                qk_norm_before_rope=True,
                qk_norm_affine=False,
                scale_query_by=3.87,
                use_attn_o_norm=use_attn_o_norm,
                use_attn_o_gate=use_attn_o_gate,
                attention_type="static" if split_mha else "static_mha",
            )
            rope = Rope(config)
            attn_mha = AttentionMHA(config, 0, rope).eval()
            static_attn = StaticAttention.from_attention_mha(
                attn_mha, split_mha=split_mha
            ).eval()
            if adopt_hf_rope:
                static_attn.adopt_hf_rope()
            if use_conv2d:
                static_attn.linear_to_conv2d()

            x = torch.rand(1, config.max_seq_len, config.dim)
            freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
            expected, _ = attn_mha(x, freqs_cos, freqs_sin)

            if adopt_hf_rope:
                config.use_hf_rope = True
                rope = Rope(config)
                freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
            mask = torch.triu(
                torch.full((1, config.max_seq_len, config.max_seq_len), float("-inf")),
                diagonal=1,
            )
            y, _ = static_attn(x, freqs_cos, freqs_sin, masks={0: mask})
            self.assertTrue(
                torch.isclose(y, expected, rtol=1e-3, atol=1e-5).all(),
                f"Failed for use_attn_o_norm={use_attn_o_norm}, "
                f"use_attn_o_gate={use_attn_o_gate}, split_mha={split_mha}, "
                f"adopt_hf_rope={adopt_hf_rope}, use_conv2d={use_conv2d}",
            )

        for args in itertools.product([False, True], repeat=5):
            test(*args)

    def test_output_transforms_reexport_at_other_length(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=8,
            use_qk_norm=True,
            qk_norm_before_rope=True,
            qk_norm_affine=False,
            use_attn_o_norm=True,
            use_attn_o_gate=True,
            attention_type="static",
        )
        rope = Rope(config)
        static_attn = StaticAttention.from_attention_mha(
            AttentionMHA(config, 0, rope).eval(), split_mha=True
        ).eval()
        static_attn.linear_to_conv2d()

        def inputs(seq_len):
            freqs_cos, freqs_sin = rope.get_freqs(None, seq_len)
            mask = torch.triu(
                torch.full((1, seq_len, seq_len), float("-inf")), diagonal=1
            )
            x = torch.rand(1, seq_len, config.dim)
            return (x, freqs_cos, freqs_sin), {"masks": {0: mask}}

        args, kwargs = inputs(config.max_seq_len)
        gm = torch.export.export(static_attn, args, kwargs).module()
        args, kwargs = inputs(1)
        ep = torch.export.export(gm, args, kwargs, strict=True)
        self.assertTrue(
            torch.allclose(
                ep.module()(*args, **kwargs)[0],
                static_attn(*args, **kwargs)[0],
                atol=1e-5,
            )
        )

    def test_with_cache(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=24,
        )
        layer_id = 0
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id, rope).eval()
        static_attn = StaticAttention.from_attention_mha(attn_mha).eval()
        static_attn.adopt_hf_rope()

        x = torch.rand(1, config.max_seq_len, config.dim)
        freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
        expected, _ = attn_mha(x, freqs_cos, freqs_sin)

        n_chunks = 3
        chunk_len = config.max_seq_len // n_chunks
        cache_len = config.max_seq_len - chunk_len

        config.use_hf_rope = True
        hf_rope = Rope(config)
        hf_freqs_cos, hf_freqs_sin = hf_rope.get_freqs(None, config.max_seq_len)

        def test_with_style(style):
            mask = StaticAttentionMask(chunk_len, cache_len, style=style)
            mask.tensor[:, :, cache_len:] = torch.triu(
                torch.full((1, chunk_len, chunk_len), float("-inf")),
                diagonal=1,
            )
            k_caches = {
                StaticKVCache.calculate_cache_key(layer_id, i): torch.zeros(
                    1, cache_len, config.head_dim
                )
                for i in range(config.n_kv_heads)
            }
            v_caches = {
                StaticKVCache.calculate_cache_key(layer_id, i): torch.zeros(
                    1, cache_len, config.head_dim
                )
                for i in range(config.n_kv_heads)
            }
            ys = []
            for i in range(n_chunks):
                y_i, attn_update = static_attn(
                    x[:, i * chunk_len : (i + 1) * chunk_len, :],
                    hf_freqs_cos[i * chunk_len : (i + 1) * chunk_len],
                    hf_freqs_sin[i * chunk_len : (i + 1) * chunk_len],
                    masks={cache_len: mask.tensor},
                    in_cache_state=(k_caches, v_caches),
                    out_cache_state=({}, {}),
                )
                ys.append(y_i)
                mask.unmask(chunk_len)
                k_cache_updates, v_cache_updates = attn_update["out_cache_state"]

                if i < n_chunks - 1:
                    for cache_id, update in k_cache_updates.items():
                        k_caches[cache_id] = StaticKVCache.apply_update(
                            k_caches[cache_id], update, pos=chunk_len * i, style=style
                        )
                    for cache_id, update in v_cache_updates.items():
                        v_caches[cache_id] = StaticKVCache.apply_update(
                            v_caches[cache_id], update, pos=chunk_len * i, style=style
                        )

            y = torch.cat(ys, dim=1)
            self.assertTrue(torch.isclose(y, expected, rtol=1e-3).all())

        test_with_style("shift_pointer")
        test_with_style("smart_mask")

    def _get_test_transformers(self, config, attention_type="static", use_conv2d=False):
        mha_transformer = construct_transformer(config).eval()

        static_transformer = transform_attention_mha_to_static_attention(
            mha_transformer,
            split_mha=(attention_type == "static"),
            inplace=False,
            use_conv2d=use_conv2d,
            use_hf_rope=True,
        ).eval()

        config = copy.copy(config)
        config.attention_type = attention_type
        config.use_hf_rope = True

        return mha_transformer, static_transformer, config

    def test_within_transformer(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=24,
            n_layers=4,
            vocab_size=128,
        )
        batch_size = 3
        x = torch.randint(config.vocab_size, (batch_size, config.max_seq_len))
        n_chunks = 3
        chunk_len = config.max_seq_len // n_chunks
        cache_len = config.max_seq_len - chunk_len

        def test(style, attention_type):
            mha_transformer, static_transformer, static_config = (
                self._get_test_transformers(
                    config,
                    attention_type,
                )
            )
            expected = mha_transformer(x)

            mgr = StaticAttentionIOManager(
                static_config, chunk_len, cache_len, style=style, batch_size=batch_size
            )
            ys = []
            for i in range(n_chunks):
                y_i = mgr.prefill(
                    static_transformer,
                    x[:, i * chunk_len : (i + 1) * chunk_len],
                )
                ys.append(y_i)

            self.assertTrue(
                torch.isclose(
                    ys[-1].flatten(), expected.flatten(), rtol=1e-3, atol=1e-5
                ).all()
            )

        for args in itertools.product(
            ["shift_pointer", "smart_mask"], ["static", "static_mha"]
        ):
            test(*args)

    def test_sliding_window_chunked_prefill(self):
        prompt_len = 24
        global_cache_len = 32

        def sliding_window_mask(window):
            causal = torch.tril(torch.ones(prompt_len, prompt_len, dtype=torch.bool))
            return causal & torch.triu(
                torch.ones(prompt_len, prompt_len, dtype=torch.bool),
                diagonal=-(window - 1),
            )

        def test(window, chunk_len, style):
            config = ModelArgs(
                dim=64,
                n_heads=4,
                n_kv_heads=2,
                max_seq_len=prompt_len,
                max_context_len=global_cache_len + prompt_len,
                n_layers=2,
                vocab_size=128,
                generate_full_logits=True,
            )
            mha_transformer, static_transformer, static_config = (
                self._get_test_transformers(config)
            )
            # Layer 0 is the local (sliding-window) layer, layer 1 is global.
            mha_transformer.layers[0].attention.mask[:prompt_len, :prompt_len] = (
                sliding_window_mask(window)
            )
            x = torch.randint(config.vocab_size, (1, prompt_len))
            expected = mha_transformer(x)

            cache_lens = [window, global_cache_len]
            single_chunk = StaticAttentionIOManager(
                static_config, prompt_len, cache_lens, style=style
            ).prefill(static_transformer, x)
            chunked = StaticAttentionIOManager(
                static_config, chunk_len, cache_lens, style=style
            ).prefill(static_transformer, x)

            msg = f"window={window}, chunk_len={chunk_len}, style={style}"
            # atol covers logits that land near zero, where a pure relative tolerance
            # is meaningless -- float noise here is ~1e-7 while a genuine windowing
            # regression moves logits by ~1e-1.
            self.assertTrue(
                torch.isclose(chunked, single_chunk, rtol=1e-3, atol=1e-5).all(), msg
            )
            self.assertTrue(
                torch.isclose(chunked, expected, rtol=1e-3, atol=1e-5).all(), msg
            )

        for style in ("shift_pointer", "smart_mask"):
            test(window=4, chunk_len=8, style=style)  # chunk longer than the window
            test(window=12, chunk_len=6, style=style)  # chunk shorter than the window

    def test_sliding_window_cache_ring(self):
        """A cache smaller than the sequence keeps the newest cache_len tokens.

        `pos` is the absolute position of the update, so it exceeds cache_len as soon
        as the window has been filled once, and an update can be longer than the cache.
        """

        def test(style, chunk_len):
            cache_len = 8
            n_chunks = 5
            cache = torch.full((1, cache_len, 1), -1, dtype=torch.int64)
            for i in range(n_chunks):
                pos = i * chunk_len
                tokens = torch.arange(pos, pos + chunk_len, dtype=torch.int64).view(
                    1, chunk_len, 1
                )
                cache = StaticKVCache.apply_update(cache, tokens, pos, style)

            total = n_chunks * chunk_len
            expected = set(range(max(0, total - cache_len), total))
            self.assertEqual(
                set(cache.flatten().tolist()),
                expected,
                f"style={style}, chunk_len={chunk_len}",
            )

        for style in ("shift_pointer", "smart_mask"):
            test(style, chunk_len=2)  # update shorter than the cache
            test(style, chunk_len=8)  # update exactly the cache length
            test(style, chunk_len=12)  # update longer than the cache

    def test_lookahead_decode(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=128,
            n_layers=4,
            vocab_size=128,
            generate_full_logits=True,
        )
        _, static_transformer, static_config = self._get_test_transformers(config)

        input_len = 32
        cache_len = static_config.max_seq_len - input_len
        prefill_input = torch.randint(static_config.vocab_size, (input_len,))
        ref_mgr = StaticAttentionIOManager(static_config, input_len, cache_len)
        lookahead_mgr = StaticAttentionIOManager(static_config, input_len, cache_len)

        next_tok = (
            ref_mgr.prefill(static_transformer, prefill_input.tolist())[0][-1]
            .argmax()
            .item()
        )
        ref_output = ref_mgr.decode(static_transformer, next_tok, 50)

        ngram_size = 3
        window_size = 8
        n_verifications = 8
        ngram_caches = defaultdict(
            lambda: StaticAttentionIOManager.NGramCache(n_verifications)
        )
        for _ in range(2):  # run twice, first run will populates the cache
            lookahead_mgr.reset()
            next_tok = (
                lookahead_mgr.prefill(static_transformer, prefill_input.tolist())[0][-1]
                .argmax()
                .item()
            )
            lookahead_output = lookahead_mgr.lookahead_decode(
                static_transformer,
                next_tok,
                50,
                ngram_size=ngram_size,
                window_size=window_size,
                n_verifications=n_verifications,
                ngram_caches=ngram_caches,
            )
            self.assertEqual(lookahead_output[: len(ref_output)], ref_output)

    def test_batched_export_with_backprop(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=128,
            n_layers=4,
            vocab_size=128,
            generate_full_logits=True,
        )
        _, static_transformer, static_config = self._get_test_transformers(config)
        batch_size = 4
        input_len = 32
        cache_len = static_config.max_seq_len - input_len
        mgr = StaticAttentionIOManager(
            static_config, input_len, cache_len, batch_size=batch_size
        )
        example_inputs = (
            torch.zeros(batch_size, input_len, dtype=torch.long),
            {
                "masks": mgr.masks,
                "freqs_cos_override": mgr.freqs_cos[:input_len],
                "freqs_sin_override": mgr.freqs_sin[:input_len],
                "in_cache_state": (mgr.k_caches, mgr.v_caches),
            },
        )
        batched_gm = torch.export.export(static_transformer, example_inputs).module()

        # Test backprop
        for _ in range(10):
            x = torch.randint(config.vocab_size, (batch_size, input_len))
            y = mgr.prefill(batched_gm, x)
            loss = torch.nn.functional.cross_entropy(
                y, torch.rand(batch_size, input_len, config.vocab_size)
            )
            loss.backward()
            mgr.reset()

        # Test loading state dict into a non batched graph for inference
        mgr = StaticAttentionIOManager(
            static_config, input_len, cache_len, batch_size=1
        )
        example_inputs = (
            torch.zeros(1, input_len, dtype=torch.long),
            {
                "masks": mgr.masks,
                "freqs_cos_override": mgr.freqs_cos[:input_len],
                "freqs_sin_override": mgr.freqs_sin[:input_len],
                "in_cache_state": (mgr.k_caches, mgr.v_caches),
            },
        )
        non_batched_gm = torch.export.export(
            static_transformer, example_inputs
        ).module()
        non_batched_gm.load_state_dict(batched_gm.state_dict())

    def test_lora_split_mha_raises(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=8,
            r=4,
            lora_alpha=8,
            target_modules=["q_proj"],
        )
        layer_id = 0
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id, rope)
        with self.assertRaises(ValueError):
            StaticAttention.from_attention_mha(attn_mha, split_mha=True)

    def test_lora_without_cache(self):
        torch.manual_seed(42)
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=8,
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        layer_id = 0
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id, rope).eval()

        self.assertIsInstance(attn_mha.wq, LoRALinear)
        self.assertIsInstance(attn_mha.wk, LoRALinear)
        self.assertIsInstance(attn_mha.wv, LoRALinear)
        self.assertIsInstance(attn_mha.wo, LoRALinear)

        static_attn = StaticAttention.from_attention_mha(
            attn_mha, split_mha=False
        ).eval()

        self.assertIsInstance(static_attn.wqs[0], LoRALinear)
        self.assertIsInstance(static_attn.wks[0], LoRALinear)
        self.assertIsInstance(static_attn.wvs[0], LoRALinear)
        self.assertIsInstance(static_attn.wo, LoRALinear)

        x = torch.rand(1, config.max_seq_len, config.dim)
        freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
        expected, _ = attn_mha(x, freqs_cos, freqs_sin)

        mask = torch.triu(
            torch.full((1, config.max_seq_len, config.max_seq_len), float("-inf")),
            diagonal=1,
        )
        y, _ = static_attn(x, freqs_cos, freqs_sin, masks={0: mask})
        self.assertTrue(torch.isclose(y, expected, rtol=1e-3).all())

    def test_lora_partial_projections(self):
        torch.manual_seed(42)
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=8,
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
        )
        layer_id = 0
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id, rope).eval()

        self.assertIsInstance(attn_mha.wq, LoRALinear)
        self.assertIsInstance(attn_mha.wk, torch.nn.Linear)
        self.assertIsInstance(attn_mha.wv, LoRALinear)
        self.assertIsInstance(attn_mha.wo, torch.nn.Linear)

        static_attn = StaticAttention.from_attention_mha(
            attn_mha, split_mha=False
        ).eval()

        self.assertIsInstance(static_attn.wqs[0], LoRALinear)
        self.assertIsInstance(static_attn.wks[0], torch.nn.Linear)
        self.assertIsInstance(static_attn.wvs[0], LoRALinear)
        self.assertIsInstance(static_attn.wo, torch.nn.Linear)

        x = torch.rand(1, config.max_seq_len, config.dim)
        freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
        expected, _ = attn_mha(x, freqs_cos, freqs_sin)

        mask = torch.triu(
            torch.full((1, config.max_seq_len, config.max_seq_len), float("-inf")),
            diagonal=1,
        )
        y, _ = static_attn(x, freqs_cos, freqs_sin, masks={0: mask})
        self.assertTrue(torch.isclose(y, expected, rtol=1e-3).all())

    def test_no_rope_layer_interval(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_batch_size=1,
            max_context_len=32,
            max_seq_len=8,
            n_layers=8,
            no_rope_layer_interval=4,
        )
        rope = Rope(config)

        expected = [True, True, True, False, True, True, True, False]

        for layer_id, expected_use_rope in enumerate(expected):
            attn_mha = AttentionMHA(config, layer_id=layer_id, rope=rope)
            self.assertEqual(
                attn_mha.use_rope,
                expected_use_rope,
                f"Unexpected RoPE setting for layer {layer_id}",
            )

    def test_invalid_no_rope_layer_interval(self):
        invalid_values = [0, -1, 2.5, True, False]

        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError,
                    "no_rope_layer_interval must be a positive integer",
                ):
                    ModelArgs(no_rope_layer_interval=value)

    def test_valid_no_rope_layer_interval(self):
        for value in [None, 1, 4]:
            with self.subTest(value=value):
                config = ModelArgs(no_rope_layer_interval=value)
                self.assertEqual(config.no_rope_layer_interval, value)

    def test_no_rope_layer_interval_preserved_in_static_attention(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_batch_size=1,
            max_context_len=32,
            max_seq_len=8,
            n_layers=8,
            no_rope_layer_interval=4,
        )
        rope = Rope(config)

        for layer_id, expected_use_rope in enumerate(
            [True, True, True, False, True, True, True, False]
        ):
            attn_mha = AttentionMHA(config, layer_id=layer_id, rope=rope)
            static_attn = StaticAttention.from_attention_mha(attn_mha)

            self.assertEqual(attn_mha.use_rope, expected_use_rope)
            self.assertEqual(static_attn.use_rope, expected_use_rope)

    def test_no_rope_layer_interval_direct_static_attention(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_batch_size=1,
            max_context_len=32,
            max_seq_len=8,
            n_layers=8,
            no_rope_layer_interval=4,
        )
        rope = Rope(config)

        for layer_id, expected_use_rope in enumerate(
            [True, True, True, False, True, True, True, False]
        ):
            static_attn = StaticAttention(config, layer_id=layer_id, rope=rope)

            self.assertEqual(
                static_attn.use_rope,
                expected_use_rope,
                f"Unexpected RoPE setting for layer {layer_id}",
            )

    def test_no_rope_layer_interval_skips_rope(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_batch_size=1,
            max_context_len=32,
            max_seq_len=8,
            n_layers=8,
            no_rope_layer_interval=4,
        )
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id=3, rope=rope).eval()

        x = torch.rand(1, config.max_seq_len, config.dim)
        freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)

        q = attn_mha.wq(x).view(1, config.max_seq_len, config.n_heads, config.head_dim)
        k = attn_mha.wk(x).view(
            1, config.max_seq_len, config.n_kv_heads, config.head_dim
        )

        prepared_q, prepared_k, _ = attn_mha._prepare_qkv(
            q,
            x,
            1,
            config.max_seq_len,
            freqs_cos,
            freqs_sin,
        )

        expected_q = q.transpose(1, 2)
        expected_k = k.transpose(1, 2)

        self.assertTrue(torch.equal(prepared_q, expected_q))
        self.assertTrue(torch.equal(prepared_k, expected_k))

    def test_no_rope_layer_interval_static_attention_forward(self):
        for split_mha in (True, False):
            with self.subTest(split_mha=split_mha):
                config = ModelArgs(
                    dim=64,
                    n_heads=4,
                    n_kv_heads=2,
                    head_dim=16,
                    max_batch_size=1,
                    max_context_len=32,
                    max_seq_len=8,
                    n_layers=4,
                    no_rope_layer_interval=2,
                )
                rope = Rope(config)
                attn_mha = AttentionMHA(config, layer_id=1, rope=rope).eval()
                static_attn = StaticAttention.from_attention_mha(
                    attn_mha, split_mha=split_mha
                ).eval()

                self.assertFalse(attn_mha.use_rope)
                self.assertFalse(static_attn.use_rope)

                x = torch.rand(1, config.max_seq_len, config.dim)
                freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)

                mask = torch.triu(
                    torch.full(
                        (1, config.max_seq_len, config.max_seq_len),
                        float("-inf"),
                    ),
                    diagonal=1,
                )

                # Verify the forward pass with RoPE disabled.
                expected_without_rope, _ = attn_mha(x, freqs_cos, freqs_sin)
                output_without_rope, _ = static_attn(
                    x, freqs_cos, freqs_sin, masks={0: mask}
                )

                self.assertTrue(
                    torch.isclose(
                        output_without_rope,
                        expected_without_rope,
                        rtol=1e-3,
                    ).all()
                )

                # Enable RoPE in both implementations and compare again.
                attn_mha.use_rope = True
                static_attn.use_rope = True

                expected_with_rope, _ = attn_mha(x, freqs_cos, freqs_sin)
                output_with_rope, _ = static_attn(
                    x, freqs_cos, freqs_sin, masks={0: mask}
                )

                self.assertTrue(
                    torch.isclose(
                        output_with_rope,
                        expected_with_rope,
                        rtol=1e-3,
                    ).all()
                )

                # Confirm that enabling RoPE changes the attention output.
                self.assertFalse(torch.allclose(output_without_rope, output_with_rope))

    # --- YOCO tests ---

    def _make_yoco_args(self, n_layers=4, num_kv_shared_layers=2):
        return ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_batch_size=1,
            max_context_len=32,
            max_seq_len=8,
            enable_dynamic_shape=True,
            n_layers=n_layers,
            num_kv_shared_layers=num_kv_shared_layers,
        )

    def test_yoco_shared_layer_no_wk_wv(self):
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id=2, rope=rope)
        static_attn = StaticAttention.from_attention_mha(attn_mha, split_mha=False)

        self.assertTrue(static_attn.is_kv_shared_layer)
        self.assertEqual(len(static_attn.wks), 0)
        self.assertEqual(len(static_attn.wvs), 0)
        self.assertEqual(len(static_attn.k_caches), 0)
        self.assertEqual(len(static_attn.v_caches), 0)
        self.assertEqual(len(static_attn.wqs), 1)
        self.assertIsNotNone(static_attn.wo)

    def test_yoco_donor_layer_has_wk_wv(self):
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id=1, rope=rope)
        static_attn = StaticAttention.from_attention_mha(attn_mha, split_mha=False)

        self.assertFalse(static_attn.is_kv_shared_layer)
        self.assertEqual(len(static_attn.wks), 1)
        self.assertEqual(len(static_attn.wvs), 1)
        self.assertEqual(len(static_attn.k_caches), 1)
        self.assertEqual(len(static_attn.v_caches), 1)

    def test_yoco_shared_layer_forward_with_shared_kv(self):
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id=2, rope=rope)
        static_attn = StaticAttention.from_attention_mha(
            attn_mha, split_mha=False
        ).eval()

        x = torch.rand(1, config.max_seq_len, config.dim)
        freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
        shared_kv = (
            torch.randn(1, config.n_kv_heads, config.max_seq_len, config.head_dim),
            torch.randn(1, config.n_kv_heads, config.max_seq_len, config.head_dim),
        )
        mask = torch.triu(
            torch.full((1, config.max_seq_len, config.max_seq_len), float("-inf")),
            diagonal=1,
        )

        y, update = static_attn(
            x, freqs_cos, freqs_sin, masks={0: mask}, shared_kv=shared_kv
        )

        self.assertEqual(y.shape, (1, config.max_seq_len, config.dim))
        self.assertIsNone(update["out_cache_state"])

    def test_yoco_shared_layer_skips_rope(self):
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        config.no_rope_layer_interval = 2
        rope = Rope(config)

        attn_mha = AttentionMHA(config, layer_id=2, rope=rope).eval()
        self.assertFalse(AttentionMHA(config, layer_id=1, rope=rope).use_rope)
        self.assertFalse(attn_mha.use_rope)

        rope_attn_mha = AttentionMHA(config, layer_id=0, rope=rope).eval()
        self.assertTrue(rope_attn_mha.use_rope)

        x = torch.rand(1, config.max_seq_len, config.dim)
        q = attn_mha.wq(x).view(1, config.max_seq_len, config.n_heads, config.head_dim)
        freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)

        shared_kv = (
            torch.randn(
                1,
                config.n_kv_heads,
                config.max_seq_len,
                config.head_dim,
            ),
            torch.randn(
                1,
                config.n_kv_heads,
                config.max_seq_len,
                config.head_dim,
            ),
        )

        prepared_q, prepared_k, prepared_v = attn_mha._prepare_qkv_shared(
            q, shared_kv, freqs_cos, freqs_sin
        )

        expected_q = q.transpose(1, 2)

        self.assertTrue(torch.equal(prepared_q, expected_q))
        self.assertTrue(torch.equal(prepared_k, shared_kv[0]))
        self.assertTrue(torch.equal(prepared_v, shared_kv[1]))

    def test_no_rope_layer_interval_direct_static_attention_yoco(self):
        config = ModelArgs(
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            max_batch_size=1,
            max_context_len=32,
            max_seq_len=8,
            n_layers=4,
            num_kv_shared_layers=2,
            no_rope_layer_interval=2,
        )
        rope = Rope(config)

        expected_use_rope = [True, False, False, False]

        for layer_id, expected in enumerate(expected_use_rope):
            with self.subTest(layer_id=layer_id):
                static_attn = StaticAttention(config, layer_id=layer_id, rope=rope)
                self.assertEqual(static_attn.use_rope, expected)

    def test_yoco_lora_with_shared_layer(self):
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        config.r = 4
        config.lora_alpha = 8
        config.target_modules = ["q_proj", "o_proj"]

        rope = Rope(config)
        attn_mha = AttentionMHA(config, layer_id=2, rope=rope)

        self.assertIsInstance(attn_mha.wq, LoRALinear)
        self.assertIsNone(attn_mha.wk)
        self.assertIsNone(attn_mha.wv)

        static_attn = StaticAttention.from_attention_mha(attn_mha, split_mha=False)

        self.assertIsInstance(static_attn.wqs[0], LoRALinear)
        self.assertIsInstance(static_attn.wo, LoRALinear)
        self.assertEqual(len(static_attn.wks), 0)
        self.assertEqual(len(static_attn.wvs), 0)

    def test_yoco_static_vs_mha_numerics(self):
        torch.manual_seed(42)
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        rope = Rope(config)

        # Donor layer (layer_id=1, not shared)
        attn_mha = AttentionMHA(config, layer_id=1, rope=rope).eval()
        static_attn = StaticAttention.from_attention_mha(
            attn_mha, split_mha=False
        ).eval()

        x = torch.rand(1, config.max_seq_len, config.dim)
        freqs_cos, freqs_sin = rope.get_freqs(None, config.max_seq_len)
        expected, _ = attn_mha(x, freqs_cos, freqs_sin)

        mask = torch.triu(
            torch.full((1, config.max_seq_len, config.max_seq_len), float("-inf")),
            diagonal=1,
        )
        y, _ = static_attn(x, freqs_cos, freqs_sin, masks={0: mask})

        self.assertTrue(
            torch.isclose(y, expected, rtol=1e-3).all(),
            "YOCO donor layer: StaticAttention vs AttentionMHA mismatch",
        )

    def test_yoco_io_manager_skips_shared_caches(self):
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        rope = Rope(config)

        layers = []
        for layer_id in range(4):
            attn_mha = AttentionMHA(config, layer_id=layer_id, rope=rope)
            static_attn = StaticAttention.from_attention_mha(attn_mha, split_mha=False)
            layers.append(static_attn)

        model = torch.nn.Sequential(*layers)
        io_mgr = StaticAttentionIOManager(
            model,
            input_len=config.max_seq_len,
            cache_lens=[config.max_context_len] * 4,
        )

        # Donor layers (0, 1) should have cache entries
        for layer_id in range(2):
            cache_key = StaticKVCache.calculate_cache_key(layer_id, 0)
            self.assertIn(cache_key, io_mgr.k_caches)
            self.assertIn(cache_key, io_mgr.v_caches)

        # Shared layers (2, 3) should NOT have cache entries
        for layer_id in range(2, 4):
            cache_key = StaticKVCache.calculate_cache_key(layer_id, 0)
            self.assertNotIn(cache_key, io_mgr.k_caches)
            self.assertNotIn(cache_key, io_mgr.v_caches)

    def test_yoco_from_config_skips_shared_caches(self):
        config = self._make_yoco_args(n_layers=4, num_kv_shared_layers=2)
        config.attention_type = "static_mha"
        io_mgr = StaticAttentionIOManager(
            config,
            input_len=config.max_seq_len,
            cache_lens=[config.max_context_len] * 4,
        )

        # Donor layers (0, 1) should have cache entries
        for layer_id in range(2):
            cache_key = StaticKVCache.calculate_cache_key(layer_id, 0)
            self.assertIn(cache_key, io_mgr.k_caches)
            self.assertIn(cache_key, io_mgr.v_caches)

        # Shared layers (2, 3) should NOT have cache entries
        for layer_id in range(2, 4):
            cache_key = StaticKVCache.calculate_cache_key(layer_id, 0)
            self.assertNotIn(cache_key, io_mgr.k_caches)
            self.assertNotIn(cache_key, io_mgr.v_caches)
