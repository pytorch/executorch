# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stock HF oracles independent of specialization and runner state repair."""

import copy
import unittest
from unittest.mock import patch

import torch
import torch.utils._pytree as pytree
from executorch.extension.llm.export import hf_static

try:
    from transformers import (
        DynamicCache,
        Gemma3ForCausalLM,
        Gemma3TextConfig,
        GenerationConfig,
        MistralConfig,
        MistralForCausalLM,
    )
    from transformers.exporters import DynamoConfig, DynamoExporter
except ImportError:
    DynamoExporter = None


CONTEXT = 32
WINDOW = 6
TOKENS = [5, 17, 42, 9, 77, 3, 64, 33, 21, 8, 99, 11, 27, 41, 62, 15]
SMALL = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "max_position_embeddings": CONTEXT,
    "sliding_window": WINDOW,
}


def _mistral():
    return MistralForCausalLM(MistralConfig(**SMALL, eos_token_id=None)).eval()


def _gemma3():
    return Gemma3ForCausalLM(
        Gemma3TextConfig(**dict(SMALL, num_hidden_layers=6), head_dim=16)
    ).eval()


class _StockOracle:
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = cls.make_model()
        sample = torch.tensor([[3, 4, 5, 6]])
        with torch.no_grad():
            cls.captured = (
                DynamoExporter()
                .export_for_generation(
                    copy.deepcopy(cls.model),
                    {"input_ids": sample, "attention_mask": torch.ones_like(sample)},
                    DynamoConfig(dynamic=True),
                    generation_config=GenerationConfig(
                        do_sample=False,
                        cache_implementation="static",
                        max_cache_len=CONTEXT,
                    ),
                    multi_token_decode=True,
                )
                .components["decode"]
                .program
            )

    def _program(self, q, sliding="full", attention=None, key_layout="hf"):
        program = hf_static.specialize(
            self.captured, q, CONTEXT, config=self.model.config, sliding=sliding
        )
        layers = hf_static._cache_attention(program.graph)
        self.assertEqual(len(layers), self.model.config.num_hidden_layers)
        for sdpa, k_write, v_write in layers:
            self.assertEqual(tuple(sdpa.args[0].meta["val"].shape), (1, 4, q, 16))
            for write in (k_write, v_write):
                self.assertEqual(tuple(write.args[3].meta["val"].shape), (1, 2, q, 16))
        if attention is not None:
            program = hf_static.to_hf_static(
                program, attention=attention, key_layout=key_layout
            )
        return program

    def _mask_windows(self):
        kinds = getattr(self.model.config, "layer_types", None)
        if kinds is None:
            return {"attention_mask": WINDOW}
        return {
            f"attention_mask_{kind}": WINDOW if kind == "sliding_attention" else None
            for kind in kinds
        }

    @torch.no_grad()
    def _assert_step(self, program, start, q, valid, sliding, key_layout):  # noqa: C901
        # With no config, DynamicCache retains every logical K/V entry. The
        # unmodified model still applies its configured sliding attention mask.
        oracle_cache = DynamicCache()
        if start:
            self.model(
                input_ids=torch.tensor([TOKENS[:start]]),
                cache=oracle_cache,
                use_cache=True,
            )
        names = [
            s.arg.name
            for s in program.graph_signature.input_specs
            if s.kind.name == "USER_INPUT"
        ]
        templates = pytree.tree_leaves(program.example_inputs)
        self.assertEqual(len(names), len(templates))
        positions = torch.arange(start, start + q)
        ids = TOKENS[start : start + valid]
        inputs = []
        state_index = 0
        mask_windows = self._mask_windows()
        for name, template in zip(names, templates):
            if name == "input_ids":
                inputs.append(torch.tensor([ids + [ids[-1]] * (q - valid)]))
            elif name == "position_ids":
                inputs.append(positions[None])
            elif name.startswith("attention_mask"):
                self.assertIn(name, mask_windows)
                slots = torch.arange(template.shape[-1])
                mask = slots[None] <= positions[:, None]
                window = mask_windows[name]
                if window is not None and sliding == "full":
                    mask &= positions[:, None] - slots[None] < window
                mask[valid:] = False
                inputs.append(mask[None, None])
            else:
                self.assertTrue(name.startswith(hf_static.CACHE_PREFIXES))
                layer, part = divmod(state_index, 3)
                value = torch.zeros_like(template)
                if part == 2:
                    value.fill_(start)
                elif start:
                    source = (
                        oracle_cache.layers[layer].keys
                        if part == 0
                        else oracle_cache.layers[layer].values
                    )
                    if part == 0 and key_layout == "transposed":
                        source = source.transpose(2, 3)
                    axis = 3 if part == 0 and key_layout == "transposed" else 2
                    count = min(start, value.shape[axis])
                    value.narrow(axis, 0, count).copy_(
                        source.narrow(axis, start - count, count)
                    )
                inputs.append(value)
                state_index += 1
        self.assertEqual(state_index, 3 * self.model.config.num_hidden_layers)
        outputs = hf_static.flat_call(program)(*inputs)
        self.assertEqual(len(outputs), 1 + state_index)
        expected = self.model(
            input_ids=torch.tensor([ids]),
            position_ids=torch.arange(start, start + valid)[None],
            cache=oracle_cache,
            use_cache=True,
        )
        self.assertEqual(tuple(outputs[0].shape), (1, q, SMALL["vocab_size"]))
        torch.testing.assert_close(outputs[0][:, :valid], expected.logits)
        raw_state = inputs[-state_index:]
        for layer, reference in enumerate(oracle_cache.layers):
            for part, source in enumerate((reference.keys, reference.values)):
                got = outputs[1 + 3 * layer + part]
                if part == 0 and key_layout == "transposed":
                    got = got.transpose(2, 3)
                end = start + valid
                count = min(end, got.shape[2])
                torch.testing.assert_close(
                    got[:, :, :count],
                    source[:, :, end - count : end],
                    msg=f"layer {layer}, {'keys' if part == 0 else 'values'}",
                )
            # Check the raw graph protocol, including padded steps, before any
            # runner can replace q with the real token count or reset counters.
            self.assertEqual(outputs[1 + 3 * layer + 2].item(), start + q)
            self.assertEqual(raw_state[3 * layer + 2].item(), start + q)

    def _assert_cases(self, program, q, sliding, key_layout="hf"):
        cases = [(start, q) for start in (0, 3, 5, 8)]
        if q == 4:
            cases.extend(((0, 3), (8, 3)))
        for start, valid in cases:
            with self.subTest(q=q, start=start, valid=valid):
                self._assert_step(program, start, q, valid, sliding, key_layout)

    def test_specialization_against_stock_model(self):
        for q in (1, 4):
            self._assert_cases(self._program(q), q, "full")

    def test_window_rewrites_against_stock_model(self):
        for attention in ("split", "concat"):
            for q in (1, 4):
                with self.subTest(attention=attention):
                    self._assert_cases(
                        self._program(q, "window", attention), q, "window"
                    )

    def test_full_transposed_rewrites_against_stock_model(self):
        for attention in ("split", "sha"):
            for q in (1, 4):
                with self.subTest(attention=attention):
                    self._assert_cases(
                        self._program(q, "full", attention, "transposed"),
                        q,
                        "full",
                        "transposed",
                    )


@unittest.skipIf(DynamoExporter is None, "needs stock transformers.exporters")
class TestStockMistral(_StockOracle, unittest.TestCase):
    """All-sliding Mistral with grouped-query attention."""

    make_model = staticmethod(_mistral)


@unittest.skipIf(DynamoExporter is None, "needs stock transformers.exporters")
class TestStockGemma3(_StockOracle, unittest.TestCase):
    """Mixed sliding/full Gemma3, including later cache layers."""

    make_model = staticmethod(_gemma3)


@unittest.skipIf(DynamoExporter is None, "needs stock transformers.exporters")
class TestStockProductionCapture(unittest.TestCase):
    """Exercise production HF capture before any QNN lowering."""

    def test_capture_reserves_two_decode_tokens_in_window(self):
        """A long calibration prompt must leave room for merged decode."""
        from executorch.backends.qualcomm.utils import hf_static as qnn_static

        class Tokenizer:
            def __call__(self, text, return_tensors=None):
                return {"input_ids": torch.tensor([TOKENS])}

        class CaptureComplete(Exception):
            pass

        with patch.object(qnn_static, "_lower", side_effect=CaptureComplete) as lower:
            with self.assertRaises(CaptureComplete):
                qnn_static.export_hf_static(
                    _mistral(),
                    Tokenizer(),
                    "SM8750",
                    max_seq_len=CONTEXT,
                    prefill_len=4,
                    calibration_prompts=["capture"],
                )
        lower.assert_called_once()
        program = lower.call_args.args[0]
        names = [
            s.arg.name
            for s in program.graph_signature.input_specs
            if s.kind.name == "USER_INPUT"
        ]
        values = dict(zip(names, pytree.tree_leaves(program.example_inputs)))
        self.assertEqual(tuple(values["input_ids"].shape), (1, 2))
        counters = [
            value
            for name, value in values.items()
            if name.startswith(hf_static.CACHE_PREFIXES) and value.dim() == 0
        ]
        self.assertEqual(len(counters), SMALL["num_hidden_layers"])
        self.assertEqual([c.item() for c in counters], [WINDOW - 2] * len(counters))

    def test_too_short_window_rejected_before_capture(self):
        """Reject impossible capture windows before exporting."""
        from executorch.backends.qualcomm.utils import hf_static as qnn_static

        for window in (1, 2):
            model = MistralForCausalLM(
                MistralConfig(**dict(SMALL, sliding_window=window))
            )
            with self.subTest(window=window), patch.object(
                qnn_static, "DynamoExporter"
            ) as exporter:
                with self.assertRaisesRegex(ValueError, "at least 3 tokens"):
                    qnn_static.export_hf_static(
                        model, None, "SM8750", max_seq_len=CONTEXT, prefill_len=None
                    )
                exporter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
