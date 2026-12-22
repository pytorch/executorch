# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import hashlib
import shutil
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from executorch.backends.native.examples.hf_llm import export_dflash
from executorch.backends.native.examples.hf_llm.dflash_testing import (
    annotate_head_base,
    export_head_base,
    export_target,
    write_dflash_v1_gguf,
)
from executorch.backends.native.examples.hf_llm.export_dflash import (
    _as_weight,
    _method_pairing,
    _read_package_tensor,
    base_pairing,
    BLOCK_SIZE_KEY,
    check_imports,
    draft_call,
    draft_metadata,
    draft_taps,
    export_draft,
    golden_samples,
    load_base_head,
    load_draft_method,
    reference_cache,
    save_draft,
    SELECTOR_TOP_K_KEY,
    TARGET_TAPS_KEY,
)
from executorch.backends.native.serialization.schema import (
    AffineGroup,
    Dim,
    Graph,
    Method,
    NamedTensorRef,
    Node,
    OpKind,
    Output,
    OutputValueKind,
    QuantSpec,
    ScalarType,
    TensorMeta,
    TensorValue,
)
from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
    load_dflash_gguf,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    MuseGlimmerWithDFlash,
)
from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
    write_dflash_gguf,
)
from executorch.exir._serialize._ptn import read_imports, read_ptn, SAFETENSORS_ENTRY
from executorch.exir.native import (
    NativeProgramManager,
    read_annotations,
    read_metadata,
    read_samples,
    write_samples,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY
from huggingface_hub import ModelInfo


class _Target(nn.Module):
    """What MuseGlimmerWithDFlash reads of a target."""

    def __init__(self, embed: nn.Embedding, head: nn.Linear) -> None:
        super().__init__()
        self.embed_tokens = embed
        self.lm_head = head
        self.activation_dtype = torch.float32


class ExportDFlashTest(unittest.TestCase):
    """A DFlash draft: one candidate a proposal row, the head's most likely
    token."""

    write_gguf = staticmethod(write_dflash_v1_gguf)
    windows = [0, 0]

    @classmethod
    def setUpClass(cls) -> None:
        cls._dir = tempfile.TemporaryDirectory()
        root = Path(cls._dir.name)
        cls.draft_gguf = str(root / "draft.gguf")
        cls.base = str(root / "base.ptn")
        cls.write_gguf(Path(cls.draft_gguf))
        package, cls.base_names = export_head_base(cls.base, root / "target.gguf")
        annotate_head_base(package, cls.base, cls.base_names)
        cls.method, cls.base_keys = load_draft_method(cls.draft_gguf, cls.base)
        cls.config = cls.method.draft.config

    @classmethod
    def tearDownClass(cls) -> None:
        cls._dir.cleanup()

    def setUp(self) -> None:
        self.generator = torch.Generator().manual_seed(0)
        self.key = f"export_dflash_test/{id(self)}"
        self.cache = reference_cache(self.config, 256)
        REGISTRY.install(self.key, self.cache)
        self.references: dict[int, MuseGlimmerWithDFlash] = {}

    def tearDown(self) -> None:
        REGISTRY.uninstall(self.key)

    def _reference(self, owner: int) -> MuseGlimmerWithDFlash:
        # The eager draft, whose context cache lives in the graph: one per
        # owner, each fed only that owner's rows.
        if owner not in self.references:
            draft, config = load_dflash_gguf(
                self.draft_gguf, max_seq_len=128, activation_dtype=torch.float32
            )
            # The loader leaves the in-graph context caches on meta.
            for name, buffer in list(draft.named_buffers()):
                if buffer.is_meta:
                    parent, _, attr = name.rpartition(".")
                    draft.get_submodule(parent).register_buffer(
                        attr, torch.zeros(buffer.shape), persistent=False
                    )
            head = load_base_head(self.base, self.base_keys, config)
            self.references[owner] = MuseGlimmerWithDFlash(
                _Target(head.embed, head.head), draft.eval(), None, config
            )
        return self.references[owner]

    def _round(self, owners: list[tuple[int, int]], proposals: int) -> None:
        """One draft call over owners 0, 1, ... at (start, context rows),
        checked against each owner's eager draft, then the blocks rewound."""
        inputs, seq_ids = draft_call(self.config, owners, proposals, self.generator)
        tokens, hidden = inputs[0], inputs[1]
        self.cache.declare_step(seq_ids)
        with REGISTRY.active(self.key), torch.no_grad():
            ids, scores = self.method(*inputs)
        self.assertEqual(ids.shape, (len(owners), proposals, self._candidates()))
        offset = 0
        for owner, (start, rows) in enumerate(owners):
            with torch.no_grad():
                want = self._reference(owner).draft_forward(
                    tokens[owner : owner + 1],
                    hidden[:, offset : offset + rows],
                    torch.tensor([start]),
                    proposal_rows=inputs[4],
                )
            if self.config.selector_top_k:
                want_ids, want_scores = want
            else:
                # The eager DFlash draft returns the whole block's logits.
                want_ids = want[:, 1 : 1 + proposals].argmax(-1, keepdim=True)
                want_scores = torch.zeros(want_ids.shape + (1,))
            torch.testing.assert_close(ids[owner : owner + 1], want_ids)
            torch.testing.assert_close(
                scores[owner : owner + 1], want_scores, atol=1e-4, rtol=1e-4
            )
            self.cache.rewind(owner, start + rows)
            offset += rows

    def _candidates(self) -> int:
        return self.config.selector_top_k or 1

    def test_matches_the_eager_draft_across_rounds_and_owners(self) -> None:
        # Owner 0 seeds a context, drafts again (past the window of 16 for a
        # DFlash2 draft), then drafts beside a new owner 1 in one call, and
        # both propose a single row. An eager ring takes at most a window of
        # rows a call.
        self._round([(0, 12)], proposals=15)
        self._round([(12, 9)], proposals=7)
        self._round([(21, 2), (0, 5)], proposals=15)
        self._round([(23, 1), (5, 1)], proposals=1)

    def test_exports_for_one_owner_and_one_context_row(self) -> None:
        # Bounds of one export as static dims.
        program = export_draft(self.method, max_context=1, max_owners=1)
        inputs = {
            node.name: node.meta["val"].shape
            for node in program.graph.nodes
            if node.op == "placeholder"
        }
        self.assertEqual(inputs["draft_tokens"][0], 1)
        self.assertEqual(inputs["target_hidden"][1], 1)

    def test_golden_samples_fit_blocks_wider_than_64_rows(self) -> None:
        draft = self.method.draft
        config = draft.config
        draft.config = dataclasses.replace(config, block_size=80)
        try:
            (sample,) = golden_samples(self.method, [[(0, 9), (0, 3)]]).samples
        finally:
            draft.config = config
        self.assertEqual(sample.calls[0].inputs[0].shape, (2, 80))

    def test_lowers_to_one_native_method_with_golden_samples(self) -> None:
        # The package binds the base's token embeddings and output head with
        # the base's metadata and imports their bytes from the base by llm
        # name, storing none of them; its own llm annotations name them too.
        self.assertEqual(
            self.base_keys,
            {
                name: self.base_names["forward"][name]
                for name in ("token_embd.weight", "output.weight")
            },
        )
        program = export_draft(self.method, max_context=32, max_owners=4)
        metadata = draft_metadata(self.config, 32)
        samples = golden_samples(self.method, [[(0, 9)], [(0, 3), (0, 5)]])
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "draft.ptn")
            save_draft(self.method, program, metadata, path)
            write_samples(path, "golden", samples)
            calls = [s.calls[0] for s in read_samples(path)["golden"].samples]
            draft_keys = {
                name: f"draft_forward/{module}.parametrizations.weight.original0"
                for name, module in (
                    ("token_embd.weight", "embed"),
                    ("output.weight", "head"),
                )
            }
            self.assertEqual(
                read_annotations(path),
                {
                    "llm": {
                        "version": "0.1",
                        "methods": {"draft_forward": draft_keys},
                    }
                },
            )
            imports = {key: name for name, key in draft_keys.items()}
            self.assertEqual(read_imports(path), imports)
            self.assertEqual(
                read_metadata(path),
                metadata | {f"import.{key}": name for key, name in imports.items()},
            )
            _, stored = read_ptn(path, allow_imports=True)
            self.assertFalse(set(stored) & set(imports))
            check_imports(path, self.base, self.base_keys)
        self.assertEqual(metadata[BLOCK_SIZE_KEY], 16)
        self.assertEqual(
            metadata[TARGET_TAPS_KEY],
            [f"blk.{layer}.inp" for layer in self.config.target_layers],
        )
        self.assertEqual(metadata["get_windows"], self.windows)
        self.assertEqual(
            SELECTOR_TOP_K_KEY in metadata, bool(self.config.selector_top_k)
        )
        k = self._candidates()
        self.assertEqual(
            [tuple(c.outputs[0].shape) for c in calls], [(1, 15, k), (2, 15, k)]
        )

    def test_pairs_with_a_base_at_an_older_minor_of_its_llm_version(self) -> None:
        taps = draft_taps(self.config)
        width = self.config.n_target_layers * self.config.dim
        with mock.patch.object(export_dflash, "LLM_VERSION", "0.2"):
            self.assertEqual(base_pairing(self.base, taps, width), self.base_keys)
        for supported in ("0.0", "1.1"):
            with self.subTest(supported=supported), mock.patch.object(
                export_dflash, "LLM_VERSION", supported
            ):
                with self.assertRaisesRegex(ValueError, "has no llm"):
                    base_pairing(self.base, taps, width)

    def test_refuses_a_base_it_cannot_pair_with(self) -> None:
        # Only a base whose llm annotations name both tensors, alike, and
        # every tap in each method that advances its off-graph cache, and
        # which returns selected logits, pairs with a draft.
        taps = draft_taps(self.config)
        width = self.config.n_target_layers * self.config.dim
        with tempfile.TemporaryDirectory() as root:
            packages: dict[str, NativeProgramManager] = {}

            def base(name: str, **kwargs: object) -> tuple[str, dict]:
                path = str(Path(root) / f"{name}.ptn")
                package, names = export_head_base(
                    path, Path(root) / "head.gguf", **kwargs
                )
                packages[path] = package
                return path, names

            path, _ = base("plain")
            with self.assertRaisesRegex(ValueError, "has no llm 0.1 annotations"):
                base_pairing(path, taps, width)
            path, names = base("last", logits_to_keep="last")
            annotate_head_base(packages[path], path, names)
            with self.assertRaisesRegex(ValueError, "does not return selected"):
                base_pairing(path, taps, width)
            path, names = base("weight_tap")
            names["forward"]["blk.0.inp"] = names["forward"]["token_embd.weight"]
            annotate_head_base(packages[path], path, names)
            with self.assertRaisesRegex(ValueError, "names the weight .* as blk.0.inp"):
                base_pairing(path, taps, width)
            # A runner taps only tensors the graph computes, each once.
            path, names = base("input_tap")
            names["forward"]["blk.0.inp"] = "input_ids"
            annotate_head_base(packages[path], path, names)
            with self.assertRaisesRegex(
                ValueError, "names the graph input input_ids as blk.0.inp"
            ):
                base_pairing(path, taps, width)
            path, names = base("shared_tap")
            names["forward"]["blk.1.inp"] = names["forward"]["blk.0.inp"]
            annotate_head_base(packages[path], path, names)
            with self.assertRaisesRegex(ValueError, "as more than one tap"):
                base_pairing(path, taps, width)
            # A tap that is not hidden rows, and hidden rows of another width.
            for name, rank4, message in (
                ("rank4_tap", True, "not hidden rows"),
                (
                    "narrow_tap",
                    False,
                    f"taps {self.config.dim + 64} values a token; the draft "
                    f"reads {width}",
                ),
            ):
                path, names = base(name)
                (method,) = packages[path].program.methods
                values = {
                    value.name: value for value in method.graph.tensor_values or []
                }

                def wanted(sizes, rank4=rank4):
                    if rank4:
                        return len(sizes) == 4
                    return len(sizes) == 3 and sizes[2].max == 64

                tap = next(
                    output.name
                    for node in method.graph.nodes
                    if node.op_kind != OpKind.PLACEHOLDER
                    for output in node.outputs or []
                    if output.name in values and wanted(values[output.name].meta.sizes)
                )
                names["forward"]["blk.1.inp"] = tap
                annotate_head_base(packages[path], path, names)
                with self.assertRaisesRegex(ValueError, message):
                    base_pairing(path, taps, width)
            path, names = base("two", methods=("forward", "prefill"))
            missing = {
                "forward": names["forward"],
                "prefill": {k: v for k, v in names["prefill"].items() if k != taps[1]},
            }
            annotate_head_base(packages[path], path, missing)
            with self.assertRaisesRegex(
                ValueError, f"prefill names no value {taps[1]}"
            ):
                base_pairing(path, taps, width)
            path, names = base("both", methods=("forward", "prefill"))
            annotate_head_base(packages[path], path, names)
            self.assertEqual(
                base_pairing(path, taps, width),
                {
                    k: names["forward"][k]
                    for k in ("token_embd.weight", "output.weight")
                },
            )
            # Every method that names an imported tensor binds forward's.
            path, names = base("other_owner", methods=("forward", "text_decoder"))
            names["text_decoder"]["output.weight"] = names["text_decoder"][
                "token_embd.weight"
            ]
            annotate_head_base(packages[path], path, names)
            with self.assertRaisesRegex(
                ValueError, "text_decoder binds another output.weight"
            ):
                base_pairing(path, taps, width)
            # A forward that reads rows still owns the imports, so one that
            # binds no token embeddings is refused.
            path, names = base(
                "rows_forward",
                methods=("forward", "text_decoder"),
                rows_named=("forward",),
            )
            (forward,) = (
                m for m in packages[path].program.methods if m.name == "forward"
            )
            self.assertIn("inputs_embeds", forward.graph.inputs)
            del names["forward"]["token_embd.weight"]
            annotate_head_base(packages[path], path, names)
            with self.assertRaisesRegex(
                ValueError, "forward binds no immutable weight as token_embd.weight"
            ):
                base_pairing(path, taps, width)
            # forward owns the imports: a base without it is refused.
            path, names = base("no_forward", methods=("prefill",))
            annotate_head_base(packages[path], path, names)
            with self.assertRaisesRegex(ValueError, "advances its cache in no forward"):
                base_pairing(path, taps, width)
            # Every method taps forward's dtypes and widths.
            path, names = base("half_tap", methods=("forward", "prefill"))
            annotate_head_base(packages[path], path, names)
            pairing = export_dflash._method_pairing

            def half_prefill(
                names: dict[str, str], method: Method, *rest: object
            ) -> tuple[dict[str, str], list[tuple[ScalarType, int]]]:
                keys, tapped = pairing(names, method, *rest)
                if method.name == "prefill":
                    tapped = [(ScalarType.HALF, w) for _, w in tapped]
                return keys, tapped

            with mock.patch.object(
                export_dflash, "_method_pairing", half_prefill
            ), self.assertRaisesRegex(
                ValueError, "prefill taps another dtype or width than forward"
            ):
                base_pairing(path, taps, width)

    def test_refuses_a_tap_that_is_no_tensor(self) -> None:
        meta = TensorMeta(ScalarType.FLOAT, [Dim(4, 4), Dim(2, 2)])
        method = Method(
            "forward",
            Graph(
                [
                    Node(
                        "size",
                        OpKind.CALL_FUNCTION,
                        outputs=[Output("size", None, OutputValueKind.INT)],
                    ),
                    Node("hidden", OpKind.CALL_FUNCTION, outputs=[Output("hidden")]),
                ],
                inputs=["input_ids"],
                tensor_values=[
                    TensorValue(
                        "input_ids", TensorMeta(ScalarType.LONG, [Dim(1, 1), Dim(1, 8)])
                    ),
                    TensorValue(
                        "hidden",
                        TensorMeta(ScalarType.FLOAT, [Dim(1, 1), Dim(1, 8), Dim(2, 2)]),
                    ),
                ],
            ),
            constants=[
                NamedTensorRef("embed", "embed_key", meta),
                NamedTensorRef("head", "head_key", meta),
            ],
        )
        names = {"token_embd.weight": "embed_key", "output.weight": "head_key"}
        self.assertEqual(
            _method_pairing(names | {"t": "hidden"}, method, ["t"], 2, "base"),
            (
                {"token_embd.weight": "embed_key", "output.weight": "head_key"},
                [(ScalarType.FLOAT, 2)],
            ),
        )
        with self.assertRaisesRegex(ValueError, "names size as t, which is no tensor"):
            _method_pairing(names | {"t": "size"}, method, ["t"], 2, "base")
        # A method that advances the cache takes token ids or rows, by name.
        method.graph.inputs = ["tokens"]
        with self.assertRaisesRegex(
            ValueError,
            r"base takes neither input_ids nor inputs_embeds, only \['tokens'\]",
        ):
            _method_pairing(names | {"t": "hidden"}, method, ["t"], 2, "base")

    def test_taps_are_hidden_rows_for_every_token_of_a_call(self) -> None:
        # One tap of width 2 in a method whose calls take up to 8 tokens.
        meta = TensorMeta(ScalarType.FLOAT, [Dim(4, 4), Dim(2, 2)])

        def method(tap: list[Dim]) -> Method:
            return Method(
                "forward",
                Graph(
                    [Node("hidden", OpKind.CALL_FUNCTION, outputs=[Output("hidden")])],
                    inputs=["input_ids"],
                    tensor_values=[
                        TensorValue(
                            "input_ids",
                            TensorMeta(ScalarType.LONG, [Dim(1, 1), Dim(1, 8)]),
                        ),
                        TensorValue("hidden", TensorMeta(ScalarType.FLOAT, tap)),
                    ],
                ),
                constants=[
                    NamedTensorRef("embed", "embed_key", meta),
                    NamedTensorRef("head", "head_key", meta),
                ],
            )

        names = {
            "token_embd.weight": "embed_key",
            "output.weight": "head_key",
            "t": "hidden",
        }
        # Rows bounded as the calls are, or past them, pair.
        for rows in (Dim(1, 8), Dim(1, 16)):
            _method_pairing(names, method([Dim(1, 1), rows, Dim(2, 2)]), ["t"], 2, "b")
        # A rank-4 tap as wide as a row is refused by its rank alone.
        with self.assertRaisesRegex(ValueError, "not hidden rows"):
            _method_pairing(
                names,
                method([Dim(1, 1), Dim(1, 1), Dim(1, 8), Dim(2, 2)]),
                ["t"],
                2,
                "b",
            )
        # Rows bounded below a call's tokens: pooled to one, or a static three.
        for rows in (Dim(1, 1), Dim(3, 3)):
            with self.assertRaisesRegex(
                ValueError,
                f"holds at most {rows.max} rows a call; its calls take up to 8",
            ):
                _method_pairing(
                    names, method([Dim(1, 1), rows, Dim(2, 2)]), ["t"], 2, "b"
                )

    def test_a_method_that_reads_rows_binds_no_token_embeddings(self) -> None:
        # A method whose calls take up to 8 rows of width 2 instead of token
        # ids, with one tap of width 2.
        meta = TensorMeta(ScalarType.FLOAT, [Dim(4, 4), Dim(2, 2)])

        def method(first: str, sizes: list[Dim]) -> Method:
            return Method(
                "text_decoder",
                Graph(
                    [Node("hidden", OpKind.CALL_FUNCTION, outputs=[Output("hidden")])],
                    inputs=[first],
                    tensor_values=[
                        TensorValue(first, TensorMeta(ScalarType.FLOAT, sizes)),
                        TensorValue(
                            "hidden",
                            TensorMeta(
                                ScalarType.FLOAT, [Dim(1, 1), Dim(1, 8), Dim(2, 2)]
                            ),
                        ),
                    ],
                ),
                constants=[NamedTensorRef("head", "head_key", meta)],
            )

        names = {"output.weight": "head_key", "t": "hidden"}
        rows = method("inputs_embeds", [Dim(1, 1), Dim(1, 8), Dim(2, 2)])
        self.assertEqual(
            _method_pairing(names, rows, ["t"], 2, "b"),
            ({"output.weight": "head_key"}, [(ScalarType.FLOAT, 2)]),
        )
        # forward owns the imports, so it binds token embeddings even when it
        # reads rows.
        with self.assertRaisesRegex(
            ValueError, "binds no immutable weight as token_embd.weight"
        ):
            _method_pairing(
                names, dataclasses.replace(rows, name="forward"), ["t"], 2, "b"
            )
        tokens = method("input_ids", [Dim(1, 1), Dim(1, 8)])
        with self.assertRaisesRegex(
            ValueError, "binds no immutable weight as token_embd.weight"
        ):
            _method_pairing(names, tokens, ["t"], 2, "b")
        # The rows input is found by name, whatever the inputs' order: with
        # `cache_position` first under another bound, rows bounded below the
        # 8 tokens of `inputs_embeds` are refused.
        reordered = method("cache_position", [Dim(1, 16)])
        reordered.graph.inputs.append("inputs_embeds")
        reordered.graph.tensor_values.append(
            TensorValue(
                "inputs_embeds",
                TensorMeta(ScalarType.FLOAT, [Dim(1, 1), Dim(1, 8), Dim(2, 2)]),
            )
        )
        reordered.graph.tensor_values[1] = TensorValue(
            "hidden", TensorMeta(ScalarType.FLOAT, [Dim(1, 1), Dim(1, 4), Dim(2, 2)])
        )
        with self.assertRaisesRegex(
            ValueError, "holds at most 4 rows a call; its calls take up to 8"
        ):
            _method_pairing(names, reordered, ["t"], 2, "b")

    def test_refuses_a_base_tensor_it_cannot_import(self) -> None:
        # Only plain float and GGUF-packed tensors are imported: an AffineGroup
        # (8da4w) weight, or unquantized bytes, is refused by name.
        affine = TensorMeta(
            ScalarType.BYTE,
            [Dim(8, 8), Dim(64, 64)],
            quant=QuantSpec(AffineGroup("scales", ScalarType.FLOAT, -8, 7, 32)),
        )
        with self.assertRaisesRegex(
            ValueError,
            r"base's token_embd.weight is BYTE \[8, 64\] AffineGroup; a draft "
            r"imports only a plain float or GGUF-packed tensor",
        ):
            _as_weight("token_embd.weight", torch.zeros(256, dtype=torch.uint8), affine)
        plain_bytes = TensorMeta(ScalarType.BYTE, [Dim(8, 8), Dim(64, 64)])
        with self.assertRaisesRegex(ValueError, "output.weight is BYTE"):
            _as_weight(
                "output.weight", torch.zeros(512, dtype=torch.uint8), plain_bytes
            )

    def test_refuses_to_pair_a_draft_with_another_base_variant(self) -> None:
        # A draft exported for one base binds its tensors as that base stores
        # them; checked against a base of another vocabulary, it is refused,
        # naming the tensor and both bindings.
        program = export_draft(self.method, max_context=8, max_owners=2)
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "draft.ptn")
            save_draft(self.method, program, draft_metadata(self.config, 8), path)
            other = str(Path(root) / "other.ptn")
            package, names = export_head_base(
                other, Path(root) / "other.gguf", vocab=1024
            )
            annotate_head_base(package, other, names)
            with self.assertRaisesRegex(
                ValueError,
                r"the draft binds token_embd.weight as BYTE \[202048, 256\] "
                r"gguf:q4_k; the base stores it as BYTE \[1024, 256\] gguf:q4_k",
            ):
                check_imports(
                    path,
                    other,
                    base_pairing(
                        other,
                        draft_taps(self.config),
                        self.config.n_target_layers * self.config.dim,
                    ),
                )

    def test_reads_only_a_well_formed_constants_member(self) -> None:
        # Bytes that no longer hold a zip local header, or a safetensors header
        # length past the member, are refused before any read they would size.
        key = self.base_keys["token_embd.weight"]
        with zipfile.ZipFile(self.base) as package:
            offset = package.getinfo(SAFETENSORS_ENTRY).header_offset
        with open(self.base, "rb") as file:
            file.seek(offset + 26)
            name_length, extra_length = struct.unpack("<HH", file.read(4))
        with tempfile.TemporaryDirectory() as root:
            for name, at, data, message in (
                ("signature", offset, b"XXXX", "has no local zip header"),
                (
                    "length",
                    offset + 30 + name_length + extra_length,
                    struct.pack("<Q", 1 << 40),
                    "header runs past the member",
                ),
            ):
                path = str(Path(root) / f"{name}.ptn")
                shutil.copyfile(self.base, path)
                with open(path, "r+b") as file:
                    file.seek(at)
                    file.write(data)
                with self.assertRaisesRegex(ValueError, message):
                    _read_package_tensor(path, key)

    def test_takes_the_vocabulary_of_its_base(self) -> None:
        # The draft GGUF records no vocabulary: a base of 1024 tokens pairs
        # with a draft whose mask token it holds, and the package records 1024.
        with tempfile.TemporaryDirectory() as root:
            draft_gguf = Path(root) / "draft.gguf"
            write_dflash_v1_gguf(draft_gguf, mask_token_id=1000)
            base = str(Path(root) / "base.ptn")
            package, names = export_head_base(
                base, Path(root) / "head.gguf", vocab=1024
            )
            annotate_head_base(package, base, names)
            method, _ = load_draft_method(str(draft_gguf), base)
            self.assertEqual(method.draft.config.vocab_size, 1024)
            self.assertEqual(
                draft_metadata(method.draft.config, 8)["get_vocab_size"], 1024
            )
            inputs, seq_ids = draft_call(
                method.draft.config, [(0, 4)], 15, self.generator
            )
            cache = reference_cache(method.draft.config, 64)
            REGISTRY.install(self.key, cache)
            cache.declare_step(seq_ids)
            with REGISTRY.active(self.key), torch.no_grad():
                ids, _ = method(*inputs)
            self.assertTrue(bool((ids < 1024).all()))
            write_dflash_v1_gguf(draft_gguf)
            with self.assertRaisesRegex(ValueError, "mask token 201818 is outside"):
                load_draft_method(str(draft_gguf), base)

    def test_main_refuses_flags_it_cannot_export_or_sample(self) -> None:
        # Before saving anything: bounds below one, one owner with more than
        # one context row, and golden samples whose two-owner call does not
        # fit the context.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "draft.ptn"
            for flags, message in (
                (["--max_context=0"], r"max_context \(0\) and max_owners \(4\)"),
                (["--max_owners=0"], r"max_context \(512\) and max_owners \(0\)"),
                (["--max_owners=-1", "--max_context=1"], "must be at least 1"),
                (["--max_owners=1", "--max_context=8"], "one owner exports only"),
                (["--max_context=2", "--samples"], "--samples needs --max_context"),
            ):
                argv = [
                    "export_dflash",
                    f"--draft_gguf={self.draft_gguf}",
                    f"--target_ptn={self.base}",
                    f"--output={path}",
                ] + flags
                with mock.patch.object(sys, "argv", argv):
                    with self.assertRaisesRegex(ValueError, message):
                        export_dflash.main()
                self.assertFalse(path.exists())

    def test_main_records_the_draft_gguf_it_exported(self) -> None:
        # The draft GGUF's hash always; its origin only with evidence of a
        # published file of the same bytes.
        data = Path(self.draft_gguf).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        published = ModelInfo(
            id="org/draft",
            sha="a" * 40,
            siblings=[
                {
                    "rfilename": "draft.gguf",
                    "size": len(data),
                    "lfs": {"sha256": digest, "size": len(data), "pointerSize": 128},
                }
            ],
        )
        prefix = "general.source.gguf."
        with tempfile.TemporaryDirectory() as root:
            for evidence, want in (
                ({}, {prefix + "sha256": digest}),
                (
                    {
                        "gguf_published": published,
                        "gguf_endpoint": "https://huggingface.co",
                    },
                    {
                        prefix + "sha256": digest,
                        prefix
                        + "repo_url": "https://huggingface.co/org/draft",  # @lint-ignore
                        prefix + "revision": "a" * 40,
                        prefix + "file": "draft.gguf",
                    },
                ),
            ):
                path = str(Path(root) / f"draft{len(evidence)}.ptn")
                argv = [
                    "export_dflash",
                    f"--draft_gguf={self.draft_gguf}",
                    f"--target_ptn={self.base}",
                    f"--output={path}",
                    "--max_context=8",
                    "--max_owners=2",
                ]
                with mock.patch.object(sys, "argv", argv):
                    export_dflash.main(**evidence)
                self.assertEqual(
                    {
                        name: value
                        for name, value in read_metadata(path).items()
                        if not name.startswith("import.")
                    },
                    draft_metadata(self.config, 8) | want,
                )
                self.assertIn("llm", read_annotations(path))


class ExportDFlash2Test(ExportDFlashTest):
    """A DFlash2 draft, with its candidate selector, convolutions and sliding
    windows."""

    write_gguf = staticmethod(write_dflash_gguf)
    windows = [16, 16]

    def test_refuses_a_base_of_another_vocabulary(self) -> None:
        # The candidate selector proposes from the vocabulary it was trained
        # on, which the base must share.
        with tempfile.TemporaryDirectory() as root:
            base = str(Path(root) / "base.ptn")
            package, names = export_head_base(
                base, Path(root) / "head.gguf", vocab=1024
            )
            annotate_head_base(package, base, names)
            with self.assertRaisesRegex(
                ValueError, "candidate selector covers 202048 tokens, its base 1024"
            ):
                load_draft_method(self.draft_gguf, base)


class ExportDFlashMethodsTest(unittest.TestCase):
    """A draft paired with a base that also has token_embedding and
    text_decoder, which reads embedded rows instead of token ids."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls._dir.name)
        cls.base = str(cls.root / "base.ptn")
        export_target(cls.base, embeddings_methods=True)
        cls.names = read_annotations(cls.base)["llm"]["methods"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._dir.cleanup()

    def _draft(self, target_layers: tuple[int, ...]) -> str:
        path = self.root / f"draft_{'_'.join(map(str, target_layers))}.gguf"
        write_dflash_v1_gguf(path, target_layers=target_layers)
        return str(path)

    def test_exports_with_forwards_imports(self) -> None:
        self.assertNotIn("token_embd.weight", self.names["text_decoder"])
        method, keys = load_draft_method(self._draft((1,)), self.base)
        self.assertEqual(
            keys,
            {
                name: self.names["forward"][name]
                for name in ("token_embd.weight", "output.weight")
            },
        )
        program = export_draft(method, max_context=32, max_owners=4)
        path = str(self.root / "draft.ptn")
        save_draft(method, program, draft_metadata(method.draft.config, 32), path)
        check_imports(path, self.base, keys)

    def test_refuses_a_tap_text_decoder_lacks(self) -> None:
        # text_decoder's blk.0.inp would be its graph input, so it names none.
        with self.assertRaisesRegex(
            ValueError, "text_decoder names no value blk.0.inp"
        ):
            load_draft_method(self._draft((0, 1)), self.base)
