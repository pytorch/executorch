# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DFlash CLI regression for a packed TorchAO target sharing its embed/head with an MLX draft."""

import sys
from unittest.mock import patch

import pytest
import torch
from executorch.examples.models.muse_glimmer.export import export_dflash
from executorch.examples.models.muse_glimmer.tests.generate_dflash_torchao_fixture import (
    write_fixtures,
)


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        (["--backend", "cuda"], "--target-torchao requires"),
        (["--activation-dtype", "float16"], "--target-torchao requires"),
        (["--target-mlx", "second"], "not allowed with argument"),
        (["--draft-torchao", "other"], "unrecognized arguments"),
    ],
)
def test_torchao_cli_restrictions(extra, error, capsys):
    """Reject contradictory sources or dtypes before either checkpoint is loaded."""
    with patch.object(
        sys,
        "argv",
        ["export_dflash", "--target-torchao", "target", "--draft-mlx", "draft", *extra],
    ), pytest.raises(SystemExit) as exc:
        export_dflash.main()
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_mixed_checkpoint_rejects_dense_projection(tmp_path):
    from executorch.examples.models.muse_glimmer._quantize_ptq import (
        Int4WeightInt8ActTensor,
    )
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        load_torchao_model,
    )

    target, _ = write_fixtures(tmp_path)
    model_pt = target / "model.pt"
    with torch.serialization.safe_globals([Int4WeightInt8ActTensor]):
        state = torch.load(model_pt, weights_only=True)
    key = "layers.1.mlp.down_proj.weight"
    state[key] = torch.zeros(state[key].shape, dtype=torch.bfloat16)
    torch.save(state, model_pt)
    with pytest.raises(ValueError, match=key):
        load_torchao_model(target, max_seq_len=None, defer_runtime_buffers=True)


@pytest.mark.parametrize("draft_format", ["mlx", "gguf"])
def test_torchao_target(tmp_path, monkeypatch, draft_format):
    """Inspect the actual combined PTE rather than merely observing loader calls."""
    from executorch.backends.mlx.pte_inspector import parse_mlx_payload
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.scalar_type import ScalarType

    target, draft = write_fixtures(tmp_path)
    if draft_format == "gguf":
        from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
            write_original_dflash_gguf,
        )

        draft = tmp_path / "draft.gguf"
        write_original_dflash_gguf(draft, dim=256)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_dflash",
            "--target-torchao",
            str(target),
            f"--draft-{draft_format}",
            str(draft),
            "--use-offgraph-kv-cache",
            "--output-dir",
            str(out),
        ],
    )
    export_dflash.main()
    program = deserialize_pte_binary((out / "model.pte").read_bytes()).program
    methods = {p.name: p for p in program.execution_plan}
    assert {p.name for p in methods.values() if p.inputs} == {
        "embed_text",
        "forward_from_embeddings",
        "draft_forward",
    }

    def const(k):
        p = methods[k]
        return p.values[p.outputs[0]].val.int_val

    assert const("get_activation_dtype") == int(ScalarType.BFLOAT16)
    assert const("get_max_context_len") == 16
    assert const("get_n_target_layers") == 2
    tp = methods["forward_from_embeddings"]
    assert len(tp.inputs) == 3
    assert [
        (tp.values[i].val.scalar_type, tp.values[i].val.sizes) for i in tp.outputs
    ] == [(ScalarType.FLOAT, [1, 16, 73]), (ScalarType.BFLOAT16, [1, 16, 512])]
    for name, count in [
        ("embed_text", 0),
        ("forward_from_embeddings", 9),
        ("draft_forward", 1),
    ]:
        (delegate,) = methods[name].delegates
        assert delegate.id == "MLXBackend"
        graph = parse_mlx_payload(
            program.backend_delegate_data[delegate.processed.index].data
        )["graph"]
        ops = [i for c in graph["instruction_chains"] for i in c["instructions"]]
        names = {
            s["slot_idx"]: s["name"].split("/", 1)[-1] for s in graph["named_slots"]
        }

        linears = [
            op
            for op in ops
            if op["op_name"] == "QuantizedMatmulNode"
            and names.get(op["w"]["tid"], "").startswith("target.")
        ]
        assert len(linears) == count
        assert all(
            (op["bits"], op["group_size"], op["mode"]) == (4, 128, "affine")
            for op in linears
        )
        assert sum(op["op_name"] == "RoundNode" for op in ops) == count
        if linears:
            assert names[linears[-1]["w"]["tid"]].startswith("target.lm_head.")
        if name in ("embed_text", "draft_forward"):
            assert any(n.startswith("target.embed_tokens.") for n in names.values())
            (embedding,) = [op for op in ops if op["op_name"] == "DequantizeNode"]
            assert embedding["dtype"] == int(ScalarType.BFLOAT16)
