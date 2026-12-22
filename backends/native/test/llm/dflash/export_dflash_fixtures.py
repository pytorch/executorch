# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a tiny random Llama base, DFlash and DFlash2 drafts for it, and the
counting targets and drafts, one target whose embeddings the counting draft
cannot import and one whose tap is not hidden rows, and a model that attends
no off-graph KV cache, for the Native speculative decoding and worker tests:

    python backends/native/test/llm/dflash/export_dflash_fixtures.py DIR
    ET_NATIVE_DFLASH_FIXTURES=DIR native_dflash_test
"""

import sys
import tempfile
import zipfile
from pathlib import Path

import torch

from executorch.backends.native.examples.hf_llm.annotations import LLM_VERSION
from executorch.backends.native.examples.hf_llm.dflash_testing import (
    CountingTarget,
    export_counting_drafts,
    export_mispaired_counting_drafts,
    export_pooled_tap_target,
    export_target,
    MAX_TOKENS,
    toy_geometry,
    write_dflash_v1_gguf,
)
from executorch.backends.native.examples.hf_llm.export_dflash import (
    BLOCK_SIZE_KEY,
    draft_metadata,
    export_draft,
    load_draft_method,
    save_draft,
)
from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
    write_dflash_gguf,
)
from executorch.exir.native import to_native
from executorch.extension.llm.export.model_metadata import write_logits_to_keep_mode
from torch import nn
from torch.export import Dim
from torchao.quantization import IntxWeightOnlyConfig, quantize_
from torchao.quantization.granularity import PerGroup


def _counting_target_package(target: CountingTarget):
    """The counting target lowered to a package, and its token embeddings'
    data key and node."""
    seq = Dim("seq", min=1, max=MAX_TOKENS)
    rows = Dim("rows", min=1, max=MAX_TOKENS)
    with torch.no_grad():
        program = torch.export.export(
            target,
            (
                torch.zeros((1, 6), dtype=torch.long),
                torch.arange(6),
                torch.tensor([0, 5]),
            ),
            dynamic_shapes=({1: seq}, {0: seq}, {0: rows}),
            strict=True,
        )
    package = to_native(
        program, metadata=toy_geometry() | write_logits_to_keep_mode("selected")
    )
    (method,) = package.program.methods
    (embedding,) = (
        node
        for node in method.graph.nodes
        if node.target == "torch.ops.aten.embedding.default"
        and node.inputs[0].arg.value.name.startswith("p_embed")
    )
    weight = embedding.inputs[0].arg.value.name.removeprefix("p_")
    (key,) = (
        constant.data_key
        for constant in method.constants or []
        if constant.data_key.replace(".", "_").endswith(weight)
    )
    return package, method, key, embedding


def export_unlendable_counting_target(root: Path) -> None:
    """Exports the counting target with its token embeddings quantized to
    int4 groups, which the counting draft, importing F32 embeddings, cannot
    import."""
    torch.manual_seed(5)
    target = CountingTarget().eval()
    quantize_(
        target,
        IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
        filter_fn=lambda module, _: isinstance(module, nn.Embedding),
    )
    package, _, key, embedding = _counting_target_package(target)
    names = {"token_embd.weight": key, "blk.0.inp": embedding.outputs[0].name}
    package.save(
        str(root / "counting_target_unlendable.ptn"),
        annotations={"llm": {"version": LLM_VERSION, "methods": {"forward": names}}},
    )


def write_draft_missing_weight(draft: Path, out: Path) -> None:
    """Copies `draft` with one of its own weights stored under another name:
    it pairs by its metadata, and only loading it on the engine finds the
    weight missing."""
    old, new = b"draft_forward/draft.fc.weight", b"draft_forward/draft.fc.missin"
    with zipfile.ZipFile(draft) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename == "program.safetensors":
                assert data.count(old) == 1
                data = data.replace(old, new)
            dst.writestr(info, data)


def export_rank4_tap_counting_target(root: Path) -> None:
    """Exports the counting target whose annotations name its attention
    output, [1, heads, rows, width], as the tapped layer: as wide a token as
    the draft reads, but not hidden rows."""
    torch.manual_seed(5)
    package, method, key, _ = _counting_target_package(CountingTarget().eval())
    (attention,) = (
        node.outputs[0].name
        for node in method.graph.nodes
        if "update_and_attend" in (node.target or "")
    )
    names = {"token_embd.weight": key, "blk.0.inp": attention}
    package.save(
        str(root / "counting_target_rank4_tap.ptn"),
        annotations={"llm": {"version": LLM_VERSION, "methods": {"forward": names}}},
    )


def export_plain_forward(path: str) -> None:
    """A forward that attends no off-graph KV cache."""
    torch.manual_seed(6)
    with torch.no_grad():
        program = torch.export.export(nn.Linear(8, 8).eval(), (torch.zeros(1, 8),))
    to_native(program).save(path)


def main() -> None:
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    target = str(root / "target.ptn")
    export_target(target)
    # The target with token_embedding and text_decoder, which image prompts
    # run.
    export_target(str(root / "target_multimodal.ptn"), embeddings_methods=True)
    with tempfile.TemporaryDirectory() as scratch:
        for name, write in (
            ("draft", write_dflash_v1_gguf),
            ("draft2", write_dflash_gguf),
        ):
            gguf = Path(scratch) / f"{name}.gguf"
            write(gguf)
            method, _ = load_draft_method(str(gguf), target)
            program = export_draft(method, max_context=32, max_owners=4)
            metadata = draft_metadata(method.draft.config, 32)
            save_draft(method, program, metadata, str(root / f"{name}.ptn"))
            # Metadata whose block would overflow any cell count.
            save_draft(
                method,
                program,
                metadata | {BLOCK_SIZE_KEY: 2**63 - 1},
                str(root / f"{name}_huge_block.ptn"),
            )

    # A three-layer target with token_embedding and text_decoder, and drafts
    # tapping layers 1 and 2, values text_decoder computes for image prompts.
    # The drafts are exported against the same target without those methods,
    # as drafts of a published base are, and pair with this one by name.
    deep = str(root / "target_deep.ptn")
    export_target(deep, layers=3, embeddings_methods=True)
    with tempfile.TemporaryDirectory() as scratch:
        text_only = str(Path(scratch) / "target_deep_text.ptn")
        export_target(text_only, layers=3)
        for name, write in (
            ("draft_deep", write_dflash_v1_gguf),
            ("draft2_deep", write_dflash_gguf),
        ):
            gguf = Path(scratch) / f"{name}.gguf"
            write(gguf, target_layers=(1, 2))
            method, _ = load_draft_method(str(gguf), text_only)
            program = export_draft(method, max_context=32, max_owners=4)
            metadata = draft_metadata(method.draft.config, 32)
            save_draft(method, program, metadata, str(root / f"{name}.ptn"))

    write_draft_missing_weight(root / "draft.ptn", root / "draft_missing_weight.ptn")
    export_counting_drafts(root)
    export_mispaired_counting_drafts(root)
    export_unlendable_counting_target(root)
    export_rank4_tap_counting_target(root)
    export_pooled_tap_target(str(root / "counting_target_pooled_tap.ptn"))
    export_plain_forward(str(root / "plain_forward.ptn"))


if __name__ == "__main__":
    main()
