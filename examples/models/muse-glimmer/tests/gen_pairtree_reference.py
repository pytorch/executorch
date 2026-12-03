# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Writes data/pairtree_reference.bin with the original PairTree code.

    git clone https://github.com/Eliran-Turgeman/pairtree /tmp/pairtree
    git -C /tmp/pairtree checkout b62eb9020d6e1e6c6125f81876c9ae7df9cd2383
    python examples/models/muse-glimmer/tests/gen_pairtree_reference.py \\
        --pairtree /tmp/pairtree \\
        --tables examples/models/muse-glimmer/tests/data/pairtree_reference.bin \\
        --out examples/models/muse-glimmer/tests/data/pairtree_reference.bin

Needs torch and numpy only: the PairTree functions are executed from their
pinned source files, without the modules' model and logging imports. With
--tables, the candidate tables, continuations and budgets of an existing file
are kept and every expected tree and walk is recomputed, which reproduces the
checked-in file byte for byte. --synthetic N adds N seeded synthetic tables.
The file format is described in tests/README.md.
"""

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MAGIC = b"PTREE001"
PINNED = {
    "src/offline_dflash2_trees.py": "04c70331e6019b2e81ead9aa8dbde7bbe4d891dd28222d89c52feeff438004a1",
    "src/ddtree.py": "94ba34a73b1e1df3b4614ee148016531a2f4f913268f48484cff5cda376e8752",
    "src/dflash2_tree.py": "7568aa83dc017bed302e812a29d5c8f3bc2d4083f3d26b4197c36262bd22c95f",
}


def load_pairtree(root: Path) -> dict:
    """The reference builder, verifier compiler and walk, from pinned files."""
    for name, digest in PINNED.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{root / name} is not the pinned b62eb90 file")
    spec = importlib.util.spec_from_file_location(
        "pairtree_offline_dflash2_trees", root / "src/offline_dflash2_trees.py"
    )
    offline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = offline
    spec.loader.exec_module(offline)
    namespace = {"torch": torch, "np": np, "__name__": "pairtree_reference"}
    for name in (
        "PAIRWISE_MASS_PRESERVING",
        "UNARY_FULL_MASS",
        "TreeNode",
        "build_best_first_tree",
        "build_scorer",
        "validate_lattice_tensors",
        "validate_unary_lattice_tensors",
    ):
        namespace[name] = getattr(offline, name)
    import heapq

    namespace["heapq"] = heapq
    for name, wanted in (
        (
            "src/ddtree.py",
            {"compile_generic_tree_for_verifier", "follow_verified_tree"},
        ),
        (
            "src/dflash2_tree.py",
            {
                "DFLASH2_UNARY_K16",
                "DFLASH2_UNARY_K32",
                "DFLASH2_UNARY_K64",
                "DFLASH2_ORIGINAL_DDTREE",
                "DFLASH2_PAIRWISE_K16",
                "DFLASH2_UNARY_METHODS",
                "DFLASH2_TREE_METHODS",
                "EXPECTED_DRAFT_DEPTH",
                "EXPECTED_CANDIDATE_COUNT",
                "build_dflash2_verifier_tree",
            },
        ),
    ):
        source = (root / name).read_text()
        found = set()
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined = node.name
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                defined = node.targets[0].id
            else:
                continue
            if defined in wanted:
                module = ast.Module(body=[node], type_ignores=[])
                exec(compile(module, str(root / name), "exec"), namespace)  # noqa: S102
                found.add(defined)
        if found != wanted:
            raise SystemExit(f"{name} lacks {sorted(wanted - found)}")
    return namespace


@contextlib.contextmanager
def stable_topk():
    """Breaks exact torch.topk ties by lower index, as the C++ builder does."""

    def topk(values, k, dim=-1, largest=True, sorted=True):
        ordered, indices = torch.sort(values, dim=dim, descending=True, stable=True)
        return torch.return_types.topk(
            (ordered.narrow(dim, 0, k), indices.narrow(dim, 0, k))
        )

    original, tensor_original = torch.topk, torch.Tensor.topk
    torch.topk = topk
    torch.Tensor.topk = topk
    try:
        yield
    finally:
        torch.topk, torch.Tensor.topk = original, tensor_original


def reference(namespace, ids, scores, extras, continuation, budget):
    """(nodes, accepted node indices, next token) or None if it raises.

    Nodes are (token, parent, depth). The walk is None when the continuation
    ends before the accepted path does.
    """
    k = ids.shape[1]
    lattice = {
        "candidate_token_ids": torch.from_numpy(ids.copy()).long(),
        "candidate_unary_logits": torch.from_numpy(extras[:, :k].copy()).float(),
        "unary_logsumexp": torch.from_numpy(extras[:, k].copy()).float(),
        "anchor_final_scores": torch.from_numpy(scores[0, 0].copy()).float(),
        "pairwise_final_scores": torch.from_numpy(scores[1:].copy()).float(),
    }
    try:
        with stable_topk():
            nodes, _, _, parents, child_maps, _ = namespace[
                "build_dflash2_verifier_tree"
            ](
                lattice,
                namespace["DFLASH2_PAIRWISE_K16"],
                budget,
                require_checkpoint_shape=False,
                validate_lattice=True,
            )
    except ValueError:
        return None
    tokens = [-1] + [int(node.token_id) for node in nodes]
    depths = [0] + [int(node.depth) for node in nodes]
    # The target's greedy token after every tree index on its own path.
    posterior = np.full(len(tokens), -1, np.int64)
    on_path = [True] + [False] * len(nodes)
    for i in range(1, len(tokens)):
        depth = depths[i]
        on_path[i] = bool(
            on_path[parents[i]]
            and depth - 1 < len(continuation)
            and tokens[i] == continuation[depth - 1]
        )
    for i in range(len(tokens)):
        if on_path[i]:
            depth = depths[i]
            posterior[i] = continuation[depth] if depth < len(continuation) else -2
    accepted, _ = namespace["follow_verified_tree"](
        child_maps, torch.from_numpy(posterior)[None]
    )
    length = len(accepted) - 1
    walk = None
    if length < len(continuation):
        walk = ([int(i) - 1 for i in accepted[1:]], int(continuation[length]))
    keys = [(int(node.token_id), int(node.parent), int(node.depth)) for node in nodes]
    return keys, walk


def read_tables(path: Path):
    data = path.read_bytes()
    if data[:8] != MAGIC:
        raise SystemExit(f"{path} is not a PairTree reference file")
    offset = 8

    def take(fmt):
        nonlocal offset
        values = struct.unpack_from(fmt, data, offset)
        offset += struct.calcsize(fmt)
        return values

    def array(dtype, count):
        nonlocal offset
        values = np.frombuffer(data, dtype, count, offset).copy()
        offset += values.nbytes
        return values

    tables = []
    for _ in range(take("<i")[0]):
        steps, k = take("<ii")
        ids = array(np.int64, steps * k).reshape(steps, k)
        scores = array(np.float32, steps * k * k).reshape(steps, k, k)
        extras = array(np.float32, steps * (k + 1)).reshape(steps, k + 1)
        continuation = array(np.int64, take("<i")[0])
        budgets = []
        for _ in range(take("<i")[0]):
            budget, built, count = take("<iii")
            offset += count * 16
            if built:
                accepted = take("<i")[0]
                if accepted >= 0:
                    offset += accepted * 4 + 8
            budgets.append(budget)
        tables.append((ids, scores, extras, continuation, budgets))
    return tables


def synthetic(rng, kind, steps=6, k=16, vocab=50000):
    """A random table; low_retained keeps little of the mass, repeated
    candidates make the reference refuse a large enough tree."""
    ids = np.stack([rng.choice(vocab, k, replace=False) for _ in range(steps)])
    spread = 0.05 if kind == "flat" else 3.0
    unary = np.sort(rng.normal(4.0, spread, (steps, k)), axis=1)[:, ::-1]
    retained = rng.uniform(0.01, 0.1 if kind == "low_retained" else 0.99, steps)
    lse = np.log(np.exp(unary).sum(1)) - np.log(retained)
    scores = unary[:, None, :] + rng.normal(0, 1.5, (steps, k, k))
    scores[0] = scores[0, :1]
    if kind == "repeated":
        ids[:, 5] = ids[:, 2]
    continuation = [int(ids[t, rng.integers(k)]) for t in range(steps)]
    continuation.append(int(rng.integers(vocab)))
    extras = np.concatenate([unary, lse[:, None]], 1)
    return (
        ids.astype(np.int64),
        scores.astype(np.float32),
        extras.astype(np.float32),
        np.asarray(continuation, np.int64),
    )


def write(path: Path, namespace, tables):
    with path.open("wb") as out:
        out.write(MAGIC)
        out.write(struct.pack("<i", len(tables)))
        for ids, scores, extras, continuation, budgets in tables:
            steps, k = ids.shape
            out.write(struct.pack("<ii", steps, k))
            out.write(ids.tobytes() + scores.tobytes() + extras.tobytes())
            out.write(struct.pack("<i", len(continuation)) + continuation.tobytes())
            out.write(struct.pack("<i", len(budgets)))
            for budget in budgets:
                result = reference(namespace, ids, scores, extras, continuation, budget)
                if result is None:
                    out.write(struct.pack("<iii", budget, 0, 0))
                    continue
                nodes, walk = result
                out.write(struct.pack("<iii", budget, 1, len(nodes)))
                for token, parent, depth in nodes:
                    out.write(struct.pack("<qii", token, parent, depth))
                if walk is None:
                    out.write(struct.pack("<i", -1))
                else:
                    path_nodes, token = walk
                    out.write(struct.pack("<i", len(path_nodes)))
                    out.write(struct.pack(f"<{len(path_nodes)}i", *path_nodes))
                    out.write(struct.pack("<q", token))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairtree", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tables", type=Path, help="Reuse this file's tables")
    parser.add_argument("--synthetic", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budgets", default="7,31")
    args = parser.parse_args()
    namespace = load_pairtree(args.pairtree)
    tables = read_tables(args.tables) if args.tables else []
    rng = np.random.default_rng(args.seed)
    kinds = ("random", "low_retained", "flat", "repeated")
    budgets = [int(b) for b in args.budgets.split(",")]
    for i in range(args.synthetic):
        tables.append((*synthetic(rng, kinds[i % len(kinds)]), budgets))
    write(args.out, namespace, tables)
    print(f"Wrote {len(tables)} tables to {args.out}")


if __name__ == "__main__":
    main()
