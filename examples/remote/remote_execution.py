# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a portable PTE and compare PyTorch, local and remote ExecuTorch."""

import argparse
from pathlib import Path

import torch

from executorch.exir import to_edge
from executorch.extension.remote import connect
from executorch.runtime import Runtime


def evaluate(method, cases):
    """Compare every batch with its eager result on the workstation."""
    for batch, expected in cases:
        (actual,) = method.execute([batch])
        torch.testing.assert_close(actual, expected)


def main():
    """Compare each remote and local result with the same PyTorch reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", help="Trusted Linux target at host:port")
    parser.add_argument("--out", type=Path, default=Path("remote-results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "linear.pte"

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 8), torch.nn.ReLU()).eval()
    x = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 32
    batches = [x + i for i in range(5)]
    cases = [(batch, model(batch).detach()) for batch in batches]
    exported = torch.export.export(model, (x,), strict=True)
    program = to_edge(exported).to_executorch()
    with path.open("wb") as f:
        program.write_to_file(f)

    local = Runtime.get().load_program(path)
    evaluate(local.load_method("forward"), cases)
    with connect(args.endpoint) as session:
        print(session.capabilities)
        with session.runtime.load_program(path) as loaded:
            evaluate(loaded.load_method("forward"), cases)
        print(f"Local, remote and eager outputs match for {len(cases)} batches.")


if __name__ == "__main__":
    main()
