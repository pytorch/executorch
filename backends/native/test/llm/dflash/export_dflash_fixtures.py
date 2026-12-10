# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a tiny random Llama base, DFlash and DFlash2 drafts for it, and the
counting target and drafts, for the Native speculative decoding tests:

    python backends/native/test/llm/dflash/export_dflash_fixtures.py DIR
    ET_NATIVE_DFLASH_FIXTURES=DIR native_dflash_test
"""

import sys
import tempfile
from pathlib import Path

from executorch.backends.native.examples.hf_llm.dflash_testing import (
    export_counting_drafts,
    export_target,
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


def main() -> None:
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    target = str(root / "target.ptn")
    export_target(target)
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
    export_counting_drafts(root)


if __name__ == "__main__":
    main()
