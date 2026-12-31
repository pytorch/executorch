# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re
from collections.abc import Collection

from huggingface_hub import HfApi

from ..source import hub_files
from ..spec import HubFile

VOICES_REPO = "gradium/phonon-voices"
VOICES_REVISION = "6eb682034a8b7ddf8b0cc14664975b93f1bcb403"
VOICE_DIM = 512


def preset_voices(languages: Collection[str]) -> dict[str, HubFile]:
    """Return the published presets for languages by name.

    Sample paths such as samples/en/en-us/male/1_easton_LMDIYE0Oa377Qh6Z.ogg give
    each voice's language, plain ASCII name and ID. voices.jsonl has only display
    names, such as "Łukasz".
    """
    info = HfApi().model_info(
        VOICES_REPO, revision=VOICES_REVISION, files_metadata=True
    )
    files = hub_files(VOICES_REPO, info)
    voices = {}
    for sibling in info.siblings:
        match = re.fullmatch(
            r"samples/(?:\d+m/)?([a-z]{2})/.+/(?:\d+_)?([a-z0-9_]+)_([\w-]{16})(?:/.+|\.ogg)",
            sibling.rfilename,
        )
        if match and match[1] in languages:
            voices[match[2]] = files[f"voices/{match[3]}.safetensors"]
    return dict(sorted(voices.items()))
