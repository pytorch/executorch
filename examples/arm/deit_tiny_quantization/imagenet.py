# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read labeled samples from local ImageNet shards or a pinned Hub dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from operator import index
from pathlib import Path
from typing import Any, Iterable

import torch
from PIL import Image  # type: ignore[import-untyped]


@dataclass(frozen=True)
class LabeledSample:
    image: torch.Tensor
    label: int
    sample_id: str
    source_url: str | None


def _extract_stream_image(example: dict[str, Any]) -> Image.Image:
    """Return a PIL RGB image from the common ImageNet WebDataset fields."""
    value: Any | None = None
    for key in ("jpg", "jpeg", "png", "image"):
        if key in example:
            value = example[key]
            break
    if value is None:
        raise KeyError(
            "ImageNet stream sample has no supported image field. "
            f"Available keys: {sorted(example.keys())}"
        )

    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, bytes):
        return Image.open(BytesIO(value)).convert("RGB")
    if isinstance(value, dict) and isinstance(value.get("bytes"), bytes):
        return Image.open(BytesIO(value["bytes"])).convert("RGB")
    raise TypeError(
        "Unsupported streamed image value type "
        f"{type(value).__name__}; keys={sorted(example.keys())}"
    )


def _extract_stream_label(example: dict[str, Any], sample_id: str) -> int:
    """Read an integer ImageNet-1K label, including text in WebDataset .cls files."""
    metadata = example.get("json")
    if "cls" in example:
        raw = example["cls"]
    elif "label" in example:
        raw = example["label"]
    elif isinstance(metadata, dict) and "label" in metadata:
        raw = metadata["label"]
    else:
        raise KeyError(f"ImageNet sample {sample_id!r} has no cls/label field.")

    message = f"ImageNet sample {sample_id!r}: expected a class index in [0, 999], got {raw!r}"
    if isinstance(raw, bool):
        raise ValueError(message)
    try:
        label = int(raw) if isinstance(raw, (str, bytes)) else index(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not 0 <= label < 1000:
        raise ValueError(message)
    return label


def _local_imagenet_shards(
    imagenet_dir: Path,
    split: str,
) -> list[Path]:
    """Return local timm/imagenet-1k-wds TAR shards for one split."""
    root = imagenet_dir.expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError(
            f"--imagenet-dir does not exist or is not a directory: {root}"
        )

    if split == "train":
        patterns = (
            "imagenet1k-train-*.tar",
            "**/imagenet1k-train-*.tar",
        )
    elif split in ("validation", "val"):
        patterns = (
            "imagenet1k-validation-*.tar",
            "**/imagenet1k-validation-*.tar",
        )
    else:
        raise ValueError(
            "Local ImageNet WebDataset mode supports only train and "
            f"validation splits, got {split!r}."
        )

    # Prefer files directly in the requested directory. Fall back to recursive
    # discovery because hf_hub_download(local_dir=...) may preserve subfolders.
    for pattern in patterns:
        files = sorted(path for path in root.glob(pattern) if path.is_file())
        if files:
            return files

    raise RuntimeError(
        f"No local ImageNet WebDataset shards for split={split!r} found under "
        f"{root}. Expected filenames like imagenet1k-train-*.tar or "
        "imagenet1k-validation-*.tar."
    )


def _validated_hf_revision(revision: str | None) -> str:
    """Accept only immutable Hub dataset commit hashes for remote streaming."""
    if revision is None or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise ValueError(
            "Remote ImageNet streaming requires --hf-revision with a full "
            "40-character hexadecimal dataset commit SHA. Use --imagenet-dir "
            "to read local WebDataset TAR shards without a revision."
        )
    return revision


def _materialize_imagenet_sample(
    example: dict[str, Any],
    transform: Any,
    split: str,
    ordinal: int,
) -> LabeledSample:
    """Decode and preprocess one sample, retaining its source metadata."""
    sample_id = str(example.get("__key__", f"{split}:{ordinal}"))
    label = _extract_stream_label(example, sample_id)
    image = _extract_stream_image(example)
    transformed = transform(image)
    if not isinstance(transformed, torch.Tensor):
        raise TypeError("timm transform did not return a Tensor")
    value = transformed.unsqueeze(0).contiguous()
    source_url_value = example.get("__url__")
    source_url = str(source_url_value) if source_url_value is not None else None
    return LabeledSample(
        image=value,
        label=label,
        sample_id=sample_id,
        source_url=source_url,
    )


def _collect_imagenet_samples(
    dataset: Iterable[dict[str, Any]],
    *,
    transform: Any,
    split: str,
    count: int,
) -> list[LabeledSample]:
    """Collect the first count samples of the bounded-shuffle iterable."""
    result: list[LabeledSample] = []
    for ordinal, example in enumerate(dataset):
        sample = _materialize_imagenet_sample(example, transform, split, ordinal)
        result.append(sample)
        if ordinal < 5:
            print(
                f"  [{ordinal:03d}] sample_id={sample.sample_id:<28} "
                f"label={sample.label:<4} shape={tuple(sample.image.shape)}"
            )
        if len(result) >= count:
            break
    return result


@dataclass(frozen=True)
class ImageNetSource:
    """ImageNet source and shuffle configuration shared by both splits."""

    dataset_name: str
    imagenet_dir: Path | None
    hf_revision: str | None
    shuffle_buffer: int

    def __post_init__(self) -> None:
        if self.imagenet_dir is None:
            _validated_hf_revision(self.hf_revision)
        if self.shuffle_buffer <= 0:
            raise ValueError("shuffle buffer must be positive")

    def _open(self, split: str):
        from datasets import (  # type: ignore[import-not-found, import-untyped]
            load_dataset,
        )

        if self.imagenet_dir is not None:
            shards = _local_imagenet_shards(self.imagenet_dir, split)
            print(f"  local shards ({len(shards)}):")
            for path in shards:
                print(f"    {path}")
            # B615: this builder receives only absolute paths to local TAR files.
            return load_dataset(  # nosec B615
                "webdataset",
                data_files={split: [str(path) for path in shards]},
                split=split,
                streaming=True,
            )

        revision = _validated_hf_revision(self.hf_revision)
        try:
            # B615: revision is a validated 40-character commit SHA.
            return load_dataset(  # nosec B615
                self.dataset_name, split=split, streaming=True, revision=revision
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not open streamed dataset {self.dataset_name!r}, "
                f"split={split!r}, revision={revision!r}. "
                "Either pass --imagenet-dir pointing at downloaded WebDataset TAR "
                "shards, or check network access/Hugging Face authentication."
            ) from exc

    def read(
        self,
        split: str,
        count: int,
        transform: Any,
        *,
        seed: int,
        description: str,
    ) -> list[LabeledSample]:
        if count <= 0:
            raise ValueError(f"{description} sample count must be positive")
        source = (
            f"local shards under {self.imagenet_dir}"
            if self.imagenet_dir is not None
            else f"Hugging Face dataset {self.dataset_name!r}"
        )
        print(f"\nReading {source}, split={split!r} for {description} ...")
        try:
            dataset = self._open(split)
        except (RuntimeError, ValueError):
            raise
        except Exception as exc:
            raise RuntimeError(f"Could not open ImageNet split={split!r}.") from exc
        dataset = dataset.shuffle(seed=seed, buffer_size=self.shuffle_buffer)
        try:
            samples = _collect_imagenet_samples(
                dataset, transform=transform, split=split, count=count
            )
        except (KeyError, TypeError, ValueError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Failed while reading {source}, split={split!r}."
            ) from exc

        if len(samples) != count:
            raise RuntimeError(
                f"ImageNet source {source} ended after {len(samples)} {description} "
                f"samples; requested {count}. Add more local shards or request fewer "
                "samples."
            )
        return samples
