# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from typing import Any, Dict, List, Sequence, Union

SCHEMA = "executorch.xnnpack.operator"
SCHEMA_VERSION = 1
DelegateMetadata = Union[bytes, bytearray, str]


def _validate(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("Not XNNPACK operator tensor metadata")
    if (
        type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError(
            "Unsupported XNNPACK operator metadata schema version: "
            f"{payload.get('schema_version')}"
        )
    if any(
        type(payload.get(key)) is not int or payload[key] < 0
        for key in ("operator_id", "runtime_index")
    ):
        raise ValueError("Invalid XNNPACK operator identity")
    for direction in ("inputs", "outputs"):
        tensors = payload.get(direction)
        if not isinstance(tensors, list):
            raise ValueError(f"Missing XNNPACK operator {direction}")
        for tensor in tensors:
            if tensor is None:
                continue
            if not isinstance(tensor, dict) or any(
                type(tensor.get(key)) is not int or tensor[key] < 0
                for key in ("value_id", "datatype")
            ):
                raise ValueError(f"Invalid XNNPACK {direction} tensor")
            shape = tensor.get("shape")
            if not isinstance(shape, list) or any(
                type(dim) is not int or dim < 0 for dim in shape
            ):
                raise ValueError(f"Invalid XNNPACK {direction} tensor shape")
            if not isinstance(tensor.get("datatype_name"), str):
                raise ValueError(f"Missing XNNPACK {direction} tensor datatype_name")
    return payload


def parse_xnnpack_operator_metadata(metadata: DelegateMetadata) -> Dict[str, Any]:
    """Decode one versioned XNNPACK runtime operator tensor metadata payload."""
    return _validate(json.loads(metadata))


def parse_xnnpack_operator_delegate_metadata(
    metadatas: Sequence[DelegateMetadata],
) -> Dict[str, Any]:
    """Inspector parser preserving timing sample positions, including missing data.

    Timing-only captures and unrelated delegate metadata return an empty dict.
    Malformed payloads with our schema and unsupported versions raise ValueError.
    """
    samples: List[Any] = []
    for metadata in metadatas:
        try:
            payload = json.loads(metadata) if metadata else None
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            metadata_bytes = (
                metadata.encode("utf-8") if isinstance(metadata, str) else metadata
            )
            if SCHEMA.encode("utf-8") in metadata_bytes:
                raise ValueError("Malformed XNNPACK operator metadata") from exc
            payload = None
        if isinstance(payload, dict) and payload.get("schema") == SCHEMA:
            samples.append(_validate(payload))
        else:
            samples.append(None)
    return {"xnnpack_operator_metadata": samples} if any(samples) else {}
