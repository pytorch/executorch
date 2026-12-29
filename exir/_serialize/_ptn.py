# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""
The .ptn package format.

A .ptn is an uncompressed zip holding a native Program flatbuffer and, when the
program references constants, those tensors as safetensors. Member names are fixed,
so renaming the package does not break it:

    program.ptg           native Program flatbuffer (file identifier "NPTG")
    program.safetensors   referenced constants, content-deduped (owners only)
    aliases.json          duplicate data_key -> owner key, only when duplicates exist
    metadata.json         producer-defined name -> JSON scalar or list, when given
    annotations.json      names of model boundaries per method, when given; last

Byte-identical *immutable* tensors (same dtype, shape, and content) are stored
once: the first key owns the safetensors entry and the rest alias to it. An owner
is always a real safetensors key and never appears in the alias map, so resolution
is ``owner = aliases.get(key, key)``.

Tensor data is laid out so a reader can map the package and use constants in
place: the data section of program.safetensors starts 64-byte aligned in the
file, padded through a zip extra field, and so does each tensor. safetensors
forbids holes in its byte buffer, so zero-filled U8 entries named
``__padding__.<n>`` fill the gaps; readers skip them, and no data key may start
with ``__padding__``.

An alias means only "these keys had identical bytes at save time, so one copy was
stored". It never asserts that two keys share runtime state, which is why mutable
keys are excluded from dedup entirely -- see _dedup. Do not overload aliases to
express mutable alias topology; that would need explicit storage groups in the
format.

Sits alongside the PTE and PTD serializers here because the format is independent
of any backend: write_ptn treats the graph blob as opaque bytes. Its producer is
``exir.native.to_native``, whose NativeProgramManager.save calls it.

Members carry fixed metadata (timestamp, permissions, host system) rather than the
writer's clock, so equal inputs give byte-identical packages.

The safetensors payload is written a tensor at a time, straight into the zip entry,
so the writer never materializes the whole model as Python bytes. Owner tensors are
still retained until the write completes, and normalizing non-CPU or non-contiguous
inputs can allocate tensor copies. The header is emitted here by hand because
safetensors.torch.save_file goes through _flatten, which converts every tensor to
bytes before writing anything. Reading goes through the real library, so the tests
validate this writer against it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zipfile

import torch

PTG_ENTRY = "program.ptg"
SAFETENSORS_ENTRY = "program.safetensors"
ALIASES_ENTRY = "aliases.json"
METADATA_ENTRY = "metadata.json"
ANNOTATIONS_ENTRY = "annotations.json"
_SAFETENSORS_METADATA_KEY = "__metadata__"

# Tensor data starts on this boundary in the file, so a reader that maps the
# package can use constants in place. Each constant starts on it too; sample
# tensors start at a multiple of their element size.
_DATA_ALIGNMENT = 64
# Names of the zero-filled entries that pad constants to _DATA_ALIGNMENT, since
# safetensors forbids holes. Readers skip them.
_PADDING_PREFIX = "__padding__"
# metadata.json names written only through write_ptn's imports:
# import.<data key> names the base llm name of a constant the package imports
# from a base package.
_IMPORT_PREFIX = "import."
# Zip extra-field id for padding, as used by Android's zipalign: a u16 alignment
# followed by zeros.
_ALIGNMENT_EXTRA_ID = 0xD935
# Fixed part of a zip local file header, and the zip64 extra field Python's
# zipfile appends to it when force_zip64 is set.
_LOCAL_HEADER_SIZE = 30
_ZIP64_LOCAL_EXTRA_SIZE = 20

# Every member's zip metadata: the earliest zip timestamp, owner read/write, and
# Unix as the host system so the permissions are read as such.
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_ZIP_EXTERNAL_ATTR = 0o600 << 16
_ZIP_CREATE_SYSTEM = 3

# safetensors dtype codes; mirrors safetensors.torch._TYPES inverted.
_DTYPE_CODES: dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.complex64: "C64",
}
for _name, _code in (("uint16", "U16"), ("uint32", "U32"), ("uint64", "U64")):
    _dtype = getattr(torch, _name, None)
    if _dtype is not None:
        _DTYPE_CODES[_dtype] = _code


def _raw(tensor: torch.Tensor) -> memoryview:
    """A zero-copy byte view of a contiguous CPU tensor.

    Reinterpreting as uint8 keeps dtypes numpy cannot express, such as bfloat16,
    working; neither the view nor .numpy() copies.
    """
    return tensor.flatten().view(torch.uint8).numpy().data


def _content_signature(tensor: torch.Tensor) -> tuple[str, tuple[int, ...], str]:
    digest = hashlib.sha256()
    digest.update(_raw(tensor))
    return (str(tensor.dtype), tuple(tensor.shape), digest.hexdigest())


def _check_mutable_storage_aliases(
    constants: dict[str, torch.Tensor], mutable_keys: frozenset[str]
) -> None:
    """Reject alias topology that the current PTN data model cannot express.

    Immutable views may be materialized independently because their storage
    identity is not observable. If either of two distinct keys is mutable,
    separating shared source storage would change program semantics. The current
    format has no storage/view manifest, so fail rather than silently sever that
    alias.
    """
    keys_by_storage: dict[tuple[str, int, int], list[str]] = {}
    for key, tensor in constants.items():
        # All empty tensors have an unobservable zero-byte range and commonly
        # report data_ptr() == 0 even when their storages are unrelated.
        if tensor.numel() == 0:
            continue
        device_index = tensor.device.index if tensor.device.index is not None else -1
        storage = (
            tensor.device.type,
            device_index,
            tensor.untyped_storage().data_ptr(),
        )
        keys_by_storage.setdefault(storage, []).append(key)

    for keys in keys_by_storage.values():
        if len(keys) > 1 and any(key in mutable_keys for key in keys):
            names = sorted(keys)
            raise ValueError(
                "write_ptn: distinct data keys share source storage and at least "
                f"one is mutable: {names}. The current PTN format cannot preserve "
                "mutable alias topology; use one data key for one logical state "
                "object."
            )


def _dedup(
    constants: dict[str, torch.Tensor],
    mutable_keys: frozenset[str],
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Split constants into safetensors owners and a duplicate -> owner alias map.

    Only immutable keys are deduplicated. Equal bytes are not evidence that two
    mutable keys are the same runtime state: two independently mutable buffers can
    be zero-initialized to identical bytes and still need separate storage, so
    aliasing them would make a write to one visible through the other. A mutable
    key is therefore always its own owner, and never becomes an owner some other
    key aliases to.

    Immutable tensors sharing storage need no special handling: each owner's bytes
    are written independently. Distinct keys sharing storage when either is
    mutable are rejected, because writing them independently would silently break
    runtime aliasing and the current PTN format cannot encode their storage
    topology.
    """
    unknown_mutable = sorted(mutable_keys.difference(constants))
    if unknown_mutable:
        raise ValueError(
            "write_ptn: mutable_keys contains keys with no tensor data: "
            f"{unknown_mutable}"
        )

    for key, tensor in constants.items():
        if not isinstance(key, str):
            raise TypeError(
                f"write_ptn: tensor data key must be str, got {type(key).__name__}"
            )
        if key == _SAFETENSORS_METADATA_KEY:
            raise ValueError(
                f"write_ptn: {_SAFETENSORS_METADATA_KEY!r} is reserved by "
                "safetensors and cannot be a tensor data key."
            )
        if key.startswith(_PADDING_PREFIX):
            raise ValueError(
                f"write_ptn: data key {key!r} starts with {_PADDING_PREFIX!r}, "
                "which names padding."
            )
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"write_ptn: value for {key!r} must be a Tensor, got "
                f"{type(tensor).__name__}"
            )
        if tensor.dtype not in _DTYPE_CODES:
            # Preflight before opening the destination. This does not make the
            # complete save atomic, but predictable schema errors must not destroy
            # an existing valid artifact.
            raise KeyError(
                f"write_ptn: safetensors cannot represent dtype {tensor.dtype} "
                f"for data key {key!r}"
            )

    _check_mutable_storage_aliases(constants, mutable_keys)
    owners: dict[str, torch.Tensor] = {}
    aliases: dict[str, str] = {}
    owner_by_content: dict[tuple[str, tuple[int, ...], str], str] = {}
    # Keys claim bytes in sorted order, forward's first, so adding a method to a
    # package never renames forward's constants.
    for key in sorted(
        constants, key=lambda name: (not name.startswith("forward/"), name)
    ):
        tensor = constants[key].detach().cpu().contiguous()
        if key in mutable_keys:
            owners[key] = tensor
            continue
        signature = _content_signature(tensor)
        owner = owner_by_content.get(signature)
        if owner is None:
            owner_by_content[signature] = key
            owners[key] = tensor
        else:
            aliases[key] = owner
    return owners, aliases


def _zip_entry(name: str) -> zipfile.ZipInfo:
    """A stored member with fixed metadata, so equal inputs write equal bytes."""
    info = zipfile.ZipInfo(name, _ZIP_DATE_TIME)
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = _ZIP_EXTERNAL_ATTR
    info.create_system = _ZIP_CREATE_SYSTEM
    return info


def _safetensors_header(
    owners: dict[str, torch.Tensor], alignment: int
) -> tuple[bytes, list[tuple[str, torch.Tensor | None, int]]]:
    """Encode the safetensors length prefix and JSON header.

    Returns the encoded bytes and the entries to write data for, in order: each
    name, its tensor (None for padding) and its size. Data is laid out widest
    element first, so with the data section aligned every tensor starts at a
    multiple of its element size. A zero-filled padding entry moves any tensor
    that would start off a multiple of `alignment` onto one, since safetensors
    forbids holes. The header is space-padded so the data section begins
    _DATA_ALIGNMENT-aligned relative to the start of the member.
    """
    offsets: dict[str, tuple[int, int]] = {}
    padding: dict[str, list[int]] = {}
    layout: list[tuple[str, torch.Tensor | None, int]] = []
    offset = 0
    for key in sorted(owners, key=lambda key: -owners[key].element_size()):
        gap = -offset % alignment
        if gap:
            name = f"{_PADDING_PREFIX}.{len(padding)}"
            padding[name] = [offset, offset + gap]
            layout.append((name, None, gap))
            offset += gap
        tensor = owners[key]
        size = tensor.numel() * tensor.element_size()
        offsets[key] = (offset, offset + size)
        layout.append((key, tensor, size))
        offset += size

    header: dict[str, dict[str, object]] = {
        key: {
            "dtype": _DTYPE_CODES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": list(offsets[key]),
        }
        for key, tensor in owners.items()
    }
    for name, (begin, end) in padding.items():
        header[name] = {
            "dtype": "U8",
            "shape": [end - begin],
            "data_offsets": [begin, end],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-8 - len(encoded)) % _DATA_ALIGNMENT)
    return len(encoded).to_bytes(8, "little") + encoded, layout


def _write_safetensors(
    pkg: zipfile.ZipFile,
    owners: dict[str, torch.Tensor],
    entry: str = SAFETENSORS_ENTRY,
    alignment: int = 1,
) -> None:
    """Stream a safetensors member into `pkg` with its data section aligned and
    each tensor starting at a multiple of `alignment`."""
    header, layout = _safetensors_header(owners, alignment)
    size = len(header) + sum(nbytes for _, _, nbytes in layout)
    zip64 = size > zipfile.ZIP64_LIMIT

    zinfo = _zip_entry(entry)
    local_header_size = (
        _LOCAL_HEADER_SIZE
        + len(entry.encode("utf-8"))
        + (_ZIP64_LOCAL_EXTRA_SIZE if zip64 else 0)
    )
    assert pkg.fp is not None
    # The padding field needs 6 bytes of its own: id, length and the u16.
    data_start = pkg.fp.tell() + local_header_size + 6
    padding = (-data_start) % _DATA_ALIGNMENT
    zinfo.extra = (
        _ALIGNMENT_EXTRA_ID.to_bytes(2, "little")
        + (2 + padding).to_bytes(2, "little")
        + _DATA_ALIGNMENT.to_bytes(2, "little")
        + bytes(padding)
    )

    with pkg.open(zinfo, "w", force_zip64=zip64) as stream:
        stream.write(header)
        for _, tensor, nbytes in layout:
            stream.write(bytes(nbytes) if tensor is None else _raw(tensor))


MetadataValue = bool | int | float | str | list[bool | int | float | str]


def _check_metadata(
    metadata: dict[str, MetadataValue], where: str, allow_imports: bool = False
) -> None:
    """Names are non-empty strings; values are JSON scalars or flat lists of them.

    Floats must be finite: JSON has no infinity or NaN. Names under import.
    are write_ptn's own unless `allow_imports`.
    """
    if not isinstance(metadata, dict):
        raise TypeError(f"{where}: metadata must be a dict.")

    def check_scalar(name: str, value: object) -> None:
        if not isinstance(value, (bool, int, float, str)):
            raise TypeError(
                f"{where}: metadata {name!r} holds a {type(value).__name__}; "
                "values are bool, int, float, str, or a list of those."
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{where}: metadata {name!r} holds a non-finite float.")

    for name, value in metadata.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"{where}: metadata names must be non-empty strings.")
        if not allow_imports and name.startswith(_IMPORT_PREFIX):
            raise ValueError(
                f"{where}: metadata {name!r} is reserved; declare imports "
                "through write_ptn's imports."
            )
        for item in value if isinstance(value, list) else [value]:
            check_scalar(name, item)


_ANNOTATIONS_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
# The C++ reader parses each version part into a uint32_t.
_MAX_VERSION_PART = (1 << 32) - 1
_ANNOTATIONS_FIELDS = frozenset({"version", "methods", "ties"})
# The C++ reader's JSON limits, runtime/deserialize/Limits.h.
_MAX_JSON_BYTES = 64 << 20
_MAX_JSON_VALUES = 1 << 20
_MAX_JSON_DEPTH = 64


def _version_parts(version: object) -> tuple[int, int] | None:
    """MAJOR.MINOR as the C++ reader parses it, or None when it refuses it."""
    match = (
        _ANNOTATIONS_VERSION.fullmatch(version) if isinstance(version, str) else None
    )
    # A uint32_t has at most 10 digits; checking the length first keeps int()
    # off arbitrarily long digit strings.
    if match is None or any(len(part) > 10 for part in match.groups()):
        return None
    major, minor = (int(part) for part in match.groups())
    if max(major, minor) > _MAX_VERSION_PART:
        return None
    return major, minor


def accepts_annotations_version(version: object, supported: str) -> bool:
    """Whether a reader implementing version `supported` of a namespace reads
    one at `version`: the same major and a minor at most its own, since a minor
    only adds. A malformed `version` is never accepted.

    Raises:
        ValueError: If `supported` is not MAJOR.MINOR.
    """
    newest = _version_parts(supported)
    if newest is None:
        raise ValueError(f"supported version {supported!r} is not MAJOR.MINOR.")
    found = _version_parts(version)
    return found is not None and found[0] == newest[0] and found[1] <= newest[1]


def _check_names(names: object, where: str) -> None:
    if not isinstance(names, dict) or not all(
        isinstance(key, str) and key and isinstance(value, str) and value
        for key, value in names.items()
    ):
        raise TypeError(f"{where} must map non-empty strings to non-empty strings.")


def _check_annotations(annotations: object, where: str) -> None:
    """Each namespace has a MAJOR.MINOR version, a methods dict of name ->
    reference dicts and, optionally, a ties dict, and nothing else."""
    if not isinstance(annotations, dict):
        raise TypeError(f"{where}: annotations must be a dict.")
    for ns, body in annotations.items():
        if not isinstance(ns, str) or not ns or not isinstance(body, dict):
            raise TypeError(f"{where}: each namespace is a non-empty name -> dict.")
        unknown = sorted(set(body) - _ANNOTATIONS_FIELDS)
        if unknown:
            raise ValueError(f"{where}: namespace {ns!r} has unknown fields {unknown}.")
        if _version_parts(body.get("version")) is None:
            raise ValueError(f"{where}: namespace {ns!r} needs a MAJOR.MINOR version.")
        methods = body.get("methods")
        if not isinstance(methods, dict):
            raise TypeError(f"{where}: namespace {ns!r} needs a methods dict.")
        for method, names in methods.items():
            if not isinstance(method, str) or not method:
                raise TypeError(
                    f"{where}: {ns}.methods keys must be non-empty strings."
                )
            _check_names(names, f"{where}: {ns}.methods.{method}")
        if "ties" in body:
            _check_names(body["ties"], f"{where}: {ns}.ties")


def _json_values(value: object, depth: int, where: str) -> int:
    """The values of a JSON document as the C++ reader counts them: every
    object, array and scalar, but not object keys. Refuses nesting deeper than
    that reader allows."""
    if depth > _MAX_JSON_DEPTH:
        raise ValueError(f"{where}: annotations exceed the JSON depth limit.")
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, list):
        children = value
    else:
        return 1
    return 1 + sum(_json_values(child, depth + 1, where) for child in children)


def _check_json_limits(doc: object, size: int, where: str) -> None:
    """Refuses a JSON document of `size` bytes that the C++ reader would
    refuse for its size, depth or number of values."""
    if size > _MAX_JSON_BYTES:
        raise ValueError(f"{where}: annotations exceed {_MAX_JSON_BYTES} bytes.")
    if _json_values(doc, 0, where) > _MAX_JSON_VALUES:
        raise ValueError(f"{where}: annotations exceed the JSON value limit.")


def _encode_annotations(annotations: object, where: str) -> str | None:
    """annotations.json for `annotations`, or None when there are none.
    Refuses annotations that the C++ reader would refuse; their shape keeps
    them within its depth limit."""
    _check_annotations(annotations, where)
    if not annotations:
        return None
    encoded = json.dumps(annotations, indent=1, sort_keys=True)
    _check_json_limits(annotations, len(encoded), where)
    return encoded


def _check_import_key(key: object, where: str) -> None:
    if not isinstance(key, str) or not key:
        raise TypeError(f"{where}: imported data keys must be non-empty strings.")
    if key == _SAFETENSORS_METADATA_KEY or key.startswith(_PADDING_PREFIX):
        raise ValueError(f"{where}: imported data key {key!r} is reserved.")


def _encode_imports(
    imports: dict[str, str], constants: dict[str, torch.Tensor], where: str
) -> dict[str, MetadataValue]:
    """The metadata entries listing `imports`, data key -> base llm name, which
    the package binds but does not store."""
    if not isinstance(imports, dict):
        raise TypeError(f"{where}: imports must be a dict.")
    for key, name in imports.items():
        _check_import_key(key, where)
        if not isinstance(name, str) or not name:
            raise TypeError(f"{where}: import base names must be non-empty strings.")
        if key in constants:
            raise ValueError(f"{where}: {key!r} is both imported and stored.")
    return {_IMPORT_PREFIX + key: name for key, name in imports.items()}


def _decode_imports(metadata: dict[str, MetadataValue], where: str) -> dict[str, str]:
    """The imports metadata names, data key -> base llm name."""
    imports: dict[str, str] = {}
    for name, value in metadata.items():
        if not name.startswith(_IMPORT_PREFIX):
            continue
        key = name[len(_IMPORT_PREFIX) :]
        if not key or not isinstance(value, str) or not value:
            raise ValueError(
                f"{where}: metadata {name!r} must import a key from a non-empty "
                "base name."
            )
        _check_import_key(key, where)
        imports[key] = value
    return imports


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return obj


def write_ptn(
    path: str,
    ptg: bytes,
    constants: dict[str, torch.Tensor],
    mutable_keys: frozenset[str] = frozenset(),
    metadata: dict[str, MetadataValue] | None = None,
    annotations: dict[str, dict[str, object]] | None = None,
    imports: dict[str, str] | None = None,
) -> None:
    """Write a .ptn package, streaming the constants a tensor at a time.

    Args:
        path: Destination .ptn path. Member names inside are fixed, so the
            filename carries no meaning and the package survives a rename.
        ptg: Serialized native Program flatbuffer.
        constants: Every data key the program references, mapped to its tensor.
        mutable_keys: Keys whose runtime state is mutable. Excluded from content
            dedup, since equal bytes do not make two mutable buffers the same
            state. Passed in rather than derived here, so this stays independent of
            the graph format. Every mutable key must occur in ``constants``.
        metadata: Producer-defined values a runtime reads by name, such as an
            LLM's cache geometry; written as metadata.json when non-empty.
        annotations: Names of the program's model boundaries by namespace,
            written as annotations.json, the last member, when non-empty.
        imports: Data keys the program binds but whose bytes the package
            leaves to a base package, each mapped to the base's llm name of
            that constant. Listed in metadata.json; never in ``constants``.

    Raises:
        KeyError: If a constant has a dtype safetensors cannot represent.
        TypeError: If a data key is not a string, a value is not a tensor,
            metadata is not a name -> scalar-or-list dict, annotations are
            not namespace -> dicts of string maps, or imports are not a
            non-empty-string -> non-empty-string dict.
        ValueError: If mutable-key policy is inconsistent, a data key is reserved,
            a metadata float is not finite or its name is under import.,
            an annotations namespace has an unknown field or no MAJOR.MINOR
            version, or exceeds the runtime's JSON limits, or an imported key
            is reserved or also a constant.
    """
    # TODO: save atomically. This opens the destination directly, so a failure
    # part way through truncates an existing valid package. Write to a temporary
    # file beside the destination and os.replace it once complete.
    metadata = metadata or {}
    _check_metadata(metadata, "write_ptn")
    if imports is None:
        imports = {}
    metadata = {**metadata, **_encode_imports(imports, constants, "write_ptn")}
    encoded_annotations = (
        None if annotations is None else _encode_annotations(annotations, "write_ptn")
    )
    owners, aliases = _dedup(constants, mutable_keys)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    # ZIP_STORED keeps entries byte-addressable; allowZip64 lifts the format's
    # 4GiB per-entry and total-size limits.
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED, allowZip64=True) as pkg:
        pkg.writestr(_zip_entry(PTG_ENTRY), ptg)
        if owners:
            _write_safetensors(pkg, owners, alignment=_DATA_ALIGNMENT)
            if aliases:
                pkg.writestr(
                    _zip_entry(ALIASES_ENTRY),
                    json.dumps(aliases, indent=2, sort_keys=True),
                )
        if metadata:
            pkg.writestr(
                _zip_entry(METADATA_ENTRY),
                json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False),
            )
        if encoded_annotations is not None:
            pkg.writestr(_zip_entry(ANNOTATIONS_ENTRY), encoded_annotations)


def read_metadata(path: str) -> dict[str, MetadataValue]:
    """The package's metadata.json, or an empty dict when it has none.

    Raises:
        TypeError: If metadata.json is not a name -> scalar-or-list object.
        ValueError: If metadata.json is not valid JSON or repeats a name.
    """
    with zipfile.ZipFile(path) as pkg:
        if METADATA_ENTRY not in pkg.namelist():
            return {}
        metadata = json.loads(pkg.read(METADATA_ENTRY), object_pairs_hook=_unique_keys)
    _check_metadata(metadata, "read_metadata", allow_imports=True)
    _decode_imports(metadata, "read_metadata")
    return metadata


def read_imports(path: str) -> dict[str, str]:
    """The constants the package imports from a base package, data key -> the
    base's llm name; empty when it imports none.

    Raises:
        ValueError: As read_metadata, or if an import is malformed.
    """
    return _decode_imports(read_metadata(path), "read_imports")


def read_annotations(path: str) -> dict[str, object]:
    """The package's annotations.json, or an empty dict when it has none.

    Readers check only the namespaces they use, so this checks no more than that
    the member is stored and is a JSON object within the runtime's JSON limits.

    Raises:
        ValueError: If annotations.json is compressed, exceeds those limits, has
            a duplicate key or is not a JSON object.
    """
    where = "read_annotations"
    with zipfile.ZipFile(path) as pkg:
        if ANNOTATIONS_ENTRY not in pkg.namelist():
            return {}
        info = pkg.getinfo(ANNOTATIONS_ENTRY)
        # A compressed member could inflate past the size its header claims.
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{where}: {ANNOTATIONS_ENTRY} is not stored.")
        if info.file_size > _MAX_JSON_BYTES:
            raise ValueError(f"{where}: annotations exceed {_MAX_JSON_BYTES} bytes.")
        data = pkg.read(info)
    try:
        annotations = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except RecursionError as error:
        raise ValueError(
            f"{where}: annotations exceed the JSON depth limit."
        ) from error
    _check_json_limits(annotations, len(data), where)
    if not isinstance(annotations, dict):
        raise ValueError(f"{where}: {ANNOTATIONS_ENTRY} is not an object.")
    return annotations


def _imports_read_ptn_allows(path: str, allow_imports: bool) -> dict[str, str]:
    imports = read_imports(path)
    if imports and not allow_imports:
        raise ValueError(
            f"read_ptn: the package imports {sorted(imports)} from a base "
            "package; pass allow_imports=True and name them with read_imports."
        )
    return imports


def read_ptn(
    path: str, allow_imports: bool = False
) -> tuple[bytes, dict[str, torch.Tensor]]:
    """Inverse of write_ptn, with aliases resolved back to their owner's tensor.

    Returns every data key the package stores, owners and aliases alike,
    without padding entries. Used by the tests to verify the round-trip; the
    lowering path only ever writes. A package that imports constants is
    refused unless `allow_imports`, so they are never silently missing: then
    the result lacks them, and read_imports names them.

    Raises:
        ValueError: If an alias names a key with no safetensors entry, a key is
            both an owner and an alias, or an alias key is reserved, or the
            package imports constants and `allow_imports` is false, or one of
            them is also stored.
    """
    imports = _imports_read_ptn_allows(path, allow_imports)
    from safetensors.torch import load as safetensors_load

    with zipfile.ZipFile(path) as pkg:
        entries = set(pkg.namelist())
        ptg = pkg.read(PTG_ENTRY)
        stored: dict[str, torch.Tensor] = (
            safetensors_load(pkg.read(SAFETENSORS_ENTRY))
            if SAFETENSORS_ENTRY in entries
            else {}
        )
        owners = {
            key: tensor
            for key, tensor in stored.items()
            if not key.startswith(_PADDING_PREFIX)
        }
        aliases: dict[str, str] = {}
        if ALIASES_ENTRY in entries:
            raw_aliases = json.loads(pkg.read(ALIASES_ENTRY))
            if not isinstance(raw_aliases, dict):
                raise ValueError("read_ptn: aliases.json must contain a JSON object.")
            for key, owner in raw_aliases.items():
                if not isinstance(key, str) or not isinstance(owner, str):
                    raise ValueError(
                        "read_ptn: every alias and owner name must be a string."
                    )
                if key == _SAFETENSORS_METADATA_KEY:
                    raise ValueError(
                        f"read_ptn: alias key {_SAFETENSORS_METADATA_KEY!r} is "
                        "reserved by safetensors."
                    )
                if key.startswith(_PADDING_PREFIX):
                    raise ValueError(
                        f"read_ptn: alias key {key!r} starts with "
                        f"{_PADDING_PREFIX!r}, which names padding."
                    )
                aliases[key] = owner

    constants = dict(owners)
    for key, owner in aliases.items():
        if owner not in owners:
            raise ValueError(
                f"read_ptn: alias {key!r} names owner {owner!r}, which has no "
                f"safetensors entry."
            )
        if key in owners:
            raise ValueError(
                f"read_ptn: {key!r} is both a safetensors owner and an alias."
            )
        constants[key] = owners[owner]
    if stored_imports := sorted(constants.keys() & imports.keys()):
        raise ValueError(f"read_ptn: {stored_imports} are both imported and stored.")
    return ptg, constants


__all__ = [
    "ALIASES_ENTRY",
    "ANNOTATIONS_ENTRY",
    "METADATA_ENTRY",
    "PTG_ENTRY",
    "SAFETENSORS_ENTRY",
    "accepts_annotations_version",
    "read_annotations",
    "read_imports",
    "read_metadata",
    "read_ptn",
    "write_ptn",
]
