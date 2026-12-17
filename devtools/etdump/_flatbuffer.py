# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read ETDump FlatBuffers into the dataclasses used by Inspector.

Regenerate the bindings from this directory with
`flatc --python --gen-onefile etdump_schema_flatcc.fbs`.
"""

import struct
from typing import Optional

from executorch.devtools.etdump import (
    etdump_schema_flatcc_generated as fb,
    schema_flatcc as schema,
)

_VALUE_TYPES = {
    fb.ValueType.Null: schema.ValueType.NULL.value,
    fb.ValueType.Int: schema.ValueType.INT.value,
    fb.ValueType.Bool: schema.ValueType.BOOL.value,
    fb.ValueType.Float: schema.ValueType.FLOAT.value,
    fb.ValueType.Double: schema.ValueType.DOUBLE.value,
    fb.ValueType.Tensor: schema.ValueType.TENSOR.value,
    fb.ValueType.TensorList: schema.ValueType.TENSOR_LIST.value,
    fb.ValueType.String: schema.ValueType.STRING.value,
}


def _decode_tensor(tensor: fb.Tensor) -> schema.Tensor:
    return schema.Tensor(
        scalar_type=schema.ScalarType(tensor.ScalarType()),
        sizes=tensor.SizesAsNumpy().tolist(),
        strides=tensor.StridesAsNumpy().tolist(),
        offset=tensor.Offset(),
    )


def _decode_value(value: fb.Value) -> schema.Value:
    tensor = value.Tensor()
    tensor_list = value.TensorList()
    int_value = value.IntValue()
    float_value = value.FloatValue()
    double_value = value.DoubleValue()
    bool_value = value.BoolValue()
    output = value.Output()
    value_type = value.Val()
    return schema.Value(
        val=_VALUE_TYPES.get(value_type, str(value_type)),
        tensor=_decode_tensor(tensor) if tensor is not None else None,
        tensor_list=(
            schema.TensorList(
                [
                    _decode_tensor(tensor_list.Tensors(i))
                    for i in range(tensor_list.TensorsLength())
                ]
            )
            if tensor_list is not None
            else None
        ),
        int_value=schema.Int(int_value.IntVal()) if int_value is not None else None,
        float_value=(
            schema.Float(float_value.FloatVal()) if float_value is not None else None
        ),
        double_value=(
            schema.Double(double_value.DoubleVal())
            if double_value is not None
            else None
        ),
        bool_value=(
            schema.Bool(bool_value.BoolVal()) if bool_value is not None else None
        ),
        output=schema.Bool(output.BoolVal()) if output is not None else None,
    )


def _decode_string(value: Optional[bytes]) -> Optional[str]:
    return value.decode("utf-8") if value is not None else None


def _decode_event(event: fb.Event) -> schema.Event:
    profile = event.ProfileEvent()
    allocation = event.AllocationEvent()
    debug = event.DebugEvent()
    return schema.Event(
        profile_event=(
            schema.ProfileEvent(
                name=_decode_string(profile.Name()),
                chain_index=profile.ChainIndex(),
                instruction_id=profile.InstructionId(),
                delegate_debug_id_int=profile.DelegateDebugIdInt(),
                delegate_debug_id_str=_decode_string(profile.DelegateDebugIdStr()),
                # Read the whole byte vector with a single copy into bytes.
                delegate_debug_metadata=(
                    None
                    if profile.DelegateDebugMetadataIsNone()
                    else profile.DelegateDebugMetadataAsNumpy().tobytes()
                ),
                start_time=profile.StartTime(),
                end_time=profile.EndTime(),
            )
            if profile is not None
            else None
        ),
        allocation_event=(
            schema.AllocationEvent(
                allocation.AllocatorId(), allocation.AllocationSize()
            )
            if allocation is not None
            else None
        ),
        debug_event=(
            schema.DebugEvent(
                name=_decode_string(debug.Name()),
                chain_index=debug.ChainIndex(),
                instruction_id=debug.InstructionId(),
                delegate_debug_id_int=debug.DelegateDebugIdInt(),
                delegate_debug_id_str=_decode_string(debug.DelegateDebugIdStr()),
                debug_entry=_decode_value(debug.DebugEntry()),
            )
            if debug is not None
            else None
        ),
    )


def _decode_run(run: fb.RunData) -> schema.RunData:
    return schema.RunData(
        name=run.Name().decode("utf-8"),
        bundled_input_index=run.BundledInputIndex(),
        allocators=(
            None
            if run.AllocatorsIsNone()
            else [
                schema.Allocator(run.Allocators(i).Name().decode("utf-8"))
                for i in range(run.AllocatorsLength())
            ]
        ),
        events=(
            None
            if run.EventsIsNone()
            else [_decode_event(run.Events(i)) for i in range(run.EventsLength())]
        ),
    )


def decode_etdump(data: bytes, size_prefixed: bool) -> schema.ETDumpFlatCC:
    """Decode an ETDump with an optional four-byte FlatBuffers size prefix."""
    offset = 4 if size_prefixed else 0
    if len(data) < offset + 8 or not fb.ETDump.ETDumpBufferHasIdentifier(
        data, 0, size_prefixed=size_prefixed
    ):
        raise ValueError("Invalid ETDump FlatBuffer identifier")

    buffer = memoryview(data)
    if size_prefixed:
        (size,) = struct.unpack_from("<I", buffer)
        if size < 8 or size > len(data) - offset:
            raise ValueError("Invalid ETDump FlatBuffer size prefix")
        buffer = buffer[: offset + size]

    (root_offset,) = struct.unpack_from("<I", buffer, offset)
    if not 8 <= root_offset <= len(buffer) - offset - 4:
        raise ValueError("Invalid ETDump FlatBuffer root offset")

    try:
        dump = fb.ETDump.GetRootAs(buffer, offset)
        if dump.RunDataIsNone():
            raise ValueError("ETDump FlatBuffer is missing run data")
        return schema.ETDumpFlatCC(
            version=dump.Version(),
            run_data=[
                _decode_run(dump.RunData(i)) for i in range(dump.RunDataLength())
            ],
        )
    except (AttributeError, IndexError, struct.error, TypeError, ValueError) as error:
        raise ValueError(f"Invalid ETDump FlatBuffer: {error}") from error
