# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

from executorch.backends.cuda.cuda_weight_collector import (
    AOTI_DEVICE_TYPE_CUDA,
    CudaAotiVariant,
    CudaWeightEntry,
    decode_cuda_aoti_metadata,
    encode_cuda_aoti_metadata,
)
from executorch.backends.cuda.merge_ptes import (
    CudaPteInput,
    main as merge_main,
    merge_cuda_pte_files,
)
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir._serialize._program import (
    deserialize_pte_binary,
    PTEFile,
    serialize_pte_binary,
)
from executorch.exir._serialize.data_serializer import DataEntry, DataPayload
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.schema import (
    BackendDelegate,
    BackendDelegateDataReference,
    BackendDelegateInlineData,
    ContainerMetadata,
    DataLocation,
    ExecutionPlan,
    Program,
    SubsegmentOffsets,
)
from executorch.extension.flat_tensor.serialize.serialize import FlatTensorSerializer


@patch("executorch.backends.cuda.merge_ptes.torch.version.hip", None)
class TestMergeCudaPtes(unittest.TestCase):
    def _write_artifact(
        self,
        directory: Path,
        target_sm: int,
        so_data: bytes,
        weight_data: bytes,
        *,
        fqn: str = "model.weight",
        weight_key: str = "cuda_fqn_weight:cuda:model.weight",
        ptx_compute: int | None = None,
        data_name: str | None = None,
        extra_specs: Sequence[tuple[str, bytes]] = (),
        offgraph_kv_nbytes: int | None = None,
    ) -> CudaPteInput:
        if ptx_compute is None:
            ptx_compute = target_sm
        so_key = hashlib.sha256(so_data).hexdigest() + "_so_blob"
        entry = CudaWeightEntry(
            fqn=fqn,
            storage_key=weight_key,
            storage_nbytes=len(weight_data),
            dtype=1,
            device_type=AOTI_DEVICE_TYPE_CUDA,
            storage_offset=0,
            sizes=(len(weight_data),),
            strides=(1,),
        )
        entries = [entry]
        if offgraph_kv_nbytes is not None:
            entries.append(
                CudaWeightEntry(
                    fqn="__et_offgraph_kv_layer_0_k",
                    storage_key="cuda_fqn_weight:cuda:__et_offgraph_kv_layer_0_k",
                    storage_nbytes=offgraph_kv_nbytes,
                    dtype=1,
                    device_type=AOTI_DEVICE_TYPE_CUDA,
                    storage_offset=0,
                    sizes=(offgraph_kv_nbytes,),
                    strides=(1,),
                )
            )
        metadata = encode_cuda_aoti_metadata(
            [CudaAotiVariant(target_sm, ptx_compute, so_key)], entries
        )
        compile_specs = [CompileSpec("method_name", b"forward")]
        compile_specs.append(
            CompileSpec("cuda_include_ptx", b"ON" if ptx_compute else b"OFF")
        )
        if data_name is not None:
            compile_specs.append(CompileSpec("data_name", data_name.encode()))
        compile_specs += [CompileSpec(key, value) for key, value in extra_specs]
        delegate = BackendDelegate(
            id="CudaBackend",
            processed=BackendDelegateDataReference(DataLocation.INLINE, 0),
            compile_specs=compile_specs,
        )
        program = Program(
            version=0,
            execution_plan=[
                ExecutionPlan(
                    name="forward",
                    container_meta_type=ContainerMetadata("", ""),
                    values=[],
                    inputs=[],
                    outputs=[],
                    chains=[],
                    operators=[],
                    delegates=[delegate],
                    non_const_buffer_sizes=[],
                )
            ],
            constant_buffer=[],
            backend_delegate_data=[BackendDelegateInlineData(metadata)],
            segments=[],
            constant_segment=SubsegmentOffsets(0, []),
        )
        store = NamedDataStore()
        store.add_named_data(so_key, so_data)
        pte_path = directory / "model.pte"
        with pte_path.open("wb") as output:
            serialize_pte_binary(
                PTEFile(
                    program=program, named_data=store.get_named_data_store_output()
                ),
                extract_delegate_segments=True,
            ).write_to_file(output)

        ptd_path = directory / "aoti_cuda_blob.ptd"
        serializer = FlatTensorSerializer()
        with ptd_path.open("wb") as output:
            serializer.serialize(
                DataPayload(
                    buffers=[weight_data],
                    named_data={weight_key: DataEntry(0, 1, None)},
                )
            ).write_to_file(output)
        return CudaPteInput(
            pte_path=pte_path,
            ptd_path=ptd_path,
        )

    @staticmethod
    def _write_merged_artifact(
        directory: Path,
        inputs: Sequence[CudaPteInput],
        fallback: CudaPteInput,
    ) -> CudaPteInput:
        pte_path = directory / "model.pte"
        with pte_path.open("wb") as output:
            merge_cuda_pte_files(inputs, fallback).write_to_file(output)
        return CudaPteInput(pte_path=pte_path, ptd_path=inputs[0].ptd_path)

    def test_merges_variants_and_keeps_one_weight_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sm80 = root / "sm80"
            sm120 = root / "sm120"
            sm80.mkdir()
            sm120.mkdir()
            inputs = [
                self._write_artifact(
                    sm80, 80, b"sm80-so", b"shared-weight", data_name="model_sm80"
                ),
                self._write_artifact(
                    sm120, 120, b"sm120-so", b"shared-weight", data_name="model_sm120"
                ),
            ]

            merged = deserialize_pte_binary(bytes(merge_cuda_pte_files(inputs)))
            delegate = merged.program.execution_plan[0].delegates[0]
            payload = merged.program.backend_delegate_data[
                delegate.processed.index
            ].data
            metadata = decode_cuda_aoti_metadata(payload)
            self.assertEqual(
                [variant.target_sm for variant in metadata.variants], [80, 120]
            )
            self.assertEqual(
                [variant.ptx_compute for variant in metadata.variants], [0, 0]
            )
            self.assertFalse(
                any(variant.fallback_only for variant in metadata.variants)
            )
            self.assertEqual(len(metadata.entries), 1)
            self.assertEqual(metadata.entries[0].fqn, "model.weight")
            self.assertEqual(
                set(merged.named_data.pte_data),
                {
                    hashlib.sha256(b"sm80-so").hexdigest() + "_so_blob",
                    hashlib.sha256(b"sm120-so").hexdigest() + "_so_blob",
                },
            )
            self.assertEqual(
                {
                    spec.key
                    for spec in merged.program.execution_plan[0]
                    .delegates[0]
                    .compile_specs
                },
                {"method_name"},
            )

    def test_merges_variants_compiled_with_and_without_helion(self) -> None:
        # one method with Helion's kernels on SM89 and the default ones on SM120
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = []
            for target_sm, mode in ((120, b"OFF"), (89, b"ON")):
                directory = root / f"sm{target_sm}"
                directory.mkdir()
                specs = [
                    (key, mode)
                    for key in (
                        "helion_attention_mode",
                        "helion_attention_strict",
                        "helion_q4_zpf16_a8_kernel_mode",
                    )
                ]
                inputs.append(
                    self._write_artifact(
                        directory,
                        target_sm,
                        f"sm{target_sm}-so".encode(),
                        b"shared-weight",
                        extra_specs=specs,
                    )
                )
            merged = deserialize_pte_binary(bytes(merge_cuda_pte_files(inputs)))
            delegate = merged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                merged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                [variant.target_sm for variant in metadata.variants], [89, 120]
            )
            self.assertEqual(
                {spec.key for spec in delegate.compile_specs}, {"method_name"}
            )

    def test_uses_ptx_only_from_explicit_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sm80 = root / "sm80"
            sm120 = root / "sm120"
            fallback_dir = root / "fallback"
            sm80.mkdir()
            sm120.mkdir()
            fallback_dir.mkdir()
            inputs = [
                self._write_artifact(sm80, 80, b"sm80-so", b"weight"),
                self._write_artifact(
                    sm120,
                    120,
                    b"sm120-so",
                    b"weight",
                    ptx_compute=0,
                ),
            ]
            fallback = self._write_artifact(fallback_dir, 75, b"fallback-so", b"weight")

            merged = deserialize_pte_binary(
                bytes(merge_cuda_pte_files(inputs, fallback))
            )
            delegate = merged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                merged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                [variant.target_sm for variant in metadata.variants], [80, 120, 75]
            )
            self.assertEqual(
                [variant.ptx_compute for variant in metadata.variants], [0, 0, 75]
            )
            self.assertEqual(
                [variant.fallback_only for variant in metadata.variants],
                [False, False, True],
            )

    def test_remerge_preserves_existing_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("sm80", "sm90", "sm120", "fallback", "merged"):
                (root / name).mkdir()
            first_inputs = [
                self._write_artifact(
                    root / "sm80", 80, b"sm80-so", b"shared-weight", ptx_compute=0
                ),
                self._write_artifact(
                    root / "sm120",
                    120,
                    b"sm120-so",
                    b"shared-weight",
                    ptx_compute=0,
                ),
            ]
            fallback = self._write_artifact(
                root / "fallback", 75, b"fallback-so", b"shared-weight"
            )
            merged_input = self._write_merged_artifact(
                root / "merged", first_inputs, fallback
            )
            sm90 = self._write_artifact(
                root / "sm90", 90, b"sm90-so", b"shared-weight", ptx_compute=0
            )

            remerged = deserialize_pte_binary(
                bytes(merge_cuda_pte_files([merged_input, sm90]))
            )
            delegate = remerged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                remerged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                [
                    (variant.target_sm, variant.ptx_compute, variant.fallback_only)
                    for variant in metadata.variants
                ],
                [
                    (80, 0, False),
                    (90, 0, False),
                    (120, 0, False),
                    (75, 75, True),
                ],
            )
            assert remerged.named_data is not None
            fallback_key = metadata.variants[-1].so_blob_key
            fallback_entry = remerged.named_data.pte_data[fallback_key]
            self.assertEqual(
                bytes(remerged.named_data.buffers[fallback_entry.buffer_index]),
                b"fallback-so",
            )

    def test_remerge_replaces_different_inherited_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in (
                "sm80",
                "sm90",
                "fallback75",
                "fallback60",
                "replacement-fallback",
                "merged80",
                "merged90",
            ):
                (root / name).mkdir()
            sm80 = self._write_artifact(
                root / "sm80", 80, b"sm80-so", b"shared-weight", ptx_compute=0
            )
            fallback75 = self._write_artifact(
                root / "fallback75", 75, b"fallback75-so", b"shared-weight"
            )
            merged80 = self._write_merged_artifact(
                root / "merged80", [sm80], fallback75
            )
            sm90 = self._write_artifact(
                root / "sm90", 90, b"sm90-so", b"shared-weight", ptx_compute=0
            )
            fallback60 = self._write_artifact(
                root / "fallback60", 60, b"fallback60-so", b"shared-weight"
            )
            merged90 = self._write_merged_artifact(
                root / "merged90", [sm90], fallback60
            )
            replacement_fallback = self._write_artifact(
                root / "replacement-fallback",
                70,
                b"replacement-fallback-so",
                b"shared-weight",
            )

            remerged = deserialize_pte_binary(
                bytes(
                    merge_cuda_pte_files(
                        [merged80, merged90], fallback=replacement_fallback
                    )
                )
            )
            delegate = remerged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                remerged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                [
                    (variant.target_sm, variant.ptx_compute, variant.fallback_only)
                    for variant in metadata.variants
                ],
                [(80, 0, False), (90, 0, False), (70, 70, True)],
            )
            assert remerged.named_data is not None
            self.assertEqual(
                set(remerged.named_data.pte_data),
                {
                    hashlib.sha256(b"sm80-so").hexdigest() + "_so_blob",
                    hashlib.sha256(b"sm90-so").hexdigest() + "_so_blob",
                    hashlib.sha256(b"replacement-fallback-so").hexdigest() + "_so_blob",
                },
            )

    def test_remerge_rejects_different_inherited_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in (
                "sm80",
                "sm90",
                "fallback75",
                "fallback70",
                "merged80",
                "merged90",
            ):
                (root / name).mkdir()
            sm80 = self._write_artifact(
                root / "sm80", 80, b"sm80-so", b"shared-weight", ptx_compute=0
            )
            sm90 = self._write_artifact(
                root / "sm90", 90, b"sm90-so", b"shared-weight", ptx_compute=0
            )
            fallback75 = self._write_artifact(
                root / "fallback75", 75, b"fallback75-so", b"shared-weight"
            )
            fallback70 = self._write_artifact(
                root / "fallback70", 70, b"fallback70-so", b"shared-weight"
            )
            merged80 = self._write_merged_artifact(
                root / "merged80", [sm80], fallback75
            )
            merged90 = self._write_merged_artifact(
                root / "merged90", [sm90], fallback70
            )

            with self.assertRaisesRegex(ValueError, "fallback variants differ"):
                merge_cuda_pte_files([merged80, merged90])

    def test_remerge_coalesces_identical_inherited_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("sm80", "sm90", "fallback", "merged80", "merged90"):
                (root / name).mkdir()
            sm80 = self._write_artifact(
                root / "sm80", 80, b"sm80-so", b"shared-weight", ptx_compute=0
            )
            sm90 = self._write_artifact(
                root / "sm90", 90, b"sm90-so", b"shared-weight", ptx_compute=0
            )
            fallback = self._write_artifact(
                root / "fallback", 75, b"fallback-so", b"shared-weight"
            )
            merged80 = self._write_merged_artifact(root / "merged80", [sm80], fallback)
            merged90 = self._write_merged_artifact(root / "merged90", [sm90], fallback)

            remerged = deserialize_pte_binary(
                bytes(merge_cuda_pte_files([merged80, merged90]))
            )
            delegate = remerged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                remerged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                [
                    (variant.target_sm, variant.ptx_compute, variant.fallback_only)
                    for variant in metadata.variants
                ],
                [(80, 0, False), (90, 0, False), (75, 75, True)],
            )

    def test_remerge_allows_native_matching_fallback_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("sm75", "sm80", "fallback", "merged"):
                (root / name).mkdir()
            sm80 = self._write_artifact(
                root / "sm80", 80, b"sm80-so", b"shared-weight", ptx_compute=0
            )
            fallback = self._write_artifact(
                root / "fallback", 75, b"fallback-so", b"shared-weight"
            )
            merged = self._write_merged_artifact(root / "merged", [sm80], fallback)
            sm75 = self._write_artifact(
                root / "sm75", 75, b"sm75-so", b"shared-weight", ptx_compute=0
            )

            remerged = deserialize_pte_binary(
                bytes(merge_cuda_pte_files([merged, sm75]))
            )
            delegate = remerged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                remerged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                [
                    (variant.target_sm, variant.ptx_compute, variant.fallback_only)
                    for variant in metadata.variants
                ],
                [(75, 0, False), (80, 0, False), (75, 75, True)],
            )

    def test_rejects_merged_fallback_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("sm80", "sm90", "sm120", "fallback", "merged"):
                (root / name).mkdir()
            sm80 = self._write_artifact(
                root / "sm80", 80, b"sm80-so", b"shared-weight", ptx_compute=0
            )
            sm120 = self._write_artifact(
                root / "sm120", 120, b"sm120-so", b"shared-weight", ptx_compute=0
            )
            fallback = self._write_artifact(
                root / "fallback", 75, b"fallback-so", b"shared-weight"
            )
            merged = self._write_merged_artifact(
                root / "merged", [sm80, sm120], fallback
            )
            sm90 = self._write_artifact(
                root / "sm90", 90, b"sm90-so", b"shared-weight", ptx_compute=0
            )

            with self.assertRaisesRegex(ValueError, "exactly one PTX-capable"):
                merge_cuda_pte_files([sm90], fallback=merged)

    def test_preserves_no_ptx_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sm80 = root / "sm80"
            sm120 = root / "sm120"
            sm80.mkdir()
            sm120.mkdir()
            inputs = [
                self._write_artifact(sm80, 80, b"sm80-so", b"weight", ptx_compute=0),
                self._write_artifact(
                    sm120,
                    120,
                    b"sm120-so",
                    b"weight",
                    ptx_compute=0,
                ),
            ]

            merged = deserialize_pte_binary(bytes(merge_cuda_pte_files(inputs)))
            delegate = merged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                merged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                [variant.ptx_compute for variant in metadata.variants], [0, 0]
            )

    def test_rejects_different_weight_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sm80 = root / "sm80"
            sm120 = root / "sm120"
            sm80.mkdir()
            sm120.mkdir()
            inputs = [
                self._write_artifact(sm80, 80, b"sm80-so", b"first-weight"),
                self._write_artifact(sm120, 120, b"sm120-so", b"other-weight"),
            ]
            with self.assertRaisesRegex(ValueError, "weight content differs"):
                merge_cuda_pte_files(inputs)

    def test_offgraph_kv_entries_merge_without_stored_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sm80, sm90, fallback = root / "sm80", root / "sm90", root / "fallback"
            for directory in (sm80, sm90, fallback):
                directory.mkdir()
            inputs = [
                self._write_artifact(
                    sm80,
                    80,
                    b"sm80-so",
                    b"weight",
                    ptx_compute=0,
                    offgraph_kv_nbytes=64,
                ),
                self._write_artifact(
                    sm90,
                    90,
                    b"sm90-so",
                    b"weight",
                    ptx_compute=0,
                    offgraph_kv_nbytes=64,
                ),
            ]
            ptx = self._write_artifact(
                fallback, 80, b"ptx-so", b"weight", offgraph_kv_nbytes=64
            )
            merged = deserialize_pte_binary(
                bytes(merge_cuda_pte_files(inputs, ptx))
            ).program
            metadata = decode_cuda_aoti_metadata(merged.backend_delegate_data[0].data)
            self.assertEqual(
                [entry.fqn for entry in metadata.entries],
                ["model.weight", "__et_offgraph_kv_layer_0_k"],
            )
            self.assertEqual(
                [
                    (v.target_sm, v.ptx_compute, v.fallback_only)
                    for v in metadata.variants
                ],
                [(80, 0, False), (90, 0, False), (80, 80, True)],
            )

            other = root / "other"
            other.mkdir()
            mismatched = self._write_artifact(
                other, 90, b"sm90-so", b"weight", ptx_compute=0, offgraph_kv_nbytes=128
            )
            with self.assertRaisesRegex(ValueError, "weight metadata differs"):
                merge_cuda_pte_files([inputs[0], mismatched])

    def test_library_local_weight_keys_are_normalized_to_base(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sm80 = root / "sm80"
            sm120 = root / "sm120"
            sm80.mkdir()
            sm120.mkdir()
            inputs = [
                self._write_artifact(
                    sm80,
                    80,
                    b"sm80-so",
                    b"constant",
                    fqn="_tensor_constant0",
                    weight_key="cuda_fqn_weight:cuda:sm80-so:_tensor_constant0",
                ),
                self._write_artifact(
                    sm120,
                    120,
                    b"sm120-so",
                    b"constant",
                    fqn="_tensor_constant0",
                    weight_key="cuda_fqn_weight:cuda:sm120-so:_tensor_constant0",
                ),
            ]

            merged = deserialize_pte_binary(bytes(merge_cuda_pte_files(inputs)))
            delegate = merged.program.execution_plan[0].delegates[0]
            metadata = decode_cuda_aoti_metadata(
                merged.program.backend_delegate_data[delegate.processed.index].data
            )
            self.assertEqual(
                metadata.entries[0].storage_key,
                "cuda_fqn_weight:cuda:sm80-so:_tensor_constant0",
            )

    def test_rejects_duplicate_target_sm(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            inputs = [
                self._write_artifact(first, 80, b"first-so", b"weight"),
                self._write_artifact(second, 80, b"second-so", b"weight"),
            ]
            with self.assertRaisesRegex(ValueError, "Duplicate CUDA target sm80"):
                merge_cuda_pte_files(inputs)

    def test_rejects_fallback_without_ptx(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            regular_dir = root / "regular"
            fallback_dir = root / "fallback"
            regular_dir.mkdir()
            fallback_dir.mkdir()
            regular = self._write_artifact(regular_dir, 80, b"sm80-so", b"weight")
            fallback = self._write_artifact(
                fallback_dir,
                75,
                b"fallback-so",
                b"weight",
                ptx_compute=0,
            )

            with self.assertRaisesRegex(ValueError, "exactly one PTX-capable"):
                merge_cuda_pte_files([regular], fallback)

    def test_rejects_rocm(self) -> None:
        with patch(
            "executorch.backends.cuda.merge_ptes.torch.version.hip", "6.3"
        ), self.assertRaisesRegex(RuntimeError, "only NVIDIA CUDA"):
            merge_cuda_pte_files([])

    def test_cli_writes_merged_pte_and_reuses_base_ptd(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sm80 = root / "sm80"
            sm120 = root / "sm120"
            fallback_dir = root / "fallback"
            output = root / "output"
            sm80.mkdir()
            sm120.mkdir()
            fallback_dir.mkdir()
            first = self._write_artifact(sm80, 80, b"sm80-so", b"weight")
            second = self._write_artifact(sm120, 120, b"sm120-so", b"weight")
            fallback = self._write_artifact(fallback_dir, 75, b"fallback-so", b"weight")
            self.assertIsNotNone(first.ptd_path)
            output_pte = output / "model.pte"
            output_ptd = output / "aoti_cuda_blob.ptd"

            with patch(
                "sys.argv",
                [
                    "merge_ptes",
                    "--input-pte",
                    str(first.pte_path),
                    "--input-pte",
                    str(second.pte_path),
                    "--input-ptd",
                    str(first.ptd_path),
                    "--input-ptd",
                    str(second.ptd_path),
                    "--fallback-pte",
                    str(fallback.pte_path),
                    "--fallback-ptd",
                    str(fallback.ptd_path),
                    "--output-pte",
                    str(output_pte),
                    "--output-ptd",
                    str(output_ptd),
                ],
            ), redirect_stdout(io.StringIO()) as stdout:
                merge_main()

            self.assertTrue(output_pte.is_file())
            assert first.ptd_path is not None
            self.assertEqual(output_ptd.read_bytes(), first.ptd_path.read_bytes())
            report = stdout.getvalue()
            self.assertIn(f"cubin\tsm80\t{first.pte_path}", report)
            self.assertIn(f"cubin\tsm120\t{second.pte_path}", report)
            self.assertIn(
                f"ptx-fallback\tcompute_75 (source sm75)\t"
                f"{fallback.pte_path} [fallback]",
                report,
            )


if __name__ == "__main__":
    unittest.main()
