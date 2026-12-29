# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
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
    _glibc_versions_by_target,
    CudaPteInput,
    CudaPteProvenance,
    main as merge_main,
    merge_cuda_pte_files,
)
from executorch.backends.cuda.tests.glibc_test_utils import library_needing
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
        other_methods: dict[str, bytes] | None = None,
    ) -> CudaPteInput:
        """``other_methods`` maps the methods next to ``forward`` to their library."""
        if ptx_compute is None:
            ptx_compute = target_sm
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
        libraries = {"forward": so_data, **(other_methods or {})}
        plans = []
        payloads = []
        store = NamedDataStore()
        for method, library in libraries.items():
            so_key = hashlib.sha256(library).hexdigest() + "_so_blob"
            store.add_named_data(so_key, library)
            compile_specs = [CompileSpec("method_name", method.encode())]
            compile_specs.append(
                CompileSpec("cuda_include_ptx", b"ON" if ptx_compute else b"OFF")
            )
            if data_name is not None:
                compile_specs.append(CompileSpec("data_name", data_name.encode()))
            compile_specs += [CompileSpec(key, value) for key, value in extra_specs]
            delegate = BackendDelegate(
                id="CudaBackend",
                processed=BackendDelegateDataReference(
                    DataLocation.INLINE, len(payloads)
                ),
                compile_specs=compile_specs,
            )
            payloads.append(
                BackendDelegateInlineData(
                    encode_cuda_aoti_metadata(
                        [CudaAotiVariant(target_sm, ptx_compute, so_key)], entries
                    )
                )
            )
            plans.append(
                ExecutionPlan(
                    name=method,
                    container_meta_type=ContainerMetadata("", ""),
                    values=[],
                    inputs=[],
                    outputs=[],
                    chains=[],
                    operators=[],
                    delegates=[delegate],
                    non_const_buffer_sizes=[],
                )
            )
        program = Program(
            version=0,
            execution_plan=plans,
            constant_buffer=[],
            backend_delegate_data=payloads,
            segments=[],
            constant_segment=SubsegmentOffsets(0, []),
        )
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

    def _write_libraries(
        self, root: Path, *libraries: tuple[int, str, str | None]
    ) -> list[CudaPteInput]:
        """An artifact per (target SM, glibc its library needs, compile spec)."""
        inputs = []
        for target_sm, needed, minimum in libraries:
            directory = root / f"sm{target_sm}"
            directory.mkdir()
            specs = [("min_glibc_version", minimum.encode())] if minimum else []
            inputs.append(
                self._write_artifact(
                    directory,
                    target_sm,
                    library_needing({"libc.so.6": ["GLIBC_2.17", f"GLIBC_{needed}"]}),
                    b"weight",
                    extra_specs=specs,
                )
            )
        return inputs

    @staticmethod
    def _min_versions(pte: PTEFile) -> list[bytes]:
        return [
            spec.value
            for plan in pte.program.execution_plan
            for delegate in plan.delegates
            for spec in delegate.compile_specs
            if spec.key == "min_glibc_version"
        ]

    def test_supports_the_oldest_glibc_an_input_asked_for(self) -> None:
        min_versions = self._min_versions
        with tempfile.TemporaryDirectory() as temporary:
            sm80, sm90, sm120, fallback = self._write_libraries(
                Path(temporary),
                (80, "2.34", "2.34"),
                (90, "2.28", "2.38"),
                (120, "2.38", None),
                (75, "2.35", None),
            )
            merged = merge_cuda_pte_files([sm80, sm90])
            self.assertEqual(
                min_versions(deserialize_pte_binary(bytes(merged))), [b"2.34"]
            )

            # A merge of the output keeps it too.
            merged_path = Path(temporary) / "merged.pte"
            merged_path.write_bytes(bytes(merged))
            sm80_90 = CudaPteInput(merged_path, sm80.ptd_path)
            with self.assertRaisesRegex(
                ValueError,
                r"support glibc 2\.34, but sm120 needs glibc 2\.38 \(.*sm120/model\.pte\)\.",
            ):
                merge_cuda_pte_files([sm80_90, sm120])
            with self.assertRaisesRegex(
                ValueError, r"but compute_75 \(source sm75\) needs glibc 2\.35 \("
            ):
                merge_cuda_pte_files([sm80_90], fallback)

            with self.assertLogs("executorch.backends.cuda.merge_ptes") as logs:
                merged = merge_cuda_pte_files(
                    [sm80_90, sm120], min_glibc_version=(2, 38)
                )
            self.assertIn("exported to support glibc 2.34, but", logs.output[0])
            self.assertEqual(
                min_versions(deserialize_pte_binary(bytes(merged))), [b"2.38"]
            )
            merged = merge_cuda_pte_files([sm120], fallback)
            self.assertEqual(min_versions(deserialize_pte_binary(bytes(merged))), [])

    def test_supports_the_glibc_only_the_fallback_asked_for(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sm80, sm120, fallback = self._write_libraries(
                Path(temporary),
                (80, "2.34", None),
                (120, "2.38", None),
                (75, "2.17", "2.34"),
            )
            merged = merge_cuda_pte_files([sm80], fallback)
            self.assertEqual(
                self._min_versions(deserialize_pte_binary(bytes(merged))), [b"2.34"]
            )
            with self.assertRaisesRegex(ValueError, "but sm120 needs glibc 2.38"):
                merge_cuda_pte_files([sm120], fallback)

    def test_checks_and_records_glibc_version_for_every_method(self) -> None:
        def library(version):
            return library_needing({"libc.so.6": [f"GLIBC_{version}"]})

        with tempfile.TemporaryDirectory() as temporary:
            inputs = []
            for target_sm, decode_needs in ((80, "2.28"), (120, "2.38")):
                directory = Path(temporary) / f"sm{target_sm}"
                directory.mkdir()
                inputs.append(
                    self._write_artifact(
                        directory,
                        target_sm,
                        library("2.17"),
                        b"weight",
                        other_methods={"decode": library(decode_needs)},
                    )
                )
            with self.assertRaisesRegex(ValueError, "but sm120 needs glibc 2.38"):
                merge_cuda_pte_files(inputs, min_glibc_version=(2, 34))
            merged = merge_cuda_pte_files(inputs, min_glibc_version=(2, 38))
            self.assertEqual(
                self._min_versions(deserialize_pte_binary(bytes(merged))),
                [b"2.38", b"2.38"],
            )

    def test_names_the_input_that_cannot_be_read(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (sm80,) = self._write_libraries(root, (80, "2.34", None))
            truncated = library_needing({"libc.so.6": ["GLIBC_2.17"]})[:80]
            for name, library, specs, message in (
                ("so", truncated, (), "has a malformed CUDA SO"),
                (
                    "spec",
                    library_needing({"libc.so.6": ["GLIBC_2.17"]}),
                    (("min_glibc_version", b"new"),),
                    "Invalid glibc version 'new'",
                ),
            ):
                (root / name).mkdir()
                other = self._write_artifact(
                    root / name, 120, library, b"weight", extra_specs=specs
                )
                with self.subTest(name), self.assertRaisesRegex(
                    ValueError, rf"/{name}/model\.pte.*{message}"
                ):
                    merge_cuda_pte_files([sm80, other])

    def test_glibc_version_covers_every_library_of_a_target(self) -> None:
        def versions(*needed):
            return _glibc_versions_by_target(
                CudaPteProvenance(
                    ("forward", i), "cubin", 80, 0, Path("a.pte"), version
                )
                for i, version in enumerate(needed)
            )

        target = ("sm80", Path("a.pte"))
        self.assertEqual(versions((2, 17), (2, 38), (2, 34)), {target: (2, 38)})
        self.assertEqual(versions((2, 17), None, (2, 34)), {target: None})

    def test_rejects_library_without_glibc_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (sm80,) = self._write_libraries(root, (80, "2.34", None))
            (root / "other").mkdir()
            other = self._write_artifact(root / "other", 120, b"not ELF", b"weight")
            merge_cuda_pte_files([sm80, other])
            with self.assertRaisesRegex(
                ValueError, r"name no known glibc version: sm120 \(.*\)$"
            ):
                merge_cuda_pte_files([sm80, other], min_glibc_version=(2, 34))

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

    def test_cli_checks_glibc_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            argv = ["merge_ptes"]
            for source in self._write_libraries(
                root, (80, "2.34", None), (120, "2.38", None)
            ):
                argv += ["--input-pte", str(source.pte_path)]
                argv += ["--input-ptd", str(source.ptd_path)]
            output_pte = root / "merged.pte"
            argv += ["--output-pte", str(output_pte)]
            argv += ["--output-ptd", str(root / "merged.ptd")]
            argv += ["--min-glibc-version"]

            with patch("sys.argv", [*argv, "2.34"]), self.assertRaisesRegex(
                ValueError, r"support glibc 2\.34, but sm120 needs glibc 2\.38"
            ):
                merge_main()
            self.assertFalse(output_pte.exists())

            with patch("sys.argv", [*argv, "2.x"]), redirect_stderr(
                io.StringIO()
            ) as stderr, self.assertRaises(SystemExit):
                merge_main()
            self.assertIn("Invalid glibc version '2.x'", stderr.getvalue())

            with patch("sys.argv", [*argv, "2.38"]), redirect_stdout(
                io.StringIO()
            ) as stdout:
                merge_main()
            self.assertTrue(output_pte.is_file())
            self.assertIn("sm80 needs glibc 2.34 or newer", stdout.getvalue())
            self.assertIn("sm120 needs glibc 2.38 or newer", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
