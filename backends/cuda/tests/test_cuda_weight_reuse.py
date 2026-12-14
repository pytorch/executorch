# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CudaWeightCollector writes a weight storage the methods share only once."""

import contextlib
import gc
import io
import tempfile
import unittest
from unittest import mock

import torch
from executorch.backends.cuda import cuda_weight_collector
from executorch.backends.cuda.cuda_weight_collector import (
    AOTI_DEVICE_TYPE_CPU,
    AOTI_DEVICE_TYPE_CUDA,
    CudaWeightCollector,
    decode_cuda_aoti_metadata,
)
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.backend_details import PreprocessResult
from torch.export.pt2_archive._package_weights import TensorProperties, Weights


def _weights(**tensors: torch.Tensor) -> Weights:
    return Weights({fqn: (t, TensorProperties(t)) for fqn, t in tensors.items()})


def _parent_result(so_key: str) -> PreprocessResult:
    store = NamedDataStore()
    store.add_named_data(so_key, so_key.encode())
    store.add_named_data("empty_weights", b"", external_tag="aoti_cuda_blob")
    return PreprocessResult(
        processed_bytes=f"{so_key}\nempty_weights".encode(),
        data_store_output=store.get_named_data_store_output(),
    )


def _as_bytes(buffer) -> bytes:
    return buffer if isinstance(buffer, bytes) else buffer.to_bytes()


@contextlib.contextmanager
def _counting_writes():
    """Yields the sizes of the storages the collector writes."""
    writes = []
    materialize_storage = cuda_weight_collector._materialize_storage

    def counting(tensor, directory):
        writes.append(tensor.untyped_storage().nbytes())
        return materialize_storage(tensor, directory)

    with mock.patch.object(cuda_weight_collector, "_materialize_storage", counting):
        yield writes


class CudaWeightContentAddressingTest(unittest.TestCase):
    """Exercise collector storage and manifests without compiling an AOTI library."""

    device = "cpu"

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def _method(self, collector, so_key, weights, *, edge_lifted_constants=frozenset()):
        """One method's preprocess: materialize, then add to the shared store."""
        with collector.capture(
            lambda tensor: (
                AOTI_DEVICE_TYPE_CUDA if tensor.is_cuda else AOTI_DEVICE_TYPE_CPU
            ),
            edge_lifted_constants=edge_lifted_constants,
        ) as capture:
            artifact = collector.materialize(weights, self.directory.name, capture)
        result = _parent_result(so_key)
        collector.add_preprocess_result(result, artifact, "cuda")
        return artifact, result

    def test_library_local_constants_may_hold_different_data(self) -> None:
        constant = torch.arange(64, dtype=torch.float32)
        for other_so, original, changed in (
            ("so-0", constant, constant + 2),
            ("so-1", torch.ones(()), torch.zeros(())),
        ):
            with self.subTest(other_so=other_so):
                # Reusing the SO key models byte-identical libraries.
                collector = CudaWeightCollector()
                _, first = self._method(
                    collector,
                    "so-0",
                    _weights(_lifted_tensor_constant0=original.to(self.device)),
                    edge_lifted_constants=frozenset({"_lifted_tensor_constant0"}),
                )
                _, second = self._method(
                    collector,
                    other_so,
                    _weights(_lifted_tensor_constant0=changed.to(self.device)),
                    edge_lifted_constants=frozenset({"_lifted_tensor_constant0"}),
                )
                collector.finish()
                for result, so_key, expected in (
                    (first, "so-0", original),
                    (second, other_so, changed),
                ):
                    manifest = decode_cuda_aoti_metadata(result.processed_bytes)
                    self.assertEqual(manifest.variants[0].so_blob_key, so_key)
                    (entry,) = manifest.entries
                    output = result.data_store_output
                    storage = output.external_data["aoti_cuda_blob"][entry.storage_key]
                    self.assertEqual(
                        _as_bytes(output.buffers[storage.buffer_index]),
                        expected.numpy().tobytes(),
                    )

    def test_user_buffers_with_lifted_constant_names_are_model_weights(self) -> None:
        weight = torch.arange(64, dtype=torch.float32, device=self.device)
        for fqn in ("_lifted_tensor_constant7", "_lifted_tensor_constant_scale"):
            with self.subTest(fqn=fqn):
                collector = CudaWeightCollector()
                with _counting_writes() as writes:
                    _, first = self._method(
                        collector, "so-0", _weights(**{fqn: weight})
                    )
                    _, second = self._method(
                        collector, "so-1", _weights(**{fqn: weight.clone()})
                    )
                if self.device == "cuda":
                    self.assertEqual(writes, [weight.untyped_storage().nbytes()])
                self.assertEqual(
                    decode_cuda_aoti_metadata(first.processed_bytes).entries,
                    decode_cuda_aoti_metadata(second.processed_bytes).entries,
                )
                with self.assertRaisesRegex(ValueError, f"{fqn}.*with different data"):
                    self._method(collector, "so-2", _weights(**{fqn: weight + 2}))

    def test_aoti_prefix_keeps_the_different_data_check_for_one_library(self) -> None:
        collector = CudaWeightCollector()
        weight = torch.arange(8, dtype=torch.float32, device=self.device)
        self._method(collector, "so-0", _weights(_tensor_constant_scale=weight))
        with self.assertRaisesRegex(
            ValueError, "_tensor_constant_scale.*with different data"
        ):
            self._method(collector, "so-0", _weights(_tensor_constant_scale=weight + 1))
        self._method(collector, "so-1", _weights(_tensor_constant_scale=weight + 1))


class CudaWeightReuseTest(CudaWeightContentAddressingTest):
    device = "cuda"

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        super().setUp()

    def test_a_storage_shared_by_methods_is_written_once(self) -> None:
        weight = torch.randn(1024, 33, device="cuda")
        bias = torch.arange(7, dtype=torch.int8, device="cuda")
        collector = CudaWeightCollector()
        with _counting_writes() as writes:
            first, first_result = self._method(
                collector, "so-0", _weights(w=weight, b=bias)
            )
            # Another method's copies: same bytes, other tensors.
            second, second_result = self._method(
                collector, "so-1", _weights(w=weight.clone(), b=bias.clone())
            )
        collector.finish()
        self.assertEqual(len(writes), 2)
        self.assertEqual(set(first.storages), {e.storage_key for e in first.entries})
        self.assertEqual(second.storages, {})
        self.assertEqual(second.stored, {e.storage_key for e in second.entries})
        first_manifest = decode_cuda_aoti_metadata(first_result.processed_bytes)
        second_manifest = decode_cuda_aoti_metadata(second_result.processed_bytes)
        for entry in first_manifest.entries:
            self.assertIn(entry.storage_key, collector._store.key_to_buffer_idx)
        self.assertEqual(second_manifest.entries, first_manifest.entries)

    def test_the_stored_bytes_match_writing_every_method(self) -> None:
        tensors = {
            "w": torch.randn(4096, 129, device="cuda"),
            "odd": torch.arange(13, dtype=torch.uint8, device="cuda"),
        }

        def stored_data(reuse: bool):
            collector = CudaWeightCollector()
            same_storage = (
                cuda_weight_collector._same_cuda_storage
                if reuse
                # Never equal, so every method writes its storages.
                else (lambda first, second: False)
            )
            with mock.patch.object(
                cuda_weight_collector, "_same_cuda_storage", same_storage
            ):
                for index in range(3):
                    self._method(
                        collector,
                        f"so-{index}",
                        _weights(**{k: v.clone() for k, v in tensors.items()}),
                    )
            collector.finish()
            store = collector._store
            return {
                key: _as_bytes(store.buffers[index])
                for key, index in store.key_to_buffer_idx.items()
            }

        self.assertEqual(stored_data(reuse=True), stored_data(reuse=False))

    def test_changed_bytes_are_written_and_rejected_as_before(self) -> None:
        weight = torch.randn(256, 8, device="cuda")
        changed = weight.clone()
        changed[3, 5] += 1
        collector = CudaWeightCollector()
        self._method(collector, "so-0", _weights(w=weight))
        with self.assertRaisesRegex(ValueError, "with different data"):
            self._method(collector, "so-1", _weights(w=changed))

    def test_library_local_constants_are_written_per_library(self) -> None:
        constant = torch.arange(5, dtype=torch.float32, device="cuda")
        for fqn, edge_lifted_constants in (
            ("_tensor_constant0", frozenset()),
            ("_lifted_tensor_constant0", frozenset({"_lifted_tensor_constant0"})),
        ):
            with self.subTest(fqn=fqn):
                collector = CudaWeightCollector()
                first, first_result = self._method(
                    collector,
                    "so-0",
                    _weights(**{fqn: constant}),
                    edge_lifted_constants=edge_lifted_constants,
                )
                second, second_result = self._method(
                    collector,
                    "so-1",
                    _weights(**{fqn: constant.clone()}),
                    edge_lifted_constants=edge_lifted_constants,
                )
                self.assertEqual(len(first.storages), 1)
                self.assertEqual(len(second.storages), 1)
                self.assertEqual(second.stored, set())
                first_key = decode_cuda_aoti_metadata(
                    first_result.processed_bytes
                ).entries[0]
                second_key = decode_cuda_aoti_metadata(
                    second_result.processed_bytes
                ).entries[0]
                self.assertNotEqual(first_key.storage_key, second_key.storage_key)

    def test_storage_differing_in_two_high_bits_is_rejected(self) -> None:
        weight = torch.arange(3 << 20, dtype=torch.int64, device="cuda")
        changed = weight.clone()
        view = changed.view(torch.uint8)
        view[7] ^= 0x80
        view[-1] ^= 0x80
        collector = CudaWeightCollector()
        self._method(collector, "so-0", _weights(w=weight))
        with self.assertRaisesRegex(ValueError, "with different data"):
            self._method(collector, "so-1", _weights(w=changed))

    def test_same_cuda_storage_tells_one_flipped_bit_apart(self) -> None:
        base = torch.randint(0, 255, (3 << 20,), dtype=torch.uint8, device="cuda")
        same = cuda_weight_collector._same_cuda_storage
        self.assertTrue(same(base, base.clone()))
        for index in (0, 12345, base.numel() - 1):
            flipped = base.clone()
            flipped[index] ^= 1
            self.assertFalse(same(base, flipped), index)

    def test_same_cuda_storage_rejects_other_sizes_and_empty_storages(self) -> None:
        same = cuda_weight_collector._same_cuda_storage
        base = torch.zeros(16, dtype=torch.uint8, device="cuda")
        self.assertFalse(same(base, base[:8].clone()))
        empty = torch.empty(0, dtype=torch.uint8, device="cuda")
        self.assertTrue(same(empty, empty.clone()))

    def _moved_method(self, collector, so_key, sources, replace=None, update=None):
        """A method whose weights are moved from ``sources`` and freed after it.

        ``replace`` drops the moved copies before AOTI sees them (as a pass
        replacing them would) and returns the tensors to materialize instead.
        ``update`` writes to the moved copies before AOTI sees them.
        """
        moved = {name: tensor.to("cuda") for name, tensor in sources.items()}
        with collector.capture(lambda _: AOTI_DEVICE_TYPE_CUDA) as capture:
            capture.record_moved_sources(sources, moved)
            if update is not None:
                with torch.no_grad():
                    for tensor in moved.values():
                        update(tensor)
            if replace is not None:
                shapes = {name: tensor.shape for name, tensor in moved.items()}
                # Only the capture's records may keep the storages alive.
                moved.clear()
                gc.collect()
                moved = replace(shapes)
            artifact = collector.materialize(
                _weights(**moved), self.directory.name, capture
            )
        result = _parent_result(so_key)
        collector.add_preprocess_result(result, artifact, "cuda")
        for tensor in moved.values():
            tensor.untyped_storage().resize_(0)
        return artifact, result

    def test_freed_copies_of_one_source_are_written_once(self) -> None:
        sources = {
            "w": torch.randn(1024, 33),
            "b": torch.arange(7, dtype=torch.int8),
        }
        collector = CudaWeightCollector()
        with _counting_writes() as writes:
            first, first_result = self._moved_method(collector, "so-0", sources)
            second, second_result = self._moved_method(collector, "so-1", sources)
            third, _ = self._moved_method(collector, "so-2", sources)
        collector.finish()
        self.assertEqual(len(writes), 2)
        self.assertEqual(second.storages, {})
        self.assertEqual(third.storages, {})
        self.assertEqual(second.stored, {e.storage_key for e in second.entries})
        self.assertEqual(
            decode_cuda_aoti_metadata(second_result.processed_bytes).entries,
            decode_cuda_aoti_metadata(first_result.processed_bytes).entries,
        )
        stored = {
            key: _as_bytes(collector._store.buffers[index])
            for key, index in collector._store.key_to_buffer_idx.items()
        }
        for entry in decode_cuda_aoti_metadata(first_result.processed_bytes).entries:
            self.assertEqual(
                stored[entry.storage_key],
                sources[entry.fqn].contiguous().view(torch.uint8).numpy().tobytes(),
            )

    def test_another_source_with_the_same_key_is_written_and_checked(self) -> None:
        collector = CudaWeightCollector()
        self._moved_method(collector, "so-0", {"w": torch.randn(256, 8)})
        with self.assertRaisesRegex(ValueError, "with different data"):
            self._moved_method(collector, "so-1", {"w": torch.randn(256, 8)})

    def test_a_source_view_with_other_metadata_is_written_again(self) -> None:
        base = torch.randn(64, 16)
        for first, second in (
            (base, base[:32]),  # shape
            (base[:32], base[32:]),  # storage offset
            (base[:, :8], base[:, ::2]),  # strides
        ):
            with self.subTest(second=(second.shape, second.storage_offset())):
                collector = CudaWeightCollector()
                with _counting_writes() as writes:
                    self._moved_method(collector, "so-0", {"w": first})
                    with self.assertRaisesRegex(ValueError, "with different data"):
                        self._moved_method(collector, "so-1", {"w": second})
                self.assertEqual(len(writes), 2)

    def test_a_source_updated_in_place_is_written_and_checked(self) -> None:
        sources = {"w": torch.nn.Parameter(torch.randn(256, 8))}
        collector = CudaWeightCollector()
        self._moved_method(collector, "so-0", sources)
        with torch.no_grad():
            sources["w"].add_(1)
        with self.assertRaisesRegex(ValueError, "with different data"):
            self._moved_method(collector, "so-1", sources)

    def test_a_moved_copy_written_before_materialize_is_checked(self) -> None:
        sources = {"w": torch.randn(256, 8)}
        collector = CudaWeightCollector()
        self._moved_method(collector, "so-0", sources)
        with self.assertRaisesRegex(ValueError, "with different data"):
            self._moved_method(
                collector, "so-1", sources, update=lambda tensor: tensor.add_(1)
            )

    def test_a_storage_freed_before_materialize_is_not_matched(self) -> None:
        sources = {"w": torch.randn(256, 8)}
        collector = CudaWeightCollector()
        self._moved_method(collector, "so-0", sources)
        # Same source, but the moved copy is freed before AOTI sees it and a
        # storage with other bytes is allocated, possibly at its old address:
        # it must be read and checked.
        with self.assertRaisesRegex(ValueError, "with different data"):
            self._moved_method(
                collector,
                "so-1",
                sources,
                replace=lambda shapes: {
                    name: torch.randn(shape, device="cuda")
                    for name, shape in shapes.items()
                },
            )

    def test_a_freed_written_source_lets_a_live_source_take_over(self) -> None:
        collector = CudaWeightCollector()
        first = torch.randn(256, 8)
        with _counting_writes() as writes:
            self._moved_method(collector, "so-0", {"w": first})
            shared = first.clone()
            del first
            self._moved_method(collector, "so-1", {"w": shared})
            self._moved_method(collector, "so-2", {"w": shared})
        self.assertEqual(len(writes), 2)


class _TwoMethodLinear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(64, 48)
        # A persistent buffer keeps the per-method handling.
        self.register_buffer("scale", (torch.rand(48) + 0.5).to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) * self.scale


class CudaWeightReuseEdgeTest(unittest.TestCase):
    def test_edge_lifted_constants_survive_partitioning(self) -> None:
        self._check_edge_lifted_constants(round_trip=False)

    def test_edge_lifted_constants_survive_save_and_load(self) -> None:
        self._check_edge_lifted_constants(round_trip=True)

    def test_lifted_constant_name_does_not_shadow_user_input(self) -> None:
        from executorch.exir import to_edge

        class Add(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._lifted_tensor_constant0 = torch.nn.Parameter(torch.zeros(1))

            def forward(self, _lifted_tensor_constant1: torch.Tensor) -> torch.Tensor:
                return _lifted_tensor_constant1 + 3

        x = torch.ones(4)
        program = to_edge(
            torch.export.export(Add(), (x,), strict=True)
        ).exported_program()
        self.assertIn("_lifted_tensor_constant2", program.graph_signature.buffers)
        self.assertEqual(
            program.graph_signature.user_inputs, ("_lifted_tensor_constant1",)
        )
        torch.testing.assert_close(program.module()(x), x + 3)

    def test_lifted_constant_name_does_not_shadow_submodule(self) -> None:
        from executorch.exir import to_edge

        class Add(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._lifted_tensor_constant1 = torch.nn.Linear(4, 4, bias=False)

            def forward(self, _lifted_tensor_constant0: torch.Tensor) -> torch.Tensor:
                return self._lifted_tensor_constant1(_lifted_tensor_constant0) + 3

        model, x = Add(), torch.ones(4)
        program = to_edge(
            torch.export.export(model, (x,), strict=True)
        ).exported_program()
        torch.testing.assert_close(program.module()(x), model(x))
        self.assertIn("_lifted_tensor_constant2", program.graph_signature.buffers)
        self.assertIn(
            "_lifted_tensor_constant1.weight", program.graph_signature.parameters
        )

    def _check_edge_lifted_constants(self, *, round_trip: bool) -> None:
        from executorch import exir
        from executorch.backends.aoti.aoti_backend import AotiBackend
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
        from executorch.exir.passes.remove_mixed_type_operators import (
            RemoveMixedTypeOperators,
        )
        from executorch.exir.passes.scalar_to_tensor_pass import ScalarToTensorPass
        from torch._inductor.codegen.cuda import compile_utils

        class Add(torch.nn.Module):
            def __init__(self, offset: int) -> None:
                super().__init__()
                self.register_buffer("_lifted_tensor_constant1", torch.arange(4.0))
                self._lifted_tensor_constant2 = torch.nn.Parameter(
                    torch.full((4,), 7.0)
                )
                self.offset = offset

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return (
                    x + self._lifted_tensor_constant1 + self._lifted_tensor_constant2
                ) + self.offset

        programs = {
            name: torch.export.export(Add(offset), (torch.zeros(4),), strict=True)
            for name, offset in (("first", 3), ("second", 5))
        }
        results = []
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        def materialize(program, _compile_specs):
            # Use the delegated graph's actual state in place of AOTI output.
            capture = CudaWeightCollector.current_capture()
            capture.artifact = capture.collector.materialize(
                _weights(**program.state_dict), directory.name, capture
            )
            result = _parent_result("so-0")
            results.append(result)
            return result

        with (
            mock.patch.object(AotiBackend, "preprocess", side_effect=materialize),
            mock.patch.object(CudaBackend, "_should_include_ptx", return_value=False),
            mock.patch.object(
                compile_utils, "_nvcc_arch_as_compile_option", return_value="80"
            ),
        ):
            config = EdgeCompileConfig(_check_ir_validity=False)
            passes = [ScalarToTensorPass(), RemoveMixedTypeOperators()]
            partitioners = {name: CudaPartitioner([]) for name in programs}
            if round_trip:
                edge = to_edge_transform_and_lower(
                    programs, transform_passes=passes, compile_config=config
                )
                reloaded = {}
                for name in programs:
                    buffer = io.BytesIO()
                    exir.save(edge.exported_program(name), buffer)
                    buffer.seek(0)
                    reloaded[name] = exir.load(buffer)
                exir.EdgeProgramManager(reloaded, compile_config=config).to_backend(
                    partitioners
                )
            else:
                to_edge_transform_and_lower(
                    programs,
                    transform_passes=passes,
                    partitioner={name: [p] for name, p in partitioners.items()},
                    compile_config=config,
                )

        self.assertEqual(len(results), 2)
        user_entries = []
        for result, offset in zip(results, (3, 5)):
            manifest = decode_cuda_aoti_metadata(result.processed_bytes)
            entries = {entry.fqn: entry for entry in manifest.entries}
            self.assertEqual(
                set(entries),
                {
                    "_lifted_tensor_constant1",
                    "_lifted_tensor_constant2",
                    "_lifted_tensor_constant3",
                },
            )
            user_entries.append(
                (
                    entries["_lifted_tensor_constant1"],
                    entries["_lifted_tensor_constant2"],
                )
            )
            for entry in user_entries[-1]:
                self.assertTrue(
                    entry.storage_key.startswith(f"cuda_fqn_weight:cpu:{entry.fqn}:")
                )
            output = result.data_store_output
            for fqn, expected in (
                ("_lifted_tensor_constant1", torch.arange(4.0)),
                ("_lifted_tensor_constant2", torch.full((4,), 7.0)),
                ("_lifted_tensor_constant3", torch.tensor(offset)),
            ):
                storage = output.external_data["aoti_cuda_blob"][
                    entries[fqn].storage_key
                ]
                self.assertEqual(
                    _as_bytes(output.buffers[storage.buffer_index]),
                    expected.numpy().tobytes(),
                )
        self.assertEqual(*user_entries)


class CudaWeightReuseExportTest(unittest.TestCase):
    """Lowers two methods through CudaBackend, as a real export does."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def _lower(self, low_memory: bool):
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
        from executorch.exir.backend.compile_spec_schema import CompileSpec

        module = _TwoMethodLinear().eval()
        programs = {
            name: torch.export.export(module, (torch.randn(rows, 64),), strict=True)
            for name, rows in (("forward_1", 1), ("forward_4", 4))
        }

        def partitioner(name):
            specs = [CudaBackend.generate_method_name_compile_spec(name)]
            if low_memory:
                specs.append(CompileSpec("low_memory_mode", b"ON"))
            return [CudaPartitioner(specs)]

        with _counting_writes() as writes:
            to_edge_transform_and_lower(
                programs,
                partitioner={name: partitioner(name) for name in programs},
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
        return writes

    # The linear weight, its bias and the bf16 buffer.
    _SIZES = (64 * 48 * 4, 48 * 4, 48 * 2)

    def test_low_memory_methods_write_shared_weights_once(self) -> None:
        writes = self._lower(low_memory=True)
        self.assertEqual([writes.count(size) for size in self._SIZES], [1, 1, 2])

    def test_default_mode_writes_each_methods_own_copy(self) -> None:
        writes = self._lower(low_memory=False)
        self.assertEqual([writes.count(size) for size in self._SIZES[:2]], [2, 2])
