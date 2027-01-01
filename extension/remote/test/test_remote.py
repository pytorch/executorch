# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end tests against the real Linux target and portable runtime."""

import hashlib
import http.client
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from executorch.exir import ExecutorchBackendConfig, to_edge
from executorch.exir.passes import MemoryPlanningPass
from executorch.extension.pybindings.test.make_test import (
    ModuleAddWithAttributes,
    ModuleLinear,
)
from executorch.extension.remote import _protocol, client, RemoteError, connect
from executorch.extension.remote._protocol import (
    VERSION,
    Limits,
    TensorData,
    TensorSpec,
    encode_values,
    read_values,
)
from executorch.runtime import Runtime


class ProtocolTest(unittest.TestCase):
    """Exercise size and representation checks before entering native code."""

    def test_size_change_during_upload(self):
        """The last chunk is withheld if the file changes after the first."""
        for length in (7, 8, 9):
            with self.subTest(length=length), tempfile.TemporaryFile() as f:
                f.write(b"abcdefgh")
                f.seek(0)
                with patch.object(client, "CHUNK", 4):
                    chunks = client._upload_chunks(f, 8)
                    self.assertEqual(next(chunks), b"abcd")
                    f.truncate(length)
                    if length == 8:
                        self.assertEqual(list(chunks), [b"efgh"])
                    else:
                        with self.assertRaisesRegex(ValueError, "size changed"):
                            next(chunks)

    def test_wire_layout(self):
        """Encode exactly the five RFC slots and 49 bytes in logical order."""
        data = struct.pack("<8f", *range(8))
        tensor = TensorData(TensorSpec((2, 4), "float32"), data)
        frame = encode_values({}, [tensor, 2, 0.5, None, True])
        body = b"".join(frame.chunks)
        self.assertEqual(
            body.partition(b"\n")[2], struct.pack("<8fqdB", *range(8), 2, 0.5, 1)
        )
        fields, values = read_values(io.BytesIO(body), len(body))
        self.assertEqual(fields, {})
        self.assertEqual(values, [tensor, 2, 0.5, None, True])
        for bad in (
            body[:-1],
            body + b"!",
            body[:-1] + b"\2",
            body.replace(b"float32", b"float64"),
        ):
            with self.assertRaises(ValueError):
                read_values(io.BytesIO(bad), len(bad))
        with self.assertRaises(EOFError):
            read_values(io.BytesIO(body[:-18]), len(body))
        with self.assertRaises(ValueError):
            read_values(io.BytesIO(body), len(body), Limits(max_tensor_bytes=8))
        with self.assertRaises(ValueError):
            TensorSpec((False,), "float32")

    def test_boundary_values(self):
        """Preserve empty dimensions, scalar tensors and signed integers."""
        values = [
            TensorData(TensorSpec((), "float32"), struct.pack("<f", 1)),
            TensorData(TensorSpec((3, 0), "int64"), b""),
            -(1 << 63),
            (1 << 63) - 1,
            float("inf"),
            False,
        ]
        body = b"".join(encode_values({}, values).chunks)
        self.assertEqual(read_values(io.BytesIO(body), len(body))[1], values)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux target")
class RemoteTest(unittest.TestCase):
    """Run the public client against the target CLI in a fresh interpreter."""

    @classmethod
    def launch_target(
        cls, cache, *options, command=("-m", "executorch.extension.remote")
    ):
        """Start a private listener and stop it when the suite finishes."""
        server = subprocess.Popen(
            [
                sys.executable,
                *command,
                "serve",
                "--bind",
                "127.0.0.1:0",
                "--cache-dir",
                str(cache),
                "--threads",
                "1",
                *options,
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        cls.addClassCleanup(server.stdout.close)
        cls.addClassCleanup(server.wait, 10)
        cls.addClassCleanup(server.terminate)
        greeting = server.stdout.readline().strip()
        if not greeting.startswith("Listening on "):
            raise RuntimeError("Failed to start server")
        return server, greeting.split()[-1]

    @classmethod
    def start_target(cls, cache, *options):
        """Return the address of a private endpoint."""
        return cls.launch_target(cache, *options)[1]

    @classmethod
    def setUpClass(cls):
        """Start a target with private storage and a stateful test model."""
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.cache = cls.root / "cache"
        cls.endpoint = cls.start_target(cls.cache, "--max-sessions", "4")
        cls.x = torch.ones(2, 2)
        model = ModuleAddWithAttributes()
        exported = torch.export.export(model, (cls.x, cls.x.clone()), strict=True)
        cls.pte = cls.root / "state.pte"
        cls.pte.write_bytes(to_edge(exported).to_executorch().buffer)

        class Adjust(torch.nn.Module):
            def forward(self, batch, *, enabled):
                x = batch["x"]
                offset, gain, marker = batch["config"]
                y = (x + offset) * gain if enabled else x
                return {"y": y, "settings": [enabled, offset, gain, marker]}

        cls.args = ({"x": cls.x, "config": (2, 0.5, None)},)
        cls.kwargs = {"enabled": True}
        cls.expected = Adjust()(*cls.args, **cls.kwargs)
        ep = torch.export.export(Adjust(), cls.args, kwargs=cls.kwargs, strict=True)
        cls.mixed = cls.root / "adjust.pte"
        cls.mixed.write_bytes(
            to_edge(ep, constant_methods={"version": 7}).to_executorch().buffer
        )

        class Step(torch.nn.Module):
            def forward(self, x):
                y = x + 1
                return y, y

        cls.step = cls.root / "step.pte"
        cls.step.write_bytes(
            to_edge(torch.export.export(Step(), (cls.x,), strict=True))
            .to_executorch()
            .buffer
        )

    def test_shared_mixed_evaluation(self):
        """Run the same evaluation code against both runtime objects."""

        def evaluate(runtime):
            program = runtime.load_program(self.mixed)
            method = program.load_method("forward")
            values = method.execute([self.x, 2, 0.5, None, True])
            self.assertIsInstance(values, list)
            self.assertEqual(
                [type(v) for v in values[1:]], [bool, int, float, type(None)]
            )
            torch.testing.assert_close(
                {"y": values[0], "settings": values[1:]}, self.expected
            )
            return values

        expected = evaluate(Runtime.get())
        with connect(self.endpoint) as session:
            runtime = session.runtime
            torch.testing.assert_close(evaluate(runtime), expected)
        with self.assertRaisesRegex(RemoteError, "Closed session"):
            runtime.load_program(self.mixed)

    def test_multiple_methods(self):
        """A failed lookup leaves other methods available in the same session."""
        with connect(self.endpoint) as session:
            program = session.runtime.load_program(self.mixed)
            self.assertEqual(program.load_method("version").execute([]), [7])
            with self.assertRaisesRegex(RemoteError, "Unknown method") as error:
                program.load_method("missing")
            self.assertEqual(error.exception.operation, "load_method")
            method = program.load_method("forward")
            y, *scalars = method.execute([self.x, 2, 0.5, None, True])
            self.assertEqual(scalars, [True, 2, 0.5, None])
            torch.testing.assert_close(y, self.expected["y"])

    def test_rejected_and_failed_calls(self):
        """Distinguish local validation from errors after entering the binding."""
        with connect(self.endpoint) as s:
            m = s.runtime.load_program(self.mixed).load_method("forward")
            flat = [self.x, 2, 0.5, None, True]
            for index, v in (
                (0, 1.0),
                (0, self.x.to(torch.int32)),
                (0, self.x.numpy()),
                (0, self.x[0]),
                (1, True),
                (1, 2.0),
                (1, 1 << 63),
                (2, False),
                (3, "None"),
                (4, 1),
            ):
                with self.subTest(index=index), self.assertRaises(RemoteError) as error:
                    bad = flat.copy()
                    bad[index] = v
                    m.execute(bad)
                self.assertEqual(
                    (error.exception.slot, error.exception.outcome), (index, "rejected")
                )
                self.assertEqual(error.exception.slot_direction, "input")
            with self.assertRaises(RemoteError):
                m.execute(flat[:-1])
            with self.assertRaises(RemoteError) as error:
                m.execute([*flat[:-1], False])
            self.assertEqual(
                (error.exception.outcome, error.exception.method),
                ("execution_failed", "forward"),
            )
            self.assertFalse(s.closed)
            torch.testing.assert_close(m.execute(flat)[0], self.expected["y"])

    def test_unsupported_output_rejected_before_execute(self):
        """Reject an unsupported output type while loading the signature."""

        class UnsupportedOutput(torch.nn.Module):
            def forward(self, x):
                return x.to(torch.bfloat16)

        ep = torch.export.export(UnsupportedOutput(), (self.x,), strict=True)
        path = self.root / "unsupported.pte"
        path.write_bytes(to_edge(ep).to_executorch().buffer)
        with connect(self.endpoint) as s:
            program = s.runtime.load_program(path)
            with self.assertRaisesRegex(RemoteError, "BFLOAT16") as error:
                program.load_method("forward")
            self.assertEqual(error.exception.operation, "load_method")
            self.assertEqual(
                (error.exception.slot_direction, error.exception.slot), ("output", 0)
            )
            self.assertIsNone(error.exception.outcome)
            self.assertFalse(s.closed)

    def test_input_slot_direction(self):
        """A rejected input and a rejected output can both be slot zero."""
        with connect(self.endpoint) as session:
            program = session.runtime.load_program(self.step)
            caps = replace(session.capabilities, dtypes=())
            with (
                patch.object(session, "capabilities", caps),
                self.assertRaisesRegex(RemoteError, "input 0") as failure,
            ):
                program.load_method("forward")
            self.assertEqual(failure.exception.slot_direction, "input")
            self.assertEqual(failure.exception.slot, 0)

    def test_fixed_output_limits(self):
        """Reject impossible results before loading the method on the worker."""
        with connect(self.endpoint) as session:
            caps = session.capabilities
            for path, method, limits, slot in (
                (self.step, "forward", Limits(max_tensor_bytes=15), 0),
                (self.step, "forward", Limits(max_payload_bytes=31), 1),
                (self.mixed, "version", Limits(max_payload_bytes=7), 0),
            ):
                with (
                    self.subTest(limits=limits),
                    session.runtime.load_program(path) as program,
                ):
                    with (
                        patch.object(
                            session, "capabilities", replace(caps, limits=limits)
                        ),
                        patch.object(session, "_call", wraps=session._call) as call,
                        self.assertRaisesRegex(RemoteError, "limit") as failure,
                    ):
                        program.load_method(method)
                    call.assert_not_called()
                    self.assertEqual(failure.exception.operation, "load_method")
                    self.assertEqual(failure.exception.method, method)
                    self.assertEqual(failure.exception.slot, slot)
                    self.assertEqual(failure.exception.slot_direction, "output")
                    self.assertIsNone(failure.exception.outcome)
                    program.load_method(method)

    def test_fixed_output_header_limit(self):
        """Check the exact response header, including its trailing newline."""
        value = TensorData(TensorSpec((2, 2), "float32"), bytes(16))
        size = len(encode_values({}, [value, value]).chunks[0])
        with connect(self.endpoint) as session:
            program = session.runtime.load_program(self.step)
            with (
                patch.object(_protocol, "MAX_CONTROL", size - 1),
                patch.object(session, "_call", wraps=session._call) as call,
                self.assertRaisesRegex(RemoteError, "header") as failure,
            ):
                program.load_method("forward")
            call.assert_not_called()
            self.assertEqual(failure.exception.operation, "load_method")
            with patch.object(_protocol, "MAX_CONTROL", size):
                method = program.load_method("forward")
            torch.testing.assert_close(method.execute([self.x])[0], self.x + 1)

    def test_dynamic_output_limits(self):
        """A dynamic upper bound may exceed the limit if the actual result fits."""

        class Repeat(torch.nn.Module):
            def forward(self, x):
                return torch.cat([x, x])

        script = """
from dataclasses import replace
from executorch.extension.remote.__main__ import _Handler, main
handle = _Handler.handle
def small_limit(self):
    options = self.server.options
    options.limits = replace(options.limits, max_tensor_bytes=8, max_payload_bytes=8)
    handle(self)
_Handler.handle = small_limit
main()
"""
        _, endpoint = self.launch_target(self.root / "limits", command=("-c", script))
        x = torch.arange(2, dtype=torch.float32)
        graph = torch.export.export(
            Repeat(),
            (x,),
            dynamic_shapes=({0: torch.export.Dim("n", min=1, max=64)},),
            strict=True,
        )
        path = self.root / "repeat.pte"
        path.write_bytes(to_edge(graph).to_executorch().buffer)
        with connect(endpoint) as session:
            program = session.runtime.load_program(path)
            # The upper bound has three digits. A one-digit output still fits.
            small = TensorData(TensorSpec((2,), "float32"), bytes(8))
            size = len(encode_values({}, [small]).chunks[0])
            with patch.object(_protocol, "MAX_CONTROL", size):
                method = program.load_method("forward")
            with self.assertRaises(RemoteError) as failure:
                method.execute([x])
            self.assertEqual(failure.exception.outcome, "result_unavailable")
            self.assertEqual(failure.exception.slot_direction, "output")
            torch.testing.assert_close(method.execute([x[:1]])[0], Repeat()(x[:1]))

    def test_unsupported_delegate(self):
        """An out-of-scope delegate is rejected without invalidating the session."""
        from executorch.exir.lowered_backend_module import LoweredBackendModule

        graph = torch.export.export(torch.nn.ReLU(), (self.x,), strict=True)
        lowered = LoweredBackendModule(
            to_edge(graph).exported_program(), "TestBackend", b"test", []
        )
        path = self.root / "unsupported-delegate.pte"
        path.write_bytes(lowered.buffer())
        with connect(self.endpoint) as s:
            with s.runtime.load_program(path) as program:
                with self.assertRaisesRegex(RemoteError, "TestBackend") as error:
                    program.load_method("forward")
                self.assertEqual(error.exception.operation, "load_method")
            self.assertFalse(s.closed)

    def test_xnnpack(self):
        """Run a delegated method or report a missing delegate on portable builds."""
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackPartitioner,
        )
        from executorch.exir import to_edge_transform_and_lower

        model = torch.nn.Linear(4, 3).eval()
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        edge = to_edge_transform_and_lower(
            torch.export.export(model, (x,), strict=True),
            partitioner=[XnnpackPartitioner()],
        )
        artifact = edge.to_executorch()
        delegates = artifact.executorch_program.execution_plan[0].delegates
        self.assertIn("XnnpackBackend", [d.id for d in delegates])
        path = self.root / "xnnpack.pte"
        path.write_bytes(artifact.buffer)
        runtime = Runtime.get()
        with connect(self.endpoint) as session:
            with session.runtime.load_program(path) as program:
                if (
                    "XnnpackBackend"
                    not in runtime.backend_registry.registered_backend_names
                ):
                    with self.assertRaisesRegex(RemoteError, "XnnpackBackend") as error:
                        program.load_method("forward")
                    self.assertEqual(error.exception.operation, "load_method")
                    self.assertEqual(error.exception.remote_type, "RuntimeError")
                    self.assertFalse(session.closed)
                    return
                local = runtime.load_program(path).load_method("forward")
                remote = program.load_method("forward")
                for value in (x, x.flip(0)):
                    expected = model(value)
                    torch.testing.assert_close(local.execute([value])[0], expected)
                    torch.testing.assert_close(remote.execute([value])[0], expected)

    def test_input_mutation(self):
        """Mutations on the worker never change the caller's input."""

        class Increment(torch.nn.Module):
            def forward(self, state):
                state.add_(1)
                return state * 1

        x = self.x.clone()
        for planned in (True, False):
            graph = torch.export.export(Increment(), (x,), strict=True)
            cfg = ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=planned)
            )
            path = self.root / f"increment-{planned}.pte"
            path.write_bytes(to_edge(graph).to_executorch(config=cfg).buffer)
            with connect(self.endpoint) as s:
                method = s.runtime.load_program(path).load_method("forward")
                first = method.execute([x])[0]
                torch.testing.assert_close(method.execute([x])[0], first)
                updated = method.execute([first])
                torch.testing.assert_close(updated[0], x + 2)
            torch.testing.assert_close(first, x + 1)
            torch.testing.assert_close(x, self.x)

    def test_bounded_shapes_and_views(self):
        """Round-trip transposes, broadcasts and offset slices at actual sizes."""

        class Add(torch.nn.Module):
            def forward(self, x):
                return x + 1

        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        graph = torch.export.export(
            Add(),
            (x,),
            dynamic_shapes=({0: torch.export.Dim("n", min=1, max=6)},),
            strict=True,
        )
        path = self.root / "dynamic.pte"
        path.write_bytes(to_edge(graph).to_executorch().buffer)
        with connect(self.endpoint) as s:
            m = s.runtime.load_program(path).load_method("forward")
            for v in (
                x,
                torch.arange(24.0).reshape(4, 6).T,
                x[0].expand(5, 4),
                torch.arange(16.0).reshape(2, 8)[:, 1::2].requires_grad_(),
            ):
                (y,) = m.execute([v])
                self.assertTrue(y.is_contiguous())
                self.assertFalse(y.requires_grad)
                torch.testing.assert_close(y, v + 1)
            with self.assertRaises(RemoteError) as error:
                m.execute([torch.zeros(7, 4)])
            self.assertEqual(error.exception.outcome, "rejected")

    def test_tensor_round_trip(self):
        """Run each wire dtype, a rank-zero tensor and an empty tensor end to end."""
        tensors = [
            torch.arange(6).reshape(2, 3).to(dtype)
            for dtype in (
                torch.bool,
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.float16,
                torch.float32,
                torch.float64,
            )
        ]
        tensors.extend((torch.tensor(1.25), torch.empty(0, 3)))
        path = self.root / "identity.pte"
        with connect(self.endpoint) as session:
            for x in tensors:
                with self.subTest(dtype=x.dtype, shape=x.shape):
                    graph = torch.export.export(torch.nn.Identity(), (x,), strict=True)
                    path.write_bytes(to_edge(graph).to_executorch().buffer)
                    with session.runtime.load_program(path) as program:
                        (result,) = program.load_method("forward").execute([x])
                    torch.testing.assert_close(result, x)

    def test_layout_and_dtype(self):
        """Preserve logical order across transfer without casting integer tensors."""

        class Double(torch.nn.Module):
            def forward(self, x):
                return x + x

        x = torch.arange(24, dtype=torch.int32).view(1, 2, 3, 4)
        ep = torch.export.export(Double(), (x,), strict=True)
        path = self.root / "double.pte"
        path.write_bytes(to_edge(ep).to_executorch().buffer)
        with connect(self.endpoint) as session:
            method = session.runtime.load_program(path).load_method("forward")
            (result,) = method.execute(
                [x.contiguous(memory_format=torch.channels_last)]
            )
        self.assertTrue(result.is_contiguous())
        torch.testing.assert_close(result, x + x)

    def test_external_data_cache_and_local_parity(self):
        """Check both program files across different worker lifetimes."""
        model = ModuleLinear().eval()
        inputs = model.get_inputs()
        edge = to_edge(torch.export.export(model, inputs, strict=True))
        program = edge.to_executorch(ExecutorchBackendConfig(external_constants=True))
        path = self.root / "linear.pte"
        path.write_bytes(program.buffer)
        program.write_tensor_data_to_file(str(self.root))
        data = next(self.root.glob("*.ptd"))
        local = Runtime.get().load_program(path, data_path=data)
        (expected,) = local.load_method("forward").execute(inputs)
        with connect(self.endpoint) as s:
            with patch.object(s._conn, "request", wraps=s._conn.request) as calls:
                p = s.runtime.load_program(path, data_path=data)
                (actual,) = p.load_method("forward").execute(inputs)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(actual, model(*inputs))
                self.assertEqual(
                    sum(c.args[0] == "PUT" for c in calls.call_args_list), 2
                )
                calls.reset_mock()
                s.runtime.load_program(path, data_path=data).close()
                self.assertNotIn("PUT", [c.args[0] for c in calls.call_args_list])
                # Regenerate only the external weights with a different value.
                with torch.no_grad():
                    next(model.parameters()).add_(0.125)
                edge = to_edge(torch.export.export(model, inputs, strict=True))
                replacement = edge.to_executorch(
                    ExecutorchBackendConfig(external_constants=True)
                )
                replacement.write_tensor_data_to_file(str(self.root))
                p = s.runtime.load_program(path, data_path=data)
                (actual,) = p.load_method("forward").execute(inputs)
                torch.testing.assert_close(actual, model(*inputs))
                self.assertEqual(
                    sum(c.args[0] == "PUT" for c in calls.call_args_list), 1
                )
                self.assertFalse(torch.equal(expected, actual))

    def test_verified_eviction(self):
        """Repair a same-size corrupt entry and keep active files pinned."""
        cache = self.root / "evict"
        limit = max(self.pte.stat().st_size, self.mixed.stat().st_size)
        endpoint = self.start_target(cache, "--max-cache-bytes", str(limit))
        entry = cache / hashlib.sha256(self.pte.read_bytes()).hexdigest()
        entry.write_bytes(bytes(self.pte.stat().st_size))
        with connect(endpoint) as s:
            with s.runtime.load_program(self.pte) as p:
                self.assertEqual(entry.read_bytes(), self.pte.read_bytes())
                with self.assertRaisesRegex(RemoteError, "Cache is full"):
                    s.runtime.load_program(self.mixed)
                self.assertFalse(s.closed)
                torch.testing.assert_close(
                    p.load_method("forward").execute([self.x, self.x]), [self.x * 3]
                )
            s.runtime.load_program(self.mixed)
            self.assertFalse(entry.exists())

    def test_upload_size_change(self):
        """A build changing a file between identification and PUT must fail locally."""
        path = self.root / "changing.pte"
        content = self.step.read_bytes()
        key = hashlib.sha256(content).hexdigest()
        for mode in ("append", "truncate", "replace"):
            cache = self.root / ("changing-" + mode)
            endpoint = self.start_target(cache)
            path.write_bytes(content)
            with (
                self.subTest(mode=mode),
                connect(endpoint, transfer_timeout=3) as session,
            ):
                call = session._call

                def change(op, **args):
                    result = call(op, **args)
                    if op == "prepare":
                        if mode == "replace":
                            other = path.with_suffix(".new")
                            other.write_bytes(b"new")
                            other.replace(path)
                        else:
                            with path.open("ab") as f:
                                if mode == "append":
                                    f.write(b"x")
                                else:
                                    f.truncate(len(content) // 2)
                    return result

                with patch.object(session, "_call", change):
                    if mode == "replace":
                        program = session.runtime.load_program(path)
                        method = program.load_method("forward")
                        torch.testing.assert_close(
                            method.execute([self.x])[0], self.x + 1
                        )
                    else:
                        with self.assertRaisesRegex(
                            RemoteError, "size changed"
                        ) as error:
                            session.runtime.load_program(path)
                        self.assertEqual(error.exception.operation, "load_program")
                        self.assertTrue(session.closed)
                        self.assertFalse((cache / key).exists())

    def test_listener_exit_preserves_live_worker(self):
        """A stopped listener must leave a live child's scratch directory intact."""
        cache = self.root / "listener-exit"
        listener, endpoint = self.launch_target(cache)
        with connect(endpoint) as session:
            m = session.runtime.load_program(self.pte).load_method("forward")
            entry = cache / hashlib.sha256(self.pte.read_bytes()).hexdigest()
            listener.send_signal(signal.SIGINT)
            listener.wait(timeout=10)
            self.assertEqual(entry.stat().st_nlink, 2)
            self.start_target(cache)
            self.assertEqual(entry.stat().st_nlink, 2)
            session.runtime.load_program(self.step).close()
            torch.testing.assert_close(m.execute([self.x, self.x]), [self.x * 3])
        self.assertEqual(entry.stat().st_nlink, 1)

    def test_recover_abandoned_pins(self):
        """Reclaim a dead endpoint's links without disturbing another live worker."""
        cache = self.root / "restart"
        limit = max(self.pte.stat().st_size, self.step.stat().st_size)
        options = ("--max-cache-bytes", str(limit))
        listener, address = self.launch_target(cache, *options)
        with connect(address) as live:
            method = live.runtime.load_program(self.pte).load_method("forward")
            # Simulate losing the parent first. Its worker still owns the program.
            listener.kill()
            listener.wait(timeout=10)
            other = self.start_target(cache, *options)
            with connect(other) as session:
                with self.assertRaisesRegex(RemoteError, "Cache is full"):
                    session.runtime.load_program(self.step)
            torch.testing.assert_close(method.execute([self.x, self.x]), [self.x * 3])
            os.kill(live.capabilities.pid, signal.SIGKILL)
        restarted = self.start_target(cache, *options)
        with connect(restarted) as session:
            session.runtime.load_program(self.step)
        self.assertFalse(
            (cache / hashlib.sha256(self.pte.read_bytes()).hexdigest()).exists()
        )

    def test_cache_verification_does_not_block_publication(self):
        """Check that hashing a pinned entry leaves the cache lock available."""
        import fcntl

        from executorch.extension.remote import _cache

        root = self.root / "verify"
        root.mkdir()
        payload = b"verified artifact"
        digest = hashlib.sha256(payload).hexdigest()
        (root / digest).write_bytes(payload)
        cache = _cache.ArtifactCache(root, root, Limits())
        transfer = _cache.transfer

        def verify(*args):
            with (root / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return transfer(*args)

        with patch.object(_cache, "transfer", side_effect=verify) as check:
            self.assertEqual(cache.prepare({digest: len(payload)}), [])
            check.assert_called_once()

    def test_shared_staging_budget(self):
        """Reserve missing bytes before accepting an upload in any session."""
        n = self.pte.stat().st_size
        files = {hashlib.sha256(self.pte.read_bytes()).hexdigest(): n}
        for limit in ("--max-staged-bytes", "--max-cache-bytes"):
            with self.subTest(limit=limit):
                endpoint = self.start_target(
                    self.root / limit, "--max-sessions", "2", limit, str(n)
                )
                with connect(endpoint) as other:
                    with connect(endpoint) as first:
                        self.assertEqual(
                            first._call("prepare", files=files), list(files)
                        )
                        with self.assertRaisesRegex(
                            RemoteError, "staging|Cache is full"
                        ):
                            other._call("prepare", files={"0" * 64: 1})
                    other.runtime.load_program(self.pte)

    def test_quotas(self):
        """Reject over-budget loads without disrupting a live program."""
        endpoint = self.start_target(
            self.root / "quotas",
            "--max-programs",
            "1",
            "--max-staged-bytes",
            str(self.pte.stat().st_size),
        )
        with connect(endpoint) as s:
            with self.assertRaisesRegex(RemoteError, "staging"):
                s._call("prepare", files={"0" * 64: self.pte.stat().st_size + 1})
            p = s.runtime.load_program(self.pte)
            with self.assertRaisesRegex(RemoteError, "program quota"):
                s.runtime.load_program(self.pte)
            torch.testing.assert_close(
                p.load_method("forward").execute([self.x, self.x]), [self.x * 3]
            )
            p.close()
            for _ in range(2):
                with s.runtime.load_program(self.pte) as program:
                    program.load_method("forward")

    def test_evict_only_unused_files(self):
        """Making room for a new file preserves an older live program."""
        cache = self.root / "pinned"
        limit = self.pte.stat().st_size + max(
            self.step.stat().st_size, self.mixed.stat().st_size
        )
        endpoint = self.start_target(cache, "--max-cache-bytes", str(limit))
        with connect(endpoint) as s:
            active = s.runtime.load_program(self.pte).load_method("forward")
            s.runtime.load_program(self.step).close()
            s.runtime.load_program(self.mixed)
            self.assertFalse(
                (cache / hashlib.sha256(self.step.read_bytes()).hexdigest()).exists()
            )
            torch.testing.assert_close(active.execute([self.x, self.x]), [self.x * 3])

    def test_deadline(self):
        """A response deadline invalidates the session and its methods."""
        with connect(self.endpoint) as session:
            method = session.runtime.load_program(self.pte).load_method("forward")
            # Pause only this test's private connection worker after the handshake.
            session._conn.timeout = 0.2
            os.kill(session.capabilities.pid, signal.SIGSTOP)
            try:
                with self.assertRaisesRegex(
                    RemoteError, "client deadline exceeded"
                ) as error:
                    method.execute([self.x, self.x])
                self.assertEqual(error.exception.outcome, "unknown")
                self.assertTrue(session.closed)
                with self.assertRaisesRegex(RemoteError, "Closed program"):
                    method.execute([self.x, self.x])
            finally:
                os.kill(session.capabilities.pid, signal.SIGCONT)

    def test_deadline_during_response_processing(self):
        """An expired socket cannot escape into the next call as an open session."""
        with connect(self.endpoint) as session:
            method = session.runtime.load_program(self.step).load_method("forward")
            with patch.object(client.threading, "Timer") as timer:

                def expire_after_read(*args):
                    result = read_values(*args)
                    timer.call_args.args[1]()
                    return result

                with (
                    patch.object(client, "read_values", expire_after_read),
                    self.assertRaisesRegex(
                        RemoteError, "client deadline exceeded"
                    ) as error,
                ):
                    method.execute([self.x])
            self.assertEqual(error.exception.outcome, "result_unavailable")
            self.assertTrue(session.closed)
            with self.assertRaisesRegex(RemoteError, "Closed program"):
                method.execute([self.x])

    def test_progressing_upload_outlives_execution_deadline(self):
        """Send actual PTE bytes over an interval longer than both call deadlines."""
        endpoint = self.start_target(
            self.root / "slow-upload",
            "--execution-timeout",
            "1",
        )
        payload = self.step.read_bytes()
        key = hashlib.sha256(payload).hexdigest()

        def chunks():
            for i in range(6):
                time.sleep(0.25)
                yield payload[i * len(payload) // 6 : (i + 1) * len(payload) // 6]

        with connect(endpoint, transfer_timeout=30) as s:
            self.assertEqual(s._call("prepare", files={key: len(payload)}), [key])
            with patch.object(s._conn, "timeout", 0.6):
                s._request("model/" + key, chunks(), size=len(payload))
                self.assertEqual(s._conn.sock.gettimeout(), 0.6)
            program = s.runtime.load_program(self.step)
            actual = program.load_method("forward").execute([self.x])
            torch.testing.assert_close(actual[0], self.x + 1)

    def test_transfer_timeout(self):
        """Waiting for cache verification still has a finite socket deadline."""
        with connect(self.endpoint, timeout=10, transfer_timeout=0.2) as s:
            os.kill(s.capabilities.pid, signal.SIGSTOP)
            try:
                with self.assertRaisesRegex(RemoteError, "transfer timed out") as error:
                    s._call("prepare", files={"0" * 64: 1})
                self.assertEqual(error.exception.operation, "prepare")
                self.assertIsInstance(error.exception.__cause__, TimeoutError)
                self.assertTrue(s.closed)
            finally:
                os.kill(s.capabilities.pid, signal.SIGCONT)

    def stalled_target(self, op, target):
        """Apply a short deadline only to the operation under test."""
        limit = "execution_timeout" if op == "execute" else "load_timeout"
        script = f"""
import time
from unittest.mock import patch
from executorch.extension.remote.__main__ import _Handler, main

def stall(*args, **kwargs):
    time.sleep(15)
    raise RuntimeError("Worker deadline did not fire")

request = _Handler._request
def dispatch(self, op):
    if op != {op!r}:
        return request(self, op)
    with patch.object(self.server.options, {limit!r}, 1), patch("executorch.{target}", stall):
        return request(self, op)

_Handler._request = dispatch
main()
"""
        _, endpoint = self.launch_target(self.root / target, command=("-c", script))
        return endpoint

    def test_worker_load_timeout(self):
        """Bound each stage independently and recover the only session slot."""
        for operation, target in (
            ("prepare", "extension.remote._cache.ArtifactCache.prepare"),
            ("load_program", "runtime.Runtime.load_program"),
            ("load_method", "runtime.Program.load_method"),
        ):
            with self.subTest(target=target):
                endpoint = self.stalled_target(operation, target)
                with connect(endpoint, timeout=60) as s:
                    with self.assertRaises(RemoteError) as error:
                        s.runtime.load_program(self.step).load_method("forward")
                    expected = "load_program" if operation == "prepare" else operation
                    self.assertEqual(error.exception.operation, expected)
                    self.assertNotIn("client deadline exceeded", str(error.exception))
                    self.assertNotIn("transfer timed out", str(error.exception))
                    self.assertTrue(s.closed)
                with connect(endpoint) as recovered:
                    self.assertFalse(recovered.closed)

    def test_worker_execution_timeout(self):
        """A stalled method must still expire before the client deadline."""
        endpoint = self.stalled_target("execute", "runtime.Method.execute")
        with connect(endpoint, timeout=60) as s:
            method = s.runtime.load_program(self.step).load_method("forward")
            with self.assertRaises(RemoteError) as error:
                method.execute([self.x])
            self.assertNotIn("client deadline exceeded", str(error.exception))
            self.assertTrue(s.closed)
            self.assertEqual(error.exception.outcome, "unknown")
        with connect(endpoint) as s:
            s.runtime.load_program(self.step)

    def test_failed_unload_still_invalidates_methods(self):
        """Do not retry an uncertain unload or use the old program ID again."""
        with connect(self.endpoint) as s:
            program = s.runtime.load_program(self.pte)
            method = program.load_method("forward")
            error = RemoteError("cleanup failed", operation="unload")
            with patch.object(s, "_call", side_effect=error) as unload:
                with self.assertRaisesRegex(RemoteError, "cleanup failed"):
                    program.close()
                program.close()
                unload.assert_called_once()
            with self.assertRaisesRegex(RemoteError, "Closed program"):
                method.execute([self.x, self.x])
            self.assertFalse(s.closed)

    def test_state_and_lifetime(self):
        """Reuse a loaded method and isolate separate instances of the same PTE."""
        args = [self.x, self.x]
        local = Runtime.get().load_program(self.pte).load_method("forward")
        with connect(self.endpoint) as session:
            with session.runtime.load_program(self.pte) as program:
                method = program.load_method("forward")
                first = method.execute(args)
                torch.testing.assert_close(first, local.execute(args))
                self.assertIs(method, program.load_method("forward"))
                second = method.execute(args)
                torch.testing.assert_close(second, local.execute(args))
            with self.assertRaisesRegex(RemoteError, "Closed program"):
                method.execute(args)
            fresh = session.runtime.load_program(self.pte).load_method("forward")
            torch.testing.assert_close(fresh.execute(args), first)
        torch.testing.assert_close(first, [self.x * 3])
        torch.testing.assert_close(second, [self.x * 4])
        with self.assertRaisesRegex(RemoteError, "Closed program"):
            fresh.execute(args)

    def test_independent_outputs(self):
        """Two output slots for the same value have independent client storage."""
        with connect(self.endpoint) as session:
            method = session.runtime.load_program(self.step).load_method("forward")
            first, second = method.execute([self.x])
            first.zero_()
            torch.testing.assert_close(second, self.x + 1)
            torch.testing.assert_close(method.execute([second])[0], self.x + 2)

    def test_handshake(self):
        """Negotiate before uploading artifacts and warn on a revision mismatch."""
        with (
            patch.object(client, "VERSION", VERSION + 1),
            self.assertRaisesRegex(RemoteError, "protocol"),
        ):
            connect(self.endpoint)
        with (
            patch.object(client, "git_version", "different"),
            self.assertWarnsRegex(RuntimeWarning, "revisions"),
        ):
            with connect(self.endpoint) as s:
                self.assertEqual(s.capabilities.protocol, VERSION)
                self.assertIn("float32", s.capabilities.dtypes)
                self.assertIn("tensor", s.capabilities.value_kinds)
        bad = {frozenset(("different", client.git_version))}
        with (
            patch.object(client, "git_version", "different"),
            patch("executorch.extension.remote._protocol.INCOMPATIBLE_REVISIONS", bad),
            self.assertRaisesRegex(RemoteError, "Incompatible") as error,
        ):
            connect(self.endpoint)
        self.assertEqual(error.exception.operation, "open")

    def test_additive_capabilities(self):
        """Extra handshake fields leave known limits and types intact."""
        request = client.Session._request

        def newer_worker(session, op, *args, **kwargs):
            info = request(session, op, *args, **kwargs)
            if op == "open":
                info["extra_feature"] = True
                info["limits"].update(extra_limit=33, max_programs=7)
            return info

        with (
            patch.object(client.Session, "_request", newer_worker),
            connect(self.endpoint) as session,
        ):
            self.assertEqual(session.capabilities.limits.max_programs, 7)
            self.assertIn("float32", session.capabilities.dtypes)
            session.runtime.load_program(self.step).close()

    def test_default_deadline_margin(self):
        """The default workstation deadlines include time for communication."""
        with connect(self.endpoint) as session:
            self.assertEqual(session._conn.timeout, 330)
            self.assertEqual(session._transfer_timeout, 330)
        with connect(self.endpoint, timeout=11, transfer_timeout=22) as session:
            self.assertEqual(session._conn.timeout, 11)
            self.assertEqual(session._transfer_timeout, 22)

    def test_worker_loss_before_dispatch_is_local_to_one_session(self):
        """Two workers share the artifact and keep independent mutable state."""
        args = [self.x, self.x]
        with connect(self.endpoint) as a, connect(self.endpoint) as b:
            first = a.runtime.load_program(self.pte).load_method("forward")
            cached = b.runtime.load_program(self.pte)
            second = cached.load_method("forward")
            torch.testing.assert_close(first.execute(args), [self.x * 3])
            torch.testing.assert_close(second.execute(args), [self.x * 3])
            os.kill(a.capabilities.pid, signal.SIGKILL)
            with self.assertRaises(RemoteError) as error:
                first.execute(args)
            self.assertEqual(error.exception.operation, "execute")
            self.assertEqual(error.exception.outcome, "unknown")
            self.assertTrue(a.closed)
            with self.assertRaisesRegex(RemoteError, "Closed session"):
                a.runtime.load_program(self.pte)
            torch.testing.assert_close(second.execute(args), [self.x * 4])

    def test_worker_startup_error(self):
        """Report an unavailable optional package to the client during open."""
        script = """
import sys
from executorch.extension.remote.__main__ import main
sys.modules["torch_tensorrt_executorch_runtime"] = None
main()
"""
        _, endpoint = self.launch_target(
            self.root / "startup-error", "--tensorrt", command=("-c", script)
        )
        with self.assertRaisesRegex(
            RemoteError, "torch_tensorrt_executorch_runtime"
        ) as error:
            connect(endpoint, timeout=5)
        self.assertEqual(error.exception.operation, "open")
        self.assertEqual(error.exception.remote_type, "ModuleNotFoundError")

    def test_slow_open_at_capacity(self):
        """A pending handshake must not delay the next busy response."""
        endpoint = self.start_target(self.root / "slow-open")
        host, port = endpoint.split(":")
        with (
            connect(endpoint),
            socket.create_connection((host, int(port)), timeout=5) as pending,
        ):
            with self.assertRaises(RemoteError) as error:
                connect(endpoint, timeout=5)
            self.assertEqual(error.exception.remote_type, "BusyError")
            # A full listener must reject even a peer that never sends a request.
            with http.client.HTTPResponse(pending) as reply:
                reply.begin()
                self.assertEqual(reply.status, 503)
        with connect(endpoint) as recovered:
            recovered.runtime.load_program(self.step)

    def test_session_limit(self):
        """Reject a second session promptly while the first one keeps its state."""
        endpoint = self.start_target(
            self.root / "single-session", "--max-sessions", "1"
        )
        with connect(endpoint) as s:
            method = s.runtime.load_program(self.pte).load_method("forward")
            args = [self.x, self.x]
            torch.testing.assert_close(method.execute(args), [self.x * 3])
            with self.assertRaises(RemoteError) as error:
                connect(endpoint, timeout=5)
            self.assertEqual(error.exception.operation, "open")
            self.assertEqual(error.exception.remote_type, "BusyError")
            self.assertIsNone(error.exception.outcome)
            torch.testing.assert_close(method.execute(args), [self.x * 4])
        # A normal close releases admission before a new connection starts.
        for _ in range(4):
            with connect(endpoint) as next_session:
                next_session.runtime.load_program(self.pte)

    def test_corrupt_upload(self):
        """A failed digest check must not publish even a same-length upload."""
        with connect(self.endpoint) as s:
            digest = hashlib.sha256(b"good").hexdigest()
            self.assertEqual(s._call("prepare", files={digest: 4}), [digest])
            with self.assertRaisesRegex(RemoteError, "digest mismatch"):
                s._request("model/" + digest, b"oops", size=4)
            self.assertFalse((self.cache / digest).exists())
            self.assertFalse(s.closed)

    def test_slow_local_preparation_preserves_state(self):
        """A slow workstation digest should not discard a loaded method."""
        endpoint = self.start_target(self.root / "slow-hash", "--idle-timeout", "1")
        with connect(endpoint) as session:
            m = session.runtime.load_program(self.pte).load_method("forward")
            args = [self.x, self.x]
            torch.testing.assert_close(m.execute(args), [self.x * 3])
            transfer = client.transfer

            def slow_digest(*args):
                time.sleep(1.5)
                return transfer(*args)

            with patch.object(client, "transfer", slow_digest):
                session.runtime.load_program(self.step).close()
            torch.testing.assert_close(m.execute(args), [self.x * 4])

    def test_idle_cleanup(self):
        """Expiring an idle session releases its model pins."""
        cache = self.root / "idle"
        endpoint = self.start_target(cache, "--idle-timeout", "1")
        with connect(endpoint) as session:
            program = session.runtime.load_program(self.pte)
            path = cache / hashlib.sha256(self.pte.read_bytes()).hexdigest()
            self.assertEqual(path.stat().st_nlink, 2)
            deadline = time.monotonic() + 15
            while path.stat().st_nlink != 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(path.stat().st_nlink, 1)
            with self.assertRaisesRegex(RemoteError, "idle timeout"):
                program.load_method("forward")
            self.assertTrue(session.closed)

    def test_no_replay(self):
        """Loss of the whole reply and a partial success have different outcomes."""
        for confirmed in (True, False):
            with connect(self.endpoint) as s:
                method = s.runtime.load_program(self.pte).load_method("forward")
                receive = s._conn.getresponse

                def broken():
                    r = receive()
                    self.assertEqual(r.status, 200)
                    if confirmed:
                        r.readinto = Mock(return_value=0)
                        return r
                    with r:
                        self.assertTrue(r.read())
                    raise TimeoutError("Lost response")

                with (
                    patch.object(s._conn, "getresponse", broken),
                    patch.object(s._conn, "request", wraps=s._conn.request) as sent,
                    self.assertRaises(RemoteError) as failure,
                ):
                    method.execute([self.x, self.x])
                self.assertEqual(
                    [call.args[1] for call in sent.call_args_list], ["/execute"]
                )
                self.assertEqual(
                    failure.exception.outcome,
                    "result_unavailable" if confirmed else "unknown",
                )
                self.assertTrue(s.closed)

    def test_lost_materialization(self):
        """A local allocation failure after receipt advances state once."""
        with connect(self.endpoint) as s:
            m = s.runtime.load_program(self.pte).load_method("forward")
            with (
                patch(
                    "executorch.extension.remote.client._tensor",
                    side_effect=MemoryError,
                ),
                self.assertRaises(RemoteError) as failure,
            ):
                m.execute([self.x, self.x])
            self.assertEqual(failure.exception.outcome, "result_unavailable")
            self.assertFalse(s.closed)
            torch.testing.assert_close(m.execute([self.x, self.x]), [self.x * 4])


if __name__ == "__main__":
    unittest.main()
