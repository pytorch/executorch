# mypy: disable-error-code=import-not-found

import contextlib
import io
import struct
import sys
from unittest import mock

import numpy as np
import openvino as ov  # type: ignore[import-untyped]
import torch
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir.backend.backend_details import BackendDetails

CORRUPT_BLOB = b"not an OpenVINO model"


class Add(torch.nn.Module):
    def forward(self, x):
        return x + 1


class Blob:
    def __init__(self, data):
        self.data = data

    def export_model(self):
        return io.BytesIO(self.data)


def compile_for_4x3(model, *args):
    # The test runs it with a (2, 3) input, so binding the input fails.
    model.reshape([4, 3])
    return ov.compile_model(model, *args)


def compile_with_bad_reshape(model, *args):
    # A (2, 3) input binds, and inference fails, since the reshape needs 4 rows.
    x = ov.opset13.parameter([-1, -1], ov.Type.f32)
    rows = ov.opset13.gather(
        ov.opset13.shape_of(x),
        ov.opset13.constant(np.array([0], np.int64)),
        ov.opset13.constant(np.int64(0)),
    )
    pattern = ov.opset13.concat(
        [
            ov.opset13.multiply(rows, ov.opset13.constant(np.array([2], np.int64))),
            ov.opset13.constant(np.array([-1], np.int64)),
        ],
        0,
    )
    y = ov.opset13.reshape(x, pattern, special_zero=False)
    return ov.compile_model(ov.Model([y], [x]), *args)


@contextlib.contextmanager
def patched_compile_model(replacement):
    # Under pytest the backend can be registered from two module paths.
    modules = {
        sys.modules[cls.__module__]
        for cls in BackendDetails.__subclasses__()
        if cls.__name__ == "OpenvinoBackend"
    }
    assert modules, "no OpenvinoBackend to patch"
    with contextlib.ExitStack() as stack:
        for module in modules:
            stack.enter_context(mock.patch.object(module, "compile_model", replacement))
        yield


def last_line(error):
    # For these failures, OpenVINO gives its reason on the last line.
    return str(error).strip().splitlines()[-1]


class TestErrorMessages(BaseOpenvinoOpTest):

    def test_failed_import_logs_openvino_reason(self):
        with self.assertRaises(RuntimeError) as raised:
            ov.Core().import_model(io.BytesIO(CORRUPT_BLOB), self.device)
        self.assertIn("Exception from", str(raised.exception))
        reason = last_line(raised.exception)
        # Some devices give no line that starts with the failed check.
        check = next(
            (
                line
                for line in str(raised.exception).splitlines()
                if line.startswith("Check '")
            ),
            None,
        )

        with patched_compile_model(lambda *args: Blob(CORRUPT_BLOB)):
            with self.assertRaises(RuntimeError) as failed:
                with contextlib.redirect_stderr(io.StringIO()) as log:
                    self.execute_layer_test(Add(), (torch.randn(2, 3),))
        self.assertIn("failed to import model", str(failed.exception))
        self.assertIn(f"OpenVINO: {reason}", str(failed.exception))
        if check:
            self.assertIn(f"OpenVINO: {check}", str(failed.exception))
        # The "Exception from" lines are logged at Info, so they leave room for
        # the reason.
        self.assertIn("OpenVINO: Exception from", log.getvalue())
        self.assertNotIn("OpenVINO: Exception from", str(failed.exception))

    def load_blob_with_header(self, edit):
        if not self.device.startswith("CPU"):
            self.skipTest("the test edits a CPU blob")
        x = ov.opset13.parameter([2, 3], ov.Type.f32)
        model = ov.Model([ov.opset13.relu(x)], [x])
        blob = ov.compile_model(model, "CPU").export_model().getvalue()
        start = blob.find(b"meta=")
        if start < 0:
            self.skipTest("this OpenVINO version writes no header in a blob")
        # The header is "meta=...;ov=...;isa=...", after its 64-bit length.
        (size,) = struct.unpack_from("<Q", blob, start - 8)
        header = edit(blob[start : start + size])
        blob = (
            blob[: start - 8]
            + struct.pack("<Q", len(header))
            + header
            + blob[start + size :]
        )
        with self.assertRaises(RuntimeError) as raised:
            ov.Core().import_model(io.BytesIO(blob), "CPU")
        # The reason comes before the lines that show the 2 headers.
        reason = [
            line
            for line in str(raised.exception).splitlines()
            if line and not line.startswith("Exception from")
        ]
        self.assertTrue(reason[0].startswith("Check '"))

        with patched_compile_model(lambda *args: Blob(blob)):
            with self.assertRaises(RuntimeError) as failed:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.execute_layer_test(Add(), (torch.randn(2, 3),))
        # A log entry keeps only the first 245 bytes of a line.
        for line in reason:
            self.assertIn(f"OpenVINO: {line[:245]}", str(failed.exception))
        self.assertIn(
            "Init failed for backend OpenvinoBackend: 0x1", str(failed.exception)
        )

    def test_blob_from_another_openvino_version(self):
        self.load_blob_with_header(lambda header: header.replace(b"ov=", b"ov=0.", 1))

    def test_long_line_leaves_room_for_the_check_line(self):
        # A long ISA name in the header makes a line longer than a log entry
        # keeps, and only the part that is kept may count.
        self.load_blob_with_header(
            lambda header: header[: header.index(b";isa=") + 5] + b"Y" * 600
        )

    def load_with_device(self, device):
        with self.assertRaises(RuntimeError) as raised:
            ov.Core().import_model(io.BytesIO(CORRUPT_BLOB), device)
        # OpenVINO repeats the device name in its message, line breaks included.
        lines = str(raised.exception).strip().splitlines()
        self.assertGreater(len(lines), 100)
        reason = lines[-1]

        self.device = device
        with patched_compile_model(lambda *args: Blob(CORRUPT_BLOB)):
            with self.assertRaises(RuntimeError) as failed:
                with contextlib.redirect_stderr(io.StringIO()) as log:
                    self.execute_layer_test(Add(), (torch.randn(2, 3),))
        self.assertIn(
            f"OpenVINO: skipped the first {len(lines) - 32} lines", log.getvalue()
        )
        self.assertIn(f"OpenVINO: {reason}", str(failed.exception))
        self.assertIn(
            "Init failed for backend OpenvinoBackend: 0x1", str(failed.exception)
        )
        return reason, log.getvalue(), str(failed.exception)

    def test_long_message_logs_last_lines(self):
        # Widths 1 and 8 reach the 32-line limit first, and the others the byte
        # limit. With OpenVINO 2026.4.1, width 95 leaves the least room in the
        # RuntimeError.
        for width in (1, 8, 9, 10, 20, 95):
            with self.subTest(width=width):
                reason, log, error = self.load_with_device(
                    ("X" * width + "\n") * 1000 + "Y"
                )
                # The last 32 lines: 31 copies of the name's "X" line, then the
                # reason.
                self.assertEqual(log.count("OpenVINO: X"), 31)
                # Only the last lines that fit in 704 bytes, each counted with
                # 12 more, are logged at Error, so only they reach the
                # RuntimeError.
                self.assertEqual(
                    error.count("OpenVINO: X"),
                    min(31, (704 - len(reason) - 12) // (width + 12)),
                )

    def test_blank_lines_are_not_logged(self):
        device = ("X" * 20 + "\n\n") * 100 + "Y"
        with self.assertRaises(RuntimeError) as raised:
            ov.Core().import_model(io.BytesIO(CORRUPT_BLOB), device)
        lines = str(raised.exception).rstrip("\n").splitlines()
        self.assertIn("", lines)
        # Where the last 32 lines that are not blank start.
        first_kept = [i for i, line in enumerate(lines) if line][-32]

        self.device = device
        with patched_compile_model(lambda *args: Blob(CORRUPT_BLOB)):
            with self.assertRaises(RuntimeError) as failed:
                with contextlib.redirect_stderr(io.StringIO()) as log:
                    self.execute_layer_test(Add(), (torch.randn(2, 3),))
        self.assertNotRegex(log.getvalue(), r"(?m)OpenVINO: *$")
        # Blank lines do not count, so the last 32 lines are still 31 copies of
        # the name's "X" line, then the reason.
        self.assertEqual(log.getvalue().count("OpenVINO: X"), 31)
        self.assertIn(f"OpenVINO: skipped the first {first_kept} lines", log.getvalue())
        self.assertIn(f"OpenVINO: {lines[-1]}", str(failed.exception))

    def test_long_last_line_reaches_the_runtime_error(self):
        device = "X" * 800
        with self.assertRaises(RuntimeError) as raised:
            ov.Core().import_model(io.BytesIO(CORRUPT_BLOB), device)
        reason = last_line(raised.exception)
        self.assertGreater(len(reason), 245)

        self.device = device
        with patched_compile_model(lambda *args: Blob(CORRUPT_BLOB)):
            with self.assertRaises(RuntimeError) as failed:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.execute_layer_test(Add(), (torch.randn(2, 3),))
        # A log entry keeps only the first 245 bytes of a line, so the end of
        # this one, with OpenVINO's own words, is cut.
        self.assertIn(f"OpenVINO: {reason[:245]}", str(failed.exception))

    def test_failed_execute_logs_openvino_reason(self):
        x = ov.opset13.parameter([4, 3], ov.Type.f32)
        model = ov.Model([ov.opset13.relu(x)], [x])
        request = ov.compile_model(model, self.device).create_infer_request()
        with self.assertRaises(RuntimeError) as raised:
            request.set_input_tensor(0, ov.Tensor(np.zeros((2, 3), np.float32)))
        reason = last_line(raised.exception)

        with patched_compile_model(compile_for_4x3):
            with self.assertRaises(RuntimeError) as failed:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.execute_layer_test(Add(), (torch.randn(2, 3),))
        self.assertIn("failed to bind input 0", str(failed.exception))
        self.assertIn(f"OpenVINO: {reason}", str(failed.exception))

    def test_failed_inference_logs_openvino_reason(self):
        request = compile_with_bad_reshape(None, self.device).create_infer_request()
        request.set_input_tensor(0, ov.Tensor(np.zeros((2, 3), np.float32)))
        with self.assertRaises(RuntimeError) as raised:
            request.infer()
        reason = last_line(raised.exception)

        with patched_compile_model(compile_with_bad_reshape):
            with self.assertRaises(RuntimeError) as failed:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.execute_layer_test(Add(), (torch.randn(2, 3),))
        self.assertIn("inference failed", str(failed.exception))
        self.assertIn(f"OpenVINO: {reason}", str(failed.exception))
