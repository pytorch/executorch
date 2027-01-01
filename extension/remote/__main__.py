# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Linux target for trusted developers. Each connection owns one process."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ForkingMixIn

from ._cache import server_scratch
from ._protocol import (
    MAX_CONTROL,
    MAX_MODEL,
    MAX_PAYLOAD,
    ExecutionFailure,
    Frame,
    Limits,
    read_values,
    transfer,
)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def handle(self):
        # A surviving worker must not keep a stopped listener's port bound.
        self.server.socket.close()
        self.opened = False
        self.worker = None
        self.connection.settimeout(self.server.options.idle_timeout)
        self.scratch = self.server.scratch / str(os.getpid())
        # Release the inherited slot after cleanup, before sending the TCP FIN.
        with self.server.slot:
            try:
                super().handle()
            finally:
                self.worker = None
                shutil.rmtree(self.scratch, ignore_errors=True)

    def _headers(self, code, kind, size):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _json(self, code, response):
        data = json.dumps(response, allow_nan=False).encode()
        if len(data) > MAX_CONTROL:
            raise ValueError("Control response too large")
        self._headers(code, "application/json", len(data))
        self.wfile.write(data)

    def _request(self, op):
        headers = self.headers.get_all("Content-Length", [])
        if len(headers) != 1 or "Transfer-Encoding" in self.headers:
            raise ValueError("Expected a single Content-Length")
        size = int(headers[0])
        if (
            size < 0
            or (not self.opened and op != "open")
            or (self.opened and op == "open")
        ):
            raise ValueError("Invalid request or session state")
        if self.command == "PUT":
            if not op.startswith("model/") or size > MAX_MODEL:
                raise ValueError("Invalid upload")
            key = op.removeprefix("model/")
            temp = self.worker.cache.upload_path(key, size)
            with temp.open("r+b") as f:
                digest = transfer(self.rfile, f, size)
            self.consumed = True
            if digest != key:
                raise ValueError("Artifact digest mismatch")
            self.worker.cache.publish(key, temp)
            return None
        values = ()
        if op == "execute":
            if size > MAX_CONTROL + MAX_PAYLOAD:
                raise ValueError("Value request too large")
            args, values = read_values(self.rfile, size, self.worker.limits)
        else:
            if size > MAX_CONTROL:
                raise ValueError("Control request too large")
            body = self.rfile.read(size)
            if len(body) != size:
                raise EOFError("Truncated request")
            args = json.loads(body)
        self.consumed = True
        options = self.server.options
        signal.alarm(
            options.execution_timeout if op == "execute" else options.load_timeout
        )
        try:
            if op == "open":
                # Initialize bindings only after fork and report failures to open.
                from ._worker import Worker

                self.scratch.mkdir()
                self.worker = Worker(self.scratch, options)
            result = self.worker.run(op, args, values)
        finally:
            signal.alarm(0)
        self.opened = True
        return result

    def do_POST(self):
        self.consumed = False
        op = self.path.removeprefix("/")
        try:
            result = self._request(op)
        except Exception as exc:
            if self.worker and (self.command == "PUT" or op == "prepare"):
                self.worker.cache.reset()
            if not self.consumed or not self.opened:
                self.close_connection = True
            cause = exc.error if isinstance(exc, ExecutionFailure) else exc
            error = {"type": type(cause).__name__, "error": str(cause)[:8192]}
            if op == "execute":
                error["outcome"] = (
                    exc.outcome if isinstance(exc, ExecutionFailure) else "rejected"
                )
                error["slot"] = getattr(exc, "slot", None)
            try:
                self._json(400, error)
            except ConnectionError:
                # The client can abort a PUT if the size of its local file changes.
                self.close_connection = True
            return
        # After success headers, delivery failure must terminate the connection.
        if isinstance(result, Frame):
            self._headers(200, "application/octet-stream", result.length)
            for chunk in result.chunks:
                if len(chunk):
                    self.wfile.write(chunk)
        else:
            self._json(200, result)

    do_PUT = do_POST


class _Server(ForkingMixIn, HTTPServer):
    # Stop accepting connections without waiting for live sessions to finish.
    block_on_close = False

    def collect_children(self, *, blocking=False):
        # The parent also releases file pins after an idle timeout or native crash.
        previous = set(self.active_children or ())
        super().collect_children(blocking=blocking)
        for pid in previous.difference(self.active_children or ()):
            shutil.rmtree(self.scratch / str(pid), ignore_errors=True)

    def process_request(self, request, client_address):
        self.collect_children()
        # The parent closes its copy after fork. The worker owns the lock until
        # cleanup or process exit, even if the listener dies.
        for index in range(self.options.max_sessions):
            with (self.scratch / f"slot-{index}").open("a") as slot:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                self.slot = slot
                return super().process_request(request, client_address)

        # Never fork or wait for a request body just to reject a connection.
        body = b'{"type":"BusyError","error":"No session available"}'
        request.setblocking(False)
        request.sendall(
            b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
            % (len(body), body)
        )
        self.shutdown_request(request)


def _positive(s):
    if int(s) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(s)


def main():
    """Run the trusted development endpoint in the foreground."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("--bind", default="127.0.0.1:8791", metavar="HOST:PORT")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    parser.add_argument(
        "--cache-dir", type=Path, default=cache / "executorch" / "remote"
    )
    parser.add_argument("--threads", type=_positive)
    parser.add_argument("--max-sessions", type=_positive, default=1)
    parser.add_argument(
        "--idle-timeout",
        type=_positive,
        default=300,
        help="Socket inactivity limit in seconds, including uploads",
    )
    parser.add_argument(
        "--load-timeout",
        type=_positive,
        default=300,
        help="Maximum seconds per worker initialization, cache check, load or unload",
    )
    parser.add_argument(
        "--execution-timeout",
        type=_positive,
        default=300,
        help="Maximum seconds for a worker to execute a method",
    )
    parser.add_argument(
        "--tensorrt",
        action="store_true",
        help="Register the installed TensorRT delegate",
    )
    parser.add_argument("--max-programs", type=_positive, default=Limits.max_programs)
    parser.add_argument(
        "--max-staged-bytes",
        type=_positive,
        default=Limits.max_staged_bytes,
        help="Total pending upload bytes across sessions sharing this cache",
    )
    parser.add_argument(
        "--max-cache-bytes",
        type=_positive,
        default=Limits.max_cache_bytes,
        help="Total bytes of published artifacts and reserved uploads",
    )
    args = parser.parse_args()
    args.limits = Limits(
        max_programs=args.max_programs,
        max_staged_bytes=args.max_staged_bytes,
        max_cache_bytes=args.max_cache_bytes,
    )
    if not sys.platform.startswith("linux") or sys.byteorder != "little":
        parser.error("Only little-endian Linux targets are supported")
    os.environ["EXECUTORCH_PYBINDINGS_TENSOR_OUTPUT"] = "executorch"
    addr, sep, port = args.bind.rpartition(":")
    if not addr or not sep or not port.isdigit() or int(port) > 65535:
        parser.error("--bind must be HOST:PORT")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with (
        server_scratch(args.cache_dir) as root,
        _Server((addr, int(port)), _Handler) as server,
    ):
        server.scratch = root
        server.options = args
        server.max_children = args.max_sessions + 1
        print("Listening on %s:%d" % server.server_address, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
