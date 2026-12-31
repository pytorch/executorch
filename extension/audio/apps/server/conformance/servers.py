# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import re
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from executorch.extension.audio.apps.server.python.server import build_app
from executorch.extension.audio.apps.server.python.worker_client import (
    spawn_audio_worker,
)


@contextmanager
def run_python_server(model_dir: Path, model_id: str) -> Iterator[str]:
    worker = spawn_audio_worker(
        [os.environ["AUDIO_WORKER"], f"--model_dir={model_dir}", "--threads=2"]
    )
    try:
        with socket.create_server(("127.0.0.1", 0)) as listener:
            server = uvicorn.Server(
                uvicorn.Config(
                    build_app(worker, model_id=model_id),
                    log_level="error",
                    lifespan="off",
                    access_log=False,
                )
            )
            thread = threading.Thread(
                target=server.run, kwargs={"sockets": [listener]}, daemon=True
            )
            thread.start()
            try:
                deadline = time.monotonic() + 10.0
                while not server.started and time.monotonic() < deadline:
                    time.sleep(0.01)
                if not server.started:
                    raise TimeoutError("uvicorn did not start")
                yield f"http://127.0.0.1:{listener.getsockname()[1]}"
            finally:
                server.should_exit = True
                thread.join(timeout=5)
    finally:
        worker.close()


@contextmanager
def run_cpp_server(model_dir: Path, model_id: str, *flags: str) -> Iterator[str]:
    server_bin = Path(os.environ["AUDIO_SERVER_CPP"])
    worker_bin = Path(os.environ["AUDIO_WORKER"])
    command = [
        str(server_bin),
        f"--model-dir={model_dir}",
        f"--model-id={model_id}",
        "--threads=2",
        "--port=0",
        *flags,
    ]
    if worker_bin.parent != server_bin.parent:
        command.append(f"--worker-bin={worker_bin}")
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as server:
        try:
            log = ""
            for line in server.stderr:
                log += line
                if match := re.search(r"Listening on (http://\S+)", line):
                    break
            else:
                raise RuntimeError(f"C++ audio server exited early: {log}")
            yield match[1]
        finally:
            server.terminate()
