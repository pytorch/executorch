# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""One worker owns the programs and methods of one session."""

import importlib.util
import itertools
import os
import shutil
from dataclasses import asdict
from pathlib import Path

from executorch.extension.pybindings import portable_lib
from executorch.runtime import ExecuTorchResult, Runtime
from executorch.version import __version__, git_version

from ._cache import ArtifactCache
from ._protocol import (
    FORMATS,
    VALUE_KINDS,
    Capabilities,
    ExecutionFailure,
    TensorData,
    TensorSpec,
    encode_values,
    negotiate,
)


def _snapshot(value, spec):
    buf = memoryview(value)
    data = buf.cast("B") if buf.c_contiguous and buf.nbytes else buf.tobytes()
    return TensorData(spec, data)


class Worker:
    def __init__(self, scratch: Path, options):
        if options.tensorrt:
            import torch_tensorrt_executorch_runtime  # noqa: F401
        self.runtime = Runtime.get()
        if options.threads is not None:
            portable_lib._unsafe_reset_threadpool(options.threads)
        self.scratch = scratch
        self.limits = options.limits
        self.idle_timeout = options.idle_timeout
        self.cache = ArtifactCache(options.cache_dir, scratch, self.limits)
        self.numpy = importlib.util.find_spec("numpy") is not None
        self.dtypes = tuple(k for k in FORMATS if k != "float16" or self.numpy)
        self.ids = itertools.count(1)
        self.programs = {}

    def _view(self, value):
        if value.spec.dtype not in self.dtypes or (
            not value.spec.nbytes and not self.numpy
        ):
            raise ValueError("Unsupported tensor on this worker")
        return value.view()

    def _load(self, model, data):
        key = next(self.ids)
        root = self.scratch / str(key)
        try:
            if len(self.programs) >= self.limits.max_programs:
                raise ValueError("Live program quota exceeded")
            self.cache.claim(root, model, data)
            self.programs[key] = self.runtime.load_program(
                root / model,
                data_path=root / data if data else None,
            )
            return key
        except Exception:
            self.cache.reset()
            if root.exists():
                shutil.rmtree(root)
            raise

    def run(self, op, args, values=()):
        if op == "open":
            agreed = negotiate(args["protocols"], git_version, args["revision"])
            return asdict(
                Capabilities(
                    protocol=agreed,
                    revision=git_version,
                    runtime_version=__version__,
                    value_kinds=VALUE_KINDS,
                    dtypes=self.dtypes,
                    limits=self.limits,
                    threads=portable_lib._threadpool_get_thread_count(),
                    pid=os.getpid(),
                    idle_timeout=self.idle_timeout,
                )
            )
        if op == "ping":
            return None
        if op == "prepare":
            if len(self.programs) >= self.limits.max_programs:
                raise ValueError("Live program quota exceeded")
            return self.cache.prepare(args["files"])
        if op == "load_program":
            return self._load(**args)
        if op not in ("unload", "load_method", "execute"):
            raise ValueError("Unknown operation")
        key = args["program"]
        if op == "unload":
            del self.programs[key]
            shutil.rmtree(self.scratch / str(key))
            return
        program = self.programs[key]
        name = args["name"]
        if name not in program.method_names:
            raise ValueError(f"Unknown method {name!r}")
        method = program.load_method(name)
        meta = method.metadata
        if op == "load_method":
            return dict(
                name=meta.name(), inputs=meta.num_inputs(), outputs=meta.num_outputs()
            )
        if len(values) != meta.num_inputs():
            raise ValueError("Invalid input count")
        inputs = []
        for i, v in enumerate(values):
            try:
                if isinstance(v, TensorData):
                    v = self._view(v)
                inputs.append(v)
            except Exception as exc:
                raise ExecutionFailure("rejected", exc, i) from exc
        try:
            outputs = method.execute(inputs, clone_outputs=True)
        except Exception as exc:
            raise ExecutionFailure("execution_failed", exc) from exc
        result = []
        slot = None
        try:
            for slot, value in enumerate(outputs):
                if isinstance(value, ExecuTorchResult):
                    if value.device != "cpu":
                        raise ValueError("Expected CPU-visible outputs")
                    spec = TensorSpec(value.shape, value.dtype)
                    spec.check(self.limits)
                    value = _snapshot(value, spec)
                result.append(value)
            slot = None
            return encode_values({}, result, self.limits)
        except Exception as exc:
            raise ExecutionFailure("result_unavailable", exc, slot) from exc
