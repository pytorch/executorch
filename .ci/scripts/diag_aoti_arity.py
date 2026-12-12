"""Branch-only, log-only probe of the Inductor Triton launcher arity assertion."""

import os
import re
import sys
from collections import deque, OrderedDict
from itertools import islice
from unittest.mock import patch

NODE = (
    "backends/cuda/tests/test_offgraph_kv_q4_gs32_zpf16.py::"
    "Q4Gs32Zpf16CompileTest::test_fused_store_reads_the_projection_in_place"
)
ARITY = "expected len(def_args) == len(arg_types) - len(extra_launcher_args), got "
ITEMS = 32
CONFIG = frozenset(
    "NORM_K D ROW H S XBLOCK YBLOCK ZBLOCK RBLOCK R0_BLOCK R1_BLOCK "
    "BLOCK_M BLOCK_N BLOCK_K num_warps num_stages num_ctas "
    "num_consumer_groups num_buffers_warp_spec".split()
)
PUBLIC = CONFIG | frozenset(
    "K_ptr V_ptr POS_ptr COL_ptr KS VS stride_kb stride_kh stride_kt stride_kd "
    "stride_vb stride_vh stride_vt stride_vd rows columns eps constexpr "
    "FixedGrid PrecomputedGrid Grid1D Grid2D Grid3D Grid2DWithYZOverflow "
    "_grid_0 _grid_1 _grid_2 decode prefill".split()
)
DTYPES = "i1 i8 i16 i32 i64 u1 u8 u16 u32 u64 fp16 bf16 fp32 fp64".split()
PUBLIC |= frozenset(DTYPES + ["*" + t for t in DTYPES])
GENERATED = re.compile(
    r"(?:(?:in|out|in_out)_ptr|arg|buf|tmp|ks|s|xnumel|rnumel|_launcher_s)[0-9]{1,5}"
    r"|(?:xnumel|ynumel|znumel|rnumel|r0_numel|r1_numel)"
)
KERNEL = re.compile(
    r"(?P<family>_q4_gs32_zpf16_kv_store_kernel|_sdpa_varlen(?:_decode|_scratch)?_kernel)"
    r"(?:_[0-9]{1,5})?"
)
HEADER = re.compile(
    r"^def [a-zA-Z_][a-zA-Z_0-9]{0,127}\(([a-zA-Z_0-9,. :\t\n]{0,2048})\):", re.M
)
OPS = (
    "tl.program_id",
    "tl.load",
    "tl.store",
    "tl.arange",
    "tl.where",
    "_bf16_rms_norm",
)


def atom(value):
    if type(value) is str and len(value) <= 64:
        if value in PUBLIC or GENERATED.fullmatch(value):
            return value
        if re.fullmatch(r"-?[0-9]{1,7}", value) and abs(int(value)) <= 2**20:
            return str(int(value))
    elif value is None or type(value) is bool:
        return str(value)
    elif type(value) is int and -(2**20) <= value <= 2**20:
        return str(value)
    elif type(value) is float:
        return "<float>"
    return "?"


def call_atom(value):
    if type(value) is str and len(value) <= 256:
        match = re.fullmatch(
            r"wrap_with_raii_handle_if_needed\(reinterpret_tensor_wrapper\("
            r"(buf[0-9]{1,5}),[ a-zA-Z_0-9.,(){}+-]*\)\)",
            value,
        )
        if match:
            return f"reinterpret({match[1]})"
    return atom(value)


def seq(values, render=atom):
    if type(values) not in (list, tuple):
        return "?"
    return f"{len(values)}:[{','.join(map(render, values[:ITEMS]))}{',...' if len(values) > ITEMS else ''}]"


def fields(values, render, keys=None):
    if type(values) is not dict:
        return "?"
    items = (
        f"{atom(k)}:{render(v)}"
        for k, v in islice(values.items(), ITEMS)
        if keys is None or (type(k) is str and len(k) <= 64 and k in keys)
    )
    return f"{len(values)}:{{{','.join(items)}{',...' if len(values) > ITEMS else ''}}}"


def body_shape(source):
    if type(source) is not str:
        return "?"
    # Never emit source text. Recognize bounded formal lists and public op tokens.
    source = source[:16384]
    headers = []
    for match in islice(HEADER.finditer(source), 6):
        args = []
        for entry in match[1].split(",", ITEMS):
            name, _, kind = entry.partition(":")
            if name.strip():
                args.append(
                    atom(name.strip())
                    + (":constexpr" if kind.strip() == "tl.constexpr" else "")
                )
        headers.append(f"{len(args)}:[{','.join(args[:ITEMS])}]")
    ops = []
    for line in islice(iter(source.splitlines()), 160):
        if re.fullmatch(r"[ a-zA-Z_0-9.(),=+*%&<>:\[\]-]{1,256}", line):
            ops.extend(
                op for op in OPS if re.search(r"\b" + re.escape(op) + r"\(", line)
            )
            if len(ops) >= 12:
                break
    return f"formals={';'.join(headers) or '?'} ops={','.join(ops[:12]) or '?'}"


class Probe:
    def __init__(self, output):
        self.output = output
        self.lines, self.chars = 0, 0
        self.history = OrderedDict()
        self.serial = 0
        self.reported = False

    def log(self, text, *, final=False):
        line = "DIAG " + text[:1018] + "\n"
        next_size = self.chars + len(line)
        if self.lines >= (24 if final else 23) or next_size > (
            12288 if final else 11264
        ):
            return
        self.lines += 1
        self.chars += len(line)
        print(line, end="", file=self.output, flush=True)

    def record(self, name):
        # Raw keys are used only for internal correlation, never rendered.
        if type(name) is not str or len(name) > 256:
            return "kernel?", deque(maxlen=2), deque(maxlen=2)
        if name not in self.history:
            if len(self.history) == 64:
                self.history.popitem(last=False)
            self.serial = (self.serial + 1) % 1_000_000
            match = KERNEL.fullmatch(name)
            family = match["family"] if match else "generated"
            self.history[name] = (
                f"{family}#{self.serial}",
                deque(maxlen=2),
                deque(maxlen=2),
            )
        self.history.move_to_end(name)
        return self.history[name]

    def patches(self, cache, gpu, dtype):
        original_set = cache.set.__func__
        original_call = gpu.CppWrapperGpu._generate_kernel_call_helper
        original_generate = gpu.DeferredTritonCallWrapper.generate

        def arg_type(value):
            for cls, label in (
                (int, "int"),
                (float, "float"),
                (bool, "bool"),
                (gpu.SymbolicCallArg, "symbolic"),
            ):
                if value is cls:
                    return label
            if type(value) is dtype:
                # torch.dtype is a concrete native type; still match the fixed vocabulary.
                return {
                    "torch.bfloat16": "bf16",
                    "torch.float16": "fp16",
                    "torch.float32": "fp32",
                    "torch.float64": "fp64",
                    "torch.uint8": "u8",
                    "torch.int8": "i8",
                    "torch.int16": "i16",
                    "torch.int32": "i32",
                    "torch.int64": "i64",
                    "torch.bool": "bool",
                }.get(str(value), "?")
            return "?"

        def arities(params):
            return f"def_args={seq(params.get('def_args'))} call_args={seq(params.get('call_args'))}"

        def traced_set(cls, key, params, *args, **kwargs):
            result = original_set(cls, key, params, *args, **kwargs)
            try:
                self.record(key)[1].append(arities(params))
            except Exception:
                pass  # Diagnostics cannot change compiler behavior.
            return result

        def traced_call(wrapper, kernel_name, call_args, *args, **kwargs):
            try:
                if kwargs.get("triton", True) is True:
                    graph = atom(kwargs.get("graph_name"))
                    types = seq(kwargs.get("arg_types"), arg_type)
                    self.record(kernel_name)[2].append(
                        f"graph={graph} args={seq(call_args, call_atom)} types={types}"
                    )
            except Exception:
                pass
            return original_call(wrapper, kernel_name, call_args, *args, **kwargs)

        def traced_generate(deferred, wrapper):
            try:
                return original_generate(deferred, wrapper)
            except AssertionError as exc:
                try:
                    msg = exc.args[0] if len(exc.args) == 1 else None
                    if (
                        not self.reported
                        and type(msg) is str
                        and len(msg) <= 128
                        and msg.startswith(ARITY)
                        and re.fullmatch(r"[0-9]{1,8}", msg[len(ARITY) :])
                    ):
                        self.reported = True
                        name = deferred.kernel_name
                        label, sets, calls = self.record(name)
                        self.log(
                            f"arity-assertion kernel={label} wrapper_types={seq(deferred.arg_types, arg_type)}"
                        )
                        params = cache.get(name) or {}
                        meta = params.get("inductor_meta") or {}
                        tm = params.get("triton_meta") or deferred.triton_meta or {}
                        self.log(arities(params))
                        self.log(
                            f"grid_type={atom(meta.get('grid_type'))} fixed_grid={seq(meta.get('fixed_grid'))} "
                            f"extra_launcher_args={seq(meta.get('extra_launcher_args'))}"
                        )
                        self.log(
                            f"config={fields(params.get('config'), atom, CONFIG)} "
                            f"constants={fields(tm.get('constants'), atom, PUBLIC)}"
                        )
                        self.log(f"signature={fields(tm.get('signature'), atom)}")
                        for entry in sets:
                            self.log("cache-set " + entry)
                        for entry in calls:
                            self.log("call-site " + entry)
                        self.log(
                            "body " + body_shape(deferred.kernel_name_to_body.get(name))
                        )
                except Exception:
                    pass
                raise  # Preserve the original assertion and traceback.

        return (
            patch.object(cache, "set", classmethod(traced_set)),
            patch.object(
                gpu.CppWrapperGpu, "_generate_kernel_call_helper", traced_call
            ),
            patch.object(gpu.DeferredTritonCallWrapper, "generate", traced_generate),
        )


class ExactCase:
    def __init__(self):
        self.phases = []
        self.invalid = False

    def pytest_collection_modifyitems(self, items):
        if len(items) != 1 or items[0].nodeid != NODE:
            self.invalid = True
            items.clear()

    def pytest_runtest_logreport(self, report):
        if report.nodeid != NODE or len(self.phases) >= 3:
            self.invalid = True
            return
        self.phases.append((report.when, report.outcome, hasattr(report, "wasxfail")))

    def result(self, rc, probe):
        if self.invalid or not self.phases:
            verdict = "wrong-or-zero-tests"
        elif any(xfail or outcome == "skipped" for _, outcome, xfail in self.phases):
            verdict = "skip-or-xfail-rejected"
        elif self.phases != [
            (p, "passed", False) for p in ("setup", "call", "teardown")
        ]:
            verdict = "test-failed-or-incomplete"
        else:
            verdict = "passed" if rc == 0 else "pytest-failed"
        probe.log(f"result={verdict} pytest_exit={int(rc)}", final=True)
        return int(rc) or int(verdict != "passed")


def main(probe):
    import pytest
    import torch
    from torch._inductor import codecache
    from torch._inductor.codegen import cpp_wrapper_gpu

    case = ExactCase()
    p_set, p_call, p_generate = probe.patches(
        codecache.CudaKernelParamCache, cpp_wrapper_gpu, torch.dtype
    )
    with p_set, p_call, p_generate:
        rc = pytest.main(
            [
                "-o",
                "addopts=",
                "-o",
                "xfail_strict=true",
                "-p",
                "no:cacheprovider",
                "-p",
                "no:terminal",
                "-s",
                NODE,
            ],
            plugins=[case],
        )
    return case.result(rc, probe)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("DIAG unexpected-arguments")
    os.environ.pop("PYTEST_ADDOPTS", None)
    os.environ.pop("PYTEST_PLUGINS", None)
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    # Ordinary compiler/pytest output may contain paths or source. Only the
    # allow-listed DIAG stream goes to the job log, including on failure.
    with os.fdopen(os.dup(1), "w", encoding="ascii") as output, open(
        os.devnull, "wb"
    ) as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        probe = Probe(output)
        try:
            rc = main(probe)
        except Exception:
            probe.log("wrapper-error", final=True)
            raise
        sys.exit(rc)
