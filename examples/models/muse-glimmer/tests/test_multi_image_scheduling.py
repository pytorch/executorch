# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in Muse-Glimmer 1.0 MLX native serving integration tests.

Set GLIMMER_SCHEDULING_TEST=1 and GLIMMER_{BUILD,PTE,POSITION_TABLE,TOKENIZER,
GPU_LOCK,TEST_OUTPUT}. BUILD is an existing Makefiles CMake build of the
batching worker with a compilation database. TEST_OUTPUT is disposable scratch.
Run this file with Python (NumPy, Pillow and tokenizers). No downloads.
"""

import asyncio
import base64
import contextlib
import hashlib
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MODEL = "examples/models/muse-glimmer/runtime/mlx_executor.cpp"
RUNNER = "extension/llm/batching/runner.cpp"
TRANSPORT = "examples/llm_server/cpp/multiplexed_worker.cpp"


def _path(key):
    return Path(os.environ["GLIMMER_" + key]).resolve()


def _digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _build_probe(out):
    # Fail closed if any observation point moves. All patched TUs, new objects
    # and the final executable live outside both the checkout and build tree.
    build = _path("BUILD")
    db = json.loads((build / "compile_commands.json").read_text())
    hooks = {
        MODEL: [
            (
                "  state.sampling.reset();\n  if (!std::isfinite(params.temperature)",
                '  std::fprintf(scheduling_test::trace(), "{\\"generation\\":%llu}\\n", static_cast<unsigned long long>(session));\n',
                False,
            ),
            (
                "      if (dflash_) {\n        if (!result->at(1).isTensor())",
                "      scheduling_test::physical(slices, seq_ids);\n",
                False,
            ),
            (
                "  const auto& params = *it->second.sampling;",
                "  scheduling_test::logits(logits.const_data_ptr<float>(), spec_->vocab_size, row, session, prediction_position);\n",
                False,
            ),
            (
                "    sessions_.erase(it);",
                "\n    scheduling_test::closed(session, sessions_.size());",
                True,
            ),
        ],
        "examples/models/muse-glimmer/runtime/engine/muse_glimmer_vision_runtime.cpp": [
            (
                "  return prepared;",
                "  scheduling_test::encoded_image(rgb, width, height, prepared.num_soft_tokens);\n",
                False,
            ),
        ],
        RUNNER: [
            (
                "    tasks = scheduler_->get_work();",
                "    if (scheduling_test::waiting_for_group(sessions_)) return false;\n",
                False,
            ),
            (
                "    if (at_breakpoint && !generation.prefill_segments.empty())",
                "    scheduling_test::after_commit(input, position, sessions_);\n",
                False,
            ),
        ],
        TRANSPORT: [
            (
                '      } else if (name == "open" || name == "close" || name == "reset")',
                "        scheduling_test::signal_cancel_returned();\n",
                False,
            ),
        ],
    }
    objects = []
    hashes = {}
    env = os.environ | {
        "TMPDIR": str(out),
        "CLANG_MODULE_CACHE_PATH": str(out / "modules"),
        "CCACHE_DISABLE": "1",
    }
    for relative, changes in hooks.items():
        matches = [r for r in db if r["file"].endswith("/" + relative)]
        if relative.endswith("/muse_glimmer_vision_runtime.cpp"):
            matches = [
                r
                for r in matches
                if "muse_glimmer_batching_preparation.dir" in r["command"]
            ]
        (row,) = matches
        original = Path(row["file"])
        assert original.read_bytes() == (ROOT / relative).read_bytes(), relative
        hashes[relative] = _digest(original)
        source = original.read_text()
        for anchor, addition, after in changes:
            assert source.count(anchor) == 1, (relative, anchor)
            source = source.replace(
                anchor, anchor + addition if after else addition + anchor
            )
        copy = out / original.name
        copy.write_text('#include "scheduling_observer.h"\n' + source)
        obj = copy.with_suffix(".o")
        args = shlex.split(row["command"])
        args[args.index(str(original))] = str(copy)
        args[args.index("-o") + 1] = str(obj)
        subprocess.run(
            [*args, "-I", str(HERE), "-I", str(original.parent)],
            cwd=row["directory"],
            env=env,
            check=True,
        )
        objects.append(str(obj))
    (main,) = [r for r in db if r["file"].endswith("/muse_glimmer_batching_worker.cpp")]
    work = Path(main["directory"])
    name = "muse_glimmer_batching_worker"
    link = shlex.split((work / "CMakeFiles" / (name + ".dir") / "link.txt").read_text())
    binary = out / name
    link[link.index("-o") + 1] = str(binary)
    link[link.index("-o") : link.index("-o")] = objects
    subprocess.run(link, cwd=work, env=env, check=True)
    shutil.copyfile(work / "mlx.metallib", out / "mlx.metallib")
    return binary, {
        "sources_sha256": hashes,
        "worker_sha256": _digest(binary),
        "stock_worker_sha256": _digest(work / name),
        "metallib_sha256": _digest(out / "mlx.metallib"),
    }


def _image(color, side, *, compress_level=6):
    from PIL import Image

    data = io.BytesIO()
    Image.new("RGB", (side, side), color).save(
        data, format="PNG", compress_level=compress_level
    )
    return {
        "image": {
            "encoding": "base64",
            "mime_type": "image/png",
            "data": base64.b64encode(data.getvalue()).decode("ascii"),
        }
    }


# Preselect the public user-facing answer channel: these tests exercise row
# ownership, not variable-length reasoning. EOS is checked by token ID.
def _prompt(which, alternate=False):
    start = "<|start|>user<|message|>"
    end = "<|eot|><|start|>assistant to=user<|message|>"
    if which == "text":
        word = "eight" if alternate else "seven"
        return [{"text": f"{start}Reply with exactly the word {word}.{end}"}]
    second = "green" if which == "short" else "blue"
    if alternate:
        second = "blue" if second == "green" else "green"
    return [
        {"text": start},
        _image("red", 224),
        _image(second, 224 if which == "short" else 896),
        {
            "text": "What solid color is each image? Answer with the two color names in order, separated by a comma, and nothing else."
            + end
        },
    ]


class _Worker:
    def __init__(self, proc, directory):
        self.proc = proc
        self.directory = directory
        self.gated = asyncio.Event()
        self.number = 0
        self.responses = {}
        self.text = {}

    async def stderr(self):
        with (self.directory / "worker.log").open("wb") as f:
            async for line in self.proc.stderr:
                f.write(line)
                if line.strip() == b"SCHEDULING_COMMIT_GATE":
                    self.gated.set()

    async def read(self):
        try:
            async for line in self.proc.stdout:
                msg = json.loads(line)
                i = msg["request_id"]
                if "token" in msg:
                    self.text[i] += msg["token"]
                else:
                    with (self.directory / "terminal.jsonl").open("a") as f:
                        f.write(json.dumps(msg) + "\n")
                    self.responses[i].set_result(msg)
        finally:
            for future in self.responses.values():
                if not future.done():
                    future.set_exception(RuntimeError("worker protocol closed"))

    async def send(self, op, **fields):
        self.number += 1
        i = self.number
        self.responses[i] = asyncio.get_running_loop().create_future()
        self.text[i] = ""
        self.proc.stdin.write(
            (json.dumps(dict(op=op, request_id=i, **fields)) + "\n").encode()
        )
        await self.proc.stdin.drain()
        return i

    async def result(self, i):
        return await asyncio.wait_for(asyncio.shield(self.responses[i]), 180)

    async def life(self, op, key):
        return await self.result(await self.send(op, session_id=key))

    async def generate(self, key, which, alternate=False, fixed=False):
        return await self.send(
            "generate",
            session_id=key,
            prompt_segments=_prompt(which, alternate),
            temperature=0,
            max_new_tokens=12 if fixed else 32,
            ignore_eos=fixed,
            seed=17,
        )

    async def close(self, key):
        response = await self.life("close", key)
        assert response.get("closed") and response["existed"], response


@contextlib.asynccontextmanager
async def _worker(binary, directory, group, cancel=False, sessions=3, snapshots=False):
    import fcntl

    directory.mkdir()
    args = [
        binary,
        "--backend=mlx",
        "--dflash=false",
        f"--pte={_path('PTE')}",
        f"--pos_embed_path={_path('POSITION_TABLE')}",
        f"--tokenizer={_path('TOKENIZER')}",
        "--max_session_tokens=4096",
        f"--max_sessions={sessions}",
        "--max_inflight_requests=5",
        f"--max_decode_sequences={sessions}",
    ]
    if snapshots:
        args += [
            "--prefix_cache_entries=2",
            "--prefix_capture_slots=1",
            "--prefix_checkpoint_prompt_end=every",
        ]
    if cancel:
        args += [
            "--prefix_cache_entries=2",
            "--prefix_capture_slots=2",
            "--prefix_checkpoint_interval=512",
        ]
    with _path("GPU_LOCK").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=directory,
            env=os.environ
            | {
                "SCHEDULING_GROUP": str(group),
                "SCHEDULING_CANCEL": str(int(cancel)),
                "TMPDIR": str(directory),
            },
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        )
        w = _Worker(proc, directory)
        err = asyncio.create_task(w.stderr())
        reader = None
        try:
            ready = await asyncio.wait_for(proc.stdout.readline(), 240)
            assert ready and json.loads(ready).get("ready"), "worker not ready"
            reader = asyncio.create_task(w.read())
            yield w
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 30)
            except asyncio.TimeoutError:
                os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
            await err
            if reader:
                await reader
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise AssertionError("native worker process group survived exit")
            (directory / "exit.json").write_text(
                json.dumps({"exit": proc.returncode, "group_gone": True})
            )
            assert proc.returncode == 0, proc.returncode


def _observations(directory):
    import numpy as np

    trace = [
        json.loads(x) for x in (directory / "trace.jsonl").read_text().splitlines()
    ]
    samples = [s for s in trace if "sample" in s]
    (vocab,) = {s["vocab"] for s in samples}
    data = np.memmap(directory / "logits.f32", dtype=np.float32, mode="r").reshape(
        len(samples), vocab
    )
    assert np.isfinite(data).all()
    closed = [s for s in trace if "closed" in s]
    assert closed and closed[-1]["remaining"] == 0, closed
    return trace, samples, data


def _metrics(a, b):
    import numpy as np

    assert a.shape == b.shape and len(a)
    delta = a.astype(np.float64) - b
    return {
        "rows": len(a),
        "logits": a.size,
        "different_fp32": int(np.count_nonzero(a.view("u4") != b.view("u4"))),
        "max_abs": float(np.abs(delta).max()),
        "rms": float(np.sqrt(np.mean(delta**2))),
        "matching_top1": int(np.sum(a.argmax(1) == b.argmax(1))),
    }


@unittest.skipUnless(
    os.getenv("GLIMMER_SCHEDULING_TEST") == "1",
    "requires a local released MLX model and native build",
)
class TestMultiImageScheduling(unittest.TestCase):
    """Exercise packed physical forwards and cancellation with the real MLX worker."""

    @classmethod
    def setUpClass(cls):
        """Build a scratch-only observer and record the exact input artifacts."""
        from tokenizers import Tokenizer

        output = _path("TEST_OUTPUT")
        output.mkdir(exist_ok=True, parents=True)
        cls.work = Path(tempfile.mkdtemp(prefix="run-", dir=output))
        cls.binary, build = _build_probe(cls.work)
        cls.tok = Tokenizer.from_file(str(_path("TOKENIZER")))
        cls.stops = {cls.tok.token_to_id(s) for s in ("<|eot|>", "<|end_of_text|>")}
        cls.receipt = {
            "model": "Muse-Glimmer 1.0",
            "backend": "MLX",
            "dflash": False,
            "source_base": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "chip": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip(),
            "build": build,
            "asset_sha256": {
                k: _digest(_path(k)) for k in ("PTE", "POSITION_TABLE", "TOKENIZER")
            },
            "run_directory": cls.work.name,
            "tracks": {},
        }
        cls._save()

    @classmethod
    def _save(cls):
        dest = _path("TEST_OUTPUT") / "summary.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(cls.receipt, indent=2) + "\n")
        tmp.replace(dest)

    def _run_case(self, key, fn):
        result = self.receipt["tracks"][key] = {"passed": False}
        try:
            asyncio.run(fn(result))
            result["passed"] = True
        except Exception as exc:
            result["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._save()

    def _answer(self, result, which, alternate, fixed):
        assert result.get("done") and not result["cancelled"], result
        ids = result["generated_token_ids"]
        if fixed:
            cut = next((i for i, token in enumerate(ids) if token in self.stops), None)
            assert (
                cut is not None
                and len(ids) == 12
                and result["finish_reason"] == "length"
            ), ids
            ids = ids[:cut]
        else:
            assert result["finish_reason"] == "stop", result
        _answer = self.tok.decode(ids, skip_special_tokens=False).strip().lower()
        expected = "eight" if alternate else "seven"
        if which != "text":
            green = (which == "short") != alternate
            expected = "red, green" if green else "red, blue"
        assert _answer == expected, (which, _answer, expected)
        return _answer

    async def _mixed(self, result):
        import numpy as np

        names = ("text", "short", "long")

        async def group(label, members, alternate):
            directory = self.work / label
            async with _worker(self.binary, directory, len(members)) as w:
                for key in members:
                    assert (await w.life("open", key)).get("opened")
                pending = [
                    await w.generate(k, k, k in alternate, fixed=True) for k in members
                ]
                responses = [await w.result(i) for i in pending]
                for key in members:
                    await w.close(key)
            t, s, data = _observations(directory)
            # Bind each stream independently by checking every argmax against
            # its native wire response, including tokens after the first EOS.
            owners = dict(zip(members, sorted({x["sid"] for x in s}), strict=True))
            rows = {}
            answers = {}
            for key, res in zip(members, responses):
                assert (
                    res["reused_prompt_tokens"] == 0
                    and res["prompt_tokens"] == res["prefilled_prompt_tokens"]
                )
                ix = [i for i, x in enumerate(s) if x["sid"] == owners[key]]
                rows[key] = data[ix]
                assert rows[key].argmax(1).tolist() == res["generated_token_ids"]
                answers[key] = self._answer(res, key, key in alternate, True)
            geometry = [v["slices"] for v in t if "forward" in v]
            return (
                owners,
                rows,
                answers,
                geometry,
                [r["prompt_tokens"] for r in responses],
            )

        ids, rows, answers, geometry, lengths = await group("mixed", names, set())
        _mixed = [g for g in geometry if len({s[0] for s in g}) > 1]
        peer_lengths = {ids[k]: n for k, n in zip(names, lengths) if k != "long"}
        proofs = [
            g
            for g in _mixed
            if any(s[0] == ids["long"] and s[2] < lengths[2] and s[3] > 1 for s in g)
            and any(s[0] in peer_lengths and s[2] >= peer_lengths[s[0]] for s in g)
        ]
        assert (
            lengths[2] > 512
            and proofs
            and any(len({s[0] for s in g}) == 3 for g in _mixed)
        ), geometry
        result.update(
            answers=answers,
            owners=ids,
            prompt_tokens=dict(zip(names, lengths)),
            physical_forwards=len(geometry),
            shared_forwards=len(_mixed),
            three_owner_forwards=sum(len({s[0] for s in g}) == 3 for g in _mixed),
            mixed_prefill_decode_forwards=len(proofs),
            first_mixed_prefill_decode=proofs[0],
            slice_fields=[
                "session",
                "cache_sequence",
                "logical_start",
                "row_count",
                "select_last",
            ],
            solo={},
            matched_cold={},
        )
        self._save()
        print("Physical co-batch:", proofs[0], flush=True)
        for key in names:
            _, single, solo_answers, _, _ = await group("solo-" + key, (key,), set())
            assert answers[key] == solo_answers[key]
            # Solo geometry can differ. Compare only homologous next-token rows
            # (through the first differing greedy draw, not its continuation).
            x, y = rows[key], single[key]
            mismatch = np.flatnonzero(x.argmax(1) != y.argmax(1))
            count = int(mismatch[0]) + 1 if len(mismatch) else len(x)
            result["solo"][key] = dict(
                answer=answers[key], **_metrics(x[:count], y[:count])
            )
            # Cold, empty sessions, identical per-owner partition and selector
            # geometry, with both *other* prompts changed. Exact invariance is
            # required for every vocabulary value, not just the sampled token.
            _, cold, other_answers, cold_geometry, _ = await group(
                "control-" + key, names, set(names) - {key}
            )
            assert geometry == cold_geometry and other_answers[key] == answers[key]
            diff = result["matched_cold"][key] = _metrics(x, cold[key])
            assert diff["different_fp32"] == 0, (key, diff)
            assert all(np.any(rows[k][0] != cold[k][0]) for k in names if k != key)
            self._save()

    def test_mixed(self):
        """Verify physical mixed rows, solo answers and matched-geometry logits."""
        self._run_case("mixed", self._mixed)

    async def _cancellation(self, result):
        # Isolated workers ensure neither retry can borrow the successful other
        # retry's suffix, and cold answers are independent of the mixed test.
        cold = {}
        async with _worker(self.binary, self.work / "cancel-cold", 1, sessions=2) as w:
            for name, which, alt in [
                ("B", "text", False),
                ("original", "long", False),
                ("changed", "long", True),
            ]:
                i = await w.generate(name, which, alt)
                r = await w.result(i)
                assert r["reused_prompt_tokens"] == 0
                cold[name] = (
                    self._answer(r, which, alt, False),
                    r["generated_token_ids"],
                )
                await w.close(name)
        _observations(self.work / "cancel-cold")
        result["episodes"] = {}
        for retry, alt in [("original", False), ("changed", True)]:
            directory = self.work / ("cancel-" + retry)
            async with _worker(self.binary, directory, 2, cancel=True, sessions=2) as w:
                for key in ("A", "B"):
                    assert (await w.life("open", key)).get("opened")
                a = await w.generate("A", "long")
                b = await w.generate("B", "text")
                await asyncio.wait_for(w.gated.wait(), 120)
                assert not w.responses[a].done() and not w.responses[b].done()
                assert (await w.result(await w.send("cancel", target_request_id=a)))[
                    "cancelled"
                ]
                stopped = await w.result(a)
                assert (
                    stopped["done"]
                    and stopped["cancelled"]
                    and stopped["prefilled_prompt_tokens"] == 512
                    and stopped["completion_tokens"] == 0
                    and w.text[a] == ""
                ), stopped
                resumed = await w.result(await w.generate("A", "long", alt))
                peer = await w.result(b)
                assert (
                    self._answer(resumed, "long", alt, False),
                    resumed["generated_token_ids"],
                ) == cold[retry]
                assert (
                    self._answer(peer, "text", False, False),
                    peer["generated_token_ids"],
                ) == cold["B"]
                full, reused = resumed["prompt_tokens"], resumed["reused_prompt_tokens"]
                assert (
                    0 <= reused <= 512 < full
                    and resumed["prefilled_prompt_tokens"] == full - reused
                ), resumed
                assert (await w.life("open", "C")).get(
                    "code"
                ) == "session_capacity_exhausted"
                await w.close("A")
                assert (await w.life("open", "C"))["opened"]
                fresh = await w.result(await w.generate("C", "text"))
                assert (
                    self._answer(fresh, "text", False, False),
                    fresh["generated_token_ids"],
                ) == cold["B"]
                await w.close("C")
                await w.close("B")
            trace, _, _ = _observations(directory)
            (gate,) = [s for s in trace if "committed" in s]
            assert (
                gate["active_peers"] == 1 and gate["image"][0] < 512 < gate["image"][1]
            )
            expected_reused = gate["image"][0] if alt else gate["committed"]
            assert reused == expected_reused, (reused, gate)
            before = [r for r in trace[: trace.index(gate)] if "forward" in r]
            assert (
                len(before) == 1
                and sum(s[3] for s in before[0]["slices"] if s[0] == gate["sid"]) == 512
            )
            starts = [
                (index, row["generation"])
                for index, row in enumerate(trace)
                if "generation" in row
            ]
            assert len(starts) == 4 and starts[0][1] == gate["sid"], starts
            (retry_begin, retry_owner), (slot_begin, _) = starts[2:]
            assert not any(
                s[0] == gate["sid"]
                for r in trace[trace.index(gate) + 1 : retry_begin]
                for s in r.get("slices", [])
            )
            physical_positions = [
                p
                for r in trace[retry_begin:slot_begin]
                for sid, _, start, count, _ in r.get("slices", [])
                if sid == retry_owner
                for p in range(start, min(start + count, full))
            ]
            assert physical_positions == list(range(reused, full)), (
                reused,
                full,
                physical_positions[:3],
                physical_positions[-3:],
            )
            result["episodes"][retry] = {
                "retry_observed_prefill_range": [
                    physical_positions[0],
                    physical_positions[-1] + 1,
                ],
                "gate": gate,
                "first_forward": before[0],
                "cancelled_prefill": 512,
                "cancelled_output_tokens": 0,
                "retry_prompt": full,
                "retry_reused": reused,
                "retry_prefilled": full - reused,
                "retry_answer": cold[retry][0],
                "peer_answer": cold["B"][0],
                "freed_slot_answer": cold["B"][0],
                "physical_sessions_after_shutdown": 0,
            }
            self._save()

    async def _encoder_calls(self, result):
        # Each terminal response follows all image forwards for that request.
        directory = self.work / "image-replay"
        red, blue, green = [(255, 0, 0), (0, 0, 255), (0, 255, 0)]
        encoded = _image(red, 224, compress_level=0)
        assert encoded != _image(red, 224)
        cases = [
            ("cold", _image(red, 224), blue, [red, blue]),
            ("exact", _image(red, 224), blue, []),
            ("reencoded", encoded, blue, []),
            ("change_second", _image(red, 224), green, [green]),
            ("change_first", _image(blue, 224), green, [blue, green]),
        ]
        reused = {}
        tail = {
            "text": "Name the two colors in order.<|eot|><¦start¦>assistant to=user<¦message¦>"
        }
        trace = directory / "trace.jsonl"
        async with _worker(self.binary, directory, 1, snapshots=True) as worker:
            for name, first, second, expected in cases:
                offset = trace.stat().st_size if trace.exists() else 0
                request = await worker.send(
                    "generate",
                    session_id="vision",
                    temperature=0,
                    seed=17,
                    max_new_tokens=8,
                    prompt_segments=[
                        {"text": "<¦start¦>user<¦message¦>"},
                        first,
                        _image(second, 224),
                        tail,
                    ],
                )
                reply = await worker.result(request)
                assert (
                    reply.get("done")
                    and not reply.get("cancelled")
                    and reply["completion_tokens"] > 0
                ), reply
                with trace.open("rb") as events:
                    events.seek(offset)
                    calls = [
                        event
                        for line in events
                        if "image_rgb" in (event := json.loads(line))
                    ]
                assert [tuple(event["image_rgb"]) for event in calls] == expected, (
                    name,
                    calls,
                )
                assert all(
                    (event["width"], event["height"], event["rows"]) == (224, 224, 64)
                    for event in calls
                )
                reused[name] = reply["reused_prompt_tokens"]
                if name in ("exact", "reencoded"):
                    assert reused[name] == reply["prompt_tokens"] - 1
                result[name] = {"encoder_calls": len(calls), "cached": reused[name]}
            await worker.close("vision")
        _observations(directory)
        assert reused["cold"] == 0
        # 64 patch rows of the first image + its <|image_end|> + second's <|image_start|>.
        assert reused["change_second"] - reused["change_first"] == 66

    def test_encoder_calls(self):
        """Count successful PTE vision_encoder calls, not inferred cache hits."""
        self._run_case("vision", self._encoder_calls)

    def test_cancel(self):
        """Cancel at a committed image boundary with an admitted peer and retry."""
        self._run_case("cancel", self._cancellation)


if __name__ == "__main__":
    unittest.main()
