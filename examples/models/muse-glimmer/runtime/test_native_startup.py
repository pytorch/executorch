# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

# The ggml device the worker tests run on; the GPU targets set gpu.
_DEVICE = os.environ.get("ET_NATIVE_BATCHING_DEVICE", "cpu")
# Buck's workers log through ET_LOG; the CMake release build compiles it out,
# and with it the engine's own lines, such as which layers store packed K/V.
_WORKER_ET_LOG = "ET_NATIVE_BATCHING_WORKER_ET_LOG" in os.environ
_VOCAB = 202048
_SPECIALS = {
    200000: "<|begin_of_text|>",
    200001: "<|eos|>",
    200002: "<|eot|>",
    200003: "<|end_of_text|>",
    200092: "<|patch|>",
}


@unittest.skipUnless(
    all(f"ET_NATIVE_BATCHING_{kind}" in os.environ for kind in ("RUNNER", "WORKER")),
    "requires native batching runner and worker binaries",
)
class NativeStartupTest(unittest.TestCase):
    def test_native_device_report_from_another_directory(self):
        worker = Path(os.environ["ET_NATIVE_BATCHING_WORKER"]).resolve()
        args = [worker, "--native_list_devices"]
        with tempfile.TemporaryDirectory() as directory:

            def report(*extra, backend="native"):
                return subprocess.run(
                    [*args, f"--backend={backend}", *extra],
                    cwd=directory,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    # A cold GPU device probe can take longer than CPU startup.
                    timeout=125 if _DEVICE == "gpu" and backend == "native" else 10,
                )

            result = report()
            self.assertEqual(len(result.stdout.splitlines()), 1, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["schema"], 1)
            cpus = [d for d in payload["devices"] if d["type"] == "cpu"]
            for device in payload["devices"]:
                self.assertIs(type(device["gpu_index"]), int)
                self.assertIsInstance(device["id"], str)
                self.assertIsInstance(device["device_id"], str)
                if device["type"] == "cpu":
                    self.assertEqual(device["id"], "cpu")
                if device["gpu_index"] >= 0:
                    self.assertRegex(device["id"], r"^[a-z0-9_]+:[0-9]+$")
                if device["type"] in ("cpu", "accel"):
                    self.assertEqual(device["gpu_index"], -1)
            self.assertEqual(result.returncode, 0 if cpus else 1, result.stderr)

            for backend in ("cuda", "mlx"):
                with self.subTest(backend=backend):
                    pte = report(backend=backend)
                    self.assertEqual(pte.returncode, 1)
                    self.assertEqual(pte.stdout, "")
                    self.assertIn(
                        "--native_list_devices requires --backend=native", pte.stderr
                    )

            explicit = report(f"--backend_dir={directory}")
            self.assertEqual(explicit.returncode, 1)
            if payload["dynamic"]:
                self.assertEqual(Path(payload["backend_dir"]), worker.parent)
                missing = json.loads(explicit.stdout)
                self.assertEqual(Path(missing["backend_dir"]), Path(directory))
                self.assertEqual(missing["devices"], [])
                self.assertTrue(any(i["module"] == "CPU" for i in missing["issues"]))
            else:
                self.assertTrue(cpus)
                self.assertEqual(payload["backend_dir"], "")
                self.assertEqual(explicit.stdout, "")
                self.assertIn(
                    "backend_dir needs ggml built with GGML_BACKEND_DL", explicit.stderr
                )

    def test_worker_rejects_invalid_initial_kv_capacity(self):
        worker = os.environ["ET_NATIVE_BATCHING_WORKER"]
        for value in (0, -2):
            with self.subTest(value=value):
                result = subprocess.run(
                    [
                        worker,
                        "--backend=native",
                        f"--offgraph_initial_capacity={value}",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertIn(
                    "--offgraph_initial_capacity must be -1 or a positive row count",
                    result.stderr,
                )

    def test_non_native_rejects_explicit_native_flags(self):
        options = {
            "native_device": "cpu",
            "native_kv_dtype": "auto",
            "native_cpu_threads": "0",
            "native_dequantize_weight_only_for_testing": "false",
            "native_f32_attention_kv_for_testing": "false",
            "dflash_draft": "draft.ptn",
            "dflash_on_cpu": "true",
            "dflash_max_verify_rows": "8",
            "dflash_stats": "true",
        }
        # Off native, each fails as a flag the binary does not define does,
        # which is how builds without these flags took them.
        for kind in ("RUNNER", "WORKER"):
            for backend in ("cuda", "mlx"):
                undefined = self._start(kind, backend, "--no_such_flag=1")
                self.assertEqual(undefined.returncode, 1, undefined.stderr)
                for name, value in options.items():
                    with self.subTest(kind=kind, backend=backend, flag=name):
                        result = self._start(kind, backend, f"--{name}={value}")
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertEqual(result.stdout, undefined.stdout)
                        self.assertIn(
                            f"--{name} requires --backend=native", result.stderr
                        )

    @staticmethod
    def _start(kind: str, backend: str, flag: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [os.environ[f"ET_NATIVE_BATCHING_{kind}"], f"--backend={backend}", flag],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_invalid_device_reports_error_instead_of_aborting(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = Path(directory) / "tokenizer.json"
            tokenizer.write_text(
                json.dumps(
                    {
                        "model": {
                            "type": "BPE",
                            "vocab": {"<|patch|>": 200092},
                            "merges": [],
                        },
                        "added_tokens": [
                            {"id": 200092, "content": "<|patch|>", "special": True}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            for kind in ("RUNNER", "WORKER"):
                with self.subTest(kind=kind):
                    result = subprocess.run(
                        [
                            os.environ[f"ET_NATIVE_BATCHING_{kind}"],
                            "--backend=native",
                            "--native_device=gpu:-1",
                            f"--tokenizer={tokenizer}",
                            f"--pte={Path(directory) / 'unused.ptn'}",
                        ],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(
                        "is not cpu, gpu[:<n>] or <backend>[:<n>]", result.stderr
                    )


def _write_tokenizer(path: Path) -> None:
    """A tokenizer that decodes every id of the fixture base's vocabulary."""
    vocab = {f"t{i} ": i for i in range(_VOCAB) if i not in _SPECIALS}
    vocab.update({text: i for i, text in _SPECIALS.items()})
    path.write_text(
        json.dumps(
            {
                "model": {"type": "BPE", "vocab": vocab, "merges": []},
                "added_tokens": [
                    {"id": i, "content": text, "special": True}
                    for i, text in _SPECIALS.items()
                ],
            }
        ),
        encoding="utf-8",
    )


@unittest.skipUnless(
    "ET_NATIVE_BATCHING_WORKER" in os.environ
    and "ET_NATIVE_DFLASH_FIXTURES" in os.environ,
    "requires the native batching worker and the DFlash fixtures",
)
class NativeDFlashWorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.tokenizer = Path(cls.scratch.name) / "tokenizer.json"
        _write_tokenizer(cls.tokenizer)
        cls.fixtures = Path(os.environ["ET_NATIVE_DFLASH_FIXTURES"])

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def command(self, *flags):
        return [
            os.environ["ET_NATIVE_BATCHING_WORKER"],
            "--backend=native",
            f"--pte={self.fixtures / 'target.ptn'}",
            f"--tokenizer={self.tokenizer}",
            f"--native_device={_DEVICE}",
            "--max_sessions=2",
            "--max_session_tokens=128",
            *flags,
        ]

    def dflash(self, draft="draft", *flags):
        return self.command(
            "--dflash",
            f"--dflash_draft={self.fixtures / (draft + '.ptn')}",
            *flags,
        )

    def generate(self, command, prompts, max_new_tokens=20):
        """Runs `prompts` one after another and returns each one's generated
        ids, and the worker's diagnostics."""
        frames = [
            {
                "request_id": i + 1,
                "op": "generate",
                "prompt_segments": [{"ids": prompt}],
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            }
            for i, prompt in enumerate(prompts)
        ]
        log = tempfile.TemporaryFile("w+")
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        )
        generated = {}
        try:
            self.assertTrue(json.loads(process.stdout.readline()).get("ready"))
            for frame in frames:
                process.stdin.write(json.dumps(frame) + "\n")
                process.stdin.flush()
                while True:
                    message = json.loads(process.stdout.readline())
                    self.assertNotIn("error", message, message)
                    if message.get("done"):
                        generated[message["request_id"]] = message[
                            "generated_token_ids"
                        ]
                        break
            process.stdin.close()
            status = process.wait(timeout=60)
            log.seek(0)
            stderr = log.read()
            self.assertEqual(status, 0, stderr)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            log.close()
        return [generated[i + 1] for i in range(len(prompts))], stderr

    def assert_packs_both_layers(self, stderr):
        self.assertIn(
            "Muse Glimmer native: q4_1 KV on 2 of 2 layers (full attention)", stderr
        )
        if _WORKER_ET_LOG:
            self.assertIn(
                "ggml cache: 2 of 2 layers store packed quantized K/V", stderr
            )

    def refuse(self, command, message):
        result = subprocess.run(
            command, input="", capture_output=True, text=True, timeout=300
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(message, result.stderr)

    def test_greedy_tokens_match_the_base_alone(self):
        prompts = [list(range(1000, 1005)), list(range(3000, 3040))]
        want, _ = self.generate(self.command(), prompts)
        self.assertEqual([len(ids) for ids in want], [20, 20])
        for draft in ("draft", "draft2"):
            with self.subTest(draft=draft):
                got, stderr = self.generate(
                    self.dflash(draft, "--dflash_on_cpu"), prompts
                )
                self.assertEqual(got, want)
                algorithm = "dflash2" if draft == "draft2" else "dflash"
                self.assertIn(f"native: {algorithm} drafts", stderr)
                self.assertNotIn("verify rows", stderr)
                self.assertIn(
                    "dflash: the draft shares 2/2 constants (0.0 MB as its own "
                    "copies)",
                    stderr,
                )

    def test_a_verify_budget_keeps_the_tokens(self):
        prompts = [list(range(1000, 1005)), list(range(3000, 3040))]
        want, _ = self.generate(self.command(), prompts)
        got, stderr = self.generate(
            self.dflash("draft", "--dflash_on_cpu", "--dflash_max_verify_rows=8"),
            prompts,
        )
        self.assertEqual(got, want)
        self.assertIn("dflash drafts 15 tokens a step, within 8 verify rows", stderr)
        self.refuse(
            self.dflash("draft", "--dflash_on_cpu", "--dflash_max_verify_rows=-1"),
            "--dflash_max_verify_rows must be nonnegative",
        )

    def test_draft_statistics_are_logged_only_if_asked(self):
        for flags, logged in (((), False), (("--dflash_stats",), True)):
            with self.subTest(flags=flags):
                _, stderr = self.generate(
                    self.dflash("draft", "--dflash_on_cpu", *flags),
                    [list(range(1000, 1005))],
                )
                self.assertEqual("speculative stats: session" in stderr, logged)

    def test_zero_or_unset_drafts_a_block_but_one(self):
        # The fixture drafts blocks of 16.
        for flags, drafts in (
            ((), 15),
            (("--dflash_n_draft=0",), 15),
            (("--dflash_n_draft=3",), 3),
        ):
            with self.subTest(flags=flags):
                _, stderr = self.generate(
                    self.dflash("draft", "--dflash_on_cpu", *flags),
                    [[1000, 1001]],
                    max_new_tokens=2,
                )
                self.assertIn(f"dflash drafts {drafts} tokens a step", stderr)

    def test_q4_1_storage_packs_the_full_attention_layers(self):
        # Both fixture layers attend without a window, so both store Q4_1, and
        # this fixture's tokens differ between Q4_1 and unquantized K/V.
        prompts = [list(range(1000, 1005)), list(range(3000, 3040))]
        unquantized, stderr = self.generate(self.command("--kv_storage=fp32"), prompts)
        self.assertNotIn(" KV on ", stderr)
        self.assertNotIn("store packed", stderr)
        for command in (
            self.command("--kv_storage=q4_1"),
            self.dflash("draft2", "--dflash_on_cpu", "--kv_storage=q4_1"),
        ):
            with self.subTest(dflash="--dflash" in command):
                got, stderr = self.generate(command, prompts)
                self.assertEqual([len(ids) for ids in got], [20, 20])
                self.assert_packs_both_layers(stderr)
                self.assertNotEqual(got, unquantized)
                # Growing from 16 rows moves the packed rows as they are.
                grown, _ = self.generate(
                    [*command, "--offgraph_initial_capacity=16"], prompts
                )
                self.assertEqual(grown, got)

    def test_refuses_kv_storage_it_does_not_store(self):
        self.refuse(
            self.command("--kv_storage=q4_gs32_zpf16"),
            "--kv_storage must be fp32 (unquantized: F16 on a GPU",
        )
        self.refuse(
            self.command("--kv_storage=q4_1", "--kv_quant_impl=emulated"),
            "--kv_quant_impl=emulated: the native worker offers Q4_1 KV packed",
        )

    def test_ignores_emulated_without_q4_1_and_takes_fp32_with_q4_1(self):
        prompt = [list(range(1000, 1005))]
        # Emulated storage concerns quantized layers only; without them it is
        # ignored.
        plain, _ = self.generate(self.command(), prompt)
        for flags in (
            ("--kv_quant_impl=emulated",),
            ("--kv_storage=fp32", "--kv_quant_impl=emulated"),
        ):
            with self.subTest(flags=flags):
                got, _ = self.generate(self.command(*flags), prompt)
                self.assertEqual(got, plain)
        got, stderr = self.generate(
            self.command("--kv_storage=q4_1", "--native_kv_dtype=fp32"), prompt
        )
        self.assertEqual([len(ids) for ids in got], [20])
        self.assert_packs_both_layers(stderr)

    def test_refuses_quantized_kv_for_a_model_without_an_offgraph_cache(self):
        self.refuse(
            [
                *self.command("--kv_storage=q4_1"),
                f"--pte={self.fixtures / 'plain_forward.ptn'}",
            ],
            "plain_forward.ptn attends no off-graph KV cache to store it",
        )

    def test_refuses_more_proposals_than_a_block_makes(self):
        self.refuse(
            self.dflash("draft", "--dflash_on_cpu", "--dflash_n_draft=16"),
            "dflash pairing: n_draft: 16 proposals a step were asked; blocks of "
            "16 make at most 15",
        )

    def test_refuses_a_draft_that_does_not_pair_by_name(self):
        self.refuse(
            self.dflash("counting_draft", "--dflash_on_cpu"),
            "dflash pairing: hidden_width:",
        )

    def test_refuses_a_base_the_draft_cannot_import_from_by_name(self):
        # The counting draft imports F32 embeddings; this base stores them as
        # int4 groups.
        self.refuse(
            [
                *self.dflash("counting_draft", "--dflash_on_cpu"),
                f"--pte={self.fixtures / 'counting_target_unlendable.ptn'}",
            ],
            "dflash pairing: imports: native package: constant "
            "'draft_forward/embed.weight' imported from base 'token_embd.weight', "
            "the base constant's dtype, sizes or quantization differ",
        )

    def test_refuses_a_draft_as_the_model(self):
        # A draft package, whose constants a base supplies, is no model.
        self.refuse(
            [*self.command(), f"--pte={self.fixtures / 'draft.ptn'}"],
            "draft.ptn: Program::get_method: no method named 'forward'",
        )

    def test_refuses_a_missing_draft_by_name(self):
        self.refuse(
            self.dflash("absent", "--dflash_on_cpu"),
            "dflash: draft: cannot read",
        )
        # A draft under a directory the worker cannot search.
        with tempfile.TemporaryDirectory() as root:
            locked = Path(root) / "locked"
            locked.mkdir()
            draft = locked / "draft.ptn"
            draft.write_bytes((self.fixtures / "draft.ptn").read_bytes())
            locked.chmod(0)
            try:
                if os.access(draft, os.R_OK):
                    self.skipTest("this user reads through an unsearchable directory")
                self.refuse(
                    [
                        *self.command("--dflash", "--dflash_on_cpu"),
                        f"--dflash_draft={draft}",
                    ],
                    "dflash: draft: cannot read",
                )
            finally:
                locked.chmod(0o700)
        self.refuse(
            self.command("--dflash", "--dflash_on_cpu"),
            "dflash: draft: --dflash needs --dflash_draft",
        )

    @unittest.skipUnless(_DEVICE == "cpu", "a CPU-only check")
    def test_the_cpu_needs_an_explicit_opt_in(self):
        self.refuse(self.dflash("draft"), "dflash: device: drafting on the CPU")

    def test_draft_options_require_dflash(self):
        for flag in (
            f"--dflash_draft={self.fixtures / 'draft.ptn'}",
            "--dflash_on_cpu",
            "--dflash_n_draft=3",
            "--dflash_max_verify_rows=8",
            "--dflash_stats",
        ):
            with self.subTest(flag=flag):
                self.refuse(
                    self.command(flag),
                    "--dflash_n_draft, --dflash_draft, --dflash_on_cpu, "
                    "--dflash_max_verify_rows and --dflash_stats require --dflash",
                )

    def test_a_failed_initialization_says_why_once(self):
        # The draft pairs by its metadata, so the worker starts; loading its
        # weights on the engine thread then fails, which the runner reports
        # only as a failed initialization. The worker prints why, once, with
        # ET_LOG compiled in or out.
        workers = [os.environ["ET_NATIVE_BATCHING_WORKER"]]
        if "ET_NATIVE_BATCHING_WORKER_LOG_OFF" in os.environ:
            workers.append(os.environ["ET_NATIVE_BATCHING_WORKER_LOG_OFF"])
        command = self.dflash("draft_missing_weight", "--dflash_on_cpu")
        for worker in workers:
            with self.subTest(worker=Path(worker).name):
                result = subprocess.run(
                    [worker, *command[1:]],
                    input="",
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("native: dflash drafts", result.stderr)
                failed = "Muse Glimmer native: dflash: initialization failed: "
                self.assertEqual(result.stderr.count(failed), 1, result.stderr)
                self.assertIn(
                    failed
                    + "native package: missing constant 'draft_forward/draft.fc.weight'\n",
                    result.stderr,
                )

    @unittest.skipUnless(
        "ET_NATIVE_BATCHING_WORKER_LOG_OFF" in os.environ,
        "requires the worker built without ET_LOG",
    )
    def test_draft_statistics_print_without_logging(self):
        command = self.dflash("draft", "--dflash_on_cpu", "--dflash_stats")
        command[0] = os.environ["ET_NATIVE_BATCHING_WORKER_LOG_OFF"]
        _, stderr = self.generate(command, [list(range(1000, 1005))])
        self.assertIn("speculative stats: session", stderr)

    @unittest.skipUnless(
        "ET_NATIVE_BATCHING_WORKER_LOG_OFF" in os.environ,
        "requires the worker built without ET_LOG",
    )
    def test_refusals_name_their_check_without_logging(self):
        worker = os.environ["ET_NATIVE_BATCHING_WORKER_LOG_OFF"]
        for command, message in (
            (
                self.command("--dflash", "--dflash_on_cpu"),
                "dflash: draft: --dflash needs --dflash_draft",
            ),
            (self.dflash("draft"), "dflash: device: drafting on the CPU"),
            (self.dflash("absent", "--dflash_on_cpu"), "dflash: draft: cannot read"),
            (
                self.dflash("counting_draft", "--dflash_on_cpu"),
                "dflash pairing: hidden_width:",
            ),
            (
                self.dflash("draft", "--dflash_on_cpu", "--dflash_n_draft=16"),
                "dflash pairing: n_draft: 16 proposals",
            ),
            (self.command("--dflash_on_cpu"), "--dflash_stats require --dflash"),
            (
                [*self.command(), f"--pte={self.fixtures / 'draft.ptn'}"],
                "draft.ptn: Program::get_method: no method named 'forward'",
            ),
            (
                self.command("--native_device=gpu:-1"),
                "is not cpu, gpu[:<n>] or <backend>[:<n>]",
            ),
            (
                self.command("--native_cpu_threads=-1"),
                "--native_cpu_threads must be nonnegative",
            ),
            (self.command("--data_path=unused"), "omit --data_path"),
            (
                self.command("--kv_storage=q4_gs32_zpf16"),
                "--kv_storage must be fp32 (unquantized: F16 on a GPU",
            ),
            (
                [*self.command(), f"--pte={self.fixtures / 'counting_target.ptn'}"],
                "cannot hold its special tokens",
            ),
            (
                self.command("--max_session_tokens=1"),
                "sessions need room for a prompt and prediction",
            ),
        ):
            with self.subTest(message=message):
                self.refuse([worker, *command[1:]], message)
