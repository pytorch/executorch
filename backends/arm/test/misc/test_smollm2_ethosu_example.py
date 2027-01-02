# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess  # nosec B404 - test launches fixed local shell scripts
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

_EXAMPLE_DIR = (
    Path(__file__).resolve().parents[4] / "examples/arm/smollm2_example_ethos_u"
)
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLE_DIR))

from examples.arm.smollm2_example_ethos_u import (
    eval_wikitext_perplexity as eval_module,
    generate_sampled as generate_module,
)
from examples.arm.smollm2_example_ethos_u.generate_sampled import (
    build_prompt_list,
    ETHOSU85_EVENT_NAMES,
    parse_ethosu_pmu,
    prepare_input,
    ProfileSample,
    select_last_token_logits,
    summarize_profile,
)


def test_prepare_input_left_pads_short_sequences() -> None:
    tokens = prepare_input([7, 8], window=5, pad_id=3)

    np.testing.assert_array_equal(
        tokens,
        np.array([[3, 3, 3, 7, 8]], dtype=np.int32),
    )


def test_prepare_input_right_pads_short_sequences() -> None:
    tokens = prepare_input([7, 8], window=5, pad_id=3, pad_left=False)

    np.testing.assert_array_equal(
        tokens,
        np.array([[7, 8, 3, 3, 3]], dtype=np.int32),
    )


def test_prepare_input_truncates_to_window() -> None:
    tokens = prepare_input([1, 2, 3, 4], window=2, pad_id=0)

    np.testing.assert_array_equal(tokens, np.array([[3, 4]], dtype=np.int32))


def test_select_last_token_logits_non_full_logits_trims_vocab() -> None:
    logits = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)

    selected = select_last_token_logits(
        logits=logits,
        vocab_size=3,
        window=8,
        use_full_logits=False,
        valid_len=1,
    )

    np.testing.assert_array_equal(selected, np.array([0.1, 0.2, 0.3], dtype=np.float32))


def test_select_last_token_logits_uses_last_valid_row_for_full_logits() -> None:
    logits = np.arange(12, dtype=np.float32)

    selected = select_last_token_logits(
        logits=logits,
        vocab_size=3,
        window=4,
        use_full_logits=True,
        valid_len=3,
    )

    np.testing.assert_array_equal(selected, np.array([6, 7, 8], dtype=np.float32))


def test_select_last_token_logits_rejects_non_divisible_full_logits() -> None:
    with pytest.raises(RuntimeError, match="divisible by window=4"):
        select_last_token_logits(
            logits=np.arange(10, dtype=np.float32),
            vocab_size=None,
            window=4,
            use_full_logits=True,
            valid_len=1,
        )


def test_build_prompt_list_uses_inline_prompt_without_file() -> None:
    prompts = build_prompt_list(
        prompt="hello",
        prompt_file=None,
        prompt_all=False,
        prompt_random=False,
        prompt_index=0,
        prompt_limit=None,
    )

    assert prompts == ["hello"]


def test_build_prompt_list_reads_all_prompts_from_file(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("first\n\nsecond\nthird\n", encoding="utf-8")

    prompts = build_prompt_list(
        prompt="ignored",
        prompt_file=prompt_file,
        prompt_all=True,
        prompt_random=False,
        prompt_index=0,
        prompt_limit=2,
    )

    assert prompts == ["first", "second"]


def test_build_prompt_list_rejects_out_of_range_index(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("first\nsecond\n", encoding="utf-8")

    with pytest.raises(ValueError, match="out of range"):
        build_prompt_list(
            prompt="ignored",
            prompt_file=prompt_file,
            prompt_all=False,
            prompt_random=False,
            prompt_index=3,
            prompt_limit=None,
        )


def test_parse_ethosu_pmu_extracts_cycle_counter_events_and_delegations() -> None:
    measurement = parse_ethosu_pmu(
        [
            "ethosu_pmu_cycle_cntr : 321\n",
            "Ethos-U NPU 0x5000a000 PMU counter 0 event 19: 11\n",
            "Ethos-U NPU 0x5000a000 PMU counter 2 event 5: 22\n",
            "NPU delegations: 7\n",
        ]
    )

    assert measurement.npu_cycles == 321
    assert measurement.delegations == 7
    assert measurement.events == {
        "sram_read_beats": 11,
        "sram_write_beats": 0,
        "external_read_beats": 22,
        "external_write_beats": 0,
        "npu_idle": 0,
        "mac_active": 0,
        "weight_decoder_active": 0,
    }


def test_parse_ethosu_pmu_requires_cycle_counter() -> None:
    with pytest.raises(RuntimeError, match="cycle count was not found"):
        parse_ethosu_pmu(["NPU delegations: 1\n"])


def test_summarize_profile_aggregates_prefill_and_decode() -> None:
    base_events = {name: 0 for name in ETHOSU85_EVENT_NAMES}
    samples = [
        ProfileSample(1, "prefill", 0, 100, 1, base_events),
        ProfileSample(1, "prefill", 1, 300, 1, base_events),
        ProfileSample(1, "decode", 2, 200, 1, base_events),
    ]

    summary = summarize_profile(samples, npu_frequency_mhz=2.0)

    assert summary == {
        "prefill": {
            "executions": 2.0,
            "total_npu_cycles": 400.0,
            "mean_npu_cycles": 200.0,
            "estimated_npu_tokens_per_second": 10000.0,
        },
        "decode": {
            "executions": 1.0,
            "total_npu_cycles": 200.0,
            "mean_npu_cycles": 200.0,
            "estimated_npu_tokens_per_second": 10000.0,
        },
    }


class _FakeTokenizer:
    pad_id = 9
    eos_id = 4
    n_words = 5

    def encode(self, text: str, bos: bool, eos: bool) -> list[int]:
        mapping = {
            "hello": [0, 1],
            "story": [0, 1],
        }
        return mapping[text]

    def decode_token(self, token_id: int) -> str:
        return {
            0: "<bos>",
            1: "hello",
            2: " world",
            3: " again",
            4: "<eos>",
        }[token_id]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.decode_token(token_id) for token_id in token_ids)


class _FakeFvpRunnerSession:
    def __init__(self, fvp: str, runner: str, pte: str | None, timeout: int) -> None:
        self.calls: list[np.ndarray] = []

    def __enter__(self) -> "_FakeFvpRunnerSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        return None

    def run(self, tokens: np.ndarray) -> np.ndarray:
        self.calls.append(tokens.copy())
        return np.array([0.0, 0.1, 9.0, 0.2, -1.0], dtype=np.float32)


class _FakeKvFvpRunnerSession:
    def __init__(
        self,
        fvp: str,
        runner: str,
        pte: str | None,
        timeout: int,
        *,
        ethosu_fast: bool = True,
        collect_profile: bool = False,
    ) -> None:
        self.calls: list[tuple[int, int, str, int]] = []
        self.samples: list[ProfileSample] = []

    def __enter__(self) -> "_FakeKvFvpRunnerSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        return None

    def run(
        self,
        token_id: int,
        input_pos: int,
        *,
        phase: str,
        prompt_no: int,
    ) -> np.ndarray:
        self.calls.append((token_id, input_pos, phase, prompt_no))
        return np.array([0.0, 0.1, 8.0, 0.2, -1.0], dtype=np.float32)


def test_generate_main_non_kv_smoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_path = tmp_path / "generations.txt"
    monkeypatch.setattr(generate_module, "get_tokenizer", lambda _: _FakeTokenizer())
    monkeypatch.setattr(generate_module, "FvpRunnerSession", _FakeFvpRunnerSession)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_sampled.py",
            "--fvp",
            "fake-fvp",
            "--runner",
            "fake-runner",
            "--pte",
            "fake.pte",
            "--prompt",
            "hello",
            "--window",
            "4",
            "--max-new-tokens",
            "1",
            "--no-topk-print",
            "--save-generations",
            str(output_path),
        ],
    )

    generate_module.main()

    stdout = capsys.readouterr().out
    assert "=== Generation complete ===" in stdout
    assert "<bos>hello world" in stdout
    assert "Prompt 0" in output_path.read_text(encoding="utf-8")
    assert "<bos>hello world" in output_path.read_text(encoding="utf-8")


def test_generate_main_kv_smoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_path = tmp_path / "kv_generations.txt"
    monkeypatch.setattr(generate_module, "get_tokenizer", lambda _: _FakeTokenizer())
    monkeypatch.setattr(generate_module, "KvFvpRunnerSession", _FakeKvFvpRunnerSession)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_sampled.py",
            "--fvp",
            "fake-fvp",
            "--runner",
            "fake-runner",
            "--embedded-pte",
            "--prompt",
            "story",
            "--use-kv-cache",
            "--window",
            "4",
            "--max-context-length",
            "4",
            "--max-new-tokens",
            "1",
            "--no-topk-print",
            "--save-generations",
            str(output_path),
        ],
    )

    generate_module.main()

    stdout = capsys.readouterr().out
    assert "=== Generation complete ===" in stdout
    assert "<bos>hello world" in stdout
    assert "<bos>hello world" in output_path.read_text(encoding="utf-8")


def test_fvp_runner_session_accepts_clean_server_exit(tmp_path: Path) -> None:
    class _FakeStdIn:
        def write(self, text: str) -> None:
            assert text == "go\n"

        def flush(self) -> None:
            return None

    class _FakeStdOut:
        def __init__(self) -> None:
            self._read_called = False

        def read(self) -> str:
            if self._read_called:
                return ""
            self._read_called = True
            return "SERVER_INFERENCE_DONE 0\n"

        def readline(self) -> str:
            return ""

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdIn()
            self.stdout = _FakeStdOut()
            self._poll_count = 0

        def poll(self) -> int | None:
            self._poll_count += 1
            return None if self._poll_count == 1 else 0

    runner = generate_module.FvpRunnerSession(
        "fake-fvp", "fake-runner", None, timeout=1
    )
    assert runner._output_prefix is not None
    output_path = runner._output_prefix.with_name(runner._output_prefix.name + "-0.bin")
    np.array([1.0, 2.0], dtype=np.float32).tofile(output_path)
    runner._proc = cast(subprocess.Popen[str], _FakeProc())

    outputs = runner._run_server_once(output_path)

    np.testing.assert_array_equal(outputs, np.array([1.0, 2.0], dtype=np.float32))
    runner._proc = None
    runner.close()


def test_fvp_runner_session_rejects_stale_server_done_marker(tmp_path: Path) -> None:
    class _FakeStdIn:
        def write(self, text: str) -> None:
            assert text == "go\n"

        def flush(self) -> None:
            return None

    class _FakeStdOut:
        def read(self) -> str:
            return "partial output\n"

        def readline(self) -> str:
            return ""

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdIn()
            self.stdout = _FakeStdOut()
            self._poll_count = 0

        def poll(self) -> int | None:
            self._poll_count += 1
            return None if self._poll_count == 1 else 1

    runner = generate_module.FvpRunnerSession(
        "fake-fvp", "fake-runner", None, timeout=1
    )
    runner._recent_stdout.append("SERVER_INFERENCE_DONE 0\n")
    assert runner._output_prefix is not None
    output_path = runner._output_prefix.with_name(runner._output_prefix.name + "-0.bin")
    np.array([1.0, 2.0], dtype=np.float32).tofile(output_path)
    runner._proc = cast(subprocess.Popen[str], _FakeProc())

    with pytest.raises(RuntimeError, match="FVP runner exited unexpectedly"):
        runner._run_server_once(output_path)

    runner._proc = None
    runner.close()


def test_generate_main_requires_pte_without_embedded_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(generate_module, "get_tokenizer", lambda _: _FakeTokenizer())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_sampled.py",
            "--fvp",
            "fake-fvp",
            "--runner",
            "fake-runner",
        ],
    )

    with pytest.raises(
        ValueError, match="--pte is required unless --embedded-pte is set"
    ):
        generate_module.main()


def test_build_prompts_skips_headings_and_trims_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PromptTokenizer:
        def encode(self, text: str, bos: bool, eos: bool) -> list[int]:
            return list(range(len(text.split())))

        def decode(self, token_ids: list[int]) -> str:
            return " ".join(f"tok{token_id}" for token_id in token_ids)

    monkeypatch.setattr(
        eval_module,
        "_load_wikitext_lines",
        lambda split: iter(
            [
                "",
                "= Heading =",
                "alpha beta",
                "gamma delta epsilon",
            ]
        ),
    )

    prompts = eval_module.build_prompts(
        tokenizer=_PromptTokenizer(),
        split="test",
        num_prompts=1,
        min_prompt_tokens=2,
        max_prompt_tokens=2,
    )

    assert prompts == ["tok0 tok1"]


def test_eval_prompt_nll_computes_expected_value() -> None:
    class _EvalTokenizer:
        def encode(self, text: str, bos: bool, eos: bool) -> list[int]:
            return [0, 1, 2]

    class _EvalRunner:
        def run(self, tokens: np.ndarray) -> np.ndarray:
            assert tokens.shape == (1, 3)
            return np.array(
                [
                    4.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    5.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )

    total_nll, total_tokens = eval_module.eval_prompt_nll(
        runner=_EvalRunner(),
        tokenizer=_EvalTokenizer(),
        prompt="hello",
        window=3,
        pad_id=_FakeTokenizer.pad_id,
        max_tokens_per_prompt=0,
    )

    expected = eval_module.token_nll(
        np.array([4.0, 1.0, 0.0, 0.0]), 1
    ) + eval_module.token_nll(np.array([0.0, 0.0, 5.0, 1.0]), 2)
    assert total_tokens == 2
    assert total_nll == pytest.approx(expected)


def test_eval_main_smoke_reuses_cached_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("prompt one\nprompt two\n", encoding="utf-8")

    class _EvalMainTokenizer:
        def encode(self, text: str, bos: bool, eos: bool) -> list[int]:
            return {
                "prompt one": [0, 1, 2],
                "prompt two": [0, 1, 2],
            }[text]

    calls: list[tuple[int, int, str, int]] = []

    class _EvalMainKvSession:
        def __init__(
            self,
            fvp: str,
            runner: str,
            pte: str | None,
            timeout: int,
        ) -> None:
            pass

        def __enter__(self) -> "_EvalMainKvSession":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
            return None

        def run(
            self,
            token_id: int,
            input_pos: int,
            *,
            phase: str,
            prompt_no: int,
        ) -> np.ndarray:
            calls.append((token_id, input_pos, phase, prompt_no))
            if input_pos == 0:
                return np.array([0.0, 100.0, 0.0], dtype=np.float32)
            return np.array([0.0, 0.0, 100.0], dtype=np.float32)

    monkeypatch.setattr(eval_module, "get_tokenizer", lambda _: _EvalMainTokenizer())
    monkeypatch.setattr(eval_module, "KvFvpRunnerSession", _EvalMainKvSession)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_wikitext_perplexity.py",
            "--runner-w8a8",
            "runner-a",
            "--runner-w8a16",
            "runner-b",
            "--prompts-file",
            str(prompts_file),
            "--ppl-prompts",
            "2",
            "--use-kv-cache",
            "--window",
            "8",
            "--max-context-length",
            "6",
        ],
    )

    eval_module.main()

    stdout = capsys.readouterr().out
    assert "[info] Using first 2 prompts" in stdout
    assert "w8a8" in stdout
    assert "1.0000" in stdout
    assert "w8a16" in stdout
    assert "1.0000" in stdout
    assert calls == [
        (0, 0, "prefill", 1),
        (1, 1, "prefill", 1),
        (0, 0, "prefill", 2),
        (1, 1, "prefill", 2),
        (0, 0, "prefill", 1),
        (1, 1, "prefill", 1),
        (0, 0, "prefill", 2),
        (1, 1, "prefill", 2),
    ]


def test_eval_main_refreshes_prompt_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts_file = tmp_path / "rebuilt_prompts.txt"
    monkeypatch.setattr(eval_module, "get_tokenizer", lambda _: _FakeTokenizer())
    monkeypatch.setattr(
        eval_module,
        "build_prompts",
        lambda **kwargs: ["prompt one", "prompt two", "prompt three"],
    )
    monkeypatch.setattr(eval_module, "eval_model_ppl", lambda **kwargs: 1.0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_wikitext_perplexity.py",
            "--runner-w8a8",
            "runner-a",
            "--runner-w8a16",
            "runner-b",
            "--prompts-file",
            str(prompts_file),
            "--refresh-prompts",
            "--num-prompts",
            "3",
            "--ppl-prompts",
            "2",
        ],
    )

    eval_module.main()

    stdout = capsys.readouterr().out
    assert f"[saved] {prompts_file} (3 prompts)" in stdout
    assert (
        prompts_file.read_text(encoding="utf-8")
        == "prompt one\nprompt two\nprompt three\n"
    )


def test_export_script_dry_run_emits_expected_command(tmp_path: Path) -> None:
    script = _EXAMPLE_DIR / "export_smollm2_ethosu.sh"
    output_dir = tmp_path / "dry-run-output"
    result = subprocess.run(  # nosec B603
        [
            "/bin/bash",
            str(script),
            "--dry-run",
            "--mode=w8a16",
            f"--output_dir={output_dir}",
            "--use-kv-cache",
            "--max_seq_length=32",
            "--max_context_length=48",
            "--calibration_limit=2",
        ],
        cwd=_REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "[dry-run]" in result.stdout
    assert "python -m extension.llm.export.export_llm" in result.stdout
    assert (
        "export.output_name=smollm2_ethosu_kv_seq32_w8a16_wikitext.pte" in result.stdout
    )
    assert "export.max_seq_length=32" in result.stdout
    assert "export.max_context_length=48" in result.stdout
    assert "quantization.calibration_limit=2" in result.stdout
    assert "quantization.pt2e_quantize=ethosu_16a8w" in result.stdout
    assert "model.use_kv_cache=True" in result.stdout
    assert not output_dir.exists()


def test_export_script_rejects_invalid_static_kv_configuration() -> None:
    script = _EXAMPLE_DIR / "export_smollm2_ethosu.sh"
    result = subprocess.run(  # nosec B603
        [
            "/bin/bash",
            str(script),
            "--dry-run",
            "--mode=w8a8",
            "--static-quantize-kv-cache",
        ],
        cwd=_REPO_ROOT,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert "Static quantized KV cache requires --mode=w8a16." in result.stderr


def test_build_runner_script_dry_run_emits_expected_command() -> None:
    script = _EXAMPLE_DIR / "build_executor_runner_semihosting.sh"
    result = subprocess.run(  # nosec B603
        [
            "/bin/bash",
            str(script),
            "--dry-run",
            "--pte=model.pte",
            "--output=/tmp/smollm2-build",
            "--method_pool_size=0x200",
            "--scratch_pool_size=0x300",
            "--input_file_pool_size=0x400",
        ],
        cwd=_REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    assert "[dry-run]" in result.stdout
    assert "backends/arm/scripts/build_executor_runner.sh" in result.stdout
    assert "--pte=model.pte" in result.stdout
    assert "--output=/tmp/smollm2-build" in result.stdout
    assert "--target=ethos-u85-256" in result.stdout
    assert "--system_config=Ethos_U85_SYS_DRAM_High" in result.stdout
    assert "--memory_mode=Dedicated_Sram_512KB" in result.stdout
    assert "DET_ARM_BAREMETAL_METHOD_ALLOCATOR_POOL_SIZE=0x200" in result.stdout
    assert "DET_ARM_BAREMETAL_SCRATCH_TEMP_ALLOCATOR_POOL_SIZE=0x300" in result.stdout
    assert (
        "DET_ARM_BAREMETAL_SEMIHOSTING_FILE_ALLOCATOR_POOL_SIZE=0x400" in result.stdout
    )
