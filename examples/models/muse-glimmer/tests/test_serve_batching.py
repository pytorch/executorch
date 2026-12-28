# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Batching launcher wiring; model formatting is shared with the legacy launcher."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

pytest.importorskip("pydantic", reason="requires llm_server serving dependencies")
pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")
pytest.importorskip("fastapi", reason="requires llm_server serving dependencies")

from executorch.examples.models.muse_glimmer.serving import (  # noqa: E402
    serve,
    serve_batching,
)
from executorch.examples.models.muse_glimmer.tests.test_serve import (  # noqa: E402
    _StubTemplate,
)


@pytest.fixture
def arguments(tmp_path):
    model = tmp_path / "model.pte"
    tokenizer = tmp_path / "tokenizer.json"
    model.touch()
    tokenizer.write_text("{}")
    return [
        "--worker-bin",
        sys.executable,
        "--model-path",
        str(model),
        "--tokenizer-path",
        str(tokenizer),
        "--hf-tokenizer",
        "template",
        "--max-context",
        "4096",
    ]


_HUB = {
    "general.source.repo_url": "model-repository",
    "general.source.revision": "abc123",
    "general.source.config_json.sha256": "e" * 64,
    "general.source.config.sha256": "c" * 64,
}
_LOCAL = {
    key: value
    for key, value in _HUB.items()
    if key not in ("general.source.repo_url", "general.source.revision")
}


def _package(path, values):
    with ZipFile(path, "w") as output:
        output.writestr("metadata.json", json.dumps(values))


@pytest.fixture
def vision_pair(arguments, tmp_path):
    """Writes the base at --model-path and a vision PTN from the same model."""
    model, vision = Path(arguments[3]), tmp_path / "vision.ptn"
    _package(model, _HUB)
    _package(vision, _HUB | {"general.source.gguf.sha256": "9" * 64})
    return model, vision


def test_native_vision_takes_a_path_and_keeps_pte_out(arguments, vision_pair, capsys):
    _, vision = vision_pair
    flags = ["--native-vision-ptn", str(vision)]
    args = serve_batching._parse_args(arguments + ["--backend", "native"] + flags)
    argv = serve_batching._worker_command(args)
    assert f"--native_vision_ptn={vision}" in argv
    names = {flag.split("=", 1)[0] for flag in argv[1:]}
    assert {name for name in names if "vision" in name} == {"--native_vision_ptn"}
    for backend in ("cuda", "mlx"):
        with pytest.raises(SystemExit):
            serve_batching._parse_args(arguments + ["--backend", backend] + flags)
        assert (
            "Native vision options require --backend native" in capsys.readouterr().err
        )
    with pytest.raises(SystemExit):
        serve_batching._parse_args(
            arguments + ["--backend", "native"] + flags + ["--max-vision-patches", "4"]
        )
    assert "at least 8 patches" in capsys.readouterr().err
    vision.unlink()
    with pytest.raises(SystemExit):
        serve_batching._parse_args(arguments + ["--backend", "native"] + flags)
    assert "--native-vision-ptn must name an existing file" in (capsys.readouterr().err)


@pytest.mark.parametrize(
    "key,other",
    [
        ("general.source.repo_url", "other-repository"),
        ("general.source.revision", "def456"),
        ("general.source.config_json.sha256", "f" * 64),
        ("general.source.config.sha256", "d" * 64),
    ],
)
def test_native_vision_refuses_a_ptn_of_another_model(
    arguments, vision_pair, capsys, key, other
):
    _, vision = vision_pair
    _package(vision, _HUB | {key: other})
    with pytest.raises(SystemExit):
        serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
        )
    error = capsys.readouterr().err
    assert "come from different models" in error
    assert "from the same model config and revision" in error
    assert f"{key}={_HUB[key]}" in error and f"{key}={other}" in error


@pytest.mark.parametrize("local", ["base", "vision", "both"])
def test_native_vision_refuses_another_config_for_local_exports(
    arguments, vision_pair, capsys, local
):
    """A local export records no Hub source, so only the config digest tells a
    PTN of another model, such as another release, from the base's."""
    model, vision = vision_pair
    other = _HUB | {"general.source.config_json.sha256": "f" * 64}
    _package(model, _LOCAL if local in ("base", "both") else _HUB)
    _package(
        vision,
        {key: other[key] for key in _LOCAL} if local in ("vision", "both") else other,
    )
    with pytest.raises(SystemExit):
        serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
        )
    assert "general.source.config_json.sha256=" + "f" * 64 in capsys.readouterr().err


def test_native_vision_accepts_local_exports_of_one_config(
    arguments, vision_pair, caplog
):
    model, vision = vision_pair
    _package(model, _LOCAL)
    _package(vision, _LOCAL)
    with caplog.at_level("WARNING"):
        args = serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
        )
    assert args.native_vision_ptn == str(vision)
    assert "records no general.source.repo_url" in caplog.text


@pytest.mark.parametrize(
    "missing,warned",
    [
        ("general.source.repo_url", True),
        ("general.source.revision", True),
        ("general.source.config_json.sha256", False),
        ("general.source.config.sha256", False),
    ],
)
@pytest.mark.parametrize("package", ["base", "vision"])
def test_native_vision_skips_a_source_a_ptn_does_not_record(
    arguments, vision_pair, caplog, missing, warned, package
):
    model, vision = vision_pair
    local = {key: value for key, value in _HUB.items() if key != missing}
    _package(model if package == "base" else vision, local)
    with caplog.at_level("WARNING"):
        args = serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
        )
    assert args.native_vision_ptn == str(vision)
    warning = (
        f"Not comparing the Hub source of the vision PTN and the base: the "
        f"{package} PTN records no general.source.repo_url/general.source.revision"
    )
    assert (warning in caplog.text) == warned


def test_native_vision_accepts_a_pair_from_one_model(arguments, vision_pair, caplog):
    _, vision = vision_pair
    with caplog.at_level("WARNING"):
        serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
        )
    assert "Not comparing" not in caplog.text


@pytest.mark.parametrize("content", [None, b"{not json"])
def test_native_vision_refuses_a_file_that_is_not_a_ptn(
    arguments, vision_pair, capsys, content
):
    _, vision = vision_pair
    if content is None:
        vision.write_bytes(b"not a zip")
    else:
        with ZipFile(vision, "w") as output:
            output.writestr("metadata.json", content)
    with pytest.raises(SystemExit):
        serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
        )
    assert "not a PTN or invalid PTN metadata" in capsys.readouterr().err


def test_native_vision_warns_for_a_base_without_metadata(
    arguments, vision_pair, caplog
):
    model, vision = vision_pair
    with ZipFile(model, "w") as output:
        output.writestr("program.bin", b"")
    with caplog.at_level("WARNING"):
        serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
        )
    assert "the base PTN records no general.source.repo_url" in caplog.text


def test_native_vision_pairs_with_dflash(arguments, vision_pair, tmp_path):
    _, vision = vision_pair
    draft = tmp_path / "draft.ptn"
    draft.write_bytes(b"draft")
    args = serve_batching._parse_args(
        arguments
        + ["--backend", "native", "--dflash", "--dflash-draft", str(draft)]
        + ["--native-vision-ptn", str(vision)]
    )
    argv = serve_batching._worker_command(args)
    assert "--dflash=true" in argv
    assert f"--native_vision_ptn={vision}" in argv


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], 4),
        (["--max-inflight-requests", "6"], 6),
        (["--max-queued-requests", "0"], 0),
    ],
)
def test_http_queue_bound_is_not_a_worker_flag(arguments, options, expected):
    args = serve_batching._parse_args(arguments + options)
    assert args.max_queued_requests == expected
    assert not any("queued" in flag for flag in serve_batching._worker_command(args))


@pytest.mark.parametrize("preserve", [False, True])
def test_tool_name_policy_reaches_template(arguments, monkeypatch, preserve):
    template = Mock(return_value=_StubTemplate())
    monkeypatch.setattr(serve_batching, "ChatTemplate", template)
    monkeypatch.setattr(serve_batching, "build_app", Mock())
    args = serve_batching._parse_args(
        arguments + (["--preserve-tool-names"] if preserve else [])
    )
    serve_batching.build_app_from_args(args)
    assert template.call_args.kwargs["preserve_tool_names"] is preserve


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], ("low", "medium", "high")),
        (
            ["--reasoning-efforts", "low,medium,high,xhigh"],
            ("low", "medium", "high", "xhigh"),
        ),
        (["--reasoning-efforts", "low, high"], ("low", "high")),
    ],
)
def test_reasoning_efforts_reach_template(arguments, monkeypatch, options, expected):
    template = Mock(return_value=_StubTemplate())
    monkeypatch.setattr(serve_batching, "ChatTemplate", template)
    monkeypatch.setattr(serve_batching, "build_app", Mock())
    serve_batching.build_app_from_args(serve_batching._parse_args(arguments + options))
    assert template.call_args.kwargs["reasoning_efforts"] == expected


@pytest.mark.parametrize("value", ["", "low,,high", "low, ,high", "low,low"])
def test_invalid_reasoning_efforts_are_rejected(arguments, value):
    with pytest.raises(SystemExit):
        serve_batching._parse_args(arguments + ["--reasoning-efforts", value])


@pytest.mark.parametrize("captures", [0, 1, 8])
def test_prefix_capture_override_reaches_worker(arguments, captures):
    args = serve_batching._parse_args(
        arguments
        + ["--prefix-cache-entries", "4", "--prefix-capture-slots", str(captures)]
    )
    assert f"--prefix_capture_slots={captures}" in serve_batching._worker_command(args)


def test_prompt_end_capture_is_opt_in_and_reaches_worker(arguments, capsys):
    default = serve_batching._parse_args(arguments + ["--prefix-cache-entries", "4"])
    assert default.prefix_checkpoint_prompt_end == "initial"
    assert not any(
        "prefix_checkpoint_prompt_end" in flag
        for flag in serve_batching._worker_command(default)
    )
    enabled = serve_batching._parse_args(
        arguments
        + ["--prefix-cache-entries", "4", "--prefix-checkpoint-prompt-end", "every"]
    )
    assert "--prefix_checkpoint_prompt_end=every" in serve_batching._worker_command(
        enabled
    )
    with pytest.raises(SystemExit):
        serve_batching._parse_args(
            arguments + ["--prefix-checkpoint-prompt-end", "every"]
        )
    assert "requires --prefix-cache-entries > 0" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        serve_batching._parse_args(
            arguments
            + [
                "--prefix-cache-entries",
                "4",
                "--prefix-checkpoint-prompt-end",
                "every",
                "--prefix-checkpoint-interval",
                "64",
            ]
        )
    assert "cannot be combined" in capsys.readouterr().err


def test_startup_template_files_reach_muse_template(arguments, tmp_path, monkeypatch):
    jinja = tmp_path / "prompt.jinja"
    jinja.write_text("Example: {{ messages[-1].content }}")
    profile = tmp_path / "profile.json"
    profile.write_text('{"model_identity":"Museum guide"}')
    template = Mock(return_value=_StubTemplate())
    monkeypatch.setattr(serve_batching, "ChatTemplate", template)
    monkeypatch.setattr(serve_batching, "build_app", Mock())
    args = serve_batching._parse_args(
        arguments
        + [
            "--chat-template-file",
            str(jinja),
            "--system-profile",
            str(profile),
            "--preserve-tool-names",
        ]
    )
    serve_batching.build_app_from_args(args)
    assert template.call_args.kwargs["chat_template"] == jinja.read_text()
    assert template.call_args.kwargs["system_profile"] == {
        "model_identity": "Museum guide"
    }
    assert template.call_args.kwargs["preserve_tool_names"] is True


def test_worker_forwards_mg_options(arguments):
    args = serve_batching._parse_args(
        arguments
        + [
            "--max-inflight-requests",
            "17",
            "--max-vision-patches",
            "2048",
            "--prefix-cache-entries",
            "3",
            "--prefix-checkpoint-interval",
            "512",
        ]
    )
    command = serve_batching._worker_command(args)
    flags = dict(arg.split("=", 1) for arg in command[1:])
    assert flags["--pte"] == args.model_path
    assert flags["--tokenizer"] == args.tokenizer_path
    assert flags["--backend"] == "mlx"
    assert flags["--max_session_tokens"] == "4096"
    assert flags["--max_inflight_requests"] == "17"
    assert flags["--max_vision_patches"] == "2048"
    assert flags["--max_image_bytes"] == str(20 * 1024 * 1024)
    assert flags["--max_input_frame_bytes"] == str(32 * 1024 * 1024)
    assert flags["--bos_id"] == "200000"
    assert flags["--eos_id"] == "200001"
    assert flags["--prefix_checkpoint_interval"] == "512"


@pytest.mark.parametrize("options", [[], ["--max-vision-patches", "0"]])
def test_worker_takes_the_model_vision_patch_limit_by_default(arguments, options):
    args = serve_batching._parse_args(arguments + options)
    command = serve_batching._worker_command(args)
    assert not any(arg.startswith("--max_vision_patches") for arg in command)


@pytest.mark.parametrize("options,enabled", [([], "false"), (["--dflash"], "true")])
def test_dflash_is_opt_in(arguments, options, enabled):
    args = serve_batching._parse_args(arguments + options)
    command = serve_batching._worker_command(args)
    flags = dict(arg.split("=", 1) for arg in command[1:])
    assert flags["--dflash"] == enabled
    assert "--draft_argmax" not in flags
    assert flags["--dflash_n_draft"] == "0"


@pytest.mark.parametrize("n_draft", [0, 1, 2, 3])
def test_draft_count_forwarded(arguments, n_draft):
    args = serve_batching._parse_args(
        arguments + ["--dflash", "--dflash-n-draft", str(n_draft)]
    )
    command = serve_batching._worker_command(args)
    flags = dict(arg.split("=", 1) for arg in command[1:])
    assert flags["--dflash_n_draft"] == str(n_draft)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--backend", "vulkan"),
        ("--dflash-n-draft", "-1"),
        ("--dflash-n-draft", str((1 << 31) - 1)),
        ("--dflash-n-draft", "2"),
        ("--max-queued-requests", "-1"),
        ("--upload-timeout", "0"),
        ("--upload-timeout", "nan"),
        ("--upload-timeout", "inf"),
        ("--max-queued-requests", str(1 << 31)),
        ("--max-vision-patches", "-1"),
        ("--max-vision-patches", "3"),
        ("--max-vision-patches", str(1 << 31)),
        ("--prefix-checkpoint-interval", "8"),
        ("--prefix-checkpoint-interval", "-1"),
        ("--prefix-checkpoint-prompt-end", "true"),
        ("--prefix-capture-slots", "-1"),
        ("--prefix-capture-slots", str(1 << 31)),
    ],
)
def test_launcher_rejects_invalid_options(arguments, flag, value):
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(arguments + [flag, value])
    assert error.value.code == 2


def test_cuda_worker_takes_the_weights_file(arguments, tmp_path):
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.touch()
    args = serve_batching._parse_args(
        arguments + ["--backend", "cuda", "--data-path", str(data)]
    )
    command = serve_batching._worker_command(args)
    flags = dict(arg.split("=", 1) for arg in command[1:])
    assert flags["--backend"] == "cuda"
    assert flags["--data_path"] == str(data)
    assert "--pos_embed_path" not in flags


@pytest.mark.parametrize("delay", [None, -1, 0, 125])
def test_cuda_launcher_forwards_explicit_kv_column_compaction_delay(
    arguments, tmp_path, delay
):
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.touch()
    cuda_args = arguments + ["--backend", "cuda", "--data-path", str(data)]
    if delay is not None:
        cuda_args += ["--kv-column-compaction-delay-ms", str(delay)]
    args = serve_batching._parse_args(cuda_args)
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert flags.get("--kv_column_compaction_delay_ms") == (
        None if delay is None else str(delay)
    )


@pytest.mark.parametrize("delay", [-2, 1 << 63])
def test_cuda_launcher_rejects_invalid_kv_column_compaction_delay(
    arguments, tmp_path, delay, capsys
):
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.touch()
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(
            arguments
            + ["--backend", "cuda", "--data-path", str(data)]
            + ["--kv-column-compaction-delay-ms", str(delay)]
        )
    assert error.value.code == 2
    assert "must be -1 or a nonnegative int64" in capsys.readouterr().err


def test_kv_column_compaction_delay_requires_cuda(arguments, capsys):
    with pytest.raises(SystemExit):
        serve_batching._parse_args(arguments + ["--kv-column-compaction-delay-ms=-1"])
    assert "requires --backend cuda" in capsys.readouterr().err


@pytest.mark.parametrize("cap", [None, 0, 7])
def test_cuda_launcher_forwards_explicit_max_growth_kv_columns(
    arguments, tmp_path, cap
):
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.touch()
    cuda_args = arguments + ["--backend", "cuda", "--data-path", str(data)]
    if cap is not None:
        cuda_args += ["--max-growth-kv-columns", str(cap)]
    args = serve_batching._parse_args(cuda_args)
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert flags.get("--max_growth_kv_columns") == (None if cap is None else str(cap))


@pytest.mark.parametrize("cap", [-1, 1 << 31])
def test_cuda_launcher_rejects_invalid_max_growth_kv_columns(
    arguments, tmp_path, cap, capsys
):
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.touch()
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(
            arguments
            + ["--backend", "cuda", "--data-path", str(data)]
            + ["--max-growth-kv-columns", str(cap)]
        )
    assert error.value.code == 2
    assert "must be nonnegative and below INT32_MAX" in capsys.readouterr().err


def test_max_growth_kv_columns_requires_cuda(arguments, capsys):
    with pytest.raises(SystemExit):
        serve_batching._parse_args(arguments + ["--max-growth-kv-columns=7"])
    assert "requires --backend cuda" in capsys.readouterr().err


def test_cuda_launcher_forwards_dflash(arguments, tmp_path):
    data = tmp_path / "aoti_cuda_blob.ptd"
    data.touch()
    args = serve_batching._parse_args(
        arguments
        + ["--backend", "cuda", "--data-path", str(data), "--dflash"]
        + ["--dflash-n-draft", "15"]
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert (flags["--backend"], flags["--dflash"], flags["--dflash_n_draft"]) == (
        "cuda",
        "true",
        "15",
    )


def test_cuda_launcher_requires_the_weights_file(arguments):
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(arguments + ["--backend", "cuda"])
    assert error.value.code == 2


def test_cuda_worker_takes_the_vision_table(arguments, tmp_path):
    data = tmp_path / "aoti_cuda_blob.ptd"
    table = tmp_path / "pos_embed.bin"
    data.touch()
    table.touch()
    args = serve_batching._parse_args(
        arguments
        + ["--backend", "cuda", "--data-path", str(data)]
        + ["--pos-embed-path", str(table)]
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert flags["--pos_embed_path"] == str(table)


def test_kv_storage_reaches_the_worker_only_when_set(arguments):
    default = serve_batching._worker_command(serve_batching._parse_args(arguments))
    assert not any(flag.startswith("--kv_") for flag in default)
    args = serve_batching._parse_args(
        arguments + ["--kv-storage", "q4_gs32_zpf16", "--kv-quant-impl", "auto"]
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert flags["--kv_storage"] == "q4_gs32_zpf16"
    assert flags["--kv_quant_impl"] == "auto"


@pytest.mark.parametrize(
    "extra, message",
    [
        (
            ["--kv-storage", "q4_gs32_zpf16"],
            "native takes --kv-storage fp32 (unquantized",
        ),
        (
            ["--kv-storage", "q4_1", "--kv-quant-impl", "emulated"],
            "offers --kv-storage q4_1 packed only",
        ),
    ],
)
def test_native_launcher_rejects_unpacked_or_other_kv_storage(
    arguments, capsys, extra, message
):
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(arguments + ["--backend", "native"] + extra)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_native_kv_storage_reaches_the_worker(arguments):
    args = serve_batching._parse_args(
        arguments
        + ["--backend", "native", "--kv-storage", "q4_1", "--kv-quant-impl", "auto"]
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert (flags["--kv_storage"], flags["--kv_quant_impl"]) == ("q4_1", "auto")
    # Unquantized layers may store FP32 on either device.
    for device in ("cpu", "gpu"):
        args = serve_batching._parse_args(
            arguments
            + ["--backend", "native", "--kv-storage", "q4_1"]
            + ["--native-device", device, "--native-kv-dtype", "fp32"]
        )
        flags = dict(
            arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:]
        )
        assert flags["--native_kv_dtype"] == "fp32"


def test_native_launcher_ignores_emulated_without_quantized_kv(arguments):
    for storage in ([], ["--kv-storage", "fp32"]):
        args = serve_batching._parse_args(
            arguments + ["--backend", "native", "--kv-quant-impl", "emulated", *storage]
        )
        flags = dict(
            arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:]
        )
        assert flags["--kv_quant_impl"] == "emulated"


def test_native_worker_takes_its_engine_options(arguments):
    args = serve_batching._parse_args(
        arguments
        + ["--backend", "native", "--prefix-cache-entries", "2"]
        + ["--native-device", "gpu"]
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert (flags["--backend"], flags["--prefix_cache_entries"]) == ("native", "2")
    assert flags["--native_device"] == "gpu"
    assert "--native_kv_dtype" not in flags


def test_native_worker_takes_the_auto_kv_dtype(arguments):
    args = serve_batching._parse_args(
        arguments + ["--backend", "native", "--native-kv-dtype", "auto"]
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert flags["--native_kv_dtype"] == "auto"


def test_native_worker_takes_its_cpu_threads(arguments):
    args = serve_batching._parse_args(
        arguments + ["--backend", "native", "--native-cpu-threads", "8"]
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    assert flags["--native_cpu_threads"] == "8"


def test_native_launcher_rejects_negative_cpu_threads(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(
            arguments + ["--backend", "native", "--native-cpu-threads", "-1"]
        )
    assert error.value.code == 2
    assert "must be nonnegative" in capsys.readouterr().err


def test_native_worker_keeps_its_default_engine_options(arguments):
    args = serve_batching._parse_args(arguments + ["--backend", "native"])
    flags = serve_batching._worker_command(args)
    assert not any(flag.startswith("--native_") for flag in flags)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--native-device", "gpu"], "need --backend native"),
        (["--native-kv-dtype", "fp16"], "need --backend native"),
        (["--native-cpu-threads", "8"], "need --backend native"),
    ],
)
def test_other_backends_reject_native_options(arguments, capsys, extra, message):
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(arguments + extra)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--dflash"], "--dflash requires --dflash-draft"),
        (["--dflash-draft", "FILE"], "require --dflash"),
        (["--dflash-on-cpu"], "require --dflash"),
        (["--dflash-max-verify-rows", "8"], "require --dflash"),
        (["--dflash-stats"], "require --dflash"),
        (
            ["--dflash", "--dflash-draft", "FILE", "--dflash-max-verify-rows", "-1"],
            "--dflash-max-verify-rows must be nonnegative",
        ),
        (["--dflash", "--dflash-draft", "absent.ptn"], "--dflash-draft must name"),
        (["--pos-embed-path", "FILE"], "does not use --pos-embed-path"),
        (["--data-path", "FILE"], "omit --data-path"),
    ],
)
def test_native_launcher_rejects_dflash_vision_and_data(
    arguments, capsys, tmp_path, extra, message
):
    path = tmp_path / "file.bin"
    path.touch()
    extra = [str(path) if value == "FILE" else value for value in extra]
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(arguments + ["--backend", "native"] + extra)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "cpu"),
    [
        (["--dflash-n-draft", "0"], None),
        (["--dflash-on-cpu"], "true"),
        (["--native-device", "gpu", "--dflash-n-draft", "3"], None),
        (["--dflash-max-verify-rows", "24"], None),
        (["--dflash-max-verify-rows", "0"], None),
    ],
)
def test_native_launcher_forwards_its_dflash_draft(arguments, tmp_path, extra, cpu):
    draft = tmp_path / "draft.ptn"
    draft.touch()
    args = serve_batching._parse_args(
        arguments
        + ["--backend", "native", "--dflash", "--dflash-draft", str(draft)]
        + extra
    )
    flags = dict(arg.split("=", 1) for arg in serve_batching._worker_command(args)[1:])
    n_draft = (
        extra[extra.index("--dflash-n-draft") + 1]
        if "--dflash-n-draft" in extra
        else "0"
    )
    assert (flags["--backend"], flags["--dflash"]) == ("native", "true")
    assert flags["--dflash_draft"] == str(draft)
    assert flags["--dflash_n_draft"] == n_draft
    assert flags.get("--dflash_on_cpu") == cpu
    rows = "--dflash-max-verify-rows"
    assert flags.get("--dflash_max_verify_rows") == (
        extra[extra.index(rows) + 1] if rows in extra else None
    )


def test_native_launcher_forwards_dflash_stats_only_if_asked(arguments, tmp_path):
    draft = tmp_path / "draft.ptn"
    draft.touch()
    for extra, stats in (([], None), (["--dflash-stats"], "true")):
        args = serve_batching._parse_args(
            arguments
            + ["--backend", "native", "--dflash", "--dflash-draft", str(draft)]
            + extra
        )
        command = serve_batching._worker_command(args)[1:]
        flags = dict(arg.split("=", 1) for arg in command)
        assert flags.get("--dflash_stats") == stats


def test_help_lists_the_native_dflash_flags(capsys):
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(["--help"])
    assert error.value.code == 0
    usage = capsys.readouterr().out
    assert "--dflash-draft PATH" in usage and "--dflash-on-cpu" in usage
    assert "--dflash-max-verify-rows ROWS" in usage
    assert "--dflash-stats" in usage


def test_launcher_keeps_dflash_draft_flags_out_by_default(arguments):
    flags = serve_batching._worker_command(serve_batching._parse_args(arguments))
    assert not any(
        flag.startswith(
            ("--dflash_draft", "--dflash_on_cpu", "--dflash_max_verify_rows")
        )
        for flag in flags
    )


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize(
    "extra",
    [
        ["--dflash-draft", "FILE"],
        ["--dflash-on-cpu"],
        ["--dflash-max-verify-rows", "8"],
        ["--dflash-stats"],
    ],
)
def test_other_backends_refuse_a_dflash_draft(
    arguments, capsys, tmp_path, backend, extra
):
    path = tmp_path / "file.bin"
    path.touch()
    extra = [str(path) if value == "FILE" else value for value in extra]
    with pytest.raises(SystemExit) as error:
        serve_batching._parse_args(
            arguments
            + ["--backend", backend, "--data-path", str(path), "--dflash"]
            + extra
        )
    assert error.value.code == 2
    assert "need --backend native" in capsys.readouterr().err


@pytest.mark.parametrize("shortfall", [0, 1])
def test_image_frame_capacity(arguments, shortfall):
    # Four image bytes need eight base64 bytes plus 1024 bytes of JSON framing.
    request_bytes = 1032 - shortfall
    argv = arguments + [
        "--max-image-bytes",
        "4",
        "--max-request-bytes",
        str(request_bytes),
    ]
    if shortfall:
        with pytest.raises(SystemExit) as error:
            serve_batching._parse_args(argv)
        assert error.value.code == 2
    else:
        args = serve_batching._parse_args(argv)
        assert args.max_request_bytes == request_bytes


def test_a_vision_pair_sets_one_image_a_prompt(arguments, vision_pair, monkeypatch):
    _, vision = vision_pair

    class Worker:
        supports_video = False

        async def close(self):
            pass

    class Runtime:
        def __init__(self, instance):
            pass

        async def aclose_worker(self):
            pass

    async def spawn(command, **kwargs):
        return Worker()

    monkeypatch.setattr(
        serve_batching, "ChatTemplate", lambda *args, **kwargs: _StubTemplate()
    )
    monkeypatch.setattr(serve_batching, "SessionRuntime", Runtime)
    monkeypatch.setattr(serve_batching, "spawn_multiplexed_worker", spawn)
    args = serve_batching._parse_args(
        arguments + ["--backend", "native", "--native-vision-ptn", str(vision)]
    )
    app = serve_batching.build_app_from_args(args)

    async def scenario():
        async with app.router.lifespan_context(app):
            assert app.state.serving._max_images == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "options,expected", [([], None), (["--default-max-tokens", "16384"], 16384)]
)
def test_default_max_tokens_reaches_serving(arguments, monkeypatch, options, expected):
    class Worker:
        supports_video = False

        async def close(self):
            pass

    class Runtime:
        def __init__(self, instance):
            pass

        async def aclose_worker(self):
            pass

    async def spawn(command, **kwargs):
        return Worker()

    monkeypatch.setattr(
        serve_batching, "ChatTemplate", lambda *args, **kwargs: _StubTemplate()
    )
    monkeypatch.setattr(serve_batching, "SessionRuntime", Runtime)
    monkeypatch.setattr(serve_batching, "spawn_multiplexed_worker", spawn)
    app = serve_batching.build_app_from_args(
        serve_batching._parse_args(arguments + options)
    )

    async def scenario():
        async with app.router.lifespan_context(app):
            assert app.state.serving._default_max_tokens == expected

    asyncio.run(scenario())


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_default_max_tokens_must_be_positive(arguments, value):
    with pytest.raises(SystemExit):
        serve_batching._parse_args(arguments + ["--default-max-tokens", value])


@pytest.mark.parametrize("supports_video", [False, True])
@pytest.mark.parametrize("constructor_failure", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_chat_factory_closes_worker(
    arguments, monkeypatch, constructor_failure, bounded, supports_video
):
    arguments = arguments + (
        ["--api-dialect", "openrouter", "--streaming-preflight-timeout", "0.25"]
        if bounded
        else []
    )
    captured = {}

    class Worker:
        closed = False

        async def close(self):
            self.closed = True

    worker = Worker()
    worker.supports_video = supports_video

    class Runtime:
        def __init__(self, instance):
            assert instance is worker
            if constructor_failure:
                raise RuntimeError("construction failed")

        async def aclose_worker(self):
            await worker.close()

        @staticmethod
        async def _finish_cleanup(task):
            await task

    async def spawn(command, **kwargs):
        captured["command"] = command
        return worker

    monkeypatch.setattr(
        serve_batching, "ChatTemplate", lambda *args, **kwargs: _StubTemplate()
    )
    monkeypatch.setattr(serve_batching, "SessionRuntime", Runtime)
    monkeypatch.setattr(serve_batching, "spawn_multiplexed_worker", spawn)
    args = serve_batching._parse_args(arguments)
    app = serve_batching.build_app_from_args(args)
    gate = next(m for m in app.user_middleware if m.cls is serve_batching.ChatAdmission)
    assert gate.kwargs == {
        "active": args.max_inflight_requests,
        "queued": args.max_queued_requests,
        "max_bytes": args.max_request_bytes,
        "upload_timeout": args.upload_timeout,
    }
    assert "command" not in captured

    async def scenario():
        async with app.router.lifespan_context(app):
            chat = app.state.serving
            assert isinstance(chat, serve.MuseGlimmerServingChat)
            assert chat._allow_video is worker.supports_video
            assert chat.api_dialect == ("openrouter" if bounded else "openai")
            assert chat._streaming_preflight_timeout == (0.25 if bounded else None)
            assert (
                chat._reasoning_token_counter.__func__
                is _StubTemplate.count_reasoning_tokens
            )
            assert chat._prompt_token_offset == 1
            assert chat._max_image_bytes == args.max_image_bytes
            assert chat._max_images == 8
            assert not worker.closed

    if constructor_failure:
        with pytest.raises(RuntimeError, match="construction failed"):
            asyncio.run(scenario())
    else:
        asyncio.run(scenario())
    assert worker.closed
    assert captured["command"] == serve_batching._worker_command(args)


@pytest.mark.parametrize("value,expected", [("none", None), ("0", 0.0), ("0.25", 0.25)])
def test_api_dialect_and_preflight_options(arguments, value, expected):
    args = serve_batching._parse_args(
        arguments
        + ["--api-dialect", "openrouter", "--streaming-preflight-timeout", value]
    )
    assert args.api_dialect == "openrouter"
    assert args.streaming_preflight_timeout == expected


@pytest.mark.parametrize("value", ["-1", "inf", "nan", "invalid"])
def test_invalid_preflight_option(arguments, value):
    with pytest.raises(SystemExit):
        serve_batching._parse_args(arguments + ["--streaming-preflight-timeout", value])
