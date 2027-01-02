# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Serve Muse Glimmer text, images and video with the batching multiplexed worker.

Requires an off-graph batching export: export_solo.py --use-offgraph-kv-cache
for MLX; add --backend cuda for CUDA. Both serve text and images when exported
with --mmproj and accept MP4 with a decoder and --vision-video.
--backend native serves a .ptn from backends/native's
export_hf_llm.py --offgraph_cache --logits_to_keep selected on the ggml engine
(text by default, or one image with a vision PTN exported from the same model).
DFlash is opt-in and requires a matching export; on --backend native it pairs
the .ptn with a DFlash or DFlash2 draft .ptn (--dflash-draft).
The legacy launcher and runners remain separate.
"""

import argparse
import asyncio
import filecmp
import json
import logging
import math
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from executorch.examples.llm_server.python.chat_admission import ChatAdmission
from executorch.examples.llm_server.python.chat_template import (
    add_template_config_arguments,
    template_config_kwargs,
)
from executorch.examples.llm_server.python.hud.worker_logs import capture_worker_logs
from executorch.examples.llm_server.python.multiplexed_worker_client import (
    spawn_multiplexed_worker,
)
from executorch.examples.llm_server.python.serve import (
    _parse_preflight_timeout,
    _validate_limits,
)
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.serving_chat import (
    add_default_max_tokens_argument,
)
from executorch.examples.llm_server.python.session_runtime import SessionRuntime
from executorch.examples.models.muse_glimmer.serving import serve as legacy
from executorch.examples.models.muse_glimmer.serving.chat_template import (
    MuseGlimmerChatTemplate as ChatTemplate,
)
from executorch.examples.models.muse_glimmer.serving.stream_parser import (
    MuseGlimmerStreamParser,
    MuseGlimmerToolReasoningParser,
)

from executorch.examples.models.muse_glimmer.serving.worker_extension import (
    GlimmerWireExtension,
)

_MAX_IMAGE_BYTES = 20 * 1024 * 1024
# Two merged rows of 2 x 2 patches: the smallest image the Native encoder takes.
_MIN_VISION_PATCHES = 2 * 2 * 2
_MAX_REQUEST_BYTES = 32 * 1024 * 1024
_MAX_MESSAGE_BYTES = 1024 * 1024
_INT32_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1


# The metadata keys that name the model a PTN was exported from, and whether
# a PTN without them is worth a warning: a local export records no Hub source.
# The digests cover the exported config.json and a local directory's model,
# processor and tokenizer files.
_SOURCE_KEYS = (
    (("general.source.repo_url", "general.source.revision"), True),
    (("general.source.config_json.sha256",), False),
    (("general.source.config.sha256",), False),
)
_MAX_PTN_METADATA_BYTES = 64 * 1024 * 1024

logger: logging.Logger = logging.getLogger(__name__)


def _add_vision_arguments(parser):
    parser.add_argument(
        "--native-vision-ptn",
        help="Optional Native image encoder PTN, exported from the base's model.",
    )


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-bin", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--hf-tokenizer", required=True)
    parser.add_argument("--pos-embed-path")
    parser.add_argument("--backend", choices=("mlx", "cuda", "native"), default="mlx")
    parser.add_argument(
        "--native-device",
        choices=("cpu", "gpu"),
        help="--backend native: the ggml device, cpu by default; gpu needs a "
        "ggml GPU backend (Metal on Apple, or one enabled in the build).",
    )
    parser.add_argument(
        "--kv-storage",
        choices=("fp32", "q4_gs32_zpf16", "q4_1"),
        help="The off-graph KV storage of the full-attention layers (the "
        "windowed layers stay unquantized); the worker's default otherwise, "
        "unquantized on MLX and native and the program's own on CUDA, which "
        "refuses any other. Native takes fp32 (unquantized) or q4_1; its "
        "unquantized layers and the DFlash draft store --native-kv-dtype.",
    )
    parser.add_argument(
        "--kv-quant-impl",
        choices=("auto", "emulated"),
        help="Keep quantized KV layers compressed (auto, the worker's default) "
        "or store their values unpacked (emulated, MLX; native offers q4_1 "
        "packed only and refuses emulated with it).",
    )
    parser.add_argument(
        "--native-kv-dtype",
        choices=("auto", "fp32", "fp16"),
        help="--backend native: the KV cache storage; auto, the default, is "
        "fp16 on a GPU and fp32 on the CPU. An explicit fp32 on a GPU stores "
        "F32, which flash attention reads as F16: twice the memory, the same "
        "output.",
    )
    parser.add_argument(
        "--native-cpu-threads",
        type=int,
        help="--backend native: ggml CPU threads; 0 keeps ggml's default.",
    )
    _add_vision_arguments(parser)
    parser.add_argument("--dflash", action="store_true")
    parser.add_argument(
        "--dflash-n-draft",
        type=int,
        default=0,
        help="Draft proposals per round; 0 uses the exported maximum minus one, "
        "or a native draft's block size minus one.",
    )
    parser.add_argument(
        "--dflash-draft",
        metavar="PATH",
        help="--backend native: the DFlash or DFlash2 draft .ptn exported for "
        "--model-path; required with --dflash.",
    )
    parser.add_argument(
        "--dflash-on-cpu",
        action="store_true",
        help="--backend native: allow --dflash on the CPU device, where "
        "drafting can be slower than decoding alone.",
    )
    parser.add_argument(
        "--dflash-max-verify-rows",
        type=int,
        metavar="ROWS",
        help="--backend native: rows every DFlash session of a step verifies "
        "together, each drafting at most its share less one; 0: no limit.",
    )
    parser.add_argument(
        "--dflash-stats",
        action="store_true",
        help="--backend native, diagnostic only: for each DFlash generation that "
        "produces output, the worker prints its draft tokens proposed and "
        "accepted, its verify steps and the running totals to stderr, at the "
        "session's next generation or close.",
    )
    parser.add_argument("--model-id", default="muse_glimmer")
    parser.add_argument("--max-context", type=int, required=True)
    add_default_max_tokens_argument(parser)
    parser.add_argument("--max-sessions", type=int, default=4)
    parser.add_argument(
        "--kv-column-compaction-delay-ms",
        type=int,
        help="CUDA batched-sequence KV compaction quiet interval (worker default: "
        "500 ms); -1 disables it, 0 allows the next idle check. Regrowing KV "
        "can copy history and recapture CUDA graphs.",
    )
    parser.add_argument(
        "--evict-idle-sessions",
        action="store_true",
        help="Evict least recently used idle sessions when logical session slots are exhausted; "
        "clients must send complete history.",
    )
    parser.add_argument("--max-decode-sequences", type=int, default=4)
    parser.add_argument("--max-inflight-requests", type=int, default=4)
    parser.add_argument(
        "--max-queued-requests",
        type=int,
        help="Waiting HTTP chat requests; defaults to --max-inflight-requests. "
        "Use 0 to reject excess requests immediately.",
    )
    parser.add_argument(
        "--prefix-cache-entries",
        type=int,
        default=0,
        help="Opt-in prefix reuse for new sessions and prompt replacements; "
        "requires batching executor cache-clone support.",
    )
    parser.add_argument(
        "--prefix-capture-slots",
        type=int,
        default=0,
        help="Transient capture rows; 0 (default): size from session/request limits",
    )
    parser.add_argument(
        "--max-vision-patches",
        type=int,
        default=None,
        help="Vision patch cap, at most the model's limit (default or 0: that limit)",
    )
    parser.add_argument(
        "--prefix-checkpoint-prompt-end",
        choices=("initial", "every"),
        default="initial",
        help="Prompt ends to capture, best effort: initial (requests that create a session) or every (every request)",
    )
    parser.add_argument(
        "--prefix-checkpoint-interval",
        type=int,
        default=0,
        help="Periodic checkpoint interval in tokens; 0 disables periodic capture.",
    )
    parser.add_argument(
        "--upload-timeout",
        type=float,
        default=60.0,
        help="Seconds to receive a complete HTTP chat body (default: 60). "
        "Does not limit queue wait or generation.",
    )
    parser.add_argument("--max-image-bytes", type=int, default=_MAX_IMAGE_BYTES)
    parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=_MAX_REQUEST_BYTES,
        help="Maximum bytes per HTTP chat body (413 if exceeded) and per worker "
        "input JSONL frame (including base64 image data and the trailing newline).",
    )
    parser.add_argument("--bos-id", type=int, default=200000)
    parser.add_argument("--eos-id", type=int, default=200001)
    parser.add_argument("--tool-parser", choices=("atem", "none"), default="none")
    parser.add_argument(
        "--constrain-atem",
        action="store_true",
        help="Constrain Glimmer auto-tool turns with the native selective grammar worker. "
        "Requires --tool-parser atem and a stock ATEM template.",
    )
    legacy._add_template_arguments(parser)
    add_template_config_arguments(parser)
    parser.add_argument(
        "--streaming-preflight-timeout",
        type=_parse_preflight_timeout,
        default=None,
        help="Seconds to wait for first output (including prefill); none waits indefinitely. "
        "Later errors are SSE events.",
    )
    parser.add_argument(
        "--api-dialect",
        choices=("openai", "openrouter"),
        default="openai",
        help="OpenRouter clients require usage on the finish chunk; OpenAI uses "
        "a separate usage-only chunk. OpenRouter also selects "
        "context-overflow error metadata.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.constrain_atem and args.tool_parser != "atem":
        parser.error("--constrain-atem requires --tool-parser atem")
    _validate_limits(
        parser,
        args,
        prefix_capture_slots=args.prefix_capture_slots,
        prefix_checkpoint_prompt_end=args.prefix_checkpoint_prompt_end,
    )
    if not math.isfinite(args.upload_timeout) or args.upload_timeout <= 0:
        parser.error("--upload-timeout must be finite and positive")
    if args.max_queued_requests is None:
        args.max_queued_requests = args.max_inflight_requests
    elif not 0 <= args.max_queued_requests <= _INT32_MAX:
        parser.error(f"--max-queued-requests must be between 0 and {_INT32_MAX}")
    if not 0 <= args.dflash_n_draft < _INT32_MAX:
        parser.error("--dflash-n-draft must be nonnegative and below INT32_MAX")
    if args.dflash_n_draft and not args.dflash:
        parser.error("--dflash-n-draft requires --dflash")
    _validate_native_dflash(parser, args)
    args.max_vision_patches = args.max_vision_patches or None
    if args.max_vision_patches is not None and not (
        4 <= args.max_vision_patches <= _INT32_MAX
    ):
        parser.error(f"--max-vision-patches must be 0 or between 4 and {_INT32_MAX}")
    if args.max_context <= 1:
        parser.error("--max-context must be greater than 1")
    _validate_image_byte_limits(parser, args)
    if not (0 <= args.bos_id <= _UINT64_MAX and 0 <= args.eos_id <= _UINT64_MAX):
        parser.error("BOS and EOS IDs must be uint64 values")
    if 4 * ((args.max_image_bytes + 2) // 3) + 1024 > args.max_request_bytes:
        parser.error("--max-request-bytes must fit the base64 image plus JSON framing")
    _validate_vision_flags(parser, args)
    _validate_backend(parser, args)
    _validate_paths(parser, args)
    _validate_atem_tokenizer(parser, args)
    _check_vision_provenance(parser, args)
    return args


def _validate_atem_tokenizer(parser, args):
    if not args.constrain_atem:
        return
    worker_tokenizer = Path(args.tokenizer_path)
    if worker_tokenizer.is_dir():
        worker_tokenizer /= "tokenizer.json"
    hf_tokenizer = Path(args.hf_tokenizer).expanduser() / "tokenizer.json"
    if not hf_tokenizer.is_file() or not (
        worker_tokenizer.samefile(hf_tokenizer)
        or filecmp.cmp(worker_tokenizer, hf_tokenizer, shallow=False)
    ):
        parser.error(
            "--constrain-atem requires the same local tokenizer.json for the worker and HF template"
        )


def _validate_image_byte_limits(parser, args):
    for name, maximum in (
        ("max_image_bytes", _MAX_IMAGE_BYTES),
        ("max_request_bytes", _MAX_REQUEST_BYTES),
    ):
        if not 1 <= getattr(args, name) <= maximum:
            parser.error(f"--{name.replace('_', '-')} must be between 1 and {maximum}")


def _ptn_metadata(path: Path) -> dict:
    """A PTN's metadata.json, read from its zip directory without hashing; empty
    for a PTN without one, which the worker loads too."""
    try:
        with ZipFile(path) as package:
            if "metadata.json" not in package.namelist():
                return {}
            item = package.getinfo("metadata.json")
            if item.file_size > _MAX_PTN_METADATA_BYTES:
                raise ValueError(f"{path}: PTN metadata exceeds 64 MiB")
            value = json.loads(package.read(item))
    except (BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: not a PTN or invalid PTN metadata") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path}: PTN metadata must be an object")
    return value


def _source(metadata: dict, keys: tuple[str, ...]) -> tuple[str, ...] | None:
    values = tuple(metadata.get(key) for key in keys)
    if all(isinstance(value, str) and value for value in values):
        return values
    return None


def _describe(keys: tuple[str, ...], values: tuple[str, ...]) -> str:
    return " ".join(f"{key}={value}" for key, value in zip(keys, values))


def _check_vision_provenance(parser, args):
    """Refuses a vision PTN whose recorded source differs from the base's; a
    source either PTN does not record is not compared."""
    if args.native_vision_ptn is None:
        return
    try:
        base = _ptn_metadata(Path(args.model_path))
        vision = _ptn_metadata(Path(args.native_vision_ptn))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for keys, warn in _SOURCE_KEYS:
        base_source, vision_source = _source(base, keys), _source(vision, keys)
        if base_source is None or vision_source is None:
            if not warn:
                continue
            logger.warning(
                "Not comparing the Hub source of the vision PTN and the base: "
                "%s records no %s",
                "the base PTN" if base_source is None else "the vision PTN",
                "/".join(keys),
            )
        elif base_source != vision_source:
            parser.error(
                f"the base PTN ({_describe(keys, base_source)}) and the vision PTN "
                f"({_describe(keys, vision_source)}) come from different models: "
                "export the base and the vision PTN from the same model config and "
                "revision (any edit to config.json between the two exports changes "
                "its digest)"
            )


def _validate_vision_flags(parser, args):
    if args.native_vision_ptn is not None:
        if args.backend != "native":
            parser.error("Native vision options require --backend native")
        if (
            args.max_vision_patches is not None
            and args.max_vision_patches < _MIN_VISION_PATCHES
        ):
            parser.error(f"Native vision needs at least {_MIN_VISION_PATCHES} patches")


def _validate_native_dflash(parser, args):
    native_dflash = (
        args.dflash_draft is not None
        or args.dflash_on_cpu
        or args.dflash_max_verify_rows is not None
        or args.dflash_stats
    )
    if native_dflash and not args.dflash:
        parser.error(
            "--dflash-draft, --dflash-on-cpu, --dflash-max-verify-rows and "
            "--dflash-stats require --dflash"
        )
    if (
        args.dflash_max_verify_rows is not None
        and not 0 <= args.dflash_max_verify_rows < _INT32_MAX
    ):
        parser.error("--dflash-max-verify-rows must be nonnegative and below INT32_MAX")


def _validate_kv_column_compaction_delay(parser, args):
    delay = args.kv_column_compaction_delay_ms
    if delay is None:
        return
    if args.backend != "cuda":
        parser.error("--kv-column-compaction-delay-ms requires --backend cuda")
    if not -1 <= delay <= _INT64_MAX:
        parser.error(
            "--kv-column-compaction-delay-ms must be -1 or a nonnegative int64"
        )


def _validate_backend(parser, args):
    _validate_kv_column_compaction_delay(parser, args)
    native_options = (args.native_device, args.native_kv_dtype, args.native_cpu_threads)
    if args.backend != "native" and any(o is not None for o in native_options):
        parser.error(
            "--native-device, --native-kv-dtype and --native-cpu-threads need "
            "--backend native"
        )
    if args.backend != "native" and (
        args.dflash_draft is not None
        or args.dflash_on_cpu
        or args.dflash_max_verify_rows is not None
        or args.dflash_stats
    ):
        parser.error(
            "--dflash-draft, --dflash-on-cpu, --dflash-max-verify-rows and "
            "--dflash-stats need --backend native; the "
            f"{args.backend} program carries its own draft"
        )
    if args.backend == "native":
        _validate_native_kv(parser, args)
        if args.native_cpu_threads is not None and args.native_cpu_threads < 0:
            parser.error("--native-cpu-threads must be nonnegative")
        if args.dflash and args.dflash_draft is None:
            parser.error("--backend native --dflash requires --dflash-draft")
        if args.pos_embed_path is not None:
            parser.error("--backend native does not use --pos-embed-path")
        if args.data_path is not None:
            parser.error(
                "--backend native reads its weights from the .ptn; omit --data-path"
            )
        return
    if args.backend != "cuda":
        return
    if args.data_path is None:
        parser.error("--backend cuda requires --data-path (aoti_cuda_blob.ptd)")


def _validate_native_kv(parser, args):
    if args.kv_storage == "q4_gs32_zpf16":
        parser.error(
            "--backend native takes --kv-storage fp32 (unquantized: F16 on a GPU "
            "and FP32 on the CPU by default, per --native-kv-dtype) or q4_1"
        )
    if args.kv_storage == "q4_1" and args.kv_quant_impl == "emulated":
        parser.error("--backend native offers --kv-storage q4_1 packed only")


def _validate_paths(parser, args):
    args.worker_bin = os.path.expanduser(args.worker_bin)
    if shutil.which(args.worker_bin) is None:
        parser.error("--worker-bin must name an executable file or command on PATH")
    for name in (
        "model_path",
        "data_path",
        "tokenizer_path",
        "pos_embed_path",
        "dflash_draft",
        "native_vision_ptn",
    ):
        value = getattr(args, name)
        if value is None:
            continue
        path = Path(value).expanduser()
        # Preserve HF tokenizer configuration, including EOS metadata, when present.
        if (
            name == "tokenizer_path"
            and path.name == "tokenizer.json"
            and path.is_file()
            and path.with_name("tokenizer_config.json").is_file()
        ):
            path = path.parent
        if name == "tokenizer_path" and path.is_dir():
            if not (path / "tokenizer.json").is_file():
                parser.error("tokenizer directory must contain tokenizer.json")
        elif not path.is_file():
            parser.error(f"--{name.replace('_', '-')} must name an existing file")
        setattr(args, name, str(path))


def _worker_command(args):
    command = [args.worker_bin]
    for flag, value in (
        ("pte", args.model_path),
        ("tokenizer", args.tokenizer_path),
        ("backend", args.backend),
        ("enable_atem_grammar", "true" if args.constrain_atem else None),
        ("dflash", str(args.dflash).lower()),
        ("dflash_n_draft", args.dflash_n_draft),
        ("max_sessions", args.max_sessions),
        ("kv_column_compaction_delay_ms", args.kv_column_compaction_delay_ms),
        ("max_session_tokens", args.max_context),
        ("max_decode_sequences", args.max_decode_sequences),
        ("max_inflight_requests", args.max_inflight_requests),
        ("prefix_cache_entries", args.prefix_cache_entries),
        (
            "prefix_capture_slots",
            args.prefix_capture_slots if args.prefix_cache_entries else None,
        ),
        ("prefix_checkpoint_interval", args.prefix_checkpoint_interval or None),
        (
            "prefix_checkpoint_prompt_end",
            "every" if args.prefix_checkpoint_prompt_end == "every" else None,
        ),
        ("max_vision_patches", args.max_vision_patches),
        ("max_image_bytes", args.max_image_bytes),
        ("max_input_frame_bytes", args.max_request_bytes),
        ("bos_id", args.bos_id),
        ("eos_id", args.eos_id),
        ("data_path", args.data_path),
        ("pos_embed_path", args.pos_embed_path),
        ("kv_storage", args.kv_storage),
        ("kv_quant_impl", args.kv_quant_impl),
        ("native_device", args.native_device),
        ("native_kv_dtype", args.native_kv_dtype),
        ("native_vision_ptn", getattr(args, "native_vision_ptn", None)),
        ("native_cpu_threads", args.native_cpu_threads),
        ("dflash_draft", args.dflash_draft),
        ("dflash_on_cpu", "true" if args.dflash_on_cpu else None),
        ("dflash_max_verify_rows", args.dflash_max_verify_rows),
        ("dflash_stats", "true" if args.dflash_stats else None),
    ):
        if value is not None:
            # gflags requires '=' to pass false for boolean flags.
            command.append(f"--{flag}={value}")
    return command


def build_app_from_args(args):
    template = ChatTemplate(
        args.hf_tokenizer,
        assistant_header=legacy._ASSISTANT_HEADER,
        preserve_tool_names=args.preserve_tool_names,
        reasoning_efforts=args.reasoning_efforts,
        strip_rendered_bos=True,
        append_generation_prompt_after_tool_response=True,
        **template_config_kwargs(args),
    )
    template.generation_preamble()

    @asynccontextmanager
    async def serving_factory():
        async with capture_worker_logs() as stderr:
            worker = await spawn_multiplexed_worker(
                _worker_command(args),
                negotiate_extension=GlimmerWireExtension.from_ready,
                stderr=stderr,
                max_request_bytes=args.max_request_bytes,
                max_message_bytes=_MAX_MESSAGE_BYTES,
            )
            runtime = None
            try:
                runtime = SessionRuntime(worker)
                yield legacy.MuseGlimmerServingChat(
                    runtime,
                    template,
                    args.model_id,
                    max_context=args.max_context,
                    default_max_tokens=args.default_max_tokens,
                    evict_idle_sessions=args.evict_idle_sessions,
                    streaming_preflight_timeout=args.streaming_preflight_timeout,
                    api_dialect=args.api_dialect,
                    max_image_bytes=args.max_image_bytes,
                    max_images=1 if getattr(args, "native_vision_ptn", None) else 8,
                    allow_video=worker.supports_video,
                    constrain_atem=args.constrain_atem,
                    tool_detector_cls=legacy._tool_detector(args.tool_parser),
                    prompt_token_offset=1,
                    content_filter_specials=legacy._MUSE_GLIMMER_HEADER_SPECIALS,
                    reasoning_extractor=legacy._extract_muse_glimmer_reasoning,
                    streaming_parser_factory=MuseGlimmerStreamParser,
                    tool_reasoning_parser_factory=MuseGlimmerToolReasoningParser,
                    reasoning_token_counter=template.count_reasoning_tokens,
                )
            finally:
                if runtime is None:
                    await SessionRuntime._finish_cleanup(
                        asyncio.create_task(worker.close())
                    )
                else:
                    await runtime.aclose_worker()

    host = f"[{args.host}]" if ":" in args.host else args.host
    app = build_app(
        None,
        args.model_id,
        serving_factory=serving_factory,
        model_path=args.model_path,
        max_context=args.max_context,
        max_concurrent_requests=args.max_inflight_requests,
        hud=True,
        listen_address=f"http://{host}:{args.port}",
    )
    app.add_middleware(
        ChatAdmission,
        active=args.max_inflight_requests,
        queued=args.max_queued_requests,
        max_bytes=args.max_request_bytes,
        upload_timeout=args.upload_timeout,
    )
    return app


def main(argv=None):
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import uvicorn

    uvicorn.run(build_app_from_args(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
