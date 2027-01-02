# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Launch the batching-backed OpenAI server with one multiplexed worker."""

import argparse
import asyncio
import logging
import math
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from .chat_template import (
    add_template_config_arguments,
    ChatTemplate,
    template_config_kwargs,
)
from .hud.worker_logs import capture_worker_logs
from .multiplexed_worker_client import spawn_multiplexed_worker
from .server import build_app
from .serving_chat import add_default_max_tokens_argument, ServingChat
from .session_runtime import SessionRuntime
from .tool_parsers import HermesDetector

_MAX_INT32 = (1 << 31) - 1


def _parse_preflight_timeout(value):
    if value == "none":
        return None
    try:
        timeout = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected a nonnegative number or none"
        ) from error
    if not math.isfinite(timeout) or timeout < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number or none")
    return timeout


def _validate_limits(
    parser,
    args,
    *,
    prefix_capture_slots=0,
    prefix_checkpoint_prompt_end="initial",
    prefix_prompt_end_retention="all",
) -> int:
    for flag, value, minimum in (
        ("--max-context", args.max_context, 1),
        ("--max-sessions", args.max_sessions, 1),
        ("--max-decode-sequences", args.max_decode_sequences, 1),
        ("--max-inflight-requests", args.max_inflight_requests, 1),
        ("--prefix-cache-entries", args.prefix_cache_entries, 0),
        ("--prefix-checkpoint-interval", args.prefix_checkpoint_interval, 0),
        ("--prefix-capture-slots", prefix_capture_slots, 0),
    ):
        if not minimum <= value <= _MAX_INT32:
            parser.error(f"{flag} must be between {minimum} and {_MAX_INT32}")
    every_prompt_end = prefix_checkpoint_prompt_end == "every"
    bounded_retention = prefix_prompt_end_retention != "all"
    if every_prompt_end and args.prefix_checkpoint_interval:
        parser.error(
            "--prefix-checkpoint-prompt-end every cannot be combined with "
            "--prefix-checkpoint-interval"
        )
    if bounded_retention and not every_prompt_end:
        parser.error(
            f"--prefix-prompt-end-retention {prefix_prompt_end_retention} requires "
            "--prefix-checkpoint-prompt-end every"
        )
    if bounded_retention and args.prefix_checkpoint_interval:
        parser.error(
            f"--prefix-prompt-end-retention {prefix_prompt_end_retention} cannot "
            "be combined with --prefix-checkpoint-interval"
        )
    if (
        args.prefix_checkpoint_interval or every_prompt_end or bounded_retention
    ) and not args.prefix_cache_entries:
        if every_prompt_end:
            flag = "--prefix-checkpoint-prompt-end every"
        elif bounded_retention:
            flag = f"--prefix-prompt-end-retention {prefix_prompt_end_retention}"
        else:
            flag = "--prefix-checkpoint-interval"
        parser.error(f"{flag} requires --prefix-cache-entries > 0")
    # Mirrors ServingRuntimeConfig::resolved_prefix_captures for row validation.
    if prefix_capture_slots == 0:
        prefix_capture_slots = min(args.max_sessions, args.max_inflight_requests)
        if args.prefix_checkpoint_interval:
            prefix_capture_slots = min(prefix_capture_slots, 2)
    if not args.prefix_cache_entries:
        prefix_capture_slots = 0
    physical_sessions = (
        args.max_sessions + args.prefix_cache_entries + prefix_capture_slots
    )
    if physical_sessions > _MAX_INT32:
        parser.error("session and prefix-cache capacity exceeds the row limit")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return prefix_capture_slots


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker-bin", required=True, help="Multiplexed worker executable"
    )
    parser.add_argument(
        "--model-path", required=True, help="Packed off-graph-cache PTE"
    )
    parser.add_argument(
        "--tokenizer-path", required=True, help="Tokenizer file or HF directory"
    )
    parser.add_argument(
        "--hf-tokenizer",
        help="HF chat-template source; defaults to the tokenizer directory",
    )
    add_template_config_arguments(parser)
    add_default_max_tokens_argument(parser)
    parser.add_argument("--model-id", default="executorch")
    parser.add_argument(
        "--assistant-header",
        default="<|im_start|>assistant\n",
        help="Exact assistant generation header, including trailing whitespace",
    )
    parser.add_argument(
        "--max-context",
        type=int,
        required=True,
        help="Context limit for sessions and HTTP validation",
    )
    parser.add_argument("--max-sessions", type=int, default=16)
    parser.add_argument("--max-decode-sequences", type=int, default=8)
    parser.add_argument("--max-inflight-requests", type=int, default=64)
    parser.add_argument("--prefix-cache-entries", type=int, default=0)
    parser.add_argument(
        "--prefix-checkpoint-prompt-end",
        choices=("initial", "every"),
        default="initial",
        help="Prompt ends to capture, best effort: initial (requests that create a session) or every (every request)",
    )
    parser.add_argument(
        "--prefix-prompt-end-retention",
        choices=("all", "newest", "initial-and-newest"),
        default="all",
        help="Per-session prompt-end retention: all (global LRU), newest, or initial-and-newest",
    )
    parser.add_argument(
        "--prefix-capture-slots",
        type=int,
        default=0,
        help="Transient capture rows; 0 (default): size from session/request limits",
    )
    parser.add_argument(
        "--prefix-checkpoint-interval",
        type=int,
        default=0,
        help="Periodic checkpoint interval in tokens; 0 disables periodic capture.",
    )
    parser.add_argument(
        "--api-dialect", choices=("openai", "openrouter"), default="openai"
    )
    parser.add_argument(
        "--streaming-preflight-timeout",
        type=_parse_preflight_timeout,
        default=None,
        help="Seconds to wait for first output (including prefill) before SSE headers; none waits indefinitely.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    _validate_limits(
        parser,
        args,
        prefix_capture_slots=args.prefix_capture_slots,
        prefix_checkpoint_prompt_end=args.prefix_checkpoint_prompt_end,
        prefix_prompt_end_retention=args.prefix_prompt_end_retention,
    )

    args.worker_bin = os.path.expanduser(args.worker_bin)
    if shutil.which(args.worker_bin) is None:
        parser.error("--worker-bin must name an executable file or command on PATH")
    args.model_path = str(Path(args.model_path).expanduser())
    if not Path(args.model_path).is_file():
        parser.error("--model-path must name an existing file")

    tokenizer = Path(args.tokenizer_path).expanduser()
    # File-only HF loading skips tokenizer_config.json, including its EOS token.
    if (
        tokenizer.name == "tokenizer.json"
        and tokenizer.is_file()
        and tokenizer.with_name("tokenizer_config.json").is_file()
    ):
        tokenizer = tokenizer.parent
    if tokenizer.is_dir():
        if not (tokenizer / "tokenizer.json").is_file():
            parser.error("--tokenizer-path directory must contain tokenizer.json")
        if args.hf_tokenizer is None:
            args.hf_tokenizer = str(tokenizer)
    elif not tokenizer.is_file():
        parser.error("--tokenizer-path must name an existing file or HF directory")
    args.tokenizer_path = str(tokenizer)
    if not args.hf_tokenizer:
        parser.error("--hf-tokenizer is required when --tokenizer-path is a file")
    return args


def main(argv=None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    import uvicorn

    template = ChatTemplate(
        hf_tokenizer_path=args.hf_tokenizer,
        assistant_header=args.assistant_header,
        **template_config_kwargs(args),
    )
    template.generation_preamble()

    @asynccontextmanager
    async def serving_factory():
        async with capture_worker_logs() as stderr:
            worker = await spawn_multiplexed_worker(
                [
                    args.worker_bin,
                    "--pte",
                    args.model_path,
                    "--tokenizer",
                    args.tokenizer_path,
                    "--max_sessions",
                    str(args.max_sessions),
                    "--max_session_tokens",
                    str(args.max_context),
                    "--max_decode_sequences",
                    str(args.max_decode_sequences),
                    "--max_inflight_requests",
                    str(args.max_inflight_requests),
                    "--prefix_cache_entries",
                    str(args.prefix_cache_entries),
                ]
                + (
                    ["--prefix_capture_slots", str(args.prefix_capture_slots)]
                    if args.prefix_cache_entries
                    else []
                )
                + (
                    [
                        "--prefix_checkpoint_interval",
                        str(args.prefix_checkpoint_interval),
                    ]
                    if args.prefix_checkpoint_interval
                    else []
                )
                + (
                    ["--prefix_checkpoint_prompt_end", "every"]
                    if args.prefix_checkpoint_prompt_end == "every"
                    else []
                )
                + (
                    [
                        "--prefix_prompt_end_retention",
                        args.prefix_prompt_end_retention,
                    ]
                    if args.prefix_prompt_end_retention != "all"
                    else []
                ),
                stderr=stderr,
            )
            runtime = None
            try:
                runtime = SessionRuntime(worker)
                yield ServingChat(
                    runtime,
                    template,
                    args.model_id,
                    max_context=args.max_context,
                    default_max_tokens=args.default_max_tokens,
                    tool_detector_cls=HermesDetector,
                    api_dialect=args.api_dialect,
                    streaming_preflight_timeout=args.streaming_preflight_timeout,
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
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
