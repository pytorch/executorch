# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""OpenAI-compatible HTTP server for Muse Glimmer.

The Python control plane drives ``muse_glimmer_worker`` over JSONL.
"""

import argparse
import base64
import json
import logging
import os
import uuid
from pathlib import Path

from executorch.examples.llm_server.python.chat_template import (
    add_template_config_arguments,
    template_config_kwargs,
)
from executorch.examples.llm_server.python.errors import APIError, ContextLengthExceeded
from executorch.examples.llm_server.python.hud.metrics import Turn
from executorch.examples.llm_server.python.protocol import (
    ChatCompletionRequest,
    ChatMessage,
)
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.serving_chat import (
    add_default_max_tokens_argument,
    ServingChat,
    ToolContext,
)
from executorch.examples.llm_server.python.session_runtime import (
    PromptInput,
    SessionRuntime,
)
from executorch.examples.llm_server.python.worker_client import spawn_worker
from executorch.examples.models.muse_glimmer.serving.chat_template import (
    MuseGlimmerChatTemplate as ChatTemplate,
    order_repeated_tool_results,
    REASONING_EFFORTS,
    resolve_tool_result_names,
)
from executorch.examples.models.muse_glimmer.serving.framing import (
    ASSISTANT_HEADER as _ASSISTANT_HEADER,
    body_spans,
    clean_body,
    CONTROLS,
    HEADER_RE,
    recipient_bodies,
    wire_tool_name,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers import (
    AtemToolCallDetector,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.atem import (
    parameter_value_spans,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (
    ToolOutputBudget,
    ToolOutputError,
    ToolSchema,
)

logger = logging.getLogger(__name__)

# The template ends at this prefix; the model emits the recipient and message
# delimiter.
_DEFAULT_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_IMAGE_ERROR_CODE = "invalid_image"

# Harmony messages may recur within one assistant turn. The framing parser
# handles their delimiters without interpreting quoted headers inside a body.
_MUSE_GLIMMER_HEADER_SPECIALS = set(CONTROLS)


def _extract_muse_glimmer_reasoning(text: str) -> tuple[str | None, str]:
    """Split a Harmony turn into private `to=self` bodies and visible messages.

    Nonempty thinking bodies retain their whitespace and are joined with a
    newline without adding channel framing. Stray controls are removed while
    quoted headers remain literal text. Warm resume compares supplied reasoning
    against the returned text before splicing stored generated token ids, preserving the original
    channel framing for unchanged echoes or omitted/null reasoning.
    """
    protected = parameter_value_spans(text)
    bodies = list(recipient_bodies(text, protected))
    matches = [header for header, _, _ in bodies]
    if not matches:
        return None, "".join(
            text[a:b] for a, b in body_spans(text, protected_spans=protected)
        )

    reasoning: list[str] = []
    visible: list[str] = []
    prefix = clean_body(text[: matches[0].start()]).strip()
    if prefix:
        visible.append(prefix)

    for match, start, end in bodies:
        body = "".join(text[a:b] for a, b in body_spans(text, start, end, protected))
        if not body.strip():
            continue
        if match.group(1) == "self":
            reasoning.append(body)
        else:
            visible.append(body.strip())

    return "\n".join(reasoning) or None, "\n\n".join(visible)


def _muse_glimmer_visible_spans(text: str) -> list[tuple[int, int]]:
    """The raw spans `_extract_muse_glimmer_reasoning` takes the visible
    content from: text before the first header and every non-`self` body."""
    protected = parameter_value_spans(text)
    bodies = list(recipient_bodies(text, protected))
    if not bodies:
        return list(body_spans(text, protected_spans=protected))
    spans = list(body_spans(text, 0, bodies[0][0].start(), protected))
    for match, start, end in bodies:
        if match.group(1) != "self":
            spans.extend(body_spans(text, start, end, protected))
    return spans


def _repo_root() -> Path:
    starts = [Path(__file__).resolve(), Path(__file__).absolute(), Path.cwd().resolve()]
    seen: set[Path] = set()
    for start in starts:
        cur = start if start.is_dir() else start.parent
        for path in (cur, *cur.parents):
            if path in seen:
                continue
            seen.add(path)
            if (path / "CMakeLists.txt").exists() and (
                path / "examples" / "models" / "muse-glimmer"
            ).is_dir():
                return path
    raise RuntimeError(
        "Could not locate the ExecuTorch source checkout; pass --worker-bin "
        "explicitly."
    )


def _default_worker_bin() -> str:
    return str(
        _repo_root()
        / "cmake-out"
        / "examples"
        / "models"
        / "muse-glimmer"
        / "muse_glimmer_worker"
    )


def _invalid_image(message: str) -> APIError:
    return APIError(400, message, "invalid_request_error", _IMAGE_ERROR_CODE)


def _inline_image(part: dict, remaining: int, max_image_bytes: int) -> tuple[dict, int]:
    if set(part) != {"type", "image_url"} or part["type"] != "image_url":
        raise _invalid_image("image_url parts must contain only type and image_url.")
    image_url = part["image_url"]
    if not isinstance(image_url, dict) or set(image_url) != {"url"}:
        raise _invalid_image("image_url must be an object containing only url.")
    url = image_url["url"]
    if not isinstance(url, str):
        raise _invalid_image("image_url.url must be a data URL string.")
    for mime_type in ("image/jpeg", "image/png"):
        prefix = f"data:{mime_type};base64,"
        if url.startswith(prefix):
            break
    else:
        raise _invalid_image("image_url.url must be a base64 JPEG or PNG data URL.")

    length = len(url) - len(prefix)
    if not length:
        raise _invalid_image("Image data must not be empty.")
    if length % 4 or url.endswith("==="):
        raise _invalid_image("Image data is not valid base64.")
    # Bound the allocation before copying or decoding a potentially large URL.
    size = length // 4 * 3 - int(url.endswith("=")) - int(url.endswith("=="))
    if size > remaining:
        raise _encoded_media_limit(max_image_bytes, _IMAGE_ERROR_CODE)
    data = url[len(prefix) :]
    try:
        base64.b64decode(data, validate=True)
    except ValueError as error:
        raise _invalid_image("Image data is not valid base64.") from error
    return {"image": {"encoding": "base64", "mime_type": mime_type, "data": data}}, size


def _encoded_media_limit(limit: int, code: str) -> APIError:
    description = f"{limit}-byte limit"
    if limit >= 1024 * 1024:
        description = f"{limit / (1024 * 1024):g} MiB ({limit}-byte limit)"
    return APIError(
        400,
        f"Combined encoded media exceeds the {description}. "
        "Reduce the upload size or remove an attachment.",
        "invalid_request_error",
        code,
        reason="media_encoded_bytes",
    )


def _inline_video(part: dict, remaining: int, max_image_bytes: int) -> tuple[dict, int]:
    video = part.get("video_url")
    url = video.get("url") if isinstance(video, dict) else None
    prefix = "data:video/mp4;base64,"
    if (
        set(part) != {"type", "video_url"}
        or part["type"] != "video_url"
        or not isinstance(video, dict)
        or set(video) != {"url"}
        or not isinstance(url, str)
        or not url.startswith(prefix)
    ):
        raise APIError(
            400,
            "Expected an inline base64 MP4 video_url.",
            "invalid_request_error",
            "invalid_video",
        )
    length = len(url) - len(prefix)
    size = length // 4 * 3 - int(url.endswith("=")) - int(url.endswith("=="))
    if not length or length % 4 or url.endswith("==="):
        raise APIError(
            400, "Invalid video data.", "invalid_request_error", "invalid_video"
        )
    if size > remaining:
        raise _encoded_media_limit(max_image_bytes, "invalid_video")
    data = url[len(prefix) :]
    try:
        base64.b64decode(data, validate=True)
    except ValueError as error:
        raise APIError(
            400,
            "Video data is not valid base64.",
            "invalid_request_error",
            "invalid_video",
        ) from error
    return {
        "video": {"encoding": "base64", "mime_type": "video/mp4", "data": data}
    }, size


def _normalize_image_request(  # noqa: C901
    req: ChatCompletionRequest,
    max_image_bytes: int,
    max_images: int = 1,
    *,
    allow_video: bool = False,
) -> tuple[ChatCompletionRequest, dict[str, dict]]:
    """Flatten content parts for rendering, keeping the original history for replay."""
    messages = req.messages
    images = {}
    image_count = video_count = 0
    remaining = max_image_bytes
    nonce = None
    for i, message in enumerate(req.messages):
        if not isinstance(message.content, list):
            continue
        text_parts = []
        for part in message.content:
            if (
                part.get("type") in ("video", "video_url", "input_video")
                or "video" in part
                or "video_url" in part
                or "input_video" in part
            ):
                if not allow_video:
                    raise APIError(
                        400,
                        "Video input is not supported.",
                        "invalid_request_error",
                        "invalid_value",
                    )
                if video_count >= max_images:
                    raise APIError(
                        400,
                        f"At most {max_images} videos are supported per request.",
                        "invalid_request_error",
                        "invalid_video",
                    )
                video, size = _inline_video(part, remaining, max_image_bytes)
                video_count += 1
                remaining -= size
                if nonce is None:
                    nonce = uuid.uuid4().hex
                marker = f"\x00muse_video_{nonce}_{video_count}\x00"
                images[marker] = video
                text_parts.append(marker)
            elif part.get("type") == "image_url" or "image_url" in part:
                if image_count >= max_images:
                    if max_images == 1:
                        raise _invalid_image(
                            "This conversation already contains an image, and "
                            "this model accepts one image per conversation. "
                            "Remove the earlier image_url part to send a new image."
                        )
                    raise _invalid_image(
                        f"At most {max_images} images are supported per "
                        "conversation. Remove earlier image_url parts to send "
                        "new ones."
                    )
                image, size = _inline_image(part, remaining, max_image_bytes)
                image_count += 1
                remaining -= size
                if nonce is None:
                    nonce = uuid.uuid4().hex
                marker = f"\x00muse_image_{nonce}_{len(images)}\x00"
                images[marker] = image
                text_parts.append(marker)
            elif part.get("type") == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            else:
                raise APIError(
                    400,
                    "Expected a text part with a string or an inline image_url part.",
                    "invalid_request_error",
                    "invalid_value",
                )
        if messages is req.messages:
            messages = messages.copy()
        messages[i] = message.model_copy(update={"content": "".join(text_parts)})

    if messages is req.messages:
        return req, images
    return req.model_copy(update={"messages": messages}), images


class MuseGlimmerServingChat(ServingChat):
    def __init__(
        self,
        *args,
        max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
        max_images: int = 1,
        allow_video: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._max_image_bytes = max_image_bytes
        self._max_images = max_images
        self._allow_video = allow_video
        self._format_tool_name = (
            self._template.format_tool_name
            if isinstance(self._template, ChatTemplate)
            else wire_tool_name
        )
        self._reasoning_efforts = (
            self._template.reasoning_efforts
            if isinstance(self._template, ChatTemplate)
            else REASONING_EFFORTS
        )

    def _preamble_for_parser(self, preamble: str | None) -> str:
        # When an external template already opened a Harmony channel (such as
        # ` to=self<|message|>`), prime buffered and streaming parsers with that
        # exact header so reasoning is not misclassified as visible content.
        if preamble and HEADER_RE.fullmatch(preamble):
            return preamble
        return ""

    def _visible_spans(self, text: str) -> list[tuple[int, int]] | None:
        if self._reasoning_extractor is _extract_muse_glimmer_reasoning:
            return _muse_glimmer_visible_spans(text)
        return super()._visible_spans(text)

    def _content_stop_watch(self, req, preamble):
        if (
            self._reasoning_extractor is not _extract_muse_glimmer_reasoning
            or not self._content_stops_only(req)
        ):
            return super()._content_stop_watch(req, preamble)
        from .stop_watch import MuseGlimmerStopWatch

        def visible_match(text, start, end):
            return (
                self._content_stop_match(text, req, preamble, start, end)[0] is not None
            )

        return MuseGlimmerStopWatch(
            self._request_stops(req), self._preamble_for_parser(preamble), visible_match
        )

    def _visible_content(self, text: str) -> str:
        # The recipient-aware extractor already removed framing. Parsing the
        # resulting bodies again would reinterpret a quoted header at offset 0.
        cut = min(
            (
                text.find(token)
                for token in self._content_specials
                if token not in CONTROLS and token in text
            ),
            default=len(text),
        )
        return text[:cut].strip()

    @staticmethod
    def _with_images(prompt: PromptInput, images: dict[str, dict]) -> PromptInput:
        try:
            return prompt.bind_images(images)
        except ValueError as exc:
            raise _invalid_image(str(exc)) from exc

    def _uses_atem(self) -> bool:
        return self._tool_detector_cls is not None and issubclass(
            self._tool_detector_cls, AtemToolCallDetector
        )

    def _tool_prompt(self, req: ChatCompletionRequest):
        if not req.requires_tool_call:
            return (None if req.tool_choice == "none" else req.tools), None
        if not req.tools:
            raise APIError(
                400,
                "Forced tool_choice requires nonempty tools.",
                "invalid_request_error",
                "invalid_value",
            )
        if req.tool_choice == "required":
            return (
                req.tools,
                "You must call at least one of the provided tools on this turn.",
            )
        for tool in req.tools:
            name = tool["function"]["name"]
            if req.tool_choice == {"type": "function", "function": {"name": name}}:
                wire = self._format_tool_name(name)
                guidance = (
                    f"You must call {json.dumps(wire)} on this turn. "
                    "Do not call any other function."
                )
                # Keep the declaration prefix stable unless the template cannot
                # represent all the names (e.g. both edit and edit.edit).
                try:
                    names = {
                        self._format_tool_name(t["function"]["name"]) for t in req.tools
                    }
                except APIError:
                    return [tool], guidance  # An unselected name cannot be rendered.
                return (req.tools if len(names) == len(req.tools) else [tool]), guidance
        raise APIError(
            400,
            "Named tool_choice must select a declared function by name.",
            "invalid_request_error",
            "invalid_value",
        )

    def _parse_tools(
        self, req, text, finish_reason, raw_text, context, request_stopped
    ):
        if self._uses_atem():
            detector = self._tool_detector_cls()
            parsed = detector.detect_and_parse(
                raw_text,
                context.schemas,
                finish_reason=finish_reason,
                truncated=request_stopped,
            )
            if req.requires_tool_call and not parsed.calls:
                if finish_reason == "length" and not request_stopped:
                    raise ToolOutputError(
                        "Reached the output token limit before a complete tool call. "
                        "Increase max_completion_tokens or max_tokens and try again."
                    )
                raise ToolOutputError("Expected at least one complete tool call")
            if any(
                emitted != self._format_tool_name(resolved)
                for emitted, resolved in getattr(detector, "emitted_names", ())
            ):
                context.skip_replay = True
            parsed.normal_text = self._split_reasoning(parsed.normal_text)[1]
            return parsed
        return super()._parse_tools(
            req, text, finish_reason, raw_text, context, request_stopped
        )

    @staticmethod
    def _validate_reasoning_options(reasoning):
        unsupported = set(reasoning) - {"effort", "enabled", "exclude"}
        if unsupported:
            raise APIError(
                400,
                "Unsupported reasoning keys: " + ", ".join(sorted(unsupported)),
                "invalid_request_error",
                "unsupported_parameter",
            )
        for key in ("enabled", "exclude"):
            if reasoning.get(key) is not None and not isinstance(reasoning[key], bool):
                raise APIError(
                    400,
                    f"reasoning.{key} must be a boolean",
                    "invalid_request_error",
                    "invalid_value",
                )
        if reasoning.get("enabled") is False:
            raise APIError(
                400,
                "Muse does not support disabling reasoning generation",
                "invalid_request_error",
                "unsupported_parameter",
            )

    def _normalize_reasoning(self, req):
        reasoning = req.reasoning or {}
        self._validate_reasoning_options(reasoning)
        # A null alias must not override the template's default.
        kwargs = {
            key: value
            for key, value in (req.chat_template_kwargs or {}).items()
            if value is not None
            or key not in ("reasoning_effort", "reasoning_strength")
        }
        controls = [
            value
            for value in (
                reasoning.get("effort"),
                req.reasoning_effort,
                kwargs.get("reasoning_effort"),
                kwargs.get("reasoning_strength"),
            )
            if value is not None
        ]
        if controls:
            effort = controls[0]
            if any(value != effort for value in controls[1:]):
                raise APIError(
                    400,
                    "Conflicting reasoning effort controls",
                    "invalid_request_error",
                    "invalid_value",
                )
            if effort not in self._reasoning_efforts:
                raise APIError(
                    400,
                    "Muse reasoning effort must be one of "
                    + ", ".join(self._reasoning_efforts),
                    "invalid_request_error",
                    "invalid_value",
                )
            kwargs["reasoning_effort"] = kwargs["reasoning_strength"] = effort
        return req.model_copy(
            update={
                "reasoning": None,
                "reasoning_effort": None,
                "chat_template_kwargs": kwargs,
            }
        )

    async def _create(
        self, req: ChatCompletionRequest, lease, admission, observer: Turn | None = None
    ):
        # The inherited create() owns the transaction around preparation and
        # response cleanup; only image-aware prompt construction differs here.
        req = self._normalize_reasoning(req)
        self._reject_unsupported_params(req, allow_forced_tools=self._uses_atem())
        self._reject_unsupported_images(req)
        template_tools, guidance = self._tool_prompt(req)
        tool_context = ToolContext(replay_guidance=guidance)
        if self._tools_active(req):
            budget = ToolOutputBudget()
            tool_context.schemas = {
                name: ToolSchema(schema, budget=budget)
                for name, schema in self._tool_schemas(req).items()
            }
            # Validate all declarations, but resolve wire names only against the
            # selected tool: both "edit" and "edit.edit" can render as "edit.edit".
            if isinstance(req.tool_choice, dict):
                selected = req.tool_choice["function"]["name"]
                tool_context.schemas = {selected: tool_context.schemas[selected]}
        if req.session_id is not None:
            self._validate_session_id(req.session_id)

        history_req = req
        req, images = _normalize_image_request(
            req,
            self._max_image_bytes,
            self._max_images,
            allow_video=self._allow_video,
        )
        messages = resolve_tool_result_names(req.messages)
        # Keep non-tool indices fixed and reorder before build_prompt_input's sentinel render.
        order_repeated_tool_results(messages, format_name=self._format_tool_name)
        if guidance:
            messages = [*messages, ChatMessage(role="developer", content=guidance)]
        req = req.model_copy(update={"messages": messages})
        template_kwargs = dict(req.chat_template_kwargs or {})
        template_kwargs.pop("return_reasoning", None)
        prompt = self._template.render(
            req.messages, tools=template_tools, template_kwargs=template_kwargs
        )
        prompt_input = self._transcript.build_prompt_input(
            session_id=req.session_id,
            messages=req.messages,
            rendered_prompt=prompt,
            tools=template_tools,
            template_kwargs=template_kwargs,
            history_messages=history_req.messages,
        )
        prompt_input = self._with_images(prompt_input, images)
        count = None
        if self._max_context:
            count = self._count_prompt_tokens(prompt_input)
            if count is not None:
                requested = req.resolved_max_tokens()
                if count >= self._max_context:
                    raise ContextLengthExceeded(count, self._max_context, requested)
                if requested > 0 and count + requested > self._max_context:
                    raise ContextLengthExceeded(count, self._max_context, requested)

        gen_stops = self._generation_stops(req)
        options = self._options(req, gen_stops, count)
        preamble = self._resolve_preamble(
            prompt, req.messages, template_kwargs, template_tools
        )
        return await self._create_response(
            history_req,
            prompt_input,
            options,
            preamble,
            gen_stops,
            lease,
            admission,
            tool_context=tool_context,
            observer=observer,
        )


def _spawn(args):
    env = dict(os.environ)
    conda = os.environ.get("CONDA_PREFIX")
    if conda:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = (
            f"{conda}/lib:{existing}" if existing else f"{conda}/lib"
        )
    worker_bin = args.worker_bin or _default_worker_bin()
    cmd = [
        worker_bin,
        "--model_path",
        args.model_path,
        "--tokenizer_path",
        args.tokenizer_path,
        "--max_sessions",
        str(args.max_sessions),
        f"--warm_resume={'true' if args.warm_resume else 'false'}",
        "--bos_id",
        str(args.bos_id),
        "--eos_id",
        str(args.eos_id),
        "--artifact_mode",
        args.artifact_mode,
        "--dflash_block_length",
        str(args.dflash_block_length),
        "--dflash_n_draft",
        str(args.dflash_n_draft),
        f"--dflash_draft_argmax={'true' if args.dflash_draft_argmax else 'false'}",
        f"--cuda_graph={'true' if args.cuda_graph else 'false'}",
    ]
    if args.data_path:
        cmd += ["--data_path", args.data_path]
    cmd += ["--max_image_bytes", str(args.max_image_bytes)]
    if args.pos_embed_path:
        cmd += ["--pos_embed_path", args.pos_embed_path]
    logger.info("Starting Muse Glimmer worker subprocess (loads the model once).")
    return spawn_worker(cmd, env=env)


def _tool_detector(name: str):
    if name == "none":
        return None
    if name == "atem":
        # The Hugging Face chat template supplies the ATEM tool definitions.
        return AtemToolCallDetector
    raise ValueError(f"unknown tool parser: {name}")


def _reasoning_efforts(value: str) -> tuple[str, ...]:
    efforts = tuple(level.strip() for level in value.split(","))
    if "" in efforts or len(set(efforts)) != len(efforts):
        raise argparse.ArgumentTypeError(
            f"{value!r}: expected distinct comma-separated levels"
        )
    return efforts


def _add_template_arguments(parser):
    parser.add_argument(
        "--preserve-tool-names",
        action="store_true",
        help="Use API tool names verbatim instead of qualifying bare names as name.name.",
    )
    parser.add_argument(
        "--reasoning-efforts",
        type=_reasoning_efforts,
        default=REASONING_EFFORTS,
        metavar="LEVELS",
        help="Comma-separated reasoning effort levels the chat template supports "
        "(default: low,medium,high).",
    )


def build_app_from_args(args):
    template = ChatTemplate(
        args.hf_tokenizer,
        assistant_header=_ASSISTANT_HEADER,
        preserve_tool_names=args.preserve_tool_names,
        reasoning_efforts=args.reasoning_efforts,
        strip_rendered_bos=True,
        append_generation_prompt_after_tool_response=True,
        **template_config_kwargs(args),
    )
    template.generation_preamble()
    worker = _spawn(args)
    runtime = SessionRuntime(worker)
    from .stream_parser import MuseGlimmerToolReasoningParser

    serving = MuseGlimmerServingChat(
        runtime,
        template,
        args.model_id,
        max_context=args.max_context,
        default_max_tokens=args.default_max_tokens,
        max_image_bytes=args.max_image_bytes,
        tool_detector_cls=_tool_detector(args.tool_parser),
        tool_reasoning_parser_factory=MuseGlimmerToolReasoningParser,
        reasoning_token_counter=template.count_reasoning_tokens,
        # The worker prepends the numeric BOS the HF template renders as text and
        # serve.py strips (strip_rendered_bos), so token counts include it.
        prompt_token_offset=1,
        content_filter_specials=_MUSE_GLIMMER_HEADER_SPECIALS,
        reasoning_extractor=_extract_muse_glimmer_reasoning,
    )
    app = build_app(serving, args.model_id)

    @app.on_event("shutdown")
    def _stop_worker():
        runtime.close_worker()

    return app, args.model_id


def main() -> None:
    p = argparse.ArgumentParser(
        description="OpenAI-compatible LLM server for Muse Glimmer"
    )
    p.add_argument("--model-path", required=True, help="Path to the .pte model")
    p.add_argument("--data-path", default=None, help="Path to the delegate blob (.ptd)")
    p.add_argument(
        "--pos-embed-path",
        default=None,
        help="Optional path to precomputed image position embeddings.",
    )
    p.add_argument(
        "--max-image-bytes",
        type=int,
        default=_DEFAULT_MAX_IMAGE_BYTES,
        help="Maximum decoded inline image size forwarded to the worker.",
    )
    p.add_argument(
        "--tokenizer-path",
        required=True,
        help="Path to the Hugging Face tokenizer.json",
    )
    p.add_argument(
        "--hf-tokenizer",
        required=True,
        help="HF tokenizer id/dir for the model's chat template",
    )
    p.add_argument("--model-id", default="muse_glimmer")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Context window; prompts exceeding it are rejected with 400.",
    )
    add_default_max_tokens_argument(p)
    p.add_argument(
        "--num-runners",
        type=int,
        default=1,
        help="Worker processes. 1 only; more would duplicate the weights.",
    )
    p.add_argument(
        "--max-sessions",
        type=int,
        default=1,
        help="Physical sessions the worker can host on one weight load. One slot "
        "is reserved for anonymous requests, so addressable named sessions are "
        "max-sessions - 1.",
    )
    p.add_argument(
        "--warm-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm append-only resume for named sessions when available.",
    )
    _add_template_arguments(p)
    add_template_config_arguments(p)
    p.add_argument(
        "--tool-parser",
        choices=("atem", "none"),
        default="none",
        help="Tool-call format parser to apply to model output. 'atem' parses the "
        "Muse Glimmer `to=NAME<|message|><atem:function_calls>...` format "
        "into OpenAI tool_calls.",
    )
    p.add_argument(
        "--bos-id",
        type=int,
        default=200000,
        help="BOS token id to prepend in the worker. The launcher strips the HF "
        "template's literal BOS before C++ tokenization.",
    )
    p.add_argument("--eos-id", type=int, default=200001)
    p.add_argument(
        "--artifact-mode",
        choices=("auto", "autoregressive", "dflash"),
        default="auto",
        help="Worker artifact mode. Auto detects the exported method contract.",
    )
    p.add_argument(
        "--dflash-block-length",
        type=int,
        default=4,
        help="DFlash block length; zero uses the artifact's exported maximum.",
    )
    p.add_argument(
        "--dflash-n-draft",
        type=int,
        default=3,
        help="DFlash candidates per iteration; zero uses block_length - 1.",
    )
    p.add_argument(
        "--dflash-draft-argmax",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use exact deterministic argmax proposals for stochastic DFlash drafting.",
    )
    p.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture CUDA graphs for supported methods. This disables CUDA "
        "multi-session state rebinding (default: off).",
    )
    p.add_argument(
        "--worker-bin",
        default=None,
        help="Path to muse_glimmer_worker. Defaults to the CMake output path.",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.num_runners != 1:
        p.error("Only 1 worker process is supported; more would duplicate weights.")

    app, _ = build_app_from_args(args)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
