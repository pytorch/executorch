# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export an audio model for ExecuTorch Native."""

import argparse
import filecmp
import json
import logging
import shutil
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from executorch.backends.native.examples.audio import _flow_lm
from executorch.examples.models.phonon import export_phonon as phonon
from executorch.examples.models.phonon.model import Phonon
from executorch.examples.models.pocket_tts import export_pocket_tts as pocket
from executorch.examples.models.pocket_tts.model import load_voice, PocketTTS
from executorch.exir.native import NativeProgramManager
from huggingface_hub import file_exists, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError

logger: logging.Logger = logging.getLogger(__name__)

TTS_OPTIONS = {"quantize", "quantize_group_size"}
FAMILIES = ("phonon", "pocket_tts", "whisper")


def model_family(source: str, family: str | None) -> str:
    if family is not None and family not in FAMILIES:
        raise ValueError(f"Unsupported audio family {family!r}")
    known = {phonon.HF_MODEL: "phonon", pocket.HF_MODEL: "pocket_tts"}
    directory = Path(source)
    candidates = set()
    if source in known and not directory.is_dir():
        candidates.add(known[source])
    else:
        config_path = directory / "config.json"
        if not directory.is_dir():
            if directory.is_absolute() or source.startswith(".") or directory.is_file():
                raise ValueError(f"Expected a checkpoint directory at {source}")
            try:
                config_path = Path(hf_hub_download(source, "config.json"))
            except EntryNotFoundError:
                if family == "pocket_tts" or (
                    family is None and file_exists(source, pocket.CHECKPOINT)
                ):
                    return "pocket_tts"
                raise
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        if not isinstance(config, dict):
            raise ValueError(f"Expected a JSON object in {config_path}")
        model_type = config.get("model_type")
        if model_type is not None:
            if model_type not in FAMILIES:
                raise ValueError(f"Unsupported audio model_type {model_type!r}")
            if family is not None and family != model_type:
                raise ValueError(
                    f"--family {family} conflicts with model_type {model_type!r}"
                )
            return model_type
        if "flow_lm" in config and "mimi" in config:
            candidates.add("phonon")
        if (directory / pocket.CHECKPOINT).is_file():
            candidates.add("pocket_tts")
    if family and (not candidates or family in candidates):
        return family
    if family:
        raise ValueError(
            f"--family {family} conflicts with {source} ({', '.join(sorted(candidates))})"
        )
    if len(candidates) != 1:
        raise ValueError(
            f"Cannot identify a single audio model in {source}; specify --family"
        )
    return candidates.pop()


def export_audio(
    model: str,
    *,
    out_dir: Path | None = None,
    out: Path | None = None,
    family: str | None = None,
    **options,
) -> Path:
    family = model_family(model, family)
    invalid = (
        TTS_OPTIONS & options.keys()
        if family == "whisper"
        else options.keys() - TTS_OPTIONS
    )
    if invalid:
        flags = ", ".join("--" + name.replace("_", "-") for name in sorted(invalid))
        raise ValueError(f"{family} does not accept {flags}")
    if (out_dir is None) == (out is None):
        raise ValueError("Choose one of --out-dir and --out")
    if out is not None and family != "whisper":
        raise ValueError(f"{family} needs --out-dir for its tokenizer and voice")
    if out is not None and out.is_dir():
        raise ValueError(f"Expected an output file at {out}")
    if out_dir is not None and out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"Expected an output directory at {out_dir}")
    destination = out_dir or out
    assert destination is not None
    staging_parent = destination if destination.is_dir() else destination.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=staging_parent.resolve()) as temp:
        stage = Path(temp)
        if out_dir is not None and staging_parent != destination:
            stage = stage / "model"
            stage.mkdir()
        if family == "whisper":
            if out_dir and "dump_dir" in options:
                dump = Path(options["dump_dir"]).resolve()
                if dump.is_relative_to(out_dir.resolve()):
                    options["dump_dir"] = str(
                        stage / dump.relative_to(out_dir.resolve())
                    )
            # Only Whisper needs Transformers.
            whisper = import_module(
                "executorch.backends.native.examples.audio._whisper"
            )
            program = whisper.build_package(
                model, assets_dir=stage if out_dir else None, **options
            )
        else:
            program = _tts_package(family, model, stage, **options)
        package = stage / f"{family}.ptn"
        program.save(str(package))
        if out_dir is None:
            package.replace(destination)
            return destination
        return _publish_directory(package, out_dir)


def _publish_directory(package: Path, destination: Path) -> Path:
    stage = package.parent
    published = destination / package.name
    if not destination.exists():
        stage.replace(destination)
    elif not any(entry != stage for entry in destination.resolve().iterdir()):
        with ExitStack() as rollback:
            for asset in stage.iterdir():
                if asset != package:
                    target = destination / asset.name
                    asset.rename(target)
                    rollback.callback(target.rename, asset)
            package.rename(published)
            rollback.pop_all()
    else:
        _check_reexport_assets(package, destination.resolve())
        package.replace(published)
    return published


def _check_reexport_assets(package: Path, destination: Path) -> None:
    if list(destination.glob("*.ptn")) != [destination / package.name]:
        raise ValueError(f"{destination} already exists; choose a new model directory")
    stage = package.parent
    assets = {
        p.relative_to(stage) for p in stage.rglob("*") if p.is_file() and p != package
    }
    if package.stem == "phonon" and (destination / "tokenizer.json").is_file():
        assets.add(Path("tokenizer.json"))
    if package.stem == "whisper":
        assets.update(
            p.relative_to(destination)
            for p in destination.rglob("*")
            if p.name in {"input_features.bin", "prompt_ids.txt", "expected_ids.txt"}
            and not p.is_relative_to(stage)
            and p.is_file()
        )
    for path in sorted(assets):
        asset, existing = stage / path, destination / path
        if not (
            asset.is_file()
            and existing.is_file()
            and filecmp.cmp(asset, existing, shallow=False)
        ):
            raise ValueError(
                f"{existing} differs; use a new directory for different assets"
            )


def _tts_package(
    family: str, model: str, stage: Path, **options
) -> NativeProgramManager:
    checkpoint = Path(model)
    is_pocket = family == "pocket_tts"
    voice = pocket.VOICE if is_pocket else "default-voice.safetensors"
    if not checkpoint.is_dir():
        source = pocket if is_pocket else phonon
        files = (
            [pocket.CHECKPOINT, "tokenizer.model", voice]
            if is_pocket
            else phonon.CHECKPOINT_FILES
        )
        checkpoint = Path(
            snapshot_download(
                model,
                revision=source.HF_REVISION if model == source.HF_MODEL else None,
                allow_patterns=list(files),
            )
        )
    shutil.copyfile(checkpoint / "tokenizer.model", stage / "tokenizer.model")
    shutil.copyfile(checkpoint / voice, stage / "default-voice.safetensors")
    if is_pocket:
        tts = PocketTTS.from_checkpoint(checkpoint / pocket.CHECKPOINT)
        load_voice(checkpoint / voice, tts.cfg.dim)
    else:
        if (checkpoint / "tokenizer.json").is_file():
            shutil.copyfile(checkpoint / "tokenizer.json", stage / "tokenizer.json")
        tts = Phonon.from_checkpoint(checkpoint / "model.safetensors")
    return _flow_lm.build_package(tts, **options)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face repo ID or local checkpoint directory",
    )
    parser.add_argument(
        "--family",
        choices=FAMILIES,
        help="Select the family for an ambiguous checkpoint",
    )
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out-dir", type=Path, help="Write a runnable model directory")
    output.add_argument(
        "--out", "--output", type=Path, help="Write a standalone Whisper PTN"
    )
    tts = parser.add_argument_group("Phonon and Pocket TTS")
    tts.add_argument(
        "--quantize", choices=("4bit",), help="Quantize FlowLM linear layers"
    )
    tts.add_argument(
        "--quantize-group-size", type=int, help="INT4 weight group size (default: 32)"
    )
    whisper = parser.add_argument_group("Whisper")
    whisper.add_argument(
        "--diagnostics",
        action="store_true",
        help="Report Native operator coverage for each method",
    )
    whisper.add_argument(
        "--random-weights",
        "--random_weights",
        action="store_true",
        help="Use only the model's config, with random weights.",
    )
    whisper.add_argument("--encoder-layers", "--encoder_layers", type=int)
    whisper.add_argument("--decoder-layers", "--decoder_layers", type=int)
    whisper.add_argument(
        "--dump-dir",
        "--dump_dir",
        help="Also write runner test vectors (mel input, prompt, eager ids).",
    )
    whisper.add_argument(
        "--max-new-tokens",
        "--max_new_tokens",
        type=int,
        help="Maximum new test-vector tokens, capped by the decoder context.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        path = export_audio(**vars(args))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    logger.info("Saved %s", path)


if __name__ == "__main__":
    main()
