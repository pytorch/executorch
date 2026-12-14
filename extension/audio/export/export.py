# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export an audio model and its runtime assets."""

from __future__ import annotations

import argparse
import logging
import sys
from importlib import import_module
from operator import attrgetter
from pathlib import Path
from collections.abc import Callable, Iterable
from typing import Literal

import torch
from executorch.exir.native import NativeProgramManager, SampleSet
from executorch.export import ExportRecipe, RecipeType, recipe_registry
from torch import nn

from .adapter import TargetProfile
from .lowering import lower
from .package import publish
from .quantization import (
    QuantPlan,
    RecipeScope,
    Scope,
    QuantScheme,
    quantize as apply_quantization,
)
from .registry import specs
from .source import CheckpointSource, inspect_checkpoint
from .spec import ModelOptions
from .weight_producers import ModuleKind, supported_schemes

logger: logging.Logger = logging.getLogger(__name__)


def _target(
    backend: str | None, recipe: ExportRecipe | RecipeType | None
) -> tuple[TargetProfile, ExportRecipe | None]:
    if backend == "native" and recipe is not None:
        raise ValueError("Native export uses to_native; --recipe requires a PTE target")
    recipe_backend = None
    if isinstance(recipe, RecipeType):
        recipe_backend = recipe.get_backend_name()
        recipe = ExportRecipe.get_recipe(recipe)
    elif recipe is not None and recipe.name:
        matches = [
            b
            for b in recipe_registry.list_backends()
            if any(
                t.value == recipe.name for t in recipe_registry.get_supported_recipes(b)
            )
        ]
        if len(matches) == 1:
            recipe_backend = matches[0]
    if backend and recipe_backend and backend != recipe_backend:
        raise ValueError(
            f"Recipe backend {recipe_backend!r} conflicts with --backend {backend}"
        )
    return (
        TargetProfile.for_backend(
            backend or recipe_backend or ("custom" if recipe else "native")
        ),
        recipe,
    )


def export_audio(
    model: str | Path | nn.Module | CheckpointSource,
    *,
    out_dir: Path,
    family: str | None = None,
    backend: str | None = None,
    export_recipe: ExportRecipe | RecipeType | None = None,
    options: ModelOptions | None = None,
    quant_plan: QuantPlan | None = None,
    scope: Scope = RecipeScope.whole_method,
    quantize: QuantScheme | str | None = None,
    quantize_group_size: int | None = None,
    qembedding: QuantScheme | str | None = None,
    dtype: Literal["fp32", "bf16"] | None = None,
    calibration_inputs: (
        dict[str, Callable[[], Iterable[tuple[torch.Tensor, ...]]]] | None
    ) = None,
    allow_synthetic_calibration: bool = False,
    revision: str | None = None,
    assets_dir: Path | None = None,
    test_vectors: dict[str, SampleSet] | None = None,
    with_test_vectors: bool = False,
    annotations: dict | None = None,
    diagnostics: bool = False,
    overwrite: bool = False,
    **flags,
) -> Path:
    """Resolve, prepare, lower, and publish a checkpoint or caller-provided eager model."""
    if options is not None and flags:
        raise ValueError("Pass model options as a dataclass or as keywords")
    values = options if options is not None else flags
    target, export_recipe = _target(backend, export_recipe)
    if quant_plan is not None and (
        scope is not RecipeScope.whole_method
        or any(v is not None for v in (quantize, quantize_group_size, qembedding))
    ):
        raise ValueError("Supply a QuantPlan or individual quantization options")
    plan = quant_plan or QuantPlan(
        quantize, qembedding, quantize_group_size, scope=scope
    )
    plan.validate(target.backend, dtype)
    has_schemes = bool(plan.linear or plan.embedding or plan.overrides)
    recipe_quant = export_recipe.quantization_recipe if export_recipe else None
    if plan.methods is not None and not has_schemes:
        raise ValueError(
            "QuantPlan.methods requires a weight scheme. Use scope for a quantized recipe."
        )
    if has_schemes and recipe_quant is not None:
        raise ValueError("Use either --quantize or a quantized export recipe")
    if plan.scope is not RecipeScope.whole_method and not (has_schemes or recipe_quant):
        raise ValueError(
            "A quantization scope requires a weight scheme or quantized recipe"
        )
    if target.runtime != "ptn" and annotations is not None:
        raise ValueError("Annotations require Native export")
    if isinstance(model, nn.Module):
        spec = next((s for s in specs() if s.name == family), None)
        if spec is None:
            raise ValueError("Choose --family for an in-memory model")
        source = None
    else:
        source = (
            model
            if isinstance(model, CheckpointSource)
            else inspect_checkpoint(model, specs(), family=family, revision=revision)
        )
        spec = source.spec
    if target.backend not in spec.backends and export_recipe is None:
        raise ValueError(
            f"{spec.name} supports these backends: {', '.join(spec.backends)}"
        )
    options = spec.options(values)
    options.validate(target.backend)
    if source is not None:
        if family is not None and family != spec.name:
            raise ValueError(
                f"--family {family} conflicts with checkpoint family {spec.name}"
            )
        assets_dir = source.resolve(options, runtime=target.runtime).directory
    _check_assets(spec.assets(target.runtime), assets_dir)
    adapter = spec.adapter()
    if not isinstance(model, nn.Module):
        model = adapter.load(assets_dir, options)
    bundle = adapter.prepare(model, target, options)
    prepared = (
        apply_quantization(bundle, plan, dtype=dtype)
        if has_schemes or dtype
        else bundle
    )
    result = lower(
        prepared,
        export_recipe,
        allow_synthetic_calibration=allow_synthetic_calibration,
        calibration_inputs=calibration_inputs,
        scope=plan.scope if recipe_quant else RecipeScope.whole_method,
        assets_dir=assets_dir,
        with_test_vectors=with_test_vectors,
        test_vectors=test_vectors,
        annotations=annotations,
    )
    if diagnostics:
        _report_lowering(result)
    return publish(result, out_dir=out_dir, overwrite=overwrite)


def _check_assets(assets, directory):
    for asset in assets:
        if asset.content is not None or asset.optional:
            continue
        src = Path(asset.source or asset.filename)
        if directory is not None:
            src = directory / src
        elif not src.is_absolute():
            raise ValueError(f"Supply assets_dir for {src}")
        if not src.is_file():
            raise FileNotFoundError(src)


def _report_lowering(result):
    artifact = result.program
    if isinstance(artifact, NativeProgramManager):
        for name in sorted(artifact.methods):
            logger.info(
                "%s operators: %s",
                name,
                [
                    n.target
                    for n in artifact.lowered_program(name).graph.nodes
                    if n.op == "call_function"
                ],
            )
    else:
        logger.info("Delegation: %s", result.description["delegation"])


def _recipe(value: str) -> ExportRecipe | RecipeType:
    module, sep, name = value.partition(":")
    if not sep:
        raise argparse.ArgumentTypeError(
            "Expected a Python module:attribute naming an ExportRecipe or RecipeType"
        )
    try:
        recipe = attrgetter(name)(import_module(module))
    except (AttributeError, ImportError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"Cannot load recipe {value!r}: {error}"
        ) from error
    if not isinstance(recipe, (ExportRecipe, RecipeType)):
        raise argparse.ArgumentTypeError(
            f"{value} is not an ExportRecipe or RecipeType"
        )
    return recipe


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS, allow_abbrev=False
    )
    models = specs()
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face repository or local checkpoint directory",
    )
    parser.add_argument("--revision", help="Hugging Face checkpoint revision")
    parser.add_argument("--family", choices=[s.name for s in models])
    parser.add_argument(
        "--backend",
        help="Built-in targets: "
        + ", ".join(sorted({b for s in models for b in s.backends})),
    )
    parser.add_argument(
        "--recipe",
        type=_recipe,
        dest="export_recipe",
        help="Python module:attribute containing an export recipe",
    )
    parser.add_argument("--quantize-group-size", type=int)
    parser.add_argument(
        "--quant-scope",
        action="append",
        metavar="METHOD[=all|KIND[,KIND...]]",
        help="Select a method, e.g. --quant-scope stream. For recipes, METHOD=all includes functional operations. Use METHOD=linear,embedding to restrict module kinds.",
    )
    parser.add_argument("--dtype", choices=("fp32", "bf16"))
    parser.add_argument(
        "--allow-synthetic-calibration",
        action="store_true",
        help="Calibrate PT2E with example tensors",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Write the program and its assets to this directory",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--with-test-vectors",
        action="store_true",
        help="Record eager inputs and expected outputs for verification",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Report operators from the lowered artifact",
    )
    selectors = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("--model", "--revision", "--family", "--backend"):
        selectors.add_argument(flag)
    selectors.add_argument("--recipe", type=_recipe)
    argv = sys.argv[1:] if argv is None else argv
    selected, _ = selectors.parse_known_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        target, _ = _target(selected.backend, selected.recipe)
        for flag, kind in (
            ("--quantize", ModuleKind.linear),
            ("--qembedding", ModuleKind.embedding),
        ):
            schemes = (
                ", ".join(s.value for s in supported_schemes(target.backend, kind))
                or "none"
            )
            parser.add_argument(
                flag,
                metavar="SCHEME",
                help=f"{kind.value.capitalize()} weight schemes for {target.backend}: {schemes}",
            )

        spec = next((s for s in models if s.name == selected.family), None)
        source = None
        if (
            selected.model
            and selected.family is None
            and not {"--help", "-h"}.intersection(argv)
        ):
            source = inspect_checkpoint(
                selected.model, models, revision=selected.revision
            )
            spec = source.spec
        if spec is not None:
            spec.options_type.add_arguments(parser.add_argument_group(spec.name))
        else:
            parser.epilog = "Use --family FAMILY --help to list model options."
        args = parser.parse_args(argv)
        if "quant_scope" in args:
            args.scope = {}
            for entry in args.quant_scope:
                method, sep, kinds = entry.partition("=")
                if not method or (sep and not kinds) or method in args.scope:
                    parser.error(
                        f"Invalid or duplicate --quant-scope {entry!r}; use METHOD or METHOD=KIND[,KIND...]"
                    )
                args.scope[method] = (
                    RecipeScope.whole_method
                    if not sep or kinds == "all"
                    else {ModuleKind(k) for k in kinds.split(",")}
                )
            del args.quant_scope
        if source is not None:
            args.model = source
        path = export_audio(**vars(args))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    logger.info("Saved %s", path)


if __name__ == "__main__":
    main()
