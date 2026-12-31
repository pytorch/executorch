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
from collections.abc import Callable, Iterable
from dataclasses import replace
from importlib import import_module
from operator import attrgetter
from pathlib import Path
from typing import Literal

import torch
from executorch.exir.native import NativeProgramManager, SampleSet
from executorch.export import ExportRecipe, recipe_registry, RecipeType
from executorch.extension.export_util.weight_producers import (
    ModuleKind,
    supported_schemes,
)
from torch import nn

from .adapter import TargetProfile
from .lowering import lower
from .package import publish
from .quantization import QuantPlan, QuantScheme, RecipeScope, Scope
from .registry import specs
from .source import CheckpointSource, inspect_checkpoint
from .spec import ModelOptions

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


def _validate_export_options(target, plan: QuantPlan, recipe_quant, annotations):
    if plan.methods is not None and not plan.has_schemes:
        raise ValueError(
            "QuantPlan.methods requires a weight scheme. Use scope for a quantized recipe."
        )
    if plan.has_schemes and recipe_quant is not None:
        raise ValueError("Use either --quantize or a quantized export recipe")
    if plan.scope is not None and not (plan.has_schemes or recipe_quant):
        raise ValueError(
            "A quantization scope requires a weight scheme or quantized recipe"
        )
    if target.runtime != "ptn" and annotations is not None:
        raise ValueError("Annotations require Native export")


def export_audio(
    model: str | Path | nn.Module | CheckpointSource,
    *,
    out_dir: Path,
    family: str | None = None,
    backend: str | None = None,
    export_recipe: ExportRecipe | RecipeType | None = None,
    options: ModelOptions | None = None,
    quant_plan: QuantPlan | None = None,
    scope: Scope | None = None,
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
    """Return the path to the exported program in out_dir."""
    if options is not None and flags:
        raise ValueError("Pass model options as a dataclass or as keywords")
    values = options if options is not None else flags
    target, export_recipe = _target(backend, export_recipe)
    if quant_plan is not None and (
        scope is not None
        or any(v is not None for v in (quantize, quantize_group_size, qembedding))
    ):
        raise ValueError("Supply a QuantPlan or individual quantization options")
    plan = quant_plan or QuantPlan(
        quantize, qembedding, quantize_group_size, scope=scope
    )
    recipe_quant = export_recipe.quantization_recipe if export_recipe else None
    resolved = plan.resolve(target.backend, dtype)
    _validate_export_options(target, plan, recipe_quant, annotations)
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
        checkpoint = source.resolve(options, runtime=target.runtime)
        assets_dir, hub_files = checkpoint.directory, checkpoint.hub_files
        _check_assets(checkpoint.spec.assets(target.runtime), assets_dir)
    else:
        hub_files = None
        _check_assets(spec.for_options(options).assets(target.runtime), assets_dir)
    adapter = spec.adapter(hub_files)
    if not isinstance(model, nn.Module):
        model = adapter.load(assets_dir, options)
    bundle = adapter.prepare(model, target, options)
    bundle = replace(
        bundle,
        assets=tuple(
            (
                replace(asset, content=asset.content(assets_dir))
                if callable(asset.content)
                else asset
            )
            for asset in bundle.assets
        ),
    )
    prepared = resolved.apply(bundle) if plan.has_schemes or dtype else bundle
    result = lower(
        prepared,
        export_recipe,
        allow_synthetic_calibration=allow_synthetic_calibration,
        calibration_inputs=calibration_inputs,
        scope=(
            plan.scope
            if recipe_quant and plan.scope is not None
            else RecipeScope.whole_method
        ),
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
        if not asset.optional:
            asset.resolve(directory)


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


def _quant_scope(entries: list[str]) -> Scope:
    if entries == ["all"]:
        return RecipeScope.all
    scope = {}
    for entry in entries:
        method, sep, kinds = entry.partition("=")
        if method == "all":
            raise ValueError("Use --quant-scope all on its own")
        if not method or (sep and not kinds) or method in scope:
            raise ValueError(
                f"Invalid or duplicate --quant-scope {entry!r}; use METHOD or METHOD=KIND[,KIND...]"
            )
        scope[method] = (
            RecipeScope.whole_method
            if not sep or kinds == "all"
            else {ModuleKind(k) for k in kinds.split(",")}
        )
    return scope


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
        metavar="all|METHOD[=all|KIND[,KIND...]]",
        help="Override model defaults with all methods or repeat for specific methods. "
        "Use METHOD=linear,embedding to restrict module kinds. "
        "For recipes, METHOD=all includes functional operations.",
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
            args.scope = _quant_scope(args.quant_scope)
            del args.quant_scope
        if source is not None:
            args.model = source
        path = export_audio(**vars(args))
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.error(str(error))
    logger.info("Saved %s", path)


if __name__ == "__main__":
    main()
