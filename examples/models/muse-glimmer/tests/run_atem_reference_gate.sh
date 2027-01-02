#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in LICENSE.
set -eu
: "${MUSE_GLIMMER_HF_DIR:?set to the local Glimmer 1.5 tokenizer directory}"
: "${MUSE_GLIMMER_REFERENCE_GATE:?build the native LLGuidance gate; see ATEM_REFERENCE_GATE.md}"
tests=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  frozen)
    [[ $# -eq 2 ]] || { echo 'usage: run_atem_reference_gate.sh frozen CAPTURE_DIRECTORY' >&2; exit 2; }
    # No framework, tokenizer wrapper, pytest or engine package in the Python path.
    exec "${PYTHON:-python}" -IBS "$tests/replay_atem_traces.py" "$MUSE_GLIMMER_REFERENCE_GATE" "$MUSE_GLIMMER_HF_DIR" "$2";;
  et)
    shift
    et=$(git -C "$tests" rev-parse --show-toplevel)
    package_dir=$(mktemp -d)
    trap 'rm -rf -- "$package_dir"' EXIT
    ln -s "$et" "$package_dir/executorch"
    export PYTHONPATH="$package_dir${PYTHONPATH:+:$PYTHONPATH}" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MUSE_GLIMMER_REQUIRE_REFERENCE=1
    "${PYTHON:-python}" -PB -m pytest -c /dev/null --noconftest -p no:cacheprovider \
      -p executorch.examples.models.muse_glimmer.tests.atem_reference_gate -q -r fEs \
      "$tests/test_atem_tool_parser.py" "$tests/test_atem_grammar.py" "$tests/test_atem_reference_controls.py" "$@";;
  *) echo 'usage: run_atem_reference_gate.sh et [pytest options] | frozen CAPTURE_DIRECTORY' >&2; exit 2;;
esac
