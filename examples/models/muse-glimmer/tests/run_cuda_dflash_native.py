# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke-test the Buck-linked CUDA runner with controlled and NVFP4-target
DFlash2 exports."""

import os
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock


GREEDY = "CudaDFlash2Native.SequencePackedGreedyMatchesTargetOnly"
GROW_COMPACT = "CudaDFlash2Native.SequenceColumnsGrowAndCompactDuringSpeculation"
NEAR_TIE_VARIABLE = "ET_MUSE_DFLASH_NEAR_TIE_GAP"
# At most the native test's kMaxNearTieGap.
NEAR_TIE_GAP = "0.1"


def near_tie_gap():
    """The NVFP4-target tests' near-tie allowance, on every GPU: decode-shaped
    and multi-row target steps run different kernels, which accumulate in
    different orders."""
    return NEAR_TIE_GAP


def runner_env(fixture, near_tie_gap):
    """The native runner's environment for the sequence fixture ``fixture``:
    ``near_tie_gap`` as the allowance, and none, whatever this process
    inherited, without it."""
    env = {**os.environ, "ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR": fixture}
    env.pop(NEAR_TIE_VARIABLE, None)
    if near_tie_gap is not None:
        env[NEAR_TIE_VARIABLE] = near_tie_gap
    return env


class CudaDFlashNativeTest(unittest.TestCase):
    def run_cases(self, cases, near_tie_gap=None, kv_cache_dtype="bf16"):
        """Export the NVFP4-target DFlash2 fixture with ``kv_cache_dtype`` as
        its target cache and run ``cases`` on it."""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [os.environ["ET_MUSE_DFLASH_EXPORTER"], "--output-dir", tmp]
                + ["--kv-layout", "sequence", "--nvfp4-target"]
                + ["--kv-cache-dtype", kv_cache_dtype],
                check=True,
            )
            report = Path(tmp) / "gtest.xml"
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_NATIVE_RUNNER"],
                    f"--gtest_filter={':'.join(cases)}",
                    f"--gtest_output=xml:{report}",
                ],
                env=runner_env(tmp, near_tie_gap),
                check=True,
            )
            ran = ET.parse(report).findall(".//testcase")
            self.assertEqual(
                sorted(f"{c.get('classname')}.{c.get('name')}" for c in ran),
                sorted(cases),
            )
            for case in ran:
                self.assertEqual(case.get("status"), "run")
                self.assertIsNone(case.find("skipped"))

    def test_nvfp4_target(self):
        """DFlash on an NVFP4 target commits the target-only tokens.
        Decode-shaped and multi-row target steps run different kernels, which
        accumulate in different orders, so a random tiny model's near-tie can
        flip over a long run: a sequence may leave the target-only tokens
        once, after matching every earlier token, where the target-only run's
        own logit row ranks the DFlash token second, less than NEAR_TIE_GAP
        standard deviations below; the rest must match target-only decoding
        teacher-forced on the DFlash tokens."""
        self.run_cases([GREEDY, GROW_COMPACT], near_tie_gap())

    def test_nvfp4_target_nvfp4_kv(self):
        """The same with NVFP4 rows in the target's full-attention cache: the
        verify steps write every proposal's K/V row, attend causally over the
        NVFP4 history and roll rejected rows back."""
        self.run_cases([GREEDY, GROW_COMPACT], near_tie_gap(), "nvfp4")

    def test_nvfp4_target_q4_gs32_zpf16_kv(self):
        """The KV cache format does not depend on the target's weights: an
        NVFP4 target also runs over a q4_gs32_zpf16 target cache."""
        self.run_cases([GREEDY, GROW_COMPACT], near_tie_gap(), "q4_gs32_zpf16")

    def test_packed_decode(self):
        # Reuse the export for the constrained sampled paths as well as the
        # unconstrained packed baseline. Exercise the default synchronous mask
        # path regardless of the GPU worker's inherited environment.
        cases = [
            "CudaDFlash2Native.PackedOwnersCommitDifferentAcceptedPrefixes",
            "CudaDFlash2Native.PerRequestGrammarAcrossVerifyPoliciesAndPendingDecode",
            "CudaDFlash2Native.ConstraintUnavailableDoesNotAbortHealthyOwner",
            "CudaDFlash2Native.OnlyReachedVerifierRowsNeedAValidDistribution",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_EXPORTER"],
                    "--output-dir",
                    tmp,
                    "--dflash2",
                    "controlled",
                ],
                check=True,
            )
            report = Path(tmp) / "gtest.xml"
            env = {**os.environ, "ET_MUSE_DFLASH2_TINY_DIR": tmp}
            env.pop("ET_CUDA_DFLASH_OVERLAP_MASKS", None)
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_NATIVE_RUNNER"],
                    f"--gtest_filter={':'.join(cases)}",
                    f"--gtest_output=xml:{report}",
                ],
                env=env,
                check=True,
            )
            ran = ET.parse(report).findall(".//testcase")
            self.assertEqual(
                sorted(f"{c.get('classname')}.{c.get('name')}" for c in ran),
                sorted(cases),
            )
            for case in ran:
                self.assertEqual(case.get("status"), "run")
                self.assertIsNone(case.find("skipped"))


class NearTieEnvironmentTest(unittest.TestCase):
    def test_strict_runs_drop_an_inherited_allowance(self):
        with mock.patch.dict(os.environ, {NEAR_TIE_VARIABLE: "1e6"}):
            self.assertNotIn(NEAR_TIE_VARIABLE, runner_env("fixture", None))
            env = runner_env("fixture", NEAR_TIE_GAP)
        self.assertEqual(env[NEAR_TIE_VARIABLE], NEAR_TIE_GAP)
        self.assertEqual(env["ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR"], "fixture")

    def test_every_nvfp4_target_case_passes_the_allowance(self):
        names = [
            name
            for name in unittest.TestLoader().getTestCaseNames(CudaDFlashNativeTest)
            if name.startswith("test_nvfp4_target")
        ]
        self.assertTrue(names)
        for name in names:
            with self.subTest(name), mock.patch.object(
                CudaDFlashNativeTest, "run_cases"
            ) as run_cases:
                CudaDFlashNativeTest(name).debug()
                self.assertEqual(run_cases.call_args.args[1], NEAR_TIE_GAP)
