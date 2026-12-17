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


def native_fp4():
    """Whether the GPU converts FP4 natively, as the NVFP4 kernels decide it
    (``_has_native_fp4_conversion``)."""
    import torch

    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] >= 12
    )


def near_tie_gap():
    """The NVFP4-target tests' near-tie allowance: off with native FP4."""
    return None if native_fp4() else NEAR_TIE_GAP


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
        """DFlash on an NVFP4 target commits the target-only tokens. Without
        native FP4, decode-shaped and multi-row target steps run different
        kernels, so a random tiny model's near-tie can flip over a long run:
        there a sequence may leave the target-only tokens once, after matching
        every earlier token, where the target-only run's own logit row ranks
        the DFlash token second, less than NEAR_TIE_GAP standard deviations
        below; the rest must match target-only decoding teacher-forced on the
        DFlash tokens. With native FP4 the tokens must match exactly."""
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
        case = "CudaDFlash2Native.PackedOwnersCommitDifferentAcceptedPrefixes"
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
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_NATIVE_RUNNER"],
                    f"--gtest_filter={case}",
                    f"--gtest_output=xml:{report}",
                ],
                env={**os.environ, "ET_MUSE_DFLASH2_TINY_DIR": tmp},
                check=True,
            )
            cases = ET.parse(report).findall(".//testcase")
            self.assertEqual(
                [f"{c.get('classname')}.{c.get('name')}" for c in cases], [case]
            )
            self.assertEqual(cases[0].get("status"), "run")
            self.assertIsNone(cases[0].find("skipped"))


class NearTieEnvironmentTest(unittest.TestCase):
    def test_strict_runs_drop_an_inherited_allowance(self):
        with mock.patch.dict(os.environ, {NEAR_TIE_VARIABLE: "1e6"}):
            self.assertNotIn(NEAR_TIE_VARIABLE, runner_env("fixture", None))
            env = runner_env("fixture", NEAR_TIE_GAP)
        self.assertEqual(env[NEAR_TIE_VARIABLE], NEAR_TIE_GAP)
        self.assertEqual(env["ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR"], "fixture")

    def test_native_fp4_follows_the_kernels(self):
        import torch

        for capability, hip, native in (
            ((8, 0), None, False),
            ((9, 0), None, False),
            ((12, 0), None, True),
            ((12, 1), None, True),
            ((13, 0), None, True),
            ((12, 0), "6.2", False),
        ):
            with (
                self.subTest(capability=capability, hip=hip),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=capability
                ),
                mock.patch.object(torch.version, "hip", hip),
            ):
                self.assertEqual(native_fp4(), native)
                self.assertEqual(near_tie_gap(), None if native else NEAR_TIE_GAP)
