# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Build, install and consume a tiny backend using the real SDK resolver."""

import shutil
import subprocess  # nosec B404 - invokes local CMake on trusted test fixtures
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).parent / "cmake/vgf_sdk"
CMAKE = shutil.which("cmake")


@unittest.skipUnless(CMAKE, "CMake is required")
class TestVgfSDKCMake(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="vgf sdk ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sdk = self.root / "sdk"
        self.prefix = self.root / "executorch"
        self.build_and_install("sdk", self.sdk)
        self.other_sdk = self.root / "unrelated sdk/lib/cmake/VGF"
        self.other_sdk.mkdir(parents=True)
        (self.other_sdk / "VGFConfig.cmake").write_text(
            'message(FATAL_ERROR "Unrelated VGF package was selected")\n'
        )

    def run_command(self, *args):
        result = subprocess.run(  # nosec B603 - fixed local test arguments
            args, capture_output=True, text=True, check=False, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def build_and_install(self, fixture, prefix, *options):
        build = self.root / f"{fixture}-build"
        self.run_command(
            CMAKE,
            "-S",
            str(FIXTURES / fixture),
            "-B",
            str(build),
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DEXECUTORCH_ROOT={ROOT}",
            *options,
        )
        self.run_command(CMAKE, "--build", str(build), "--target", "install")

    def install_backend(self, layout, *options):
        self.build_and_install(
            "producer",
            self.prefix,
            f"-DSDK_ROOT={self.sdk}",
            f"-DSDK_LAYOUT={layout}",
            *options,
        )

    def build_consumer(self, expected_archive=None, *options, expect_backend=None):
        build = self.root / "consumer-build"
        if expect_backend is None:
            expect_backend = expected_archive is not None
        self.run_command(
            CMAKE,
            "-S",
            str(FIXTURES / "consumer"),
            "-B",
            str(build),
            f"-Dexecutorch_DIR={self.prefix}/lib/cmake/ExecuTorch",
            f"-DCMAKE_PREFIX_PATH={self.other_sdk}",
            f"-DVGF_DIR={self.other_sdk}",
            f"-DEXPECT_VGF={'ON' if expect_backend else 'OFF'}",
            f"-DEXPECT_SDK={'ON' if expected_archive else 'OFF'}",
            "-DCMAKE_BUILD_TYPE=Release",
            *options,
        )
        self.run_command(CMAKE, "--build", str(build))
        self.run_command("ctest", "--test-dir", str(build), "--output-on-failure")
        if expected_archive:
            self.assertEqual(
                (build / "vgf-library.txt").read_text(), str(expected_archive)
            )

    def test_recorded_sdk_links_despite_competing_package(self):
        for layout in ("archive", "package", "scratch"):
            with self.subTest(layout=layout):
                self.install_backend(layout)
                archive = (
                    "build/src/libvgf.a" if layout == "scratch" else "lib/libvgf.a"
                )
                self.build_consumer(self.sdk / archive)

    def test_missing_sdk_still_links_core_consumers(self):
        for layout in ("archive", "package"):
            with self.subTest(layout=layout):
                self.install_backend(layout)
                hidden = self.root / "hidden sdk"
                self.sdk.rename(hidden)
                try:
                    self.build_consumer()
                finally:
                    hidden.rename(self.sdk)

    def test_explicit_root_replaces_recorded_package(self):
        self.install_backend("package")
        replacement = self.root / "replacement sdk"
        self.sdk.rename(replacement)
        shutil.rmtree(replacement / "lib/cmake")
        self.build_consumer(
            replacement / "lib/libvgf.a", f"-DEXECUTORCH_VGF_ROOT={replacement}"
        )

    def test_missing_package_archive_still_links_core_consumers(self):
        self.install_backend("package")
        (self.sdk / "lib/libvgf.a").unlink()
        self.build_consumer()

    def test_shared_backend_runs_without_sdk(self):
        for layout in ("archive", "package"):
            with self.subTest(layout=layout):
                self.install_backend(layout, "-DBUILD_SHARED_LIBS=ON")
                hidden = self.root / "hidden sdk"
                self.sdk.rename(hidden)
                try:
                    self.build_consumer(expect_backend=True)
                finally:
                    hidden.rename(self.sdk)

    def test_shared_backend_does_not_load_sdk_config(self):
        self.install_backend("package", "-DBUILD_SHARED_LIBS=ON")
        (self.sdk / "lib/cmake/VGF/VGFConfig.cmake").write_text(
            'message(FATAL_ERROR "Shared backend must not load the SDK config")\n'
        )
        self.build_consumer(expect_backend=True)

    def test_incomplete_override_does_not_borrow_recorded_headers(self):
        self.install_backend("archive")
        replacement = self.root / "incomplete sdk"
        (replacement / "lib").mkdir(parents=True)
        shutil.copyfile(self.sdk / "lib/libvgf.a", replacement / "lib/libvgf.a")
        self.build_consumer(None, f"-DEXECUTORCH_VGF_ROOT={replacement}")

    def test_missing_scratch_archive_does_not_use_other_layout(self):
        self.install_backend("scratch")
        (self.sdk / "build/src/libvgf.a").unlink()
        self.build_consumer()

    def test_predefined_target_satisfies_package_export(self):
        self.install_backend("package")
        self.build_consumer(self.sdk / "lib/libvgf.a", f"-DSDK_TARGET_ROOT={self.sdk}")


if __name__ == "__main__":
    unittest.main()
