# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os
import platform
import runpy
import subprocess
import sys

from install_utils import (
    determine_torch_url,
    ensure_pip,
    is_intel_mac_os,
    python_is_compatible,
    TORCHAO_CHANNEL_OVERRIDES,
)

# Loaded by path because setup.py executes this file without the project directory on sys.path.
TORCH_VERSION = runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "torch_pin.py")
)["TORCH_VERSION"]

TORCH_URL_BASE = "https://download.pytorch.org/whl"
TORCHAO_URL_BASE = "https://download.pytorch.org/whl/nightly"
TORCHAO_STABLE_VERSION = "0.18.0"
TORCHAO_NIGHTLY_VERSION = "0.19.0.dev20261129"
# Newest rocm7.2 TorchAO nightly with compiled kernels (cp310-abi3); later ROCm nightlies
# are py3-none-any only, and none are published after 0.19.0.dev20260831.
ROCM_TORCHAO_NIGHTLY_VERSION = "0.19.0.dev20260805"
# The rocm7.2 index publishes no torch release newer than 2.14.0.
ROCM_TORCH_VERSION = "2.14.0"

# PyTorch 2.16 reuses the existing TorchVision and TorchAudio releases.
TORCHVISION_VERSION = "0.29.2"
TORCHAUDIO_VERSION = "2.11.1"


def torchao_from_source():
    return (
        os.environ.get("EXECUTORCH_BUILD_KERNELS_TORCHAO") == "1"
        or os.environ.get("TORCHAO_BUILD_EXPERIMENTAL_MPS") == "1"
    )


def torch_requirement(name, version, variant, use_release_wheels):
    if not use_release_wheels:
        return name
    # macOS wheels have no local version label. On Linux and Windows the label
    # selects the requested build when pip also searches PyPI.
    suffix = "" if platform.system() == "Darwin" else f"+{variant}"
    return f"{name}=={version}{suffix}"


def install_requirements(use_release_wheels):
    # Intel macOS requires a source build of PyTorch.
    if use_release_wheels and is_intel_mac_os():
        print(
            "ERROR: Prebuilt PyTorch wheels are no longer available for Intel-based macOS.\n"
            "Please build from source by following https://docs.pytorch.org/executorch/main/using-executorch-building-from-source.html",
            file=sys.stderr,
        )
        sys.exit(1)

    torch_url = determine_torch_url(TORCH_URL_BASE)
    variant = torch_url.rsplit("/", 1)[-1]
    torch_packages = [
        torch_requirement("torch", TORCH_VERSION, variant, use_release_wheels)
    ]
    torchao_index = []
    if not torchao_from_source():
        # Use the CPU channel on Arm to keep its compiled TorchAO kernels.
        ao_variant = (
            "cpu"
            if platform.machine().lower() in ("aarch64", "arm64")
            else TORCHAO_CHANNEL_OVERRIDES.get(variant, variant)
        )
        if ao_variant == "cu134":
            # The 0.18.0 release has no cu134 build.
            ao_version = TORCHAO_NIGHTLY_VERSION
            ao_base = TORCHAO_URL_BASE
        else:
            ao_version = TORCHAO_STABLE_VERSION
            ao_base = TORCH_URL_BASE
        torch_packages.append(f"torchao=={ao_version}+{ao_variant}")
        ao_url = f"{ao_base}/{ao_variant}"
        if ao_url != torch_url:
            torchao_index = ["--extra-index-url", ao_url]

    # Install the requirements for core ExecuTorch package.
    # `--extra-index-url` tells pip to look for package
    # versions on the provided URL if they aren't available on the default URL.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements-dev.txt",
            *torch_packages,
            "--extra-index-url",
            torch_url,
            *torchao_index,
        ],
        check=True,
    )

    LOCAL_REQUIREMENTS = []
    if torchao_from_source():
        LOCAL_REQUIREMENTS.append("third-party/ao")
    if sys.platform != "win32":
        if sys.platform == "darwin" and sys.version_info >= (3, 15):
            # SentencePiece 0.2.2 hardcodes a 10.9 compile target despite the
            # wheel's newer deployment target. Scope the libc++ workaround to it.
            sentencepiece_env = os.environ.copy()
            sentencepiece_env["CXXFLAGS"] = (
                f"{sentencepiece_env.get('CXXFLAGS', '')} -D_LIBCPP_DISABLE_AVAILABILITY"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-build-isolation",
                    "sentencepiece==0.2.2",
                ],
                env=sentencepiece_env,
                check=True,
            )
        # TODO(larryliu0820): Setup a pypi package for this.
        LOCAL_REQUIREMENTS.append("extension/llm/tokenizers")
    # TODO(gjcomer): Re-enable when buildable on Windows.

    if LOCAL_REQUIREMENTS:
        # Install packages directly from local copy instead of pypi.
        # This is usually not recommended.
        new_env = os.environ.copy()
        if ("EXECUTORCH_BUILD_KERNELS_TORCHAO" not in new_env) or (
            new_env["EXECUTORCH_BUILD_KERNELS_TORCHAO"] == "0"
        ):
            new_env["USE_CPP"] = "0"
        else:
            assert new_env["EXECUTORCH_BUILD_KERNELS_TORCHAO"] == "1"
            new_env["USE_CPP"] = "1"
            new_env["CMAKE_POLICY_VERSION_MINIMUM"] = "3.5"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                # Without --no-build-isolation, setup.py can't find the torch module.
                "--no-build-isolation",
                *LOCAL_REQUIREMENTS,
            ],
            env=new_env,
            check=True,
        )


def install_optional_example_requirements(use_release_wheels):
    # Determine the appropriate PyTorch URL based on CUDA delegate status
    torch_url = determine_torch_url(TORCH_URL_BASE)
    variant = torch_url.rsplit("/", 1)[-1]

    print("Installing torch domain libraries")
    # The 2.16 release reuses the CUDA 13.4 domain wheels for CUDA 13.5.
    domain_variant = "cu134" if variant == "cu135" else variant
    DOMAIN_LIBRARIES = [
        torch_requirement(
            "torchvision", TORCHVISION_VERSION, domain_variant, use_release_wheels
        ),
        torch_requirement(
            "torchaudio", TORCHAUDIO_VERSION, domain_variant, use_release_wheels
        ),
    ]
    domain_indexes = ["--extra-index-url", torch_url]
    if use_release_wheels and domain_variant != variant:
        DOMAIN_LIBRARIES.append(
            torch_requirement("torch", TORCH_VERSION, variant, True)
        )
        domain_indexes.extend(
            ["--extra-index-url", f"{TORCH_URL_BASE}/{domain_variant}"]
        )
    # Then install domain libraries
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            *DOMAIN_LIBRARIES,
            *domain_indexes,
        ],
        check=True,
    )

    print("Installing packages in requirements-examples.txt")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements-examples.txt",
            "--extra-index-url",
            torch_url,
            "--upgrade-strategy",
            "only-if-needed",
        ],
        check=True,
    )


def main(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use-pt-pinned-commit",
        action="store_true",
        help="use the already installed PyTorch build from the pinned commit",
    )
    parser.add_argument(
        "--example",
        action="store_true",
        help="Also installs required packages for running example scripts.",
    )
    args = parser.parse_args(args)
    use_release_wheels = not bool(args.use_pt_pinned_commit)
    install_requirements(use_release_wheels)
    if args.example:
        install_optional_example_requirements(use_release_wheels)


if __name__ == "__main__":
    # Before doing anything, cd to the directory containing this script.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    ensure_pip()
    if not python_is_compatible():
        sys.exit(1)
    main(sys.argv[1:])
