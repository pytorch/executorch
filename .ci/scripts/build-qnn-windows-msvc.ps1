# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

param(
    [switch]$SkipX86Windows,
    [switch]$SkipArm64Windows
)

$ErrorActionPreference = "Stop"

if ($SkipX86Windows -eq $SkipArm64Windows) {
    Write-Error "Specify exactly one of -SkipArm64Windows (to build x86_64) or -SkipX86Windows (to build arm64)."
    exit 1
}

if ($SkipX86Windows) {
    $ArchLabel = "arm64"
    py -3.12 -m venv et
    .\et\Scripts\Activate.ps1
    # ARM64 prebuilt wheels are not available for some Python modules.
    # To unblock the build process, only a minimal set of dependencies
    # is installed via pip. `PyYAML`/`torch` for ExecuTorch's codegen,
    # `requests` for download_qnn_sdk.py.
    pip install pyyaml requests
    pip install torch --index-url https://download.pytorch.org/whl/cpu
} else {
    $ArchLabel = "x86_64"
    conda create --yes --quiet -n et python=3.12
    conda activate et
    # Install CI requirements
    pip install -r .ci/docker/requirements-ci.txt
}

# Provision the QNN SDK
if ($env:QNN_SDK_ROOT -and (Test-Path -Path $env:QNN_SDK_ROOT)) {
    Write-Host "Using existing QNN SDK at $env:QNN_SDK_ROOT"
} else {
    # Resolve the QNN_VERSION and QNN_ZIP_URL
    $qnnInfo = python -c "import sys; sys.path.insert(0, r'backends\qualcomm\scripts'); import download_qnn_sdk as d; print(d.QNN_VERSION); print(d.QNN_ZIP_URL)"
    if ($LASTEXITCODE -ne 0 -or $qnnInfo.Count -lt 2) {
        Write-Error "Failed to read QNN_VERSION and QNN_ZIP_URL from download_qnn_sdk.py."
        exit 1
    }
    $qnnVersion = $qnnInfo[0].Trim()
    $qnnZipUrl  = $qnnInfo[1].Trim()

    $qnnInstallDir = Join-Path $env:TEMP "qnn"
    New-Item -Path $qnnInstallDir -ItemType Directory -Force | Out-Null
    $qnnZip = Join-Path $env:TEMP "qnn_sdk.zip"
    Write-Host "Downloading QNN SDK v$qnnVersion ..."
    # The server often closes a slow connection after 5 minutes. This helper continues the download,
    # so remove a file that an earlier run left.
    Remove-Item -Path $qnnZip -Force -ErrorAction SilentlyContinue
    python -c "import pathlib, sys; sys.path.insert(0, r'backends\qualcomm\scripts'); import download_qnn_sdk as d; sys.exit(not d._download_archive(sys.argv[1], pathlib.Path(sys.argv[2]), max_retries=10))" $qnnZipUrl $qnnZip
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to download the QNN SDK from $qnnZipUrl."
        exit 1
    }
    Write-Host "Extracting QNN SDK ..."
    Expand-Archive -Path $qnnZip -DestinationPath $qnnInstallDir -Force
    Remove-Item -Path $qnnZip -Force

    $env:QNN_SDK_ROOT = Join-Path $qnnInstallDir "qairt\$qnnVersion"
    Write-Host "Set QNN_SDK_ROOT=$env:QNN_SDK_ROOT"
}

if (-not (Test-Path -Path (Join-Path $env:QNN_SDK_ROOT "include\QNN"))) {
    Write-Error "QNN SDK layout unexpected: missing include\QNN under $env:QNN_SDK_ROOT"
    exit 1
}

if ($SkipArm64Windows) {
    .\backends\qualcomm\scripts\build.ps1 -SkipArm64Windows -Release
} else {
    .\backends\qualcomm\scripts\build.ps1 -SkipX86Windows -Release
}

$Artifacts = @(
    "build-$ArchLabel-windows\backends\qualcomm\Release\qnn_executorch_backend.dll",
    "build-$ArchLabel-windows\examples\qualcomm\executor_runner\Release\qnn_executor_runner.exe"
)
if ($SkipArm64Windows) {
    # Only run PyQnnManagerAdaptor validation for x86_64 Windows artifacts,
    # since AOT is not fully supported on native ARM64 Windows.
    $Artifacts += "build-x86_64-windows\backends\qualcomm\Release\PyQnnManagerAdaptor*.pyd"
}
foreach ($artifact in $Artifacts) {
    if (-not (Get-ChildItem -Path $artifact -ErrorAction SilentlyContinue)) {
        Write-Error "ERROR: $ArchLabel artifact not found: $artifact"
        exit 1
    }
}

Write-Host "PASSED: QNN backend Windows MSVC build ($ArchLabel) completed"
