TORCH_VERSION = "2.15.0"
NIGHTLY_VERSION = "dev20261004"
TORCHVISION_VERSION = "0.29.2"
TORCHAUDIO_VERSION = "2.11.1"

# Changed to True by scripts/release/apply-release-changes.sh. Release wheels
# declare the PyTorch release above; development and minimal wheels do not.
RELEASE_WHEEL = False

# Changed to True after stable third-party artifacts and submodule tags exist.
RELEASE_DEPENDENCIES_FINALIZED = False
