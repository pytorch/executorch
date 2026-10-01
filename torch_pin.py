TORCH_VERSION = "2.15.0"
NIGHTLY_VERSION = "dev20261004"
TORCHVISION_VERSION = "0.30.0"
TORCHAUDIO_VERSION = "2.11.0"

# Changed to True by scripts/release/apply-release-changes.sh. Release wheels
# declare the PyTorch release above; development and minimal wheels do not.
RELEASE_WHEEL = False
