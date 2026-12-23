# Copyright 2024-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os.path
from pathlib import Path
from typing import Iterator

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision

from executorch.examples.nxp.models.nxp_test_base_model import NXPTestBaseModel
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class CifarNet(NXPTestBaseModel):
    """CifarNet model trained on the CIFAR-10 dataset.

    If neither `dataset_path` nor `use_random_dataset` is provided, the CIFAR-10 testing dataset from torchvision is
    used for calibration. It is downloaded only when the calibration or QAT inputs are requested, so creating the
    eager model alone does not require the dataset.
    """

    INPUT_SHAPE = (1, 3, 32, 32)
    IDX_TO_LABEL = {
        0: "airplane",
        1: "automobile",
        2: "bird",
        3: "cat",
        4: "deer",
        5: "dog",
        6: "frog",
        7: "horse",
        8: "ship",
        9: "truck",
    }

    TRAIN_HYPERPARAMETERS = {
        "num_epochs": 1,
        "batch_size": 1,
        "lr": 1e-4,
        "momentum": 0.6,
    }

    def __init__(
        self,
        dataset_path: Path | str | None = None,
        use_random_dataset: bool = False,
        num_samples: int | None = None,
        balanced_dataset: bool = True,
        num_workers: int = 4,
        pth_file: str | None = None,
    ):
        self._pth_file = pth_file or os.path.join(
            os.path.dirname(__file__), "cifar_net.pth"
        )
        super().__init__(
            dataset_path=dataset_path,
            use_random_dataset=use_random_dataset,
            num_samples=num_samples,
            balanced_dataset=balanced_dataset,
            num_workers=num_workers,
        )

    @property
    def input_shape(self):
        return self.INPUT_SHAPE

    @property
    def labels(self):
        return self.IDX_TO_LABEL

    @staticmethod
    def get_cifar10_dataset(train: bool) -> Dataset:
        """Get the normalized CIFAR-10 training or testing dataset."""
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        return torchvision.datasets.CIFAR10(
            root="./data", train=train, download=True, transform=transform
        )

    @staticmethod
    def get_train_loader(batch_size: int = 1) -> DataLoader:
        """Get a shuffling loader for the CIFAR-10 training data."""
        return DataLoader(
            CifarNet.get_cifar10_dataset(train=True),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        )

    @staticmethod
    def get_test_loader(batch_size: int = 1) -> DataLoader:
        """Get a loader for the CIFAR-10 testing data."""
        return DataLoader(
            CifarNet.get_cifar10_dataset(train=False),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )

    def _use_torchvision_dataset(self) -> bool:
        return not self._use_random_dataset and self._dataset_path is None

    def _validate_args(self):
        if not self._use_torchvision_dataset():
            super()._validate_args()

    def _init_dataset(self) -> Dataset | None:
        if self._use_torchvision_dataset():
            return None
        return super()._init_dataset()

    def _ensure_dataset(self):
        if self.dataset is None:
            self.dataset = self.get_cifar10_dataset(train=False)

    def get_calibration_inputs(
        self, batch_size: int = 1
    ) -> Iterator[tuple[torch.Tensor]]:
        self._ensure_dataset()
        return super().get_calibration_inputs(batch_size)

    def get_qat_train_inputs(
        self, batch_size: int = 5, dataset_portion: float = 0.1
    ) -> Iterator[tuple[torch.Tensor]]:
        self._ensure_dataset()
        return super().get_qat_train_inputs(batch_size, dataset_portion)

    def _init_eager_model(self) -> torch.nn.Module:
        model = CifarNetModel()
        if os.path.isfile(self._pth_file):
            logger.info(f"Using pre-trained weights from `{self._pth_file}`.")
            model.load_state_dict(torch.load(self._pth_file, weights_only=True))
        return model

    def train_model_fn(
        self, model, num_epochs=None, batch_size=None, channels_last=False
    ):
        """Train the model on the CIFAR-10 training dataset."""
        hyperparameters = self.TRAIN_HYPERPARAMETERS
        num_epochs = num_epochs or hyperparameters["num_epochs"]
        batch_size = batch_size or hyperparameters["batch_size"]

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            model.parameters(),
            lr=hyperparameters["lr"],
            momentum=hyperparameters["momentum"],
        )
        train_loader = self.get_train_loader(batch_size)

        for epoch in range(num_epochs):
            running_loss = 0.0
            for i, data in enumerate(train_loader, 0):
                # get the inputs; data is a list of [inputs, labels]
                inputs, labels = data
                if channels_last:
                    inputs = inputs.to(memory_format=torch.channels_last)

                # zero the parameter gradients
                optimizer.zero_grad()

                # forward + backward + optimize
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                # print statistics
                running_loss += loss.item()
                if i % 2000 == 1999:  # print every 2000 mini-batches
                    print(f"[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}")
                    running_loss = 0.0

        logger.info("Finished training.")
        return model

    def evaluate_model_fn(self, model: nn.Module, batch_size: int = 1) -> float:
        """Test the model on the CIFAR-10 testing dataset and return the accuracy.

        :param model: The model to test with the CIFAR-10 testing dataset.
        :param batch_size: Batch size used for the inference.
        :return: The accuracy of the model (between 0 and 1).
        """
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in self.get_test_loader(batch_size):
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += torch.sum(predicted == labels).item()

        return correct / total

    def store_test_data(self, path="./cifar10_test_data", count=10):
        """Store the first `count` CIFAR-10 testing images as raw float32 `.bin` files for the executor runner."""
        os.makedirs(path, exist_ok=True)

        for index, (image, label) in enumerate(self.get_cifar10_dataset(train=False)):
            if index >= count:
                break
            arr = image.numpy().astype(np.float32)
            file_name = f"img{str(index)}_class{str(int(label))}.bin"
            arr.tofile(os.path.join(path, file_name))


class CifarNetModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, 5)
        self.conv2 = nn.Conv2d(32, 32, 5)
        self.conv3 = nn.Conv2d(32, 64, 5)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.pool2 = nn.MaxPool2d(1, 2)
        self.fc = nn.Linear(1024, 10)
        self.softmax = nn.Softmax(1)

    def forward(self, x):
        x = F.pad(x, (2, 2, 2, 2))
        x = self.conv1(x)
        x = self.pool1(x)

        x = F.pad(x, (2, 2, 2, 2))
        x = self.conv2(x)
        x = self.pool1(x)

        x = F.pad(x, (2, 2, 2, 2))
        x = self.conv3(x)
        x = self.pool2(x)

        # The output of the previous MaxPool has shape [batch, 64, 4, 4] ([batch, 4, 4, 64] in Neutron IR). When running
        #  inference of the `FullyConnected`, Neutron IR will automatically collapse the channels and spatial dimensions and
        #  work with a tensor of shape [batch, 1024].
        # PyTorch will combine the C and H with `batch`, and leave the last dimension (W). This will result in a tensor of
        #  shape [batch * 256, 4]. This cannot be multiplied with the weight matrix of shape [1024, 10].
        x = torch.reshape(x, (-1, 1024))
        x = self.fc(x)
        x = self.softmax(x)

        return x
