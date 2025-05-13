#
# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Albin Vernhes <albin.vernhes@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only
#
from PIL import Image
from enum import Enum

import os
from typing import Any, Callable, List, Optional


from torch import tensor

from dinov2.data.datasets.extended import ExtendedVisionDataset
import torch.utils.data as data
import torch
import random


class HistopathologicalDataset(ExtendedVisionDataset):
    def __init__(self, data_dir: str, image_files: List, transform: Optional[Callable] = None) -> None:
        super().__init__(data_dir, transform=transform)
        self.data_dir = data_dir
        self.images_files = image_files

        self.transforms = transform

    def __getitem__(self, index: int) -> Any:
        img_path = os.path.join(self.data_dir, self.images_files[index])
        image = Image.open(img_path).convert("RGB")

        if self.transforms is not None:
            image = self.transforms(image)
        return image

    def __len__(self) -> int:
        return len(self.images_files)
