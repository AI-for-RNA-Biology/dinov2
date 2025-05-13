#
# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Albin Vernhes <albin.vernhes@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only
#
import h5py
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


# Custom Dataset class for HDF5 data
class HDF5Dataset(Dataset):
    def __init__(self, x_path, y_path, transform=None):
        self.x_file = h5py.File(x_path, "r")
        self.y_file = h5py.File(y_path, "r")
        self.x_data = self.x_file["x"]
        self.y_data = self.y_file["y"]
        self.transform = transform

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        x = self.x_data[idx]
        y = self.y_data[idx]
        x = Image.fromarray(x)  # Convert numpy array to PIL image
        if self.transform:
            x = self.transform(x)
        else:
            x = transforms.ToTensor()(x)
        return x, y  # Return x and y directly without converting to torch tensors
    
    
# only give the input without labels
class SSLHDF5Dataset(Dataset):
    def __init__(self, x_paths, transform=None):
        """
        Initializes the dataset with multiple HDF5 files for x and y.

        Args:
            x_paths (list of str): List of file paths for x HDF5 datasets.
            y_paths (list of str): List of file paths for y HDF5 datasets.
            transform (callable, optional): Optional transformation to apply to x data.
        """

        self.x_files = [h5py.File(x_path, "r") for x_path in x_paths]

        self.x_datasets = [x_file[key] for x_file in self.x_files for key in x_file.keys()]

        self.transform = transform

    def __len__(self):
        return len(self.x_datasets)

    def __getitem__(self, idx):
        x = np.array(self.x_datasets[idx])  # Ensure it's a NumPy array

        if x.dtype == np.float32:
            x = (x * 255).astype(np.uint8)  # Convert to proper format

        x = Image.fromarray(x)  # Convert numpy array to PIL image


        if self.transform:
            x = self.transform(x)
        else:
            x = transforms.ToTensor()(x)

        return x



