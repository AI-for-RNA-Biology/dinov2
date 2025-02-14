# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import logging
from enum import Enum
from typing import Any, Callable, List, Optional, TypeVar

from cv2 import resize
from numpy import double
from sympy import Q, frac
import test
import torch
from torch.utils.data import Sampler

from dinov2 import data
from dinov2.data.datasets.HistopathologicalDataset import HistopathologicalDataset
from dinov2.data.datasets.HDF5Dataset import HDF5Dataset, SSLHDF5Dataset
from .datasets import ImageNet, ImageNet22k
from .samplers import EpochSampler, InfiniteSampler, ShardedInfiniteSampler
from wilds import get_dataset
from wilds.common.data_loaders import get_train_loader
from wilds.datasets.wilds_dataset import WILDSSubset

logger = logging.getLogger("dinov2")


class SamplerType(Enum):
    DISTRIBUTED = 0
    EPOCH = 1
    INFINITE = 2
    SHARDED_INFINITE = 3
    SHARDED_INFINITE_NEW = 4


def _make_bool_str(b: bool) -> str:
    return "yes" if b else "no"


def _make_sample_transform(image_transform: Optional[Callable] = None, target_transform: Optional[Callable] = None):
    def transform(sample):
        image, target = sample
        if image_transform is not None:
            image = image_transform(image)
        if target_transform is not None:
            target = target_transform(target)
        return image, target

    return transform


def _parse_dataset_str(dataset_str: str):
    tokens = dataset_str.split(":")

    name = tokens[0]
    kwargs = {}

    for token in tokens[1:]:
        key, value = token.split("=")
        assert key in ("root", "extra", "split")
        kwargs[key] = value

    if name == "ImageNet":
        class_ = ImageNet
        if "split" in kwargs:
            kwargs["split"] = ImageNet.Split[kwargs["split"]]
    elif name == "ImageNet22k":
        class_ = ImageNet22k
    else:
        raise ValueError(f'Unsupported dataset "{name}"')

    return class_, kwargs
import os
from typing import Callable, Optional
import random
from dinov2.data.datasets.HDF5Dataset import HDF5Dataset
from dinov2.data.datasets.HistopathologicalDataset import HistopathologicalDataset
from dinov2.data.augmentations import DataAugmentationDINO, DataAugmentationSupervised, DataAugmentationResize
import numpy as np
from torch.utils.data import random_split
import glob
import h5py
class WILDSSubsetNoLabels(WILDSSubset):
    def __getitem__(self, idx):
        x, _, metadata = self.dataset[self.indices[idx]]
        if self.transform is not None:
            x = self.transform(x)

        return x
from sklearn.model_selection import train_test_split
from PIL import Image
import gzip
import pickle
import pandas as pd
def load_patches_infos(self):
    """Load the patches information from the patches_info_filename attribute.

    Returns:
        pd.DataFrame: Dataframe with the patches information.
    """
    patches_info_filename = "/idiap/temp/avernhes/digitalhistopathology/results/TNBC/patches_info.pkl.gz"
    if patches_info_filename.endswith(".pkl.gz"):
        with gzip.open(patches_info_filename) as file:
            patches_info = pickle.load(file)
        patches_info = (
            pd.DataFrame.from_records(patches_info)
            .sort_values(by="name")
            .reset_index(drop=True)
            .rename(columns={"name": "index"})
            .set_index("index")
        )
    elif patches_info_filename.endswith(".csv"):
        patches_info = pd.read_csv(self.patches_info_filename).set_index("index")
    else:
        raise Exception("The file format for self.patches_info_filename is not supported. It needs a .pkl.gz or .csv!")
    return patches_info
def make_dataset(
    cfg,
    supervised: bool = False,
):
    """
    Creates a dataset with the specified parameters.

    Args:
        data_path: Path to the dataset.
        split: The dataset split to use ("train" or "test").
        transform: A transform to apply to images.
        target_transform: A transform to apply to targets.

    Returns:
        The created dataset.
    """
    dino_transform = DataAugmentationDINO(
        cfg.crops.global_crops_scale,
        cfg.crops.local_crops_scale,
        cfg.crops.local_crops_number,
        global_crops_size=cfg.crops.global_crops_size,
        local_crops_size=cfg.crops.local_crops_size,
    )
    transform_resize = DataAugmentationResize(
        cfg.crops.global_crops_size,
    )

    if cfg.train.data_type == "camelyon":
        x_train_path = os.path.join(cfg.train.data_path, "camelyonpatch_level_2_split_train_x.h5")
        if supervised:

            y_train_path = os.path.join(cfg.train.data_path, "camelyonpatch_level_2_split_train_y.h5")
            train_dataset = HDF5Dataset(x_train_path, y_train_path, transform_resize)

            x_test_path = os.path.join(cfg.train.data_path, "camelyonpatch_level_2_split_test_x.h5")
            y_test_path = os.path.join(cfg.train.data_path, "camelyonpatch_level_2_split_test_y.h5")
            test_dataset = HDF5Dataset(x_test_path, y_test_path, transform_resize)

            x_validation_path = os.path.join(cfg.train.data_path, "camelyonpatch_level_2_split_valid_x.h5")
            y_validation_path = os.path.join(cfg.train.data_path, "camelyonpatch_level_2_split_valid_y.h5")
            validation_dataset = HDF5Dataset(x_validation_path, y_validation_path, transform_resize)

        ssl_dataset = SSLHDF5Dataset(
            [x_train_path, x_test_path, x_validation_path],
            transform=dino_transform,
        )
        if supervised:
            return ssl_dataset, train_dataset, validation_dataset, test_dataset
        else:
            return ssl_dataset
    if cfg.train.data_type == "tnbc":
        h5 = glob.glob(cfg.train.data_path + "/*hdf5")
        return SSLHDF5Dataset(h5, transform=dino_transform)
    if "wilds" in cfg.train.data_path:

        dataset = get_dataset(dataset="camelyon17", download=True)
        split_idx = list(range(len(dataset)))
        frac = 0.1
        if frac < 1.0:
            # Randomly sample a fraction of the split
            num_to_retain = int(np.round(float(len(split_idx)) * frac))
            split_idx = np.sort(np.random.permutation(split_idx)[:num_to_retain])
        # Initialize the WILDSSubset with the dataset, all indices, and the transform
        ssl_dataset = WILDSSubsetNoLabels(dataset, split_idx, transform=dino_transform)
        if supervised:
            train_dataset = dataset.get_subset("train", transform=transform_resize)
            validation_dataset = dataset.get_subset("val", transform=transform_resize)
            test_dataset = dataset.get_subset("test", transform=transform_resize)

            return ssl_dataset, train_dataset, validation_dataset, test_dataset
        else:
            return ssl_dataset
    images_files = [
        f
        for f in os.listdir(cfg.train.data_path)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif"))
    ]
    random.shuffle(images_files)
    train_images = images_files
    train_dataset = HistopathologicalDataset(cfg.train.data_path, train_images, transform=dino_transform)

    logger.info(f"# of training samples: {len(train_dataset):,d}")
    return train_dataset


def _make_sampler(
    *,
    dataset,
    type: Optional[SamplerType] = None,
    shuffle: bool = False,
    seed: int = 0,
    size: int = -1,
    advance: int = 0,
) -> Optional[Sampler]:
    sample_count = len(dataset)

    if type == SamplerType.INFINITE:
        logger.info("sampler: infinite")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        return InfiniteSampler(
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
            advance=advance,
        )
    elif type in (SamplerType.SHARDED_INFINITE, SamplerType.SHARDED_INFINITE_NEW):
        logger.info("sampler: sharded infinite")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        # TODO: Remove support for old shuffling
        use_new_shuffle_tensor_slice = type == SamplerType.SHARDED_INFINITE_NEW
        return ShardedInfiniteSampler(
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
            advance=advance,
            use_new_shuffle_tensor_slice=use_new_shuffle_tensor_slice,
        )
    elif type == SamplerType.EPOCH:
        logger.info("sampler: epoch")
        if advance > 0:
            raise NotImplementedError("sampler advance > 0 is not supported")
        size = size if size > 0 else sample_count
        logger.info(f"# of samples / epoch: {size:,d}")
        return EpochSampler(
            size=size,
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
        )
    elif type == SamplerType.DISTRIBUTED:
        logger.info("sampler: distributed")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        if advance > 0:
            raise ValueError("sampler advance > 0 is invalid")
        return torch.utils.data.DistributedSampler(
            dataset=dataset,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )

    logger.info("sampler: none")
    return None


T = TypeVar("T")
from functools import partial


def make_data_loader(
    *,
    dataset,
    batch_size: int,
    cfg,
):
    """
    Creates a data loader with the specified parameters.

    Args:
        dataset: A dataset (third party, LaViDa or WebDataset).
        batch_size: The size of batches to generate.
        num_workers: The number of workers to use.
        shuffle: Whether to shuffle samples.
        seed: The random seed to use.
        sampler_type: Which sampler to use: EPOCH, INFINITE, SHARDED_INFINITE, SHARDED_INFINITE_NEW, DISTRIBUTED or None.
        sampler_size: The number of images per epoch (when applicable) or -1 for the entire dataset.
        sampler_advance: How many samples to skip (when applicable).
        drop_last: Whether the last non-full batch of data should be dropped.
        persistent_workers: maintain the workers Dataset instances alive after a dataset has been consumed once.
        collate_fn: Function that performs batch collation
    """
    # setup data preprocessing
    from dinov2.data import (
        SamplerType,
        collate_data_and_cast,
        MaskingGenerator,
    )

    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )
    collate_fn = partial(
        collate_data_and_cast,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        dtype=torch.half,
    )
    test = cfg.train.test

    sampler_type = SamplerType.EPOCH
    sampler = _make_sampler(
        dataset=dataset,
        type=sampler_type,
        shuffle=True,
        seed=42,
        size=-1,
        advance=0,
    )

    logger.info("using PyTorch data loader")
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=cfg.train.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

    try:
        logger.info(f"# of batches: {len(data_loader):,d}")
    except TypeError:  # data loader has no length
        logger.info("infinite data loader")
    return data_loader
