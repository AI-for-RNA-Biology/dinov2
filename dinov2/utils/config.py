# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from ast import arg
import math
import logging
import os

from jax import config
from omegaconf import OmegaConf

import dinov2.distributed as distributed
from dinov2.logging import setup_logging
from dinov2.utils import utils


logger = logging.getLogger("dinov2")


def apply_scaling_rules_to_cfg(cfg):  # to fix
    if cfg.optim.scaling_rule == "sqrt_wrt_1024":
        base_lr = cfg.optim.base_lr
        cfg.optim.lr = base_lr
        cfg.optim.lr *= math.sqrt(cfg.train.batch_size * distributed.get_global_size() / 1024.0)
        logger.info(f"sqrt scaling learning rate; base: {base_lr}, new: {cfg.optim.lr}")
    else:
        raise NotImplementedError
    return cfg


def write_config(cfg, output_dir="config_saves", name="config.yaml"):
    saved_cfg_path = os.path.join(output_dir, name)

    if os.path.exists(saved_cfg_path):
        base, ext = os.path.splitext(saved_cfg_path)
        counter = 1
        new_saved_cfg_path = f"{base}_{counter}{ext}"
        while os.path.exists(new_saved_cfg_path):
            counter += 1
            new_saved_cfg_path = f"{base}_{counter}{ext}"
        saved_cfg_path = new_saved_cfg_path

    with open(saved_cfg_path, "w") as f:
        OmegaConf.save(config=cfg, f=f)

    path_parts = saved_cfg_path.split(os.sep)

    # Remove the first part
    new_path = os.path.join(*path_parts[1:])

    return new_path


def get_cfg_from_file(config_file):
    default_cfg = OmegaConf.load(os.path.join("configs", "ssl_default_config.yaml"))
    cfg = OmegaConf.load(os.path.join("configs", config_file + ".yaml"))
    cfg = OmegaConf.merge(default_cfg, cfg)
    return cfg


def default_setup():
    distributed.enable(overwrite=True)
    seed = 0
    rank = distributed.get_global_rank()

    global logger
    setup_logging(output='', level=logging.INFO)
    logger = logging.getLogger("dinov2")

    utils.fix_random_seeds(seed + rank)
    logger.info("git:\n  {}\n".format(utils.get_sha()))
