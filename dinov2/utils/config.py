# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from ast import arg
import math
import logging
import os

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


def write_config(cfg, output_dir, name="config.yaml"):
    saved_cfg_path = os.path.join(output_dir, name)
    with open(saved_cfg_path, "w") as f:
        OmegaConf.save(config=cfg, f=f)
    return saved_cfg_path

def get_cfg_from_file(config_file):
    default_cfg = OmegaConf.load(os.path.join("../", "configs", "ssl_default_config.yaml"))
    cfg = OmegaConf.load(os.path.join("../", "configs", config_file + ".yaml"))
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


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg_from_file(args)
    default_setup()
    apply_scaling_rules_to_cfg(cfg)
    write_config(cfg, '')
    return cfg
