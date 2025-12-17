# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
# It has been modified from the original version by SPDX-FileContributor: Albin Vernhes <albin.vernhes@idiap.ch>

from ast import arg
import math
import logging
import os
from xxlimited import new

from omegaconf import OmegaConf

import dinov2.distributed as distributed
from dinov2.logging import setup_logging
from dinov2.utils import utils
import omegaconf

import itertools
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


# def get_cfg_from_file(config_file):
#     default_cfg = OmegaConf.load(os.path.join("configs", "ssl_default_config.yaml"))
#     cfg = OmegaConf.load(os.path.join("configs", config_file + ".yaml"))
#     cfg = OmegaConf.merge(default_cfg, cfg)
#     return cfg
def get_cfg_from_file(config_file):
    # Check if config_file is already a full path (contains / and extension)
    if ('/' in config_file or '\\' in config_file) and '.' in os.path.basename(config_file):
        # It's already a full path
        config_path = config_file
    else:
        # It's just a filename, construct the path
        config_path = os.path.join("config", "extended_pretraining", config_file + ".yaml")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
        
    default_cfg = OmegaConf.load(os.path.join("config", "extended_pretraining", "ssl_default_config.yaml"))
    cfg = OmegaConf.load(config_path)
    cfg = OmegaConf.merge(default_cfg, cfg)
    return cfg
import omegaconf



def ensure_list(value):
    """Ensure the value is a list (wrap it if needed)."""
    return value if isinstance(value, omegaconf.listconfig.ListConfig) else [value]

def generate_linked_configs(cfg):
    """Generate configurations with linked grid search parameters while handling single values. The koleo and kde loss are linked , batch size and train strategy are linked, and the head_n_prototypes from ibot and dino are linked. """
    # Ensure train_strategy & batch_size are lists
    train_batches = ensure_list(cfg.train.batch_size)
    train_strategies = ensure_list(cfg.student.train_strategy)

    # Ensure head_n_prototypes are lists
    dino_prototypes = ensure_list(cfg.dino.head_n_prototypes)
    ibot_prototypes = ensure_list(cfg.ibot.head_n_prototypes)

    # Ensure loss parameters are lists
    koleo_weights = ensure_list(cfg.dino.koleo_loss_weight)
    kde_losses = ensure_list(cfg.dino.kde_loss_weight)
    kde_kappas = ensure_list(cfg.dino.kde_kappa)
    output_dirs = ensure_list(cfg.train.output_dir)

    # Generate configurations
    configs = []
    for i in range(len(train_batches)):
        for m in range(len(koleo_weights)):
            for k in range(len(dino_prototypes)):
                new_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))  # Deep copy
                # Assign linked parameters
                new_cfg.train.batch_size = train_batches[i]
                new_cfg.student.train_strategy = train_strategies[i]
                new_cfg.dino.head_n_prototypes = dino_prototypes[k]
                new_cfg.ibot.head_n_prototypes = ibot_prototypes[k]
                new_cfg.dino.koleo_loss_weight = koleo_weights[m]
                new_cfg.dino.kde_loss_weight = kde_losses[m]
                new_cfg.dino.kde_kappa = kde_kappas[m]
                new_cfg.train.output_dir = output_dirs[
                    i * len(koleo_weights) * len(dino_prototypes) + m * len(dino_prototypes) + k
                ]

                configs.append(new_cfg)

    return configs
