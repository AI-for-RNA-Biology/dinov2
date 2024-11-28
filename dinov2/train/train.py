# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
from ast import arg
from IPython import embed, embed_kernel
from jax import config
from dinov2.data.samplers import EpochSampler
from dinov2.fsdp import FSDPCheckpointer
import argparse
import logging
import math
import os
from functools import partial
import torchvision
import warnings
import torchvision

# Disable torchvision beta transforms warning
torchvision.disable_beta_transforms_warning()

# Ignore xFormers availability warnings
warnings.filterwarnings("ignore", message="xFormers is available")

from fvcore.common.checkpoint import PeriodicCheckpointer
import torch

from dinov2.data import SamplerType, make_data_loader, make_dataset
from dinov2.data import collate_data_and_cast, DataAugmentationDINO, MaskingGenerator
import dinov2.distributed as distributed
from dinov2.logging import MetricLogger
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch import SSLMetaArch

torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default

logger = logging.getLogger("dinov2")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import sys

# Get the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Go three levels up
external_dir = os.path.abspath(os.path.join(current_dir, "../../.."))

# Add the external directory to sys.path
sys.path.append(external_dir)

import wandb
# from digitalhistopathology.embedding import compute_shannon_entropy_svd


def is_debugging():
    return any("ptvsd" in mod or "debugpy" in mod for mod in sys.modules)


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))


def build_schedulers(cfg, epoch_length, model):

    lr = dict(
        base_value=cfg.optim["base_lr"],
        final_value=cfg.optim["final_lr"],
        total_iters=cfg.optim["epochs"] * epoch_length,
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * epoch_length,
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * epoch_length,
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp_start"],
        final_value=cfg.teacher["teacher_temp_end"],
        total_iters=cfg.optim["epochs"] * epoch_length,
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[: cfg.optim["freeze_last_layer_epochs"] * epoch_length] = (
        0  # mimicking the original schedules
    )
    optimizer = build_optimizer(cfg, model.get_params_groups())

    logger.info("Schedulers ready.")

    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
        optimizer,
    )


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        param_group["lr"] = (last_layer_lr if is_last_layer else lr) * lr_multiplier

import torch
from torch.nn import Module
import sys


def remove_fsdp_layers(module):
    # Recursively traverse the model to find and replace FSDP-wrapped modules
    for name, child in module.named_children():
        # Check if the child module is FSDP-wrapped
        if isinstance(child, torch.distributed.fsdp.FullyShardedDataParallel):
            # Replace with the underlying module
            setattr(module, name, child._fsdp_wrapped_module)
            # Recur for nested modules
        remove_fsdp_layers(child)


def do_test(cfg, model, iteration):
    new_state_dict = model.teacher.state_dict()

    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(cfg.train.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        # save teacher checkpoint
        teacher_ckp_path = os.path.join(eval_dir, "teacher_checkpoint.pth")
        torch.save({"teacher": new_state_dict}, teacher_ckp_path)


def do_train(cfg, model, experience_name, resume=False):
    model.train()
    inputs_dtype = torch.half
    fp16_scaler = model.fp16_scaler  # for mixed precision training

    start_iter = 0
    # setup data preprocessing

    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )

    data_transform = DataAugmentationDINO(
        cfg.crops.global_crops_scale,
        cfg.crops.local_crops_scale,
        cfg.crops.local_crops_number,
        global_crops_size=cfg.crops.global_crops_size,
        local_crops_size=cfg.crops.local_crops_size,
    )

    collate_fn = partial(
        collate_data_and_cast,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        dtype=inputs_dtype,
    )
    test = cfg.train.test
    # setup data loaders
    if test:
        train_dataset, test_dataset = make_dataset(
            data_path=cfg.train.data_path,
            split=cfg.train.split,
            transform=data_transform,
            target_transform=lambda _: (),
            test=cfg.train.test,
        )
    else:
        train_dataset = make_dataset(
            data_path=cfg.train.data_path,
            split=cfg.train.split,
            transform=data_transform,
            target_transform=lambda _: (),
            test=cfg.train.test,
        )

    sampler_type = SamplerType.EPOCH
    train_data_loader = make_data_loader(
        dataset=train_dataset,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        seed=start_iter,  # TODO: Fix this -- cfg.train.seed
        sampler_type=sampler_type,
        sampler_advance=0,  # TODO: Fix this -- start_iter * cfg.train.batch_size,
        drop_last=True,
        collate_fn=collate_fn,
    )
    if test:
        test_data_loader = make_data_loader(
            dataset=test_dataset,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            shuffle=False,
            seed=start_iter,  # TODO: Fix this -- cfg.train.seed
            sampler_type=sampler_type,
            sampler_advance=0,  # TODO: Fix this -- start_iter * cfg.train.batch_size,
            drop_last=True,
            collate_fn=collate_fn,
        )
    epoch_length = len(train_data_loader)

    # training loop
    # setup optimizer

    (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
        optimizer,
    ) = build_schedulers(cfg, epoch_length, model)

    # checkpointer
    checkpointer = FSDPCheckpointer(model, cfg.train.output_dir, optimizer=optimizer, save_to_disk=True)

    max_epoch = cfg.optim.epochs

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=epoch_length,
        max_iter=max_epoch * epoch_length,
        max_to_keep=3,
    )

    iteration = start_iter
    last_average_test_loss = math.inf
    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"
    remove_fsdp_layers(model.student.backbone.module)
    remove_fsdp_layers(model.teacher.backbone.module)
    # Print the different data name keys present in train_data_loader and test_data_loader and their data type

    # Check if wandb logging is enabled
    if not is_debugging():
        wandb.watch(model, log="all")

    for epoch in range(1, max_epoch + 1):
        epoch_losses = []
        for data in metric_logger.log_every(train_data_loader, print_freq=10, header=header):
            current_batch_size = data["collated_global_crops"].shape[0] / 2
            if iteration >= max_epoch * epoch_length:
                break

            # apply schedules

            lr = lr_schedule[iteration]
            wd = wd_schedule[iteration]
            mom = momentum_schedule[iteration]
            teacher_temp = teacher_temp_schedule[iteration]
            last_layer_lr = last_layer_lr_schedule[iteration]
            apply_optim_scheduler(optimizer, lr, wd, last_layer_lr)

            # compute losses

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss_dict = model.forward_backward(data, teacher_temp=teacher_temp)

            # clip gradients

            if fp16_scaler is not None:
                if cfg.optim.clip_grad:
                    fp16_scaler.unscale_(optimizer)
                    for v in model.student.values():
                        v.clip_grad_norm_(cfg.optim.clip_grad)
                fp16_scaler.step(optimizer)
                fp16_scaler.update()
            else:
                if cfg.optim.clip_grad:
                    for v in model.student.values():
                        v.clip_grad_norm_(cfg.optim.clip_grad)
                loss_dict["total_loss"].backward()
                optimizer.step()

            # perform teacher EMA update

            model.update_teacher(mom)

            # logging

            if distributed.get_global_size() > 1:
                for v in loss_dict.values():
                    torch.distributed.all_reduce(v)
            loss_dict_reduced = {k: v.item() / distributed.get_global_size() for k, v in loss_dict.items()}

            if math.isnan(sum(loss_dict_reduced.values())):
                logger.info("NaN detected")
                raise AssertionError
            losses_reduced = sum(loss for loss in loss_dict_reduced.values())

            # Log metrics to wandb
            if not is_debugging():
                wandb.log(
                    {
                        "lr": lr,
                        "wd": wd,
                        "momentum": mom,
                        "last_layer_lr": last_layer_lr,
                        "teacher_temp": teacher_temp,
                        "total_loss": losses_reduced,
                        **loss_dict_reduced,
                    }
                )
            else:
                metric_logger.update(lr=lr)
                metric_logger.update(wd=wd)
                metric_logger.update(mom=mom)
                metric_logger.update(last_layer_lr=last_layer_lr)
                metric_logger.update(current_batch_size=current_batch_size)
                metric_logger.update(total_loss=losses_reduced, **loss_dict_reduced)

            epoch_losses.append(losses_reduced)
            iteration += 1

        avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        logger.info("Epoch {} done. Average training loss: {:.4f}".format(epoch, avg_epoch_loss))

        # Log average epoch loss to wandb
        if not is_debugging():
            wandb.log({"avg_epoch_loss": avg_epoch_loss, "epoch": epoch})
        if test:
            encodings = torch.empty(len(test_data_loader) * cfg.train.batch_size * 2, model.embed_dim, device=device)
            # test loop
            test_losses = []
            model.eval()
            with torch.no_grad():
                for i, data in enumerate(test_data_loader):
                    # Ensure correct dtype
                    with torch.cuda.amp.autocast():
                        loss_dict, _, encodings[cfg.train.batch_size * i * 2 : cfg.train.batch_size * (i + 1) * 2] = (
                            model.forward_dinov2(data, teacher_temp=teacher_temp)
                        )
                    if distributed.get_global_size() > 1:
                        for v in loss_dict.values():
                            torch.distributed.all_reduce(v)
                    loss_dict_reduced = {k: v.item() / distributed.get_global_size() for k, v in loss_dict.items()}
                    test_losses.append(sum(loss for loss in loss_dict_reduced.values()))
                start_time = time.time()
                # raw, denoised = compute_shannon_entropy_svd(encodings)
                end_time = time.time()

                execution_time = end_time - start_time
                # logger.info(f"Shannon entropy raw: {raw:.8f}, denoised: {denoised:.8f}")
                logger.info(f"Shannon entropy computation time: {execution_time:.4f} seconds")

                # Logging
                if not is_debugging():
                    # wandb.log({"raw_shannon_entropy": raw, "denoised_shannon_entropy": denoised, "epoch": epoch})
                    wandb.log({"avg_epoch_loss": avg_epoch_loss, "epoch": epoch})
            avg_test_loss = sum(test_losses) / len(test_losses)
            logger.info("Epoch {} test done. Average test loss: {:.4f}".format(epoch, avg_test_loss))
            if not is_debugging():
                wandb.log({"avg_test_loss": avg_test_loss})
            if avg_test_loss > last_average_test_loss:
                logger.info("Early stopping activated because test loss did not improve.")
                break
            last_average_test_loss = avg_test_loss
        checkpointer.save(experience_name, f"epoch_{epoch}", iteration=iteration, avg_epoch_loss=avg_epoch_loss)

        model.train()

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


import json
import time


def sanitize_config(cfg):
    sanitized_cfg = {}
    for k, v in cfg.items():
        try:
            json.dumps(v)  # Check if the value is JSON-serializable
            sanitized_cfg[k] = v
        except (TypeError, OverflowError):
            sanitized_cfg[k] = str(v)  # Convert non-serializable values to strings
    return sanitized_cfg
from dinov2.utils.config import get_cfg_from_file, write_config, apply_scaling_rules_to_cfg, default_setup

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        config_file = sys.argv[1]
    else:
        config_file = "ssl_default_config"

    cfg = get_cfg_from_file(config_file)
    default_setup()
    experience_name = write_config(cfg, name=config_file)

    # Sanitize the configuration object
    sanitized_cfg = sanitize_config(cfg)

    # Check if wandb logging is enabled in the config and not launched by pydebug
    if not is_debugging():
        # Initialize wandb with the sanitized configuration and set the run name
        wandb.init(project="dinov2_training", config=sanitized_cfg, name=config_file)
    apply_scaling_rules_to_cfg(cfg)

    model = SSLMetaArch(cfg).to(torch.device("cuda"))
    model.prepare_for_distributed_training()

    do_train(cfg, model, experience_name)
