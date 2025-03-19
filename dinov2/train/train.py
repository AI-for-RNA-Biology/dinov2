import json
from re import L
import time
import sys
import os
import logging
import math
from onnx import save
import torch
import torchvision
import warnings
from functools import partial

from zmq import FD
from dinov2 import data
from dinov2.fsdp import FSDPCheckpointer
from fvcore.common.checkpoint import PeriodicCheckpointer
from dinov2.data import (
    make_data_loader,
    make_dataset,
)
import dinov2.distributed as distributed
from dinov2.logging import MetricLogger
from dinov2.utils.utils import CosineScheduler
from dinov2.train.ssl_meta_arch import SSLMetaArch
from dinov2.utils.config import get_cfg_from_file, apply_scaling_rules_to_cfg, default_setup, generate_linked_configs
import wandb
from peft import LoraModel
from plism import plism_metrics
import glob

# Disable torchvision beta transforms warning
torchvision.disable_beta_transforms_warning()

# Ignore xFormers availability warnings
warnings.filterwarnings("ignore", message="xFormers is available")

logger = logging.getLogger("dinov2")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


def do_train(cfg, model, save_dir, train_dataset, test_dataset=None):
    model.train()
    fp16_scaler = model.fp16_scaler
    train_data_loader = make_data_loader(
        dataset=train_dataset,
        batch_size=cfg.train.batch_size,
        cfg=cfg,
    )
    if cfg.train.test:
        test_data_loader = make_data_loader(
            dataset=test_dataset,
            batch_size=cfg.train.batch_size,
            cfg=cfg,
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

    iteration = 0
    last_average_test_loss = math.inf
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"
    remove_fsdp_layers(model.student.backbone.module)
    remove_fsdp_layers(model.teacher.backbone.module)
    remove_fsdp_layers(model.student.dino_head.module)

    # Check if wandb logging is enabled
    if cfg.wandb and not is_debugging():
        wandb.watch(model, log="all")

    for epoch in range(1, max_epoch + 1):
        epoch_losses = []
        for data in metric_logger.log_every(train_data_loader, print_freq=10, header=header):
            avg_epoch_loss = 0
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
            if cfg.wandb and not is_debugging():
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
        if cfg.wandb and not is_debugging():
            wandb.log({"avg_epoch_loss": avg_epoch_loss, "epoch": epoch})
        if cfg.train.test:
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

                # Logging
                if cfg.wandb and not is_debugging():
                    wandb.log({"avg_epoch_loss": avg_epoch_loss, "epoch": epoch})
            avg_test_loss = sum(test_losses) / len(test_losses)
            logger.info("Epoch {} test done. Average test loss: {:.4f}".format(epoch, avg_test_loss))
            if cfg.wandb and not is_debugging():
                wandb.log({"avg_test_loss": avg_test_loss})
            if avg_test_loss > last_average_test_loss:
                logger.info("Early stopping activated because test loss did not improve.")
                break
            last_average_test_loss = avg_test_loss
        
        checkpointer.save(save_dir, f"epoch_{epoch}")

        model.train()
    if cfg.student.train_strategy == 'explora':
        return model.student.backbone.module.merge_and_unload()
    else:
        return model.student.backbone.module

import omegaconf

def sanitize_config(cfg):
    sanitized_cfg = {}
    for k, v in cfg.items():
        try:
            json.dumps(v)  # Check if the value is JSON-serializable
            sanitized_cfg[k] = v
        except (TypeError, OverflowError):
            sanitized_cfg[k] = str(v)  # Convert non-serializable values to strings
    return sanitized_cfg

if __name__ == "__main__":
    # Parse command-line arguments
    if len(sys.argv) >= 1:
        config_file = sys.argv[1]
    else:
        config_file = "ssl_default_config"
    print(f"Using config file: {config_file}")


    # Load base config
    base_cfg = get_cfg_from_file(config_file)

    # Generate all possible configurations for grid search
    def contains_list(d):
        if isinstance(d, dict) or isinstance(d, omegaconf.dictconfig.DictConfig):
            return any(contains_list(v) for v in d.values())
        elif isinstance(d, omegaconf.listconfig.ListConfig):
            return True
        return False

    configs = generate_linked_configs(base_cfg) if contains_list(base_cfg) else [base_cfg]

    for idx, cfg in enumerate(configs):
        save_dir = cfg.train.output_dir[idx]
        print(f"Running experiment {idx + 1}/{len(configs)} named {save_dir}.")
        if cfg.skip_extended_pre_training:
            # List all files ending with .pth
            pth_files = glob.glob(os.path.join(save_dir, "*.pth"))

            # Sort files by modification date and take the last one
            latest_pth_file = max(pth_files, key=os.path.getmtime)

            print(f"Loading model from {latest_pth_file}")
            model = torch.load(latest_pth_file)

        else:

            # Setup dataset
            train_dataset = make_dataset(cfg=cfg, supervised=False)
            default_setup()

            # Sanitize configuration
            sanitized_cfg = sanitize_config(cfg)

            # Initialize wandb if enabled
            if cfg.get("wandb", False) and not is_debugging():
                wandb.init(project="dinov2_extended_pre-training", config=sanitized_cfg, name=save_dir.split("/")[-3:])

            apply_scaling_rules_to_cfg(cfg)

            # Initialize model
            model = SSLMetaArch(cfg).to(torch.device("cuda"))
            model.prepare_for_distributed_training()

            # Setup save directory

            # Train model
            model = do_train(cfg, model, save_dir, train_dataset)

        # Run evaluation if needed
        if "plism" in config_file:
            plism_metrics(model, save_dir)

    print("All grid search experiments completed.")
