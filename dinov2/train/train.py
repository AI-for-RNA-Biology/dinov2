# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
# It has been modified from the original version by SPDX-FileContributor: Albin Vernhes <albin.vernhes@idiap.ch>

import json
import sys
import os
import logging
import math
import torch
import torchvision
import warnings
from dinov2.fsdp import SingleGPUCheckpointer
from dinov2.data import make_data_loader, make_dataset
import dinov2.distributed as distributed
from dinov2.logging import MetricLogger
from dinov2.utils.utils import CosineScheduler, fix_random_seeds
from dinov2.train.ssl_meta_arch import SSLMetaArch
from dinov2.utils.config import get_cfg_from_file, apply_scaling_rules_to_cfg, generate_linked_configs
import wandb
# from plism import plism_metrics
import omegaconf
from torch.amp import GradScaler, autocast

# Disable torchvision beta transforms warning
torchvision.disable_beta_transforms_warning()

# Ignore xFormers availability warnings
warnings.filterwarnings("ignore", message="xFormers is available")

# Force deterministic behavior for reproducibility
# os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
# torch.use_deterministic_algorithms(True)
# torch.backends.cudnn.deterministic = True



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
    last_layer_lr_schedule.schedule[: cfg.optim["freeze_last_layer_epochs"] * epoch_length] = 0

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

def do_test(cfg, model, iteration):
    new_state_dict = model.teacher.state_dict()

    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(cfg.train.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        teacher_ckp_path = os.path.join(eval_dir, "teacher_checkpoint.pth")
        torch.save({"teacher": new_state_dict}, teacher_ckp_path)


def sanitize_config(cfg):
    sanitized_cfg = {}
    for k, v in cfg.items():
        try:
            json.dumps(v)
            sanitized_cfg[k] = v
        except (TypeError, OverflowError):
            sanitized_cfg[k] = str(v)
    return sanitized_cfg


from torch.nn.utils import clip_grad_norm_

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
    checkpointer = SingleGPUCheckpointer(model, cfg.train.output_dir, optimizer=optimizer, save_to_disk=True)

    max_epoch = cfg.optim.epochs

    iteration = 0
    last_average_test_loss = math.inf
    print(cfg.train.output_dir)
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"

    # Check if wandb logging is enabled
    if cfg.wandb and not is_debugging():
        wandb.watch(model, log="all")

    for epoch in range(1, max_epoch + 1):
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
            with autocast(enabled=cfg.compute_precision.grad_scaler, device_type="cuda"):
                loss_dict = model.forward_backward(data, teacher_temp=teacher_temp)

            # Calculate total loss
            total_loss = sum(loss for loss in loss_dict.values())

            # Backward pass and optimizer step with GradScaler
            if fp16_scaler is not None:
                if cfg.optim.clip_grad:
                    fp16_scaler.unscale_(optimizer)
                    clip_grad_norm_(
                        model.student.parameters(),
                        cfg.optim.clip_grad,
                    )
                fp16_scaler.step(optimizer)
                fp16_scaler.update()
            else:
                if cfg.optim.clip_grad:
                    clip_grad_norm_(
                        model.student.parameters(),
                        cfg.optim.clip_grad,
                    )
                optimizer.step()

            # perform teacher EMA update
            model.update_teacher(mom)

            # Log metrics to wandb
            if cfg.wandb and not is_debugging():
                wandb.log(
                    {
                        "lr": lr,
                        "wd": wd,
                        "momentum": mom,
                        "last_layer_lr": last_layer_lr,
                        "teacher_temp": teacher_temp,
                        "total_loss": total_loss,
                    }
                )

            iteration += 1
            if iteration % 10 == 0:
                print(
                    f"Iteration: {iteration + 1}/{max_epoch * epoch_length}, "
                    f"lr: {lr}, "
                    f"wd: {wd}, "
                    f"momentum: {mom}, "
                    f"last_layer_lr: {last_layer_lr}, "
                    f"teacher_temp: {teacher_temp}, "
                    f"total_loss: {total_loss}, "
                    f"gpu_memory: {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB"
                )

        # Log average epoch loss to wandb
        if cfg.wandb and not is_debugging():
            wandb.log({"avg_epoch_loss": avg_epoch_loss, "epoch": epoch})

        if cfg.train.test:
            encodings = torch.empty(
                len(test_data_loader) * cfg.train.batch_size * 2, model.embed_dim, device=torch.device("cuda")
            )
            # test loop
            test_losses = []
            model.eval()
            with torch.no_grad():
                for i, data in enumerate(test_data_loader):
                    # Ensure correct dtype
                    with autocast(enabled=cfg.compute_precision.grad_scaler):
                        loss_dict, _, encodings[cfg.train.batch_size * i * 2 : cfg.train.batch_size * (i + 1) * 2] = (
                            model.forward_dinov2(data, teacher_temp=teacher_temp)
                        )
                    loss_dict_reduced = {k: v.item() for k, v in loss_dict.items()}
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
        return model.student.backbone.merge_and_unload()
    else:
        return model.student.backbone


if __name__ == "__main__":

    fix_random_seeds(seed=42)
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

    # obtain the list of configs corresponding to the inputed yaml
    configs = generate_linked_configs(base_cfg) if contains_list(base_cfg) else [base_cfg]
    # Setup dataset
    train_dataset = make_dataset(cfg=configs[0], supervised=False)
    
    print(train_dataset, flush=True)

    for idx, cfg in enumerate(configs):
        save_dir = cfg.train.output_dir
        print(f"Running experiment {idx + 1}/{len(configs)} named {save_dir}.", flush=True)
        loss_name = 'KoLeo'
        if cfg.dino.koleo_loss_weight == 0:
            loss_name = 'KDE'
        print(f"Startegy: {cfg.student.train_strategy}, prototypes number: {cfg.dino.head_n_prototypes}, loss: {loss_name} ", flush=True)

        # Sanitize configuration
        sanitized_cfg = sanitize_config(cfg)

        # Initialize wandb if enabled
        if cfg.get("wandb", False) and not is_debugging():
            wandb.init(project="dinov2_extended_pre-training", config=sanitized_cfg, name=save_dir)

        apply_scaling_rules_to_cfg(cfg)

        # Initialize model
        model = SSLMetaArch(cfg).to(torch.device("cuda"))

        # Train model
        model = do_train(cfg, model, save_dir, train_dataset)

        # Run evaluation if needed
        # if "plism" in config_file:
        #     plism_metrics(model, save_dir)

    print("All grid search experiments completed.")
