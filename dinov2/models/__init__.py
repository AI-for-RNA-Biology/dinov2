# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from ast import arg
from hmac import new
import logging
from turtle import st

import timm
from timm.layers import SwiGLUPacked
from . import vision_transformer as vits
from timm.models.vision_transformer import VisionTransformer, _convert_dinov2
import copy
from typing import Union, List

logger = logging.getLogger("dinov2")
import torch
from dinov2.layers.block import NestedTensorBlock
import re
from typing import Dict
import torch


def _inverse_convert_dinov2(
    state_dict: Dict[str, torch.Tensor],
    flip_ftow: bool = False,
) -> Dict[str, torch.Tensor]:
    out_dict = {}

    # Restore the mask_token if it was present
    if "mask_token" in state_dict:
        out_dict["mask_token"] = state_dict.pop("mask_token")
    if "reg_token" in state_dict:
        out_dict["register_tokens"] = state_dict.pop("reg_token")
    for k, v in state_dict.items():
        if flip_ftow:
            if re.match(r"blocks\.(\d+)\.mlp\.fc1\.(?:weight|bias)", k):
                out_dict[k.replace("fc1", "w12")] = v
                continue
            elif re.match(r"blocks\.(\d+)\.mlp\.fc2\.(?:weight|bias)", k):
                out_dict[k.replace("fc2", "w3")] = v
                continue
        if re.match(r"blocks\.(\d+)\.attn\.(?:qkv)\.(?:weight|bias)", k):
            split_qkv_weights(out_dict, k, v)
            continue
        out_dict[k] = v

    return out_dict


def split_qkv_weights(ouput_dict, layer_name, qkv):

    dim = qkv.shape[0]
    q_weight, k_weight, v_weight = torch.chunk(qkv, 3, dim=0)

    ouput_dict[layer_name.replace("qkv", "q_proj")] = q_weight
    ouput_dict[layer_name.replace("qkv", "k_proj")] = k_weight
    ouput_dict[layer_name.replace("qkv", "v_proj")] = v_weight


from torch import mode, nn
import os
def load_weights(student, teacher, args):
    # Load pretrained weights for both student and teacher models
    if args.pretrained_weights == "uni":
        model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
        flip_ftow = False
    elif args.pretrained_weights == "uni2":
        timm_kwargs = {
            "img_size": 224,
            "patch_size": 14,
            "depth": 24,
            "num_heads": 24,
            "init_values": 1e-5,
            "embed_dim": 1536,
            "mlp_ratio": 2.66667 * 2,
            "num_classes": 0,
            "no_embed_class": True,
            "mlp_layer": timm.layers.SwiGLUPacked,
            "act_layer": torch.nn.SiLU,
            "reg_tokens": 8,
            "dynamic_img_size": True,
        }
        model: timm.models.VisionTransformer = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs
        )
        print(model.pos_embed.shape)
        result = model.forward(torch.randn(1, 3, 224, 224))
        flip_ftow = True
    elif args.pretrained_weights == "prov-gigapath":
        model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
        flip_ftow = True
    elif args.pretrained_weights == "virchow":
        model = timm.create_model(
            "hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU
        )
        result = model.forward(torch.randn(1, 3, 224, 224))
        flip_ftow = True

    elif args.pretrained_weights:
        print("Loading weights from", os.path.join("/models", args.pretrained_weights))
        student.load_state_dict(torch.load(os.path.join("/models", args.pretrained_weights)))
        teacher.load_state_dict(torch.load(os.path.join("/models", args.pretrained_weights)))
        # Load the modified state_dict into the student and teacher models

        student.load_state_dict(new_state_dict)

        teacher.load_state_dict(new_state_dict)
        return student, teacher
    else:
        return student, teacher
    print("Loaded weights from", args.pretrained_weights)
    new_state_dict = _inverse_convert_dinov2(model.state_dict(), flip_ftow=flip_ftow)

    missing_keys, unexpected_keys = student.load_state_dict(new_state_dict, strict=False)
    if missing_keys:
        print("Missing keys in the state_dict:", missing_keys)
    if unexpected_keys:
        print("Unexpected keys in the state_dict:", unexpected_keys)
    teacher.load_state_dict(new_state_dict, strict=False)
    return student, teacher


def build_architecture_student_teacher(args, img_size):
    args.arch = args.arch.removesuffix("_memeff")
    if "vit" in args.arch:
        vit_kwargs = dict(
            img_size=img_size,
            patch_size=args.patch_size,
            init_values=args.layerscale,
            ffn_layer=args.ffn_layer,
            qkv_bias=args.qkv_bias,
            proj_bias=args.proj_bias,
            ffn_bias=args.ffn_bias,
        )

        teacher = vits.__dict__[args.arch](**vit_kwargs)

        student = vits.__dict__[args.arch](
            **vit_kwargs,
            drop_path_rate=args.drop_path_rate,
            drop_path_uniform=args.drop_path_uniform,
        )
        embed_dim = student.embed_dim
    return student, teacher, embed_dim


def build_vit_architecture(args, img_size=224):
    args.arch = args.arch.removesuffix("_memeff")
    if "vit" in args.arch:
        vit_kwargs = dict(
            img_size=img_size,
            patch_size=args.patch_size,
            init_values=args.layerscale,
            ffn_layer=args.ffn_layer,
            block_chunks=args.block_chunks,
            qkv_bias=args.qkv_bias,
            proj_bias=args.proj_bias,
            ffn_bias=args.ffn_bias,
            num_register_tokens=args.num_register_tokens,
            interpolate_offset=args.interpolate_offset,
            interpolate_antialias=args.interpolate_antialias,
        )
        model = vits.__dict__[args.arch](**vit_kwargs)

    return model


def build_model_from_cfg(args, img_size=224):
    img_size = args.crops.global_crops_size
    args = args.student
    student, teacher, embed_dim = build_architecture_student_teacher(args, img_size)
    if hasattr(args, 'pretrained_weights'):
        student, teacher = load_weights(student, teacher, args)
    if hasattr(args, 'train_strategy'):
        student, teacher = train_strategy(student, teacher, args)
    logger.info(f"OPTIONS -- architecture : embed_dim: {embed_dim}")

    return student, teacher, embed_dim


def train_strategy(student,teacher, args):
    if args.train_strategy == "explora":
        student = explora(student, number_of_unfreezed_blocks=1)
        teacher = explora(teacher, freeze=True, number_of_unfreezed_blocks=1)
        logger.info(f"OPTIONS -- train_strategy : explora")
    return student, teacher
from peft import LoraModel, LoraConfig


def explora(model, freeze=True, number_of_unfreezed_blocks=1):
    # Update the target modules path based on the printed structure
    num_blocks = model.n_blocks
    target_modules = []
    for i in range(num_blocks - number_of_unfreezed_blocks):
        target_modules.append(f"blocks.{i}.attn.q_proj")
        target_modules.append(f"blocks.{i}.attn.v_proj")

    config = LoraConfig(
        r=64,
        target_modules=target_modules,
        layers_to_transform=range(0, num_blocks - number_of_unfreezed_blocks),
    )
    model = LoraModel(model, config,"default")
    if freeze:
        for name, param in model.named_parameters():
            if "blocks" in name:
                block_number = int(name.split(".")[2])
                if block_number < num_blocks - number_of_unfreezed_blocks:
                    # Allow norm layers within the LoRA blocks to be trainable
                    if "norm" in name or "ls1.gamma" in name or "ls2.gamma" in name or "lora_A" in name or "lora_B" in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
                else:
                    param.requires_grad = True
            else:
                param.requires_grad = True

    return model
