# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from ast import arg
import logging
from re import S
from cv2 import log
from jax import config
from numpy import block, number
from sympy import false, im
import timm

from . import vision_transformer as vits


logger = logging.getLogger("dinov2")
import torch
from PIL import Image


def split_qkv_weights(state_dict, layer_name):
    qkv = state_dict.pop(layer_name)

    dim = qkv.shape[0]
    q_weight, k_weight, v_weight = torch.chunk(qkv, 3, dim=0)

    state_dict[layer_name.replace("qkv", "q_proj")] = q_weight
    state_dict[layer_name.replace("qkv", "k_proj")] = k_weight
    state_dict[layer_name.replace("qkv", "v_proj")] = v_weight


def convert_to_vit(model, arch):
    state_dict = model.state_dict()

    # Modify the state_dict keys
    new_state_dict = {}
    if arch == "vit_giant2":
        block_group_size = 10
    else:
        block_group_size = 6
    for layer_name in state_dict.keys():
        parts = layer_name.split(".")
        if parts[0] == "blocks":
            # Extract the block index
            block_idx = int(parts[1])

            # Calculate the new group and subgroup
            new_group = block_idx // block_group_size  # integer division

            # Construct the new layer name by inserting the subgroup into the block index
            new_layer_name = f"blocks.{new_group}.{block_idx}.{'.'.join(parts[2:])}"
            # Add the new layer name to the new_state_dict
            new_state_dict[new_layer_name] = state_dict[layer_name]
        else:
            new_state_dict[layer_name] = state_dict[layer_name]

    # Split qkv weights and update the new_state_dict
    for layer_name in list(new_state_dict.keys()):
        if "attn.qkv" in layer_name:
            split_qkv_weights(new_state_dict, layer_name)

    return new_state_dict

import os
def load_weights(student, teacher, args):
    # Load pretrained weights for both student and teacher models
    if args.pretrained_weights == "uni":
        model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
    elif args.pretrained_weights == "prov-gigapath":
        model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    elif args.pretrained_weights == "prism":
        model = AutoModel.from_pretrained("paige-ai/Prism", trust_remote_code=True)
    else:
        print("Loading weights from", os.path.join("/pretrained_models", args.pretrained_weights))
        student.load_state_dict(torch.load(os.path.join('/pretrained_models',args.pretrained_weights)))
        teacher.load_state_dict(torch.load(os.path.join("/pretrained_models", args.pretrained_weights)))
        # Load the modified state_dict into the student and teacher models

        student.load_state_dict(new_state_dict)

        teacher.load_state_dict(new_state_dict)

    if model is not None:
        print("Loaded weights from", args.pretrained_weights)
        new_state_dict = convert_to_vit(model,args.arch)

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
            block_chunks=args.block_chunks,
            qkv_bias=args.qkv_bias,
            proj_bias=args.proj_bias,
            ffn_bias=args.ffn_bias,
            num_register_tokens=args.num_register_tokens,
            interpolate_offset=args.interpolate_offset,
            interpolate_antialias=args.interpolate_antialias,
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


from transformers import AutoModel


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
        student = explora(student,num_blocks=24, number_of_unfreezed_blocks=1)
        teacher = explora(teacher,freeze = True,num_blocks=24, number_of_unfreezed_blocks=1)
        logger.info(f"OPTIONS -- train_strategy : explora")
    return student, teacher
from peft import LoraModel, LoraConfig
import torchviz


def explora(model, freeze = True,num_blocks=24, number_of_unfreezed_blocks=1):
    #print(model)

    config = LoraConfig(
        r=64,  # The rank of the low-rank adaptation matrices
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=range(0,num_blocks - number_of_unfreezed_blocks),
    )
    model = LoraModel(model, config,"default")
    if freeze:
        for name, param in model.named_parameters():
            if "blocks" in name:
                block_number = int(name.split(".")[3])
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
