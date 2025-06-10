# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.
# It has been modified from the original version by SPDX-FileContributor: Albin Vernhes <albin.vernhes@idiap.ch>

import copy
import os
from typing import Any

import torch
import dinov2.distributed as distributed
from functools import partial
from fvcore.common.checkpoint import Checkpointer


def rankstr():
    return f"rank_{distributed.get_global_rank()}"

import torch
import os
from typing import Any
from peft import LoraModel


class SingleGPUCheckpointer(Checkpointer):

    def __init__(self, model, save_dir, optimizer=None, save_to_disk=True):
        super().__init__(model, save_dir, optimizer=optimizer, save_to_disk=save_to_disk)

    def save(self, save_dir, name: str) -> None:
        basename = f"{name}.pth"
        os.makedirs(save_dir, exist_ok=True)
        save_file = os.path.join(save_dir, basename)

        self.logger.info("Saving checkpoint to {}".format(save_file))
        if self.model.student.backbone is LoraModel:
            model = self.model.student.backbone.merge_and_unload()
        else:
            model = self.model.student.backbone
        torch.save(model, save_file)

    def load(self, *args, **kwargs):
        return self.model.student.backbone.merge_and_unload()

    def has_checkpoint(self) -> bool:
        save_file = os.path.join(self.save_dir, "last_checkpoint")
        return self.path_manager.exists(save_file)

    def get_checkpoint_file(self) -> str:
        save_file = os.path.join(self.save_dir, "last_checkpoint")
        try:
            with self.path_manager.open(save_file, "r") as f:
                last_saved = f.read().strip()
        except IOError:
            return ""
        return os.path.join(self.save_dir, last_saved)

    def tag_last_checkpoint(self, last_filename_basename: str) -> None:
        save_file = os.path.join(self.save_dir, "last_checkpoint")
        with self.path_manager.open(save_file, "w") as f:
            f.write(last_filename_basename)
