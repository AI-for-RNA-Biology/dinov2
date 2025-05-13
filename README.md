# DINOv2 extended pre-training

This is a fork from [DinoV2 original repository](https://github.com/facebookresearch/dinov2). It has been adapted to facilitate extended pre-training of pathology foundation models using [ExPLoRA](https://arxiv.org/abs/2406.10973) or fully retraining the model.

## Installation

This code was developed on a 64-bit Debian GNU/Linux system (x86_64), running kernel version 6.1.0-26-amd64 (Debian 6.1.112-1), with dynamic preemption enabled (PREEMPT_DYNAMIC). It has been run on a NVIDIA GeForce RTX 3090 GPU, but should be compatible with other GPUs.


First you have to install the environement:

```bash
conda env create -f conda.yaml  
```

### FAQ: Environment problems

You may have a problem with cuml-cu12. This depend on your cuda version. For example if you are using cuda 11.7 you will have to install cuml-cu11 instead.


## Pretrained models

Currently, we have implemented models: [UNI](https://github.com/mahmoodlab/UNI), [UNI2](https://github.com/mahmoodlab/UNI) and [Virchow2](https://arxiv.org/abs/2408.00738). However, extented pre-training strategy has been implemented for UNI only, as it was the only model with available training parameters at the time of our study.

In order to train other models you will need to create the corresponding ViT architecture and modify the function `dinov2/dinov2/models/__init__.py/load_weights`.

<table>
  <thead>
    <tr>
      <th style="text-align: center;">Name</th>
      <th style="text-align: center;">Group</th>
      <th style="text-align: center;">Released</th>
      <th style="text-align: center;">SSL</th>
      <th style="text-align: center;">WSIs</th>
      <th style="text-align: center;">Tiles</th>
      <th style="text-align: center;">Patients</th>
      <th style="text-align: center;">Batch size</th>
      <th style="text-align: center;">Iterations</th>
      <th style="text-align: center;">Architecture</th>
      <th style="text-align: center;">Parameters</th>
      <th style="text-align: center;">Embed dim</th>
      <th style="text-align: center;">Input size</th>
      <th style="text-align: center;">Dataset</th>
      <th style="text-align: center;">Links</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: center;"><a href="https://www.nature.com/articles/s41591-024-02857-3">UNI</a></td>
      <td style="text-align: center;"><a href="https://faisal.ai">Mahmood Lab</a></td>
      <td style="text-align: center;">Aug 2023<a href="https://arxiv.org/abs/2308.15474v1">[*]</a></td>
      <td style="text-align: center;">DINOv2</td>
      <td style="text-align: center;"><b>100K</b></td>
      <td style="text-align: center;">100M</td>
      <td style="text-align: center;"></td>
      <td style="text-align: center;"></td>
      <td style="text-align: center;"></td>
      <td style="text-align: center;">ViT-L</td>
      <td style="text-align: center;"></td>
      <td style="text-align: center;">1024</td>
      <td style="text-align: center;">224</td>
      <td style="text-align: center;">proprietary (Mass-100K)</td>
      <td style="text-align: center;">
        <a href="https://github.com/mahmoodlab/UNI">
          <img src="https://raw.githubusercontent.com/FortAwesome/Font-Awesome/6.x/svgs/brands/github.svg" width="20">
        </a>
        <a href="https://huggingface.co/MahmoodLab/UNI">
          <img src="https://huggingface.co/datasets/huggingface/brand-assets/resolve/main/hf-logo.svg" width="25">
        </a>
      </td>
    </tr>
    <tr>
      <td style="text-align: center;"><a href="https://arxiv.org/abs/2408.00738">Virchow 2</a></td>
      <td style="text-align: center;">
        <a href="https://paige.ai">Paige</a> /
        <a href="https://www.microsoft.com/en-us/research/lab/microsoft-health-futures">Microsoft</a>
      </td>
      <td style="text-align: center;">Aug 2024<a href="https://arxiv.org/abs/2408.00738v1">[*]</a></td>
      <td style="text-align: center;">DINOv2 (+ ECT and KDE)</td>
      <td style="text-align: center;"><b>3.1M</b></td>
      <td style="text-align: center;">2B</td>
      <td style="text-align: center;">230K</td>
      <td style="text-align: center;">4096</td>
      <td style="text-align: center;"></td>
      <td style="text-align: center;">ViT-H with 4 registers</td>
      <td style="text-align: center;">632M</td>
      <td style="text-align: center;">3584</td>
      <td style="text-align: center;">224</td>
      <td style="text-align: center;">proprietary (from MSKCC and international sites)</td>
      <td style="text-align: center;">
        <a href="https://huggingface.co/paige-ai/Virchow2">
          <img src="https://huggingface.co/datasets/huggingface/brand-assets/resolve/main/hf-logo.svg" width="25">
        </a>
      </td>
    </tr>
  </tbody>
</table>

## Extended pre-training

You can run the extended pre-training using:

```bash
PYTHONPATH=$(pwd) python dinov2/train/train.py path_to_your_config_file
```

The different configurations we used in our study are stored in `configs` folder. Args from `ssl_default_config.yaml` will be used if no config file is given and if an argument is not specified in the selected configuration file.

## Yaml parameters

Refer to [DinoV2](https://github.com/facebookresearch/dinov2) documentation for parameters that are were already present for self-supervised learning.

Other added parameters:
- `wandb`: controls if wandb is used for logging or not.  You will need an account in order for the logging to work properly. Otherwise the code will constantly print indications.
- `data_path`: path to your patches dataset
- `data_type`: use `images` if you store all your patches in the given `data_path`, or `hdf5` if you store them in a .hdf5 file. The patches will be resized to 224 * 224 pixels.
You will then have to complete `data_path` and `output_dir`.
- `train_strategy`: `explora` or `full` for the extended-pretraining strategy. Default is set to `full`.
- `kde_loss_weight`: weight for the KDE loss
- `kde_kappa`: kappa argument in the KDE loss
- `koleo_loss_weight`: weight for the KoLeo loss

```yaml
wandb:
train:
  data_type:
  data_path:
  output_dir: 
  
student:
  train_strategy:
  pretrained_weights:

dino:
  kde_loss_weight: 
  kde_kappa: 
  koleo_loss_weight:
```
## Third-party code
- argparse
- ast
- collections
- copy
- csv
- dataclasses
- datetime
- enum
- functools
- fvcore
- gettext
- glob
- gzip
- h5py
- hmac
- io
- itertools
- json
- logging
- math
- mim
- mmap
- numpy
- omegaconf
- opencv
- os
- pandas
- pathlib
- peft
- pickle
- pillow
- plism
- random
- re
- regex
- socket
- subprocess
- submitit
- sys
- setuptools
- threading
- time
- timm
- torch
- torchvision
- tqdm
- turtle
- typing
- urllib
- wandb
- warnings