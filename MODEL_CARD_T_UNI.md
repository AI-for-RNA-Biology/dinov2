SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
SPDX-FileContributor: Lisa Fournier <lisa.fournier@idiap.ch>
SPDX-License-Identifier: GPL-3.0-only

# Model Card for the T-UNI models

---
license: cc-by-nc-nd-4.0
language:
- en
tags:
- histology
- pathology
- vision
- pytorch
- self-supervised
- vit
---

## What are T-UNI?
T-UNI models are models obtained from extended pretraining on [UNI](https://github.com/mahmoodlab/UNI/tree/main) [[1]](#ref) using a small dataset of invasive cancer patches. 

Extended pretraining is performed using two different strategies:
- [ExPloRa](#https://arxiv.org/abs/2406.10973)
- full retraining

Extended pretraining has been tested using two different regularization losses on CLS tokens:
- KoLeo
- KDE

Finally, different number of prototypes have been tested:
- 4096
- 16384
655536

## Access

The models weights are available on [Zenodo](https://zenodo.org/records/15053890)

## UNI Description

- **Developed by:** Mahmood Lab AI for Pathology @ Harvard/BWH
- **Model type:** Pretrained vision backbone (ViT-L/16 via DINOv2) for multi-purpose evaluation on histopathology images
- **Pretraining dataset:** Mass-100K, sourced from private histology collections (BWH / MGH), in addition to slides from the public GTEx consortium.
- **Repository:** https://github.com/mahmoodlab/UNI
- **Paper:** https://www.nature.com/articles/s41591-024-02857-3
- **License:** CC-BY-NC-ND-4.0

### Training Details

- **Training data:** Mass-100K, a pretraining dataset (sourced from MGH, BWH, and GTEx) composed of 75,832,905  [256×256] and 24,297,995 [512×512] histology images at 20× resolution, sampled from 100,402 H&E WSIs (100,130,900 images in total).
- **Training regime:** fp16 using PyTorch-FSDP mixed-precision.
- **Training objective:** DINOv2 SSL recipe with the following losses:
  - DINO self-distillation loss with multi-crop
  - iBOT masked-image modeling loss
  - KoLeo regularization on [CLS] tokens
- **Training length:** 125,000 iterations with a batch size of 3072
- **Model architecture:** ViT-Large (0.3B params): Patch size 16, embedding dimension 1024, 16 heads, MLP FFN
- **Hardware used:** 4x8 Nvidia A100 80GB
- **Hours trained:** Approx 1024 GPU hours (32 hours total)
- **Cloud provider:** MGB ERIS Research Computing Core

## T-UNI description 

### Extended pre-training details

- **Extended pre-training data:** Invasive cancer patches from the [HER2 dataset](#https://zenodo.org/records/4751624), selected using k-NN relabeling. The invasive cancer is dataset composed of 54'311 [100x100] histology images at 10× resolution, sampled from 7 H&E WSIs.
- **Extended pre-training regime:** fp16 using PyTorch-FSDP mixed-precision.
- **Extended pre-training pre-training strategy:** ExPloRa or full 
- **Extended pre-training objective:** DINOv2 SSL recipe with the following losses:
  - DINO self-distillation loss with multi-crop
  - iBOT masked-image modeling loss
  - KoLeo regularization **OR** KDE regularization on [CLS] tokens 
- **Extended pre-training length:** 2170 iterations with a batch size of 25
- **Model architecture:** ViT-Large (0.3B params): Patch size 16, embedding dimension 1024, 16 heads, MLP FFN, 4K, 16K or 65K prototypes
- **Hardware used:** NVIDIA GeForce RTX 3090 GPU
- **Hours trained:** Approx 0.5 GPU hours (30 minutes)

## Software Dependencies

**Python Packages**
- torch>=2.0: https://pytorch.org
- xformers>=0.0.18: https://github.com/facebookresearch/xformers
- timm>=0.9.8: https://github.com/huggingface/pytorch-image-models

**Repositories**
- UNI: https://github.com/mahmoodlab/UNI
- DINOv2 (self-supervised learning): https://github.com/facebookresearch/dinov2
- CLAM (slide classification): https://github.com/mahmoodlab/CLAM
- Mask2Former (cell and tissue segmentation): https://github.com/facebookresearch/Mask2Former
- ViT-Adapter (cell and tissue segmentation): https://github.com/czczup/ViT-Adapter
- LGSSL (Linear Probe & Few-Shot Eval): https://github.com/mbanani/lgssl

## License and Terms of Use
UNI model and associated code are released under the CC-BY-NC-ND 4.0 license and may only be used for non-commercial, academic research purposes with proper attribution. Any commercial use, sale, or other monetization of the UNI model and its derivatives, which include models trained on outputs from the UNI model or datasets created from the UNI model, is prohibited and requires prior approval. Downloading the model requires prior registration on Hugging Face and agreeing to the terms of use. By downloading this model, you agree not to distribute, publish or reproduce a copy of the model. If another user within your organization wishes to use the UNI model, they must register as an individual user and agree to comply with the terms of use. Users may not attempt to re-identify the deidentified data used to develop the underlying model. If you are a commercial entity, please contact the corresponding author.


## Contact
Will be provided later.


## Acknowledgements
The project was built on top of [UNI](https://github.com/mahmoodlab/UNI), itself build on repositories such as [ViT](https://github.com/google-research/big_vision), [DINOv2](https://github.com/facebookresearch/dinov2), [LGSSL](https://github.com/mbanani/lgssl),  and [Timm](https://github.com/huggingface/pytorch-image-models/) (ViT model implementation). We thank the authors and developers for their contribution. 


## References

<a name="ref1"></a>
[1] Chen, Richard J., Tong Ding, Ming Y. Lu, Drew F. K. Williamson, Guillaume Jaume, Andrew H. Song, Bowen Chen, et al. 2024. “Towards a General-Purpose Foundation Model for Computational Pathology.” Nature Medicine 30 (3): 850–62.

```
