# DINOv2 extended pre-training

This is a fork from DinoV2 original repo. This code is intended to facilitate extended pre-training of pathology foundation models using ExPLoRA or fully retraining the model.

## Requirement

This code has been developped for linux but may function on other OS.

First you have to instal the environement:

```bash
conda env create -f conda.yaml  
```

You may have a problem with cuml-cu12. This depend on your cuda version. For example if you are using cuda 11.7 you will have to change this line for cuml-cu11.

The code require a GPU to run because of the distributed training functions from dinov2. Ultimatly this should be fixable.

## Pretrained models

Currently only 3 models are trainable from the get go: UNI, UNI2 and Virchow2

In order to train other models you will need to create the corresponding ViT architecture using the yaml and modify the function `def load_weights(student, teacher, args). `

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

## Configuration of your extended pre-training

You can run the training using:

```bash
PYTHONPATH=$(pwd) python dinov2/train/train.py config_file_name
PYTHONPATH=$(pwd) python dinov2/train/train.py plism
```

The diffrent configurations that i've used are stored in `configs` folder. Args from `ssl_default_config.yaml` will be used if no config file is given and if an argument is not specified in the selected configuration file.

## Yaml parameters

Refere to [DinoV2](https://github.com/facebookresearch/dinov2) documentation for paramters that are already present for ssl.

The `wandb` parameter controle if wandb is used for logging or not.  You will need an account in order for the logging to work properly. Else the code will constantly print indications.

There are 2 possible `data_type` in order to contain the patches :

1. Use  `images` if you store every patch directly in your data
2. Use hdf5 if you store those images in an hdf5

Those images will be transformed into 224 * 224 images and inputed to the model in both case.

You will then have to complete `data_path` and `output_dir`.

```yaml
train:
  data_type:
  data_path:
  output_dir: 
```

For now there exist only 2 training strategies explora or default full training there is also a parameter to controle wich pretrained model you are using.

```
student:
  train_strategy:
  pretrained_weights:
```

Using this parameters you can controle the kde loss:

```yaml
dino:
  kde_loss_weight: 
  kde_kappa: 
```

The code use epoch instead of steps that are usind with the original DinoV2 repo

## Yaml parameters if you want to launch multiple trainings

The idea here is to grid search on multiple parameters. The grid search will for loop on 3 sets of parameters that will be contained in yaml lists :

1. The number of prototype in dino and ibot
2. The parameters in koleo and kde loss
3. Traning strategy and batch size

Consequently you will have to use a list as output_dir parameter.

An example of this type of training is the file [plism](configs/plism.yaml).
