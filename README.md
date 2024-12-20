🆕 [2023-10-26] *Added DINOv2 backbones with registers, following [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588).*

# DINOv2 extended pre-training

[[`Paper #1`](https://arxiv.org/abs/2304.07193)] [`Paper #2`](https://arxiv.org/abs/2309.16588)] [[`Blog`](https://ai.facebook.com/blog/dino-v2-computer-vision-self-supervised-learning/)] [[`Demo`](https://dinov2.metademolab.com)] [[`BibTeX`](#citing-dinov2)]

This is a fork from DinoV2 original repo. This code is intended to facilitate extended pre-training.

## Requirement

This code has been developped for linux but may function on other OS.

First you have to instal the environement:

```bash
conda env create -f conda.yaml  
```

You may have a problem with cuml-cu12. This depend on your cuda version. For example if you are using cuda 11.7 you will have to change this line for cuml-cu11.

The code require a GPU to run because of the distributed training functions from dinov2. Ultimatly this should be fixable.

This code log the results using wandb you will need an account in order for the logging to work properly.

## Configuration of your extended pre-training

You can run the training using:

```bash
PYTHONPATH=$(pwd) python dinov2/train/train.py config_file_name experience_name
#For example
PYTHONPATH=$(pwd) python dinov2/train/train.py uni uni_explora
```

The diffrent configuration are stored in `configs` folder. Args from `ssl_default_config.yaml` will be used if no config file is given and if an argument is not specified in the selected configuration file.

## Pretrained models

Currently only 2 models are trainable from the get go. In order to train other models you will need to create the corresponding ViT architecture using the yaml and modify the function `def load_weights(student, teacher, args). `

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

## yaml parameters

The class used is HistopathologicalDataset you need to create a folder with your images and a folder where you are going to save your models specify them in the yaml as

```yaml
train:
  data_path:
  output_dir: 
```

The `wandb` parameter controle if wandb is used for logging or not.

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

The rest of the parameters are standard dino paraameters.

## Guide for choosing the parameters

Taking the same parameters from pre-training is a good idea in generql. That beeing said, I've found that some parameters are capable of performance improovement with more hyperparameter tuning:

1. Learning rate: is controled by a cosine scheduler there is no warmup time because it's not usefull for an extended pre-training. You will have to find it yourself it can be vastly different than the one used for pre-training.
2. Batch_size can be extremely lower than during pre-training given the lower diversity of the data. I have found success with a 16 batch_size.
3. Momentum and weight decay are crutial in general using a con (it's not a continuation)

## Citing DINOv2

If you find this repository useful, please consider giving a star ⭐️ and citation :t-rex::

```
@misc{oquab2023dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timothée and Moutakanni, Theo and Vo, Huy V. and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and Howes, Russell and Huang, Po-Yao and Xu, Hu and Sharma, Vasu and Li, Shang-Wen and Galuba, Wojciech and Rabbat, Mike and Assran, Mido and Ballas, Nicolas and Synnaeve, Gabriel and Misra, Ishan and Jegou, Herve and Mairal, Julien and Labatut, Patrick and Joulin, Armand and Bojanowski, Piotr},
  journal={arXiv:2304.07193},
  year={2023}
}
```

```
@misc{darcet2023vitneedreg,
  title={Vision Transformers Need Registers},
  author={Darcet, Timothée and Oquab, Maxime and Mairal, Julien and Bojanowski, Piotr},
  journal={arXiv:2309.16588},
  year={2023}
}
```
