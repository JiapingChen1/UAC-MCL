# Uncertain area correction and multi-scale consistency learning for semi-supervised endoscopic image segmentation

Authors: Dongzhi He, Jiaping Chen, Rui Zhang, Yu Liang, Yunqi Li

## Introduction

![teaser](figures/framework.png)

This paper proposes UAC-MCL, a novel semi-supervised framework that
addresses high prediction uncertainty and limited multi-scale adaptability in
endoscopic image segmentation.

## Running

### Environment

|  name   |     version     |
|:-------:|:---------------:|
|   GPU   | NVIDIA RTX 4090 |
| System  |  Ubuntu 22.04   |
| Python  |     3.12.3      |
| Pytorch |      2.5.1      |

### Data

The dataset should be organized as:

```
data
├─ Kvasir_SEG
│  ├── Train
│  │   ├── images
│  │   └── masks
│  ├── Valid
│  │   ├── images
│  │   └── masks
│  └── Test
│      ├── images
│      └── masks
├─ CVC_ClinicDB
│  ├── ...
├─ CVC_ColonDB
│  ├── ...
├─ ...
```

There are same file names in `images` and `masks` folders.

### Training
```shell
python train_model.py
```
### Testing
```shell
python test_model.py
```


# Reference Code

|     Name     |                   Link                    |
|:------------:|:-----------------------------------------:|
|      MT      | https://github.com/CuriousAI/mean-teacher |
|     UAMT     |     https://github.com/yulequan/UA-MT     |
|   PolypMix   |   https://github.com/YChienHung/PolypMix   |
|    SAMT_PCL     |     https://codeocean.com/capsule/1760199/tree/v1     |


Thanks for their work again.