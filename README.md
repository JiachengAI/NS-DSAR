
# NS-DSAR

**Zero-Shot SAR Image Restoration via Measurement-Consistent Null-Space Dual-Statistics Regularization**

## 方法简介

NS-DSAR 是一种基于观测一致性与零空间双统计自适应正则化的零样本 SAR 图像恢复方法。

该方法利用预训练扩散模型作为图像先验，根据像素响应与局部标准差构建双统计空间权重，在观测一致性校正后计算正则梯度，并沿退化算子的零空间进行修正，在保持观测一致性的条件下改善图像恢复精度。整个恢复过程无需使用 SAR 数据重新训练或微调扩散模型。

本项目支持以下图像恢复任务：

- 压缩感知（Compressed Sensing）
- 各向异性去模糊（Anisotropic Deblurring）
- 高斯去模糊（Gaussian Deblurring）

## 预训练模型

本项目采用 ImageNet 256 × 256 无条件扩散模型作为预训练先验。

请点击[下载预训练模型](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt)，并将下载后的模型放入：

```text
exp/logs/imagenet/
```

模型文件路径为：

```text
exp/logs/imagenet/256x256_diffusion_uncond.pt
```

## 数据集

本项目在 SSDD 和 HRSID 两个 SAR 舰船数据集上进行实验。请从以下链接下载原始数据集，并按照实验设置完成图像预处理。

### SSDD

请从 [SSDD 官方仓库](https://github.com/TianwenZhang0825/Official-SSDD) 下载数据集。

将预处理后的测试图像放入：

```text
SSDD_100/
```

### HRSID

请从 [HRSID 官方仓库](https://github.com/chaozhong2010/HRSID) 下载数据集。

将预处理后的测试图像放入：

```text
HRSID_100/
```

本项目实验中将输入图像统一处理为 256 × 256，并分别选取 100 幅图像进行测试。复现论文结果时，应使用与论文实验一致的测试图像及预处理方式。

## 项目结构

```text
NS-DSAR/
├── configs/
│   └── imagenet_256.yml
├── datasets/
├── functions/
│   ├── svd_ddnm.py
│   └── svd_operators.py
├── guided_diffusion/
│   └── diffusion.py
├── exp/
│   ├── logs/
│   │   └── imagenet/
│   │       └── 256x256_diffusion_uncond.pt
│   └── image_samples/
├── SSDD_100/
├── HRSID_100/
├── main.py
└── README.md
```

## 实验运行

### 1. 压缩感知（25%采样率）

#### SSDD

```bash
python main.py --ni --config imagenet_256.yml --path_y ./SSDD_100 --eta 0.85 --deg "cs_blockbased" --deg_scale 0.25 --sigma_y 0. --seed 1234 -i SSDD_CS25_NSDSAR --NS-DSAR
```

#### HRSID

```bash
python main.py --ni --config imagenet_256.yml --path_y ./HRSID_100 --eta 0.85 --deg "cs_blockbased" --deg_scale 0.25 --sigma_y 0. --seed 1234 -i HRSID_CS25_NSDSAR --NS-DSAR
```

### 2. 各向异性去模糊

#### SSDD

```bash
python main.py --ni --config imagenet_256.yml --path_y ./SSDD_100 --eta 0.85 --deg "deblur_aniso" --sigma_y 0. --seed 1234 -i SSDD_DeblurAniso_NSDSAR --NS-DSAR
```

#### HRSID

```bash
python main.py --ni --config imagenet_256.yml --path_y ./HRSID_100 --eta 0.85 --deg "deblur_aniso" --sigma_y 0. --seed 1234 -i HRSID_DeblurAniso_NSDSAR --NS-DSAR
```

### 3. 高斯去模糊

#### SSDD

```bash
python main.py --ni --config imagenet_256.yml --path_y ./SSDD_100 --eta 0.85 --deg "deblur_gauss" --sigma_y 0. --seed 1234 -i SSDD_DeblurGauss_NSDSAR --NS-DSAR
```

#### HRSID

```bash
python main.py --ni --config imagenet_256.yml --path_y ./HRSID_100 --eta 0.85 --deg "deblur_gauss" --sigma_y 0. --seed 1234 -i HRSID_DeblurGauss_NSDSAR --NS-DSAR
```

## 默认参数

| Parameter | Symbol | Value |
| :--- | :---: | :---: |
| Response threshold | τ | 0.20 |
| Steepness coefficient | γ | 15 |
| Regularization step size | λ | 0.05 |
| Noise scaling coefficient | ρ | 0.50 |
| Sampling coefficient | η | 0.85 |
| Local window size | k | 7 × 7 |
| Diffusion timesteps | T | 1000 |
| Sampling steps | S | 100 |
| Random seed | — | 1234 |

论文主实验采用 100 步反向扩散采样，不启用时间回跳。请确保配置文件 `configs/imagenet_256.yml` 中的设置与论文保持一致。

## 实验环境

本项目基于 PyTorch 实现，论文主实验在 NVIDIA GeForce RTX 4090 GPU 上完成。

## 实验结果

恢复后的 SAR 图像及评价结果保存在：

```text
exp/image_samples/
```

采用 PSNR、SSIM 和 LPIPS 等指标评价图像恢复性能。

## Acknowledgements

This work builds upon pretrained diffusion models,
DDNM, and Equivariant Sampling (EquS).

We thank the authors of these methods and the
contributors of the SSDD and HRSID datasets for
making their work publicly available.

