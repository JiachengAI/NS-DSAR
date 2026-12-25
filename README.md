
# NS-DSAR

**Zero-Shot SAR Image Restoration via Measurement-Consistent Null-Space Dual-Statistics Regularization**

## Overview

NS-DSAR is a zero-shot synthetic aperture radar (SAR) image restoration method based on measurement consistency and null-space dual-statistics adaptive regularization.

The method employs a pretrained diffusion model as the image prior and constructs spatially adaptive weights from pixel responses and local standard deviations. The regularization gradient is evaluated after measurement projection, and its null-space component is used to correct the image estimate while preserving measurement consistency under the exact-pseudoinverse assumption. No SAR-specific training or fine-tuning is required.

The following image restoration tasks are supported:

- Compressed Sensing
- Anisotropic Deblurring
- Gaussian Deblurring

## Pretrained Model

We use an unconditional diffusion model pretrained on ImageNet at a resolution of 256 × 256.

Download the [pretrained model](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt) and place it in the following directory:

```text
exp/logs/imagenet/
```

The complete model path should be:

```text
exp/logs/imagenet/256x256_diffusion_uncond.pt
```

## Datasets

Experiments are conducted on two SAR ship detection datasets: SSDD and HRSID. Download the original datasets from the official repositories and preprocess the images according to the experimental settings.

### SSDD

Download the dataset from the [official SSDD repository](https://github.com/TianwenZhang0825/Official-SSDD).

Place the preprocessed test images in:

```text
SSDD_100/
```

### HRSID

Download the dataset from the [official HRSID repository](https://github.com/chaozhong2010/HRSID).

Place the preprocessed test images in:

```text
HRSID_100/
```

For each dataset, 100 images are selected and resized to 256 × 256 pixels. To reproduce the reported results, use the same test images and preprocessing procedures as those employed in the paper.

## Project Structure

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
├── evaluation.sh
└── README.md
```

## Experiments

Use `--NS-DSAR` to activate the proposed method. All commands should be executed from the project root directory.

### 1. Compressed Sensing (25% Sampling Rate)

#### SSDD

```bash
python main.py --ni --config imagenet_256.yml --path_y ./SSDD_100 --eta 0.85 --deg "cs_blockbased" --deg_scale 0.25 --sigma_y 0. --seed 1234 -i SSDD_CS25_NSDSAR --NS-DSAR
```

#### HRSID

```bash
python main.py --ni --config imagenet_256.yml --path_y ./HRSID_100 --eta 0.85 --deg "cs_blockbased" --deg_scale 0.25 --sigma_y 0. --seed 1234 -i HRSID_CS25_NSDSAR --NS-DSAR
```

### 2. Anisotropic Deblurring

#### SSDD

```bash
python main.py --ni --config imagenet_256.yml --path_y ./SSDD_100 --eta 0.85 --deg "deblur_aniso" --sigma_y 0. --seed 1234 -i SSDD_DeblurAniso_NSDSAR --NS-DSAR
```

#### HRSID

```bash
python main.py --ni --config imagenet_256.yml --path_y ./HRSID_100 --eta 0.85 --deg "deblur_aniso" --sigma_y 0. --seed 1234 -i HRSID_DeblurAniso_NSDSAR --NS-DSAR
```

### 3. Gaussian Deblurring

#### SSDD

```bash
python main.py --ni --config imagenet_256.yml --path_y ./SSDD_100 --eta 0.85 --deg "deblur_gauss" --sigma_y 0. --seed 1234 -i SSDD_DeblurGauss_NSDSAR --NS-DSAR
```

#### HRSID

```bash
python main.py --ni --config imagenet_256.yml --path_y ./HRSID_100 --eta 0.85 --deg "deblur_gauss" --sigma_y 0. --seed 1234 -i HRSID_DeblurGauss_NSDSAR --NS-DSAR
```

## Default Parameters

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

All main experiments use 100 reverse diffusion sampling steps without time travel. Ensure that the settings in `configs/imagenet_256.yml` are consistent with those reported in the paper.

## Experimental Environment

NS-DSAR is implemented in PyTorch. The main experiments were conducted on an NVIDIA GeForce RTX 4090 GPU.

## Results

All reconstructed SAR images and evaluation results are saved in the following directory:

```text
exp/image_samples/
```

Restoration performance is evaluated using the following metrics:

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index Measure (SSIM)
- Learned Perceptual Image Patch Similarity (LPIPS)

Higher PSNR and SSIM values and lower LPIPS values indicate better restoration fidelity.

## Method Overview

## Method Overview

<p align="center">
  <img src="figures/fig1.png" width="100%">
</p>

**Figure 1. Overview of the proposed NS-DSAR framework.**

NS-DSAR integrates a pretrained diffusion model with measurement-consistent null-space regularization. Pixel responses and local standard deviations are combined to construct spatially adaptive edge weights. The regularization gradient is evaluated after measurement projection, and its null-space component is used to refine the image estimate before reverse diffusion sampling.

## Visual Results

### Compressed Sensing (25% Sampling Rate)


## Method Overview

<p align="center">
  <img src="figures/fig1.png" width="100%">
</p>

**Figure 1. Overview of the proposed NS-DSAR framework.**

NS-DSAR integrates a pretrained diffusion model with measurement-consistent null-space regularization. Pixel responses and local standard deviations are combined to construct spatially adaptive edge weights. The regularization gradient is evaluated after measurement projection, and its null-space component is used to refine the image estimate before reverse diffusion sampling.

## Visual Results

### Compressed Sensing (25% Sampling Rate)

<p align="center">
  <img src="figures/fig2.png" width="100%">
</p>

**Figure 2. Qualitative comparison of compressed sensing reconstruction on HRSID at a sampling rate of 25%.**

Compared with existing zero-shot restoration methods, NS-DSAR better preserves local scattering structures, ship contours, and coastal textures in the illustrated examples. The enlarged regions highlight differences in structural reconstruction and fine-detail preservation.

### Anisotropic Deblurring
<img width="1481" height="742" alt="fig3" src="https://github.com/user-attachments/assets/7f51e5eb-70b3-4e59-9222-002bd7692421" />


**Figure 3. Qualitative comparison of anisotropic deblurring on SSDD.**

NS-DSAR recovers ship structures and local scattering details while reducing directional blur. The enlarged regions illustrate its ability to preserve ship boundaries and internal scattering patterns without excessive smoothing.


**Figure 2. Qualitative comparison of compressed sensing reconstruction on HRSID at a sampling rate of 25%.**

Compared with existing zero-shot restoration methods, NS-DSAR better preserves local scattering structures, ship contours, and coastal textures in the illustrated examples. The enlarged regions highlight differences in structural reconstruction and fine-detail preservation.

### Anisotropic Deblurring

<p align="center">
  <img src="figures/fig3.png" width="100%">
</p>

**Figure 3. Qualitative comparison of anisotropic deblurring on SSDD.**

NS-DSAR recovers ship structures and local scattering details while reducing directional blur. The enlarged regions illustrate its ability to preserve ship boundaries and internal scattering patterns without excessive smoothing.


**Figure 1. Overview of the proposed NS-DSAR framework.**

NS-DSAR integrates a pretrained diffusion model with measurement-consistent null-space regularization. Pixel responses and local standard deviations are combined to construct spatially adaptive edge weights. The regularization gradient is evaluated after measurement projection, and its null-space component is used to refine the image estimate before reverse diffusion sampling.

## Visual Results

### Compressed Sensing (25% Sampling Rate)

<p align="center">
  <img src="figures/fig2.png" width="100%">
</p>

**Figure 2. Qualitative comparison of compressed sensing reconstruction on HRSID at a sampling rate of 25%.**

Compared with existing zero-shot restoration methods, NS-DSAR better preserves local scattering structures, ship contours, and coastal textures in the illustrated examples. The enlarged regions highlight differences in structural reconstruction and fine-detail preservation.

### Anisotropic Deblurring

<p align="center">
  <img src="figures/fig3.png" width="100%">
</p>

**Figure 3. Qualitative comparison of anisotropic deblurring on SSDD.**

NS-DSAR recovers ship structures and local scattering details while reducing directional blur. The enlarged regions illustrate its ability to preserve ship boundaries and internal scattering patterns without excessive smoothing.

