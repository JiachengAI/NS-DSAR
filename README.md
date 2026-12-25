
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

<img width="1288" height="751" alt="fig1" src="https://github.com/user-attachments/assets/bcb09e0c-3c29-4949-8545-526322ea7696" />


**Figure 1. Overview of the proposed NS-DSAR framework.**

NS-DSAR integrates a pretrained diffusion model with measurement-consistent null-space regularization. Pixel responses and local standard deviations are combined to construct spatially adaptive edge weights. The regularization gradient is evaluated after measurement projection, and its null-space component is used to refine the image estimate before reverse diffusion sampling.

## Visual Results

### Compressed Sensing (25% Sampling Rate)

<img width="1481" height="723" alt="fig2" src="https://github.com/user-attachments/assets/4e548571-da05-48a1-a58f-83884514d72a" />



**Figure 2. Qualitative comparison of compressed sensing reconstruction on HRSID at a sampling rate of 25%.**

Compared with existing zero-shot restoration methods, NS-DSAR better preserves local scattering structures, ship contours, and coastal textures in the illustrated examples. The enlarged regions highlight differences in structural reconstruction and fine-detail preservation.

### Anisotropic Deblurring

<img width="1481" height="742" alt="fig3" src="https://github.com/user-attachments/assets/a30a733e-94c4-4b0f-ae32-6f041fd7c1d0" />


**Figure 3. Qualitative comparison of anisotropic deblurring on SSDD.**

NS-DSAR recovers ship structures and local scattering details while reducing directional blur. The enlarged regions illustrate its ability to preserve ship boundaries and internal scattering patterns without excessive smoothing.

## Quantitative Results

Quantitative comparisons are conducted on the SSDD and HRSID datasets for three image restoration tasks: compressed sensing at a 25% sampling rate, anisotropic deblurring, and Gaussian deblurring. Each experiment is evaluated on 100 SAR images.

The best PSNR, SSIM, and LPIPS results are highlighted in bold.

### 1. Quantitative Results on SSDD

#### Compressed Sensing (25% Sampling Rate)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ENL |
| :--- | ---: | ---: | ---: | ---: |
| Pseudoinverse | 17.51 | 0.329 | 0.427 | 0.181 |
| DPS | 23.33 | 0.519 | 0.574 | 26.471 |
| DAPS | 27.12 | 0.651 | 0.392 | 4.942 |
| DDRM | 28.43 | 0.706 | 0.349 | 4.425 |
| DDNM | 28.44 | 0.688 | 0.342 | 3.692 |
| EquS | 29.59 | 0.741 | 0.315 | 4.841 |
| **NS-DSAR (Ours)** | **31.55** | **0.812** | **0.237** | 5.520 |

#### Anisotropic Deblurring

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ENL |
| :--- | ---: | ---: | ---: | ---: |
| Pseudoinverse | 23.57 | 0.559 | 0.480 | 2.640 |
| DPS | 23.04 | 0.521 | 0.581 | 14.590 |
| DAPS | 29.00 | 0.730 | 0.391 | 5.161 |
| DDRM | 40.20 | 0.957 | 0.066 | 3.762 |
| DDNM | 39.63 | 0.949 | 0.072 | 3.640 |
| EquS | 40.47 | 0.959 | 0.063 | 3.798 |
| **NS-DSAR (Ours)** | **42.03** | **0.971** | **0.052** | 4.007 |

#### Gaussian Deblurring

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ENL |
| :--- | ---: | ---: | ---: | ---: |
| Pseudoinverse | 25.02 | 0.694 | 0.403 | 2.981 |
| DPS | 23.28 | 0.521 | 0.578 | 17.070 |
| DAPS | 29.41 | 0.751 | 0.366 | 5.265 |
| DDRM | 44.38 | 0.977 | 0.039 | 3.777 |
| DDNM | 43.74 | 0.973 | 0.044 | 3.716 |
| EquS | 44.47 | 0.978 | 0.038 | 3.797 |
| **NS-DSAR (Ours)** | **45.99** | **0.985** | **0.030** | 3.907 |

### 2. Quantitative Results on HRSID

#### Compressed Sensing (25% Sampling Rate)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ENL |
| :--- | ---: | ---: | ---: | ---: |
| Pseudoinverse | 19.70 | 0.232 | 0.419 | 0.273 |
| DPS | 26.73 | 0.641 | 0.563 | 45.931 |
| DAPS | 29.63 | 0.728 | 0.355 | 17.881 |
| DDRM | 31.51 | 0.781 | 0.314 | 18.593 |
| DDNM | 31.32 | 0.767 | 0.271 | 15.763 |
| EquS | 32.43 | 0.817 | 0.252 | 19.289 |
| **NS-DSAR (Ours)** | **34.01** | **0.871** | **0.218** | 20.698 |

#### Anisotropic Deblurring

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ENL |
| :--- | ---: | ---: | ---: | ---: |
| Pseudoinverse | 26.11 | 0.646 | 0.428 | 7.656 |
| DPS | 26.22 | 0.639 | 0.574 | 19.384 |
| DAPS | 30.41 | 0.766 | 0.315 | 10.584 |
| DDRM | 41.17 | 0.968 | 0.070 | 12.854 |
| DDNM | 40.23 | 0.961 | 0.078 | 12.415 |
| EquS | 41.26 | 0.970 | 0.067 | 12.829 |
| **NS-DSAR (Ours)** | **42.72** | **0.978** | **0.057** | 13.135 |

#### Gaussian Deblurring

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ENL |
| :--- | ---: | ---: | ---: | ---: |
| Pseudoinverse | 28.14 | 0.774 | 0.362 | 9.494 |
| DPS | 26.50 | 0.640 | 0.570 | 22.798 |
| DAPS | 30.90 | 0.789 | 0.294 | 11.082 |
| DDRM | 44.80 | 0.984 | 0.040 | 12.448 |
| DDNM | 43.85 | 0.980 | 0.047 | 12.243 |
| EquS | 44.81 | 0.984 | 0.040 | 12.446 |
| **NS-DSAR (Ours)** | **46.29** | **0.989** | **0.032** | 12.586 |

### 3. Performance Improvements over EquS

| Dataset | Restoration Task | EquS (dB) | NS-DSAR (dB) | PSNR Gain |
| :--- | :--- | ---: | ---: | ---: |
| SSDD | Compressed Sensing | 29.59 | **31.55** | +1.96 |
| SSDD | Anisotropic Deblurring | 40.47 | **42.03** | +1.56 |
| SSDD | Gaussian Deblurring | 44.47 | **45.99** | +1.52 |
| HRSID | Compressed Sensing | 32.43 | **34.01** | +1.58 |
| HRSID | Anisotropic Deblurring | 41.26 | **42.72** | +1.46 |
| HRSID | Gaussian Deblurring | 44.81 | **46.29** | +1.48 |
| **Average** | — | — | — | **+1.59** |

NS-DSAR achieves the highest PSNR and SSIM and the lowest LPIPS among the compared methods across all six experimental settings. Compared with EquS, NS-DSAR improves PSNR by an average of 1.59 dB, with an average SSIM gain of 0.026 and an average LPIPS reduction of 0.025.

ENL is reported as a complementary measure of intensity fluctuations and is interpreted alongside the full-reference metrics.



