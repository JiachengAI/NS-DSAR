## Experiments on SSDD ##

## Add "--NS-DSAR" to activate the proposed NS-DSAR method ##

    # Noise-free tasks

    # Compressed sensing (25% sampling rate)
python main.py --ni --config imagenet_256.yml --path_y SSDD_100 --eta 0.85 --deg "cs_blockbased" --deg_scale 0.25 --sigma_y 0. --seed 1234 -i SSDD_CS25_NSDSAR --NS-DSAR

    # Anisotropic deblurring
python main.py --ni --config imagenet_256.yml --path_y SSDD_100 --eta 0.85 --deg "deblur_aniso" --sigma_y 0. --seed 1234 -i SSDD_DeblurAniso_NSDSAR --NS-DSAR

    # Gaussian deblurring
python main.py --ni --config imagenet_256.yml --path_y SSDD_100 --eta 0.85 --deg "deblur_gauss" --sigma_y 0. --seed 1234 -i SSDD_DeblurGauss_NSDSAR --NS-DSAR


## Experiments on HRSID ##

## Add "--NS-DSAR" to activate the proposed NS-DSAR method ##

    # Noise-free tasks

    # Compressed sensing (25% sampling rate)
python main.py --ni --config imagenet_256.yml --path_y HRSID_100 --eta 0.85 --deg "cs_blockbased" --deg_scale 0.25 --sigma_y 0. --seed 1234 -i HRSID_CS25_NSDSAR --NS-DSAR

    # Anisotropic deblurring
python main.py --ni --config imagenet_256.yml --path_y HRSID_100 --eta 0.85 --deg "deblur_aniso" --sigma_y 0. --seed 1234 -i HRSID_DeblurAniso_NSDSAR --NS-DSAR

    # Gaussian deblurring
python main.py --ni --config imagenet_256.yml --path_y HRSID_100 --eta 0.85 --deg "deblur_gauss" --sigma_y 0. --seed 1234 -i HRSID_DeblurGauss_NSDSAR --NS-DSAR


## Default parameter settings ##

# Response threshold: tau = 0.20
# Steepness coefficient: gamma = 15
# Regularization step size: lambda = 0.05
# Noise scaling coefficient: rho = 0.50
# Sampling coefficient: eta = 0.85
# Local window size: 7 x 7
# Diffusion timesteps: 1000
# Sampling steps: 100
# Random seed: 1234
# Time travel: Disabled


## Output directory ##

# All reconstructed images and evaluation results
# are saved in exp/image_samples/