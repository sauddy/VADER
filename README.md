# VADER

Planet induced sub-structures, like annular gaps, observed in dust emission from protoplanetary disks (PPDs)  provide a unique probe to characterize unseen young planets and disk properties. While a deep learning based model has an edge in characterizing these properties over traditional methods, like customized simulations and empirical relations, it lacks in its ability to quantify the uncertainty associated with the predictions. In this paper, we implement a probabilistic generative model (a Variational Autoencoder) that can infer planetary and disk parameters from images of PPDs while quantifying the uncertainties associated with the predictions. The model is trained on synthetic images of PPDs  that are generated using FARGO3D (a hydrodynamic code )  and post-processed using RADMC3D. This probabilistic framework allows us to carry out Bayesian parameter inference, thereby quantifying the uncertainty linked to each prediction. 


# VADER — Variational Autoencoder for Protoplanetary Disk Images

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/framework-PyTorch-red)
![Ray-Tune](https://img.shields.io/badge/hpo-Ray%20Tune-lightgrey)

VADER is a PyTorch VAE pipeline for 256×256 RGB images of protoplanetary disks.

It includes:
- a clean training loop with checkpointing,
- a configurable VAE (`VAE_DPNNET`) with tunable depth/width/latent size,
- data loaders that cache splits to speed up experimentation,
- Ray Tune–based hyperparameter search (PB2).


## Features
- **Two VAE variants**
  - `ImprovedVAE`: fixed 3-layer Conv encoder/decoder (default `latent_dim=32`).
  - `VAE_DPNNET`: configurable via `latent_dim`, `num_layers`, `base_channels`.
- **Dataloaders with on-disk caching**  
  Splits are saved as compressed NPZ files to `PROCESSED_DATA/cached_{split}_split.npz`.
- **Deterministic preprocessing**  
  Crop → resize to 256×256 → RGB → [0,1] normalization → CHW tensor.
- **Training script** with auto-resume from latest checkpoint.
- **Ray Tune HPO** with PB2 scheduler (population-based).

---

## Repo Structure
VADER/
├─ model/
│ └─ network.py # ImprovedVAE, VAE_DPNNET
├─ nn_utils/
│ ├─ customer_loader.py # CustomImageDataset (images + CSV labels)
│ ├─ get_loaders.py # get_the_dataloaders(...)
│ ├─ image_transform.py # CustomCrop + TransformPipeline
│ └─ loss.py # VAE loss (recon + KL)
├─ python_utils/ # paths, device, visualization, sanity checks
│ └─ ... # expects: path.py, constant.py, visual.py, sanity_check.py
├─ VAE_train.py # main training loop
├─ VAE_hypertune.py # Ray Tune hyperparameter search (PB2)
├─ requirements.txt
├─ setup.py
└─ README.md # (this file)


---

## Requirements
- Python **3.9+**
- PyTorch, torchvision
- Ray (Tune), NumPy, pandas, tqdm, matplotlib, scikit-learn, etc.

Install pinned deps:
```bash
pip install -r requirements.txt
``` 
## Installation
git clone https://github.com/sauddy/VADER.git
cd VADER
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Optional (import as a package):
pip install -e .

## Data & Labels

DATA_PATH/
  RT_A_1/
    *.png|*.jpg|*.jpeg
  RT_A_2/
    ...
  RT_A_N/

LABEL_PATH  (CSV with columns)
  Index, <label_1>, <label_2>, ...

## Train the Baseline VAE

python VAE_train.py \
  --lr 1e-3 \
  --batch_size 32 \
  --fixed_seed 42 \
  --epochs 150

## Hyperparameter Tuning (Ray Tune)

python VAE_hypertune.py \
  --experiment Planet_VAE_T1 \
  --perturb-interval 50 \
  --population-size 100 \
  --concurrency 4 \
  --max_epochs 200
