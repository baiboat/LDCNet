# LDCNet

**Rotation-Consistent Image Segmentation of Retinal Vessels via Global-Local Feature Collaboration**

Wenhui Ye · Wenchao Zhang · Zhenhua Yu · Li-bo Zhang

[Results](#validation-results) · [Installation](#installation) · [Inference](#predict-a-vessel-map) · [Training](#training) · [Experiment guide](REPRODUCIBILITY.md) · [简体中文](README.zh-CN.md)

LDCNet segments retinal vessels in a single forward pass. A frozen FastSAM-s encoder provides global context, while a lightweight convolutional branch uses Mamba2D at its coarsest scale. The network fuses both feature streams at four resolutions. During training, the same network processes an image and a rotated view. A rotation consistency constraint (RCC) compares the predictions after inverse alignment.

![LDCNet architecture showing the two encoders, four feature selectors and residual decoder](docs/architecture.png)

The full model has **12,791,550 parameters**. Training updates **1,001,067** of them (7.83%). Each dataset uses a 4.24 MB task checkpoint and shares the same 23.83 MB FastSAM-s weights. One complete model occupies approximately 28.08 MB.

## Reproduce the reported numbers

Run these commands from the repository root. This check uses the saved measurements and does not require a GPU, images, FastSAM-s or PyTorch.

```bash
python -m pip install numpy==1.24.4
python verify_release.py
```

The script verifies the archived files, recomputes the three-seed scores and 16 paired bootstrap intervals, and checks the rotation, transfer, efficiency and ablation records. It writes three CSV files to `outputs/reproduced/`. To rerun the network on images, follow the installation and evaluation steps below.

## Validation results

Values are percentages, reported as mean ± sample standard deviation for seeds **17, 29 and 43**. Each dataset uses a fixed partition. The same validation images were used for checkpoint selection and reporting.

| Dataset | mIoU | F1 | Accuracy | ROC AUC | Sensitivity | MCC |
|:--|--:|--:|--:|--:|--:|--:|
| CHASE_DB1 | 83.08 ± 0.09 | 81.42 ± 0.13 | 97.636 ± 0.012 | 98.998 ± 0.049 | 84.46 ± 0.83 | 80.22 ± 0.15 |
| DRIVE | 83.95 ± 0.03 | 83.11 ± 0.04 | 97.029 ± 0.006 | 98.835 ± 0.005 | 83.50 ± 0.24 | 81.49 ± 0.04 |
| STARE | 86.08 ± 0.13 | 85.40 ± 0.16 | 97.784 ± 0.025 | 99.294 ± 0.012 | 84.57 ± 0.35 | 84.21 ± 0.17 |
| HRF | 83.18 ± 0.10 | 81.92 ± 0.11 | 97.176 ± 0.036 | 98.857 ± 0.035 | 82.19 ± 0.50 | 80.39 ± 0.12 |

[Individual runs](FullSeedRuns/individual_percent.csv) · [Means and SDs](FullSeedRuns/mean_sample_sd.csv) · [Paired intervals](FullSeedRuns/paired_miou_points.csv)

## Installation

The training scripts use Linux file locks. Use Linux and Python 3.8 for the reference setup. For the archived statistics alone, Python 3.10 and NumPy 1.24.4 also work.

```bash
conda create -n ldcnet python=3.8 -y
conda activate ldcnet
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python main.py --help
```

For CUDA 12.1, replace the CPU installation line above with the following command before installing the remaining dependencies.

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
```

The PyTorch scan works without extra kernels. The original GPU runs used the optional `mamba-ssm==2.2.2` selective scan. Use a build compatible with your CUDA toolkit and PyTorch installation. The [original environment](environment.txt) records the local Torchvision build. The installation example uses a paired PyTorch and Torchvision wheel set.

## Weights and data

**For inference on one image**, obtain the original [FastSAM-s checkpoint](https://github.com/CASIA-IVA-Lab/FastSAM) from the upstream project and place it at `models/FastSAM/weights/FastSAM-s.pt`. The loader verifies its SHA-256 before loading the legacy model.

```text
e9034d7478a8e9d1bfb57b51592e521a253287c7cdcf79258f61ea6d68584a0d
```

All 12 task checkpoints are included at `FullSeedRuns/records/<dataset>/<seed>/best.pt`. The four earlier checkpoints in `model_ckpt/LDCNet_result/` support the original single-run analyses. The main CLI uses the three-seed collection.

**For training and evaluation**, obtain the datasets from their providers. The study used the prepared [FSG-Net](https://github.com/ZombaSY/FSG-Net-pytorch) layout and reference masks. [images.csv](images.csv) lists the exact filenames and SHA-256 hashes for all 133 pairs. HRF uses prepared 1344 × 896 images.

| Dataset | Training | Validation | Padded side |
|:--|--:|--:|--:|
| [DRIVE](https://drive.grand-challenge.org/) | 20 | 20 | 608 |
| [STARE](https://cecas.clemson.edu/~ahoover/stare/) | 10 | 10 | 704 |
| [CHASE_DB1](https://researchdata.kingston.ac.uk/96/) | 14 | 14 | 1024 |
| [HRF](https://www5.cs.fau.de/research/data/fundus-images/) | 24 | 21 | 1344 |

Use `dataset/<dataset>/{train,val}/{input,label}/`. For example, DRIVE contains these files.

```text
dataset/DRIVE/train/input/21.tif
dataset/DRIVE/train/label/21.png
dataset/DRIVE/val/input/01.tif
dataset/DRIVE/val/label/01_manual1.png
```

Run `python main.py check --dataset DRIVE` to check the encoder and both DRIVE splits. Omit `--dataset` to check all four datasets. If you store data elsewhere, set `LDC_ROOT` to the absolute path containing both `dataset/` and `models/`, or pass `--root` to the CLI. The task weights stay in this repository.

## Predict a vessel map

```bash
python main.py predict --dataset DRIVE --seed 17 \
  --image dataset/DRIVE/val/input/01.tif --out outputs/example
```

Replace the input path with a fundus image at the intended resolution. No label is needed. The loader converts to RGB, pads to the dataset canvas and normalizes the channels. It rejects oversized inputs to avoid silent cropping. Predictions are cropped back to the input dimensions. The output directory must be new or empty.

- `mask.png` is an 8-bit binary mask with vessel pixels in white (probability > 0.5).
- `probability.npy` contains the original floating-point probability map.

The default device is CPU. Add `--device cuda:0` to use a GPU. Pass `--weights path/to/best.pt` to use your own task state dictionary.

## Evaluate a checkpoint

```bash
for seed in 17 29 43; do
  python main.py evaluate --dataset DRIVE --seed "$seed" --out "outputs/DRIVE-$seed"
done
```

Each directory contains `metrics_percent.json` and `per_image.json`. The latter holds counts and AUC on a 0–1 scale. Evaluation removes the added border, keeps the full image rectangle and pools confusion counts. mIoU averages the vessel and background IoUs. ROC AUC uses continuous pixel scores and is averaged across images. Numerical differences near 0.5 can change a few threshold decisions across hardware and scan implementations.

## Training

```bash
# Run one training batch, including backward propagation, in a temporary directory.
python main.py train --dataset DRIVE --seed 17 --smoke

# Start or resume a full fit.
python main.py train --dataset DRIVE --seed 17 --device cuda:0
python FullSeedRuns/status.py
```

The main experiments use 288 × 288 crops, batch size 4, AdamW, peak learning rate 0.001, weight decay 0.05, 20 warm-up epochs and a cosine schedule. The loss averages the two supervised Dice–BCE losses and adds 0.5 times the aligned prediction MSE. Dice-dependent weighting belongs to the separate adaptation experiments.

Training retains the first maximum of mean per-image F1 on padded validation images. The patience is 800 epochs for DRIVE and CHASE_DB1 and 1,200 for STARE and HRF. The cap is 20,000 epochs. New runs go to `FullSeedRuns/runs/<dataset>/<seed>/`. Repeating the command resumes from the latest complete epoch. Only resume from locally trusted training state. Use `best.pt` for evaluation.

To schedule all 12 fits, use `bash FullSeedRuns/start_gpu.sh`. The scheduler checks for at least 16 GiB free per GPU. After completing all seeds for a dataset, `python FullSeedRuns/summarize.py` summarizes new runs. See the [experiment guide](REPRODUCIBILITY.md) for device history, rotation tests, matched controls and profiling.

## Repository guide

| Path | Purpose |
|:--|:--|
| [main.py](main.py) | Check inputs, train, predict and evaluate |
| [FullSeedRuns/code/ldcnet.py](FullSeedRuns/code/ldcnet.py) | Dual encoders, feature selectors and residual decoder |
| [FullSeedRuns/code/portable.py](FullSeedRuns/code/portable.py) | Frozen FastSAM-s features and the selective scan |
| [FullSeedRuns/code/controls.py](FullSeedRuns/code/controls.py) | Supervised and consistency losses |
| [FullSeedRuns/code/fit_seed.py](FullSeedRuns/code/fit_seed.py) | Seeded training, resume and validation |
| [config/study.json](config/study.json) | Architecture and experiment settings |
| [code/](code/) | Original single-fit experiments, transfer comparisons and profiling |
| [Ablations/](Ablations/README.md) | CHASE_DB1 variants and per-image AUC verification |
| [measurements/](measurements/) | Recorded measurements for the supplementary analyses |

The YAML files under `config/` document earlier training configurations. The main CLI uses the settings in `FullSeedRuns/code/`. The archived predictions are model outputs. Raw fundus photographs, reference masks and third-party model weights are distributed by their respective providers.

## Citation and acknowledgments

If you use this implementation, please cite the manuscript listed in [CITATION.cff](CITATION.cff).

```bibtex
@unpublished{ye_ldcnet,
  author = {Ye, Wenhui and Zhang, Wenchao and Yu, Zhenhua and Zhang, Li-bo},
  title  = {Rotation-Consistent Image Segmentation of Retinal Vessels via Global-Local Feature Collaboration},
  note   = {Manuscript}
}
```

We thank the authors of [FSG-Net](https://github.com/ZombaSY/FSG-Net-pytorch) for the retinal vessel segmentation pipeline, [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM) for the global encoder, [Ultralytics](https://github.com/ultralytics/ultralytics) for its model implementation and [Mamba](https://github.com/state-spaces/mamba) for selective state space modeling. Please follow the terms of the respective datasets, software and pretrained weights.

