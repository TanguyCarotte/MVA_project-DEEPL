# Classifier-Free Diffusion Guidance on CIFAR-10 + Post-training DDIM Timestep Selection

This repository contains an end-to-end pipeline to:
1) train a **class-conditional diffusion model** on **CIFAR-10** with **Classifier-Free Guidance (CFG)**, and  
2) **post-train** a **data-driven DDIM timestep schedule** for fast sampling at a fixed step budget.

The project was developed for the **MVA (ENS Paris-Saclay) – Introduction to Deep Learning** course.

## Colab tutorial notebook (inference + training)

We provide a step-by-step notebook to **download the checkpoint, run inference, and optionally train the model on Colab**:  
https://drive.google.com/file/d/1ttMDRt2ggUrmXjyoICYSjWF9oIz-78R6/view?usp=sharing
---

## Highlights

- **Single denoiser** trained with conditional dropout (CFG training).
- **DDPM** and **DDIM** samplers
- **Offline schedule search**: compute a learned DDIM schedule via teacher-trajectory matching + dynamic programming.
- **FID / Inception Score** evaluation with `torch-fidelity`.

---

## Repository structure

```
.
├── train.py # Training
├── sample.py # Sampling (DDPM/DDIM) including custom learned schedule
├── eval_scores.py # FID/IS evaluation via torch-fidelity
├── optimal_ddim_schedule.py # Offline schedule search (saves a .json/.npy schedule)
├── diffusion.py # GaussianDiffusion + DDPM/DDIM updates + CFG rule
├── unet.py # UNet backbone
├── embedding.py # Conditional embedding module
├── dataloader_cifar.py # CIFAR-10 dataloader + normalization utilities
├── utils.py # beta schedules, helpers
├── Scheduler.py # warmup + cosine LR schedule
│
├── model/ # Model checkpoints (download at https://drive.google.com/file/d/1SdchzT3DTfhT9OG7TSKLjShL7n1GyZ_R/view?usp=sharing for inference)
├── sample/ # Generated samples (DDPM/DDIM inference outputs)
├── schedules/ # Learned DDIM schedules for different K (saved .json/.npy)
└── useful_csv/ # CSV logs used to build some figures of the pdf report
```

---

## Requirements
Install Python dependencies:

```bash
pip install -r requirements.txt
mkdir -p model sample schedules useful_csv eval_runs
```
`requirements.txt` lists `torch`/`torchvision`, but you should install the right build for your machine (specific CUDA version, ...).
We used Google Colab to run our project.

---

## Data: CIFAR-10

The project expects the CIFAR-10 dataset to be available locally (the default dataloader uses `download=False`).

### Option recommended on Colab: download the official tarball

```bash
wget -q https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzf cifar-10-python.tar.gz
```

This creates a folder `cifar-10-batches-py/` in the current directory.

---

## Training

```bash
torchrun --standalone --nproc_per_node=1 train.py --epoch 200 \
  --interval 10 --batchsize 128 --numworkers 1 --genbatch 30 \
  --moddir model --samdir sample
```

### Key arguments
- `--T` (default `1000`): diffusion horizon
- `--threshold` (default `0.1`): CFG conditioning dropout probability during training
- `--lr` (default `2e-4`), `--multiplier` (default `2.5`): warmup peak multiplier  
  LR schedule = linear warmup (first 10% epochs) → cosine annealing to 0.
- `--interval`: every `interval` epochs, saves a grid under `--samdir` and a checkpoint under `--moddir`.

### Checkpoints
Saved to:

- `model/ckpt_{epoch}_checkpoint.pt`
- `model/last_epoch.pt` (resume support)

A checkpoint contains:
- `net` (UNet weights)
- `cemblayer` (class embedding weights)
- `optimizer`, `scheduler`

---

## Sampling (DDPM / DDIM / learned schedule)

### DDPM sampling (slow, 1000 steps)
```bash
torchrun --standalone --nproc_per_node=1 sample.py \
  --moddir model --epoch 200 --w 2.0 \
  --ddim False --genbatch 80
```

### DDIM sampling with linear schedule
```bash
torchrun --standalone --nproc_per_node=1 sample.py \
  --moddir model --epoch 200 --w 2.0 \
  --ddim True --num_steps 50 --select linear --genbatch 80
```

### DDIM sampling with our learned schedule
First, compute a schedule offline (or used a given one on the file schedules), then sample with:

```bash
torchrun --standalone --nproc_per_node=1 sample.py \
  --moddir model --epoch 200 --w 2.0 \
  --ddim True --select optimal \
  --tseq_path schedules/ddim_opt_epoch200_K50_teacher200_w2.json \
  --genbatch 80
```

---

## Post-training DDIM timestep schedule search (offline)

This step does **not retrain** the model. It runs additional inference to compute a better timestep subsequence for a chosen budget `K`.

Example (K=50):

```bash
python optimal_ddim_schedule.py \
  --moddir model --epoch 200 --T 1000 --w 2.0 --v 1.0 \
  --K 50 --teacher_steps 200 --num_batches 2 --batch_size 8 \
  --out schedules/ddim_opt_epoch200_K50_teacher200_w2.json
```

---

## Evaluation (FID / Inception Score)

We generate `N` PNG samples and compute **FID** and **Inception Score** using the `fidelity` CLI from `torch-fidelity`.
Run the commands **from the repository root** (same folder as `eval_scores.py`).

### DDIM evaluation (linear schedule)

```bash
torchrun --standalone --nproc_per_node=1 eval_scores.py \
  --moddir model --epoch 200 \
  --N 1000 --genbatch 1000 \
  --w_list 2 \
  --ddim True --num_steps 50 --select linear \
  --outdir eval_runs


