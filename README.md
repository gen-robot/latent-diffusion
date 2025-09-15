# Latent Diffusion for Sim2Sim — Project Handbook

This repository is a focused fork of CompVis/latent-diffusion, tailored for image-to-image sim-to-sim mapping: predicting a canonical simulation view from a randomized simulation (and optionally real) view. It documents the training/evaluation pipelines, dataset format, configs, and all project-specific scripts so a new engineer can take over smoothly.

If you need the original LDM paper, models, and generic text-to-image guides, see “Upstream References” at the end.

## Quick Start

1) Create the environment and install in editable mode:

```
conda env create -f environment.yaml
conda activate ldm
pip install -e .
```

2) Verify first-stage (KL-f8) weights exist:

```
ls models/first_stage_models/kl-f8/model.ckpt
```

3) Train on the default sim2sim config (fp32, no LR scaling):

```
python main.py --base configs/latent-diffusion/sim2sim-kl-8.yaml -t --gpus 1 --scale_lr False
```

4) Resume a run later:

```
python main.py -r logs/<run>/checkpoints/epoch=000010.ckpt -t --gpus 1 --scale_lr False
```

5) Evaluate or export comparisons (see Evaluation below):

```
python eval.py --sim-eval --resume logs/<run>/checkpoints/last.ckpt --data-root data_pair
```

## Repository Layout

- ldm/: Core library
  - models/: Autoencoder KL, UNet diffusion, samplers, training module (LatentDiffusion)
  - modules/: UNet blocks, attention, EMA, losses
  - data/: Project datasets (Sim2SimBase, Sim2SimReal) and a ConcatDataset wrapper
  - util.py, lr_scheduler.py: Instantiation helpers and warmup scheduler
- scripts/: CLI utilities
  - txt2img.py, inpaint.py, knn2img.py: Standard LDM sampling scripts
  - transform_real2sim_data.py: Convert “real2sim” raw pairs to the expected pair layout
  - collect_pair_real.py: Collect paired sim images with Homebot (rand vs cano)
  - train_searcher.py: Train ScaNN searcher for RDM (optional)
  - train_quality.sh: High-quality training wrapper (resume/scratch, dataset selector)
- configs/: YAML configs
  - latent-diffusion/sim2sim-kl-8.yaml: Main training config for sim-to-sim (default)
  - latent-diffusion/finetune-*.yaml: Narrow-scope finetuning variants
- models/: Pretrained weights and configs
  - first_stage_models/kl-f8/model.ckpt: KL-f8 autoencoder checkpoint
- data/: Example inputs (large datasets should be symlinked here)
- logs/: Lightning logs and checkpoints (`<timestamp>_<name>`)
- Entrypoints: main.py (train), eval.py (evaluate/compare), ldm_server.py (realtime server)

## Architecture Overview

- Two‑stage setup
  - First stage: Autoencoder KL‑f8 compresses 256×256 RGB images into 4‑channel latents.
  - Second stage: UNet diffusion model operates in the 4‑channel latent space.
- Conditioning scheme
  - conditioning_key: "hybrid" in sim2sim-kl-8.yaml
  - first_stage_key: canonical_image (the model reconstructs canonical targets)
  - cond_stage_key: random_image (the model is conditioned on randomized inputs)
- Important config knobs
  - unet_config.in_channels=8 and out_channels=4 (concat conditioning)
  - scheduler_config: warmup, constant LR thereafter
  - monitor: val/loss_simple_ema (used by ModelCheckpoint)

## Dataset Format and Preparation

Sim2SimBase expects a paired dataset layout that encodes both random and canonical views per step and per seed.

Directory layout (example):

```
data_pair/
  cnt.pkl                     # list[int], length per seed (see below)
  seed_0/
    ep_0/
      env_rand_cam_third_step_0.jpg
      env_cano_cam_third_step_0.jpg
      env_rand_cam_third_step_10.jpg
      env_cano_cam_third_step_10.jpg
      ...
  seed_1/
    ep_0/
      ...
```

Naming rules
- Randomized view: env_rand_cam_third_step_{k*10}.jpg
- Canonical view: env_cano_cam_third_step_{k*10}.jpg
- Steps are spaced by 10 in filenames (0, 10, 20, ...). The loader indexes these as 0..N.

cnt.pkl
- Pickled Python list; one integer per seed directory.
- Each entry represents the maximum valid step value per seed (not the count of images).
- Sim2SimBase automatically converts this into the dataset length per seed as ((length-1)//10)+1.
- If cnt.pkl is missing, Sim2SimBase will scan the dataset and auto-generate it.

Transform for real2sim inputs
- If your raw real2sim pairs don’t match the layout above, use:

```
python scripts/transform_real2sim_data.py \
  --source data_pair_real2sim \
  --destination data_pair_real2sim_transformed \
  --clean
```

This creates seed_*/ep_0 folders, renames files to env_rand/env_cano, renumbers steps (multiples of 10), and writes cnt.pkl.

Real images (inference only)
- Sim2SimReal wraps a list of raw image paths. It crops/resizes to the same 256×256 input (CenterCrop ratio, then Resize), sets canonical_image to zeros, and feeds the real image as random_image.

Performance and robustness
- Loader uses PyTurboJPEG for fast JPEG decode. Install `PyTurboJPEG` and ensure `libjpeg-turbo` is available in your environment.
- The dataset is resilient to missing seeds or missing steps; it skips missing entries and continues with valid data. It can fall back to dummy images in extreme cases (for stability during training).

## Training

Base config
- configs/latent-diffusion/sim2sim-kl-8.yaml
- Two datasets are combined by default:
  - data_pair
  - data_pair_real2sim_transformed

Standard command (recommended defaults)

```
python main.py \
  --base configs/latent-diffusion/sim2sim-kl-8.yaml \
  -t --gpus 1 --scale_lr False
```

Notes
- Set `CUDA_VISIBLE_DEVICES` to pick GPUs, e.g. `export CUDA_VISIBLE_DEVICES=0,1`.
- WandB logging defaults to the project logdir; to run offline, set:
  - `export WANDB_MODE=offline` and `export WANDB_DISABLED=true` (or pass `--debug`).
- Logs go to `logs/<timestamp>_sim2sim-kl-8/` with subfolders `checkpoints/` and `configs/`.

High-quality wrapper (train_quality.sh)

```
bash scripts/train_quality.sh --mode scratch \
  --dataset both --precision 32 --batch-size 32 --accum 1 --gpus 1

# Resume example
bash scripts/train_quality.sh --mode resume \
  --ckpt logs/<run>/checkpoints/epoch=000004.ckpt --gpus 1
```

Features of the wrapper
- Convenient resumable flow (`--mode resume|scratch`), dataset selection (`both|data_pair|real2sim`), precision (`32|bf16|16`), batch size and accumulation, LR (`--scale_lr False` in trainer), and WandB offline support.
- `--dataset-dir` can point the first dataset’s `data_root` (and `cnt.pkl`) to a custom path without touching YAML.

Finetuning-only configs
- `configs/latent-diffusion/finetune-data_pair.yaml` (only data_pair)
- `configs/latent-diffusion/finetune-real2sim.yaml` (only real2sim transformed)

Dataset selection at runtime (no YAML edits)
- The `ldm.data.concat.ConcatDatasetFromConfig` accepts a `datasets` selector via CLI overrides:
  - Only synthetic-style pairs: `--data.params.train.params.datasets=data_pair` (and same for validation)
  - Only real2sim: `--data.params.train.params.datasets=real2sim`
  - Both (default): omit the flag

Learning rate scaling
- We recommend `--scale_lr False` and set `model.base_learning_rate` directly in YAML or via CLI override. The code will print the effective LR at startup.

## Evaluation and Exports

Compare on simulation pairs (rand -> cano)

```
python eval.py --sim-eval \
  --resume logs/<run>/checkpoints/last.ckpt \
  --data-root data_pair \
  --sample-every 10 --max-samples 100
```

This produces side-by-side comparisons in `tmp/sim/<timestamp>/sim_rand_to_cano/`:
- “Rand Image | Generated Cano | Ground Truth Cano” triptychs

Process a folder of real images (real -> canonical) for qualitative checks

```
python eval.py --real-images --resume logs/<run>/checkpoints/last.ckpt
```

By default, this matches the training crop (CenterCrop with ratio=0.95 on 480×640, then Resize to 256×256) and saves comparisons under `tmp/real/<timestamp>/real_to_canonical/`.

## Realtime Server

- File: `ldm_server.py` (Flask)
- Purpose: Accepts one or more images via POST `/ldm`, runs the model, returns generated samples as JSON (HWC uint8 lists).
- Configuration:
  - Edit `stamp`, `logdir`, `ckpt_path`, `cfg_path` at the top to point to a valid training run (checkpoint + its saved YAML in `logs/<run>/configs/`).
  - Inference dtype: fp16 is supported and enabled by default for speed.
- Start:

```
python ldm_server.py  # binds localhost:9966 by default
```

- Client example (Python):

```python
import requests
files = {"0": open("path/to/image.jpg", "rb")}
r = requests.post("http://localhost:9966/ldm", files=files)
print(r.json().keys())  # ['samples', 'xc_image']
```

If exposing externally, switch to `host="0.0.0.0"` and secure the endpoint appropriately.

## Scripts Reference

- scripts/txt2img.py: Text-to-image sampling (from upstream LDM)
- scripts/inpaint.py: Inpainting sampling (from upstream LDM)
- scripts/knn2img.py: Retrieval-augmented diffusion demo (RDM); see also `scripts/train_searcher.py`
- scripts/sample_diffusion.py: Unconditional sampling utility
- scripts/transform_real2sim_data.py: Transform raw real2sim pairs into the expected `seed_*/ep_0` layout and create `cnt.pkl`
- scripts/collect_pair_real.py: Homebot-based data collection for paired rand/cano sim images
- scripts/train_searcher.py: Trains a ScaNN searcher on CLIP embeddings for RDM workflows
- scripts/train_quality.sh: Opinionated training wrapper with convenient flags
- start_training.sh: Minimal example for launching a default training (fp32, offline WandB)

## Configuration Notes

- Main sim2sim config: `configs/latent-diffusion/sim2sim-kl-8.yaml`
  - `model.first_stage_config`: Autoencoder KL‑f8, `embed_dim=4` (z-channels=4)
  - `model.unet_config`: UNet with `in_channels=8` (concat conditioning) and `out_channels=4`
  - `data`: Uses `ConcatDatasetFromConfig` to combine multiple Sim2SimBase datasets
  - `lightning.trainer`: control `val_check_interval`, `max_epochs`, etc.
- Finetune configs: narrow the dataset to a single source and adjust validation cadence and LR
- Overriding via CLI: any nested key can be overridden using OmegaConf dotlist, e.g.:

```
--data.params.batch_size 32 \
--model.base_learning_rate 1e-5 \
--val_check_interval 200
```

## Build and Development

- Environment: Python 3.8 (see `environment.yaml`)
- Install: `pip install -e .`
- GPU selection: `export CUDA_VISIBLE_DEVICES=...`
- WandB offline: `export WANDB_MODE=offline && export WANDB_DISABLED=true`
- Pinned deps: prefer versions in `environment.yaml`; avoid unpinned upgrades

Coding style
- 4‑space indentation, PEP 8
- snake_case for functions/variables, PascalCase for classes
- Add type hints and short docstrings for new/changed functions
- Keep configs declarative; avoid hard‑coded absolute paths (except for local scratch scripts)

## Testing Guidelines

- Prefer `pytest`; place tests under `ldm/tests/`
- Add smoke tests for new features; for sampling, run with `--n_samples 1 --n_iter 1` and assert output files exist
- When touching training/eval, confirm resume works:

```
python eval.py --sim-eval --resume logs/<run>/checkpoints/last.ckpt
```

## Troubleshooting

- TurboJPEG missing: install `PyTurboJPEG` and ensure `libjpeg-turbo` is present; otherwise image loading will fall back slowly or error
- cnt.pkl issues: delete a stale cnt.pkl and let the loader regenerate it, or rerun `transform_real2sim_data.py`
- Datasets: keep large datasets outside the repo; symlink into `data/` (e.g., `ln -s /mnt/... data_pair`)
- Checkpoint/config mismatch: the realtime server (`ldm_server.py`) must load the YAML saved alongside the checkpoint under `logs/<run>/configs/`

## Upstream References

- This project builds on CompVis/latent-diffusion.
- Original paper: High-Resolution Image Synthesis with Latent Diffusion Models — https://arxiv.org/abs/2112.10752
- For generic text-to-image, inpainting, and model zoo details, consult the upstream README and model zoo.

