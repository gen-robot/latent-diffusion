# Latent Diffusion for Sim2Sim

Latent-diffusion fork focused on translating randomized simulation views into a canonical view. The repo provides the training setup, evaluation tooling, dataset utilities, and an optional realtime server so a new engineer can reproduce and extend the project.

## Contents
1. [Environment Setup](#environment-setup)
2. [Repository Layout](#repository-layout)
3. [Data & Preprocessing](#data--preprocessing)
4. [Training Workflows](#training-workflows)
5. [Evaluation & Sampling](#evaluation--sampling)
6. [Realtime Server](#realtime-server)
7. [Utility Scripts](#utility-scripts)
8. [Development Guidelines](#development-guidelines)
9. [Troubleshooting](#troubleshooting)
10. [Upstream References](#upstream-references)

## Environment Setup
- Create the conda environment and install the repo in editable mode:
  ```
  conda env create -f environment.yaml
  conda activate ldm
  pip install -e .
  ```
- Install TurboJPEG for fast JPEG decode (required by `Sim2SimBase`): `pip install PyTurboJPEG` and ensure `libjpeg-turbo` is available on the system path.
- Download the KL first-stage weights. Either copy existing checkpoints into `models/first_stage_models/kl-f8/model.ckpt` or run:
  ```
  bash scripts/download_first_stages.sh
  ```
- Optionally fetch upstream diffusion checkpoints with `bash scripts/download_models.sh`.

## Repository Layout
- `ldm/`: Core library
  - `data/`: Sim2Sim datasets (`Sim2SimBase`, `Sim2SimReal`), concat wrapper, shared helpers
  - `models/`: Autoencoder KL, latent diffusion UNet, sampling utilities
  - `modules/`: Attention/residual blocks, EMA, diffusion layers
  - `util.py`, `lr_scheduler.py`: Instantiation helpers and LR warmup schedule
- `configs/`: YAML configs, notably `latent-diffusion/sim2sim-kl-8.yaml`
- `scripts/`: CLI helpers (`txt2img.py`, `inpaint.py`, `knn2img.py`, dataset transforms, training wrappers)
- `main.py`: Training entrypoint
- `eval.py`: Evaluation / export utilities
- `ldm_server.py`: Simple Flask server for realtime inference
- `environment.yaml`, `requirements.txt`, `constraints.txt`: Environment baselines (prefer `environment.yaml`)

## Data & Preprocessing
- **Dataset layout** (`Sim2SimBase`):
  ```
  data_pair/
    cnt.pkl                  # list[int] of max step values for each seed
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
- `cnt.pkl` holds the maximum step index per seed. If it is missing (or a CLI override points elsewhere), `Sim2SimBase` regenerates it when the dataset is instantiated and stores it next to the dataset.
- The dataset converts each recorded max step to a usable sample count via `((length - 1) // 10) + 1`.
- Train/val split happens automatically inside `Sim2SimBase`: 99% of seeds feed the training split and the remainder feed validation. Ensure each seed directory is complete or the loader will log missing seeds once and continue.
- Training transforms:
  - Random image: optional RandomCrop (ratio `crop_ratio`, default 0.95), Resize to `out_size` (default 256×256), RandomRotation ±5°, and ColorJitter.
  - Canonical image: shares cropping/resize but no augmentations.
  - JPEG decode uses TurboJPEG; missing libraries fall back to slower PIL.
- Real-image adapter (`Sim2SimReal`): takes an explicit list of image paths, applies CenterCrop with ratio `60/70 ≈ 0.857`, resizes to 256×256, normalizes to `[-1, 1]`, and returns zero-filled canonical targets. Use this for quick prototyping inside notebooks or custom inference scripts.
- Dataset conversion:
  - `scripts/transform_real2sim_data.py` reshapes raw real2sim captures into the expected `seed_*/ep_0` layout, renames frames to the `env_rand` / `env_cano` convention, enforces step multiples of 10, and writes `cnt.pkl`.
  - `scripts/collect_pair_real.py` (Homebot workflow) can be adapted to record new pairs.
- Large datasets should live outside the repo (e.g., `/mnt/...`) and be symlinked into `data_pair*` paths.

## Training Workflows
- Base config: `configs/latent-diffusion/sim2sim-kl-8.yaml` combines `data_pair` and `data_pair_real2sim_transformed` through `ConcatDatasetFromConfig`.
- Standard training command (fp32, no LR scaling):
  ```
  python main.py \
    --base configs/latent-diffusion/sim2sim-kl-8.yaml \
    -t --gpus 1 --scale_lr False
  ```
- Resume from a checkpoint recorded under `logs/<run>/checkpoints/`:
  ```
  python main.py -r logs/<run>/checkpoints/epoch=000010.ckpt -t --gpus 1 --scale_lr False
  ```
- Dataset selection without editing YAML (applies to both train and validation):
  ```
  # Only synthetic-style pairs
  --data.params.train.params.datasets=data_pair \
  --data.params.validation.params.datasets=data_pair

  # Only real2sim transformed pairs
  --data.params.train.params.datasets=real2sim \
  --data.params.validation.params.datasets=real2sim
  ```
  Using `both` (or omitting the flag) keeps every dataset listed in the config.
- Override dataset roots in-place during launch:
  ```
  --data.params.train.params.configs.0.params.data_root /mnt/datasets/my_pairs \
  --data.params.validation.params.configs.0.params.data_root /mnt/datasets/my_pairs
  ```
  Add matching `len_file` overrides if the cnt file is stored elsewhere.
- High-quality wrapper (`scripts/train_quality.sh`): opinionated shell wrapper with resume/scratch modes. Defaults to `--dataset data_pair`; pass `--dataset both` to mirror the YAML default or `--dataset real2sim` to restrict training. Additional features:
  - `--dataset-dir` rewrites the first dataset’s `data_root`/`len_file` pair without touching YAML.
  - `--precision`, `--batch-size`, `--accum`, `--val-interval`, `--max-epochs`, and `--lr` map directly to Lightning arguments.
  - `--wandb-offline` configures WANDB for offline logging.

## Evaluation & Sampling
- **Simulation pairs (rand → canonical)**:
  ```
  python eval.py --sim-eval \
    --resume logs/<run>/checkpoints/last.ckpt \
    --data-root data_pair \
    --sample-every 10 --max-samples 100
  ```
  Outputs are written under `tmp/sim/<timestamp>/sim_rand_to_cano/` with triptychs labelled `Rand Sim | Generated Cano | Ground Truth Cano`.
- **Real images (real → canonical)**:
  - `eval.py` includes `--real-images` mode that currently reads the image directory and checkpoint path from constants at the bottom of the file. Update `real_images_dir` and `checkpoint_path` before running `python eval.py --real-images`.
  - For programmatic use, instantiate `Sim2SimReal` directly or call `generate_real_to_canonical_comparisons(model, real_images_dir, ...)` from your own script after loading a checkpoint.
- Standard text-to-image / inpainting demos remain upstream-compatible: run `scripts/txt2img.py`, `scripts/inpaint.py`, or `scripts/knn2img.py` with the usual latent-diffusion flags.

## Realtime Server
- `ldm_server.py` hosts a Flask endpoint (`POST /ldm`) that consumes uploaded images and returns generated samples.
- Update the top-level constants—`stamp`, `logdir`, `ckpt_path`, `cfg_path`—to point at a valid training run (and matching YAML under `logs/<run>/configs/`).
- Mixed-precision inference is enabled by default (`float16`); disable or change `dtype` if needed.
- The server saves temporary uploads to `tmp/`; ensure the directory is writable.
- Launch with `python ldm_server.py` (binds to `localhost:9966`). Adjust the host/port as required and secure the endpoint before exposing it beyond localhost.

## Utility Scripts
- `scripts/transform_real2sim_data.py`: Normalize raw real2sim recordings to the expected dataset layout and generate `cnt.pkl`.
- `scripts/train_quality.sh`: Training convenience wrapper (resume/scratch, dataset selectors, LR overrides).
- `scripts/collect_pair_real.py`: Prototype data collection script for Homebot-style pipelines.
- `scripts/sample_diffusion.py`: Lightweight unconditional sampling utility.
- `scripts/txt2img.py`, `scripts/inpaint.py`, `scripts/knn2img.py`: Upstream sampling demos kept for reference.
- `scripts/download_first_stages.sh` / `scripts/download_models.sh`: Fetch pretrained checkpoints from the original latent-diffusion release.

## Development Guidelines
- Follow the coding standards and contribution workflow in [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Python 3.8, 4-space indentation, snake_case variables/functions, PascalCase classes, and add concise docstrings/type hints when touching public APIs.
- Prefer `pytest` for validation. Place new tests in `ldm/tests/` and create smoke tests for new features (e.g., run sampling with `--n_samples 1 --n_iter 1`).
- Datasets and large weights must remain outside version control—symlink from `/mnt/...` into the repository if necessary.

## Troubleshooting
- **TurboJPEG missing**: install `PyTurboJPEG` and `libjpeg-turbo`; otherwise decoding falls back to slower PIL or fails.
- **`cnt.pkl` mismatch**: delete the stale file and let `Sim2SimBase` regenerate it during the next run, or rerun `scripts/transform_real2sim_data.py` for transformed datasets.
- **Dataset symlinks**: confirm symlinks point to directories accessible to the current user—Lightning dataloaders will silently skip empty roots.
- **Checkpoint/config mismatch**: when running inference (eval or server), always pair the checkpoint with the YAML archived in `logs/<run>/configs/`.

## Upstream References
- Forked from [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion).
- Paper: *High-Resolution Image Synthesis with Latent Diffusion Models* — https://arxiv.org/abs/2112.10752.
- For generic text-to-image guidance, consult the upstream documentation and model zoo.
