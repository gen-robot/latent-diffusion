#!/bin/bash

# Sim2Sim Latent Diffusion Training Script
# This script starts formal training (not testing) with full dataset

echo "=== Starting Sim2Sim Latent Diffusion Training ==="
echo "Training Configuration:"
echo "  - Model: LatentDiffusion with KL-f8 autoencoder"
echo "  - Dataset: 192,391 training samples, 1,922 validation samples"
echo "  - Batch size: 32"
echo "  - Epochs: 5"
echo "  - GPU: 1"
echo "  - Validation every 1000 steps"
echo ""

# Activate conda environment
echo "Activating ldm environment..."
source /nvme_data/wangyukun/miniconda3/etc/profile.d/conda.sh
conda activate ldm

# Set environment variables
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=7

# Start training
echo "Starting training..."

python main.py --base configs/latent-diffusion/sim2sim-kl-8.yaml -t --gpus 1 --scale_lr False

echo "Training completed!"
