#!/bin/bash

# Sim2Sim Latent Diffusion Training Script
# This script starts formal training (not testing) with full dataset

echo "=== Starting Sim2Sim Latent Diffusion Training ==="
echo "Training Configuration:"
echo "  - Model: LatentDiffusion with KL-f8 autoencoder"
echo ""


# Set environment variables
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=3

# Start training
echo "Starting training..."

python main.py --base configs/latent-diffusion/sim2sim-kl-8.yaml -t --gpus 1 --scale_lr False

echo "Training completed!"
