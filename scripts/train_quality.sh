#!/usr/bin/env bash
set -euo pipefail

# High-quality training wrapper for Latent Diffusion (sim2sim)
# - Supports resume or scratch
# - Easy dataset selection via CLI (both | data_pair | real2sim)
# - Tuned defaults for quality: higher precision, larger batch, no LR scaling

usage() {
  cat <<EOF
Usage: $(basename "$0") --mode resume|scratch [options]

Required:
  --mode MODE              resume | scratch

Resume mode:
  --ckpt PATH              checkpoint path to resume (when --mode resume)

Common options:
  --gpus N                 number of GPUs (default: 1)
  --device-ids IDS         CUDA_VISIBLE_DEVICES value (e.g. "0" or "0,1"). If set, overrides GPUs visibility
  --dataset NAME           both | data_pair | real2sim (default: data_pair)
  --dataset-dir DIR        path to a dataset directory with the same layout as data_pair; overrides configs[0].params.data_root/len_file
  --precision P            32 | bf16 | 16 (default: 32)
  --batch-size N           dataloader batch size (default: 32)
  --accum N                gradient accumulation steps (default: 1)
  --lr LR                  base LR; respected with --scale_lr False (default: 1e-5)
  --val-interval N         validate every N training steps (default: 200)
  --max-epochs N           max epochs (default: 20)
  --name STR               run name postfix (default: empty)
  --wandb-offline          set WANDB_MODE=offline
  --extra "ARGS"           additional args passed to Trainer/config (quoted string)

Examples:
  # Resume with fp32, larger batch, only data_pair
  $(basename "$0") --mode resume \
    --ckpt logs/2025-08-20T03-50-52_sim2sim-kl-8/checkpoints/epoch=000004.ckpt \
    --dataset data_pair --precision 32 --batch-size 32 --accum 1 --gpus 1 --val-interval 200

  # Train from scratch on both datasets with bf16 (if supported)
  $(basename "$0") --mode scratch --dataset both --precision bf16 --batch-size 24 --accum 2

  # Train from scratch on a custom dataset dir (auto-generates cnt.pkl if missing)
  $(basename "$0") --mode scratch --dataset data_pair --dataset-dir /data/my_pairs
EOF
}

MODE=""
CKPT=""
GPUS=1
DEV_IDS=""
DATASET="data_pair"
DATASET_DIR=""
PRECISION="32"
BATCH_SIZE=32
ACCUM=1
LR="1e-5"
VAL_INTERVAL=200
MAX_EPOCHS=20
NAME=""
WANDB_OFFLINE=0
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --ckpt) CKPT="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --device-ids) DEV_IDS="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --accum) ACCUM="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --val-interval) VAL_INTERVAL="$2"; shift 2 ;;
    --max-epochs) MAX_EPOCHS="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --wandb-offline) WANDB_OFFLINE=1; shift 1 ;;
    --extra) EXTRA_ARGS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$MODE" ]]; then
  echo "Error: --mode is required"; usage; exit 1
fi

if [[ "$MODE" == "resume" && -z "$CKPT" ]]; then
  echo "Error: --ckpt is required in resume mode"; usage; exit 1
fi

BASE_CFG="configs/latent-diffusion/sim2sim-kl-8.yaml"

if [[ $WANDB_OFFLINE -eq 1 ]]; then
  # Force WandB to run without network
  export WANDB_MODE=offline
  export WANDB_DISABLED=true
fi

if [[ -n "$DEV_IDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$DEV_IDS"
fi

echo "=== Training (mode=$MODE) ==="
echo "GPUs: $GPUS  (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set})"
echo "Dataset selector: $DATASET"
[[ -n "$DATASET_DIR" ]] && echo "Dataset dir override: $DATASET_DIR"
echo "Precision: $PRECISION"
echo "Batch size: $BATCH_SIZE  Accumulation: $ACCUM"
echo "LR: $LR  (scale_lr=False)"
echo "Val interval: $VAL_INTERVAL  Max epochs: $MAX_EPOCHS"
[[ -n "$NAME" ]] && echo "Run name postfix: $NAME"
[[ "$MODE" == "resume" ]] && echo "Resume ckpt: $CKPT"

# Build common args; add base config and dataset selector only for scratch.
COMMON_ARGS=(
  -t
  --gpus "$GPUS"
  --precision "$PRECISION"
  --scale_lr False
  --data.params.batch_size "$BATCH_SIZE"
  --accumulate_grad_batches "$ACCUM"
  --model.base_learning_rate "$LR"
  --val_check_interval "$VAL_INTERVAL"
  --max_epochs "$MAX_EPOCHS"
)

if [[ "$MODE" == "scratch" ]]; then
  COMMON_ARGS=( --base "$BASE_CFG" "${COMMON_ARGS[@]}" \
    --data.params.train.params.datasets "$DATASET" \
    --data.params.validation.params.datasets "$DATASET" )
fi

if [[ -n "$NAME" ]]; then
  COMMON_ARGS+=( --name "$NAME" )
fi

if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  COMMON_ARGS+=( $EXTRA_ARGS )
fi

# If a dataset dir override is provided, point the first dataset config to it
if [[ -n "$DATASET_DIR" ]]; then
  # Auto-select synthetic-style datasets by default; real2sim is excluded by selector
  COMMON_ARGS+=( \
    --data.params.train.params.configs.0.params.data_root "$DATASET_DIR" \
    --data.params.validation.params.configs.0.params.data_root "$DATASET_DIR" \
    --data.params.train.params.configs.0.params.len_file "$DATASET_DIR/cnt.pkl" \
    --data.params.validation.params.configs.0.params.len_file "$DATASET_DIR/cnt.pkl" \
  )
fi

if [[ "$MODE" == "resume" ]]; then
  # Do not pass --base when resuming; main.py will load archived configs.
  # Also avoid dataset selector flags, as prior runs may not use ConcatDataset.
  python main.py -r "$CKPT" "${COMMON_ARGS[@]}"
elif [[ "$MODE" == "scratch" ]]; then
  python main.py "${COMMON_ARGS[@]}"
else
  echo "Unknown mode: $MODE"; usage; exit 1
fi
