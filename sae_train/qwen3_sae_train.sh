#!/bin/bash

MODEL_PATH="/path/to/Qwen3-VL-8B-Instruct"
TRAIN_SCRIPT="./sae_train/qwen3_sae_train.py"
DATA_DIR="/path/to/the/training/data"

BATCH_SIZE=4096
HIDDEN_DIM=4096
D_SAE=32768
N_EPOCHS=5

PYTHONPATH=. python $TRAIN_SCRIPT \
  --model_id "$MODEL_PATH" \
  --data_dir "$DATA_DIR" \
  --sae_batch_size $BATCH_SIZE \
  --hidden_dim $HIDDEN_DIM \
  --d_sae $D_SAE \
  --n_epochs $N_EPOCHS
