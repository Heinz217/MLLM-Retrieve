#!/bin/bash

MODEL_PATH="/path/to/paligemma2-3b-mix-224"
TRAIN_SCRIPT="./sae_train/paligemma_sae_train.py"
DATA_DIR="/path/to/the/training/data"

BATCH_SIZE=4096
HIDDEN_DIM=2304
D_SAE=20736
N_EPOCHS=5

PYTHONPATH=. python $TRAIN_SCRIPT \
  --model_id "$MODEL_PATH" \
  --data_dir "$DATA_DIR" \
  --sae_batch_size $BATCH_SIZE \
  --hidden_dim $HIDDEN_DIM \
  --d_sae $D_SAE \
  --n_epochs $N_EPOCHS
