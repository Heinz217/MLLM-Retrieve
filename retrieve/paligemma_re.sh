#!/bin/bash
DATASET_DIR="/path/to/your/dataset"
MODEL_PATH="/path/to/paligemma2-3b-mix-224"
TASK=8

PYTHONPATH=. python ./retrieve/paligemma_retrieve.py \
  --model_path $MODEL_PATH \
  --batch_size 1 \
  --task_num $TASK \
  --dataset_path "$DATASET_DIR"

