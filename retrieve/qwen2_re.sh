#!/bin/bash
DATASET_DIR="/path/to/your/dataset"
MODEL_PATH="/path/to/Qwen2-VL-7B-Instruct"
TASK=8

PYTHONPATH=. python ./retrieve/qwen2_retrieve.py \
  --model_path $MODEL_PATH \
  --batch_size 1 \
  --task_num $TASK \
  --dataset_path "$DATASET_DIR"

