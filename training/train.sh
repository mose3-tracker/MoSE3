#!/bin/bash
# Train MoSE3 on one node with 4 GPUs (LR 5e-5). Run from the repository root: bash training/train.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
accelerate launch --config_file training/config/accelerate/ddp.yaml --num_machines 1 --num_processes 4 \
    -m training.launch name=mose3 data_dir=data train.optimizer.lr=5e-5
