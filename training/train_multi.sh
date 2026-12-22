#!/bin/bash
# MoSE3 training recipe: 16 nodes x 4 GPUs (batch 64 clips), 200 epochs of 800 steps; LR warmup over 800 steps
# to 8e-5, flat until epoch 120, then cosine to 4e-8. One accelerate launch per node. Run from the repository root:
#   sbatch training/train_multi.sh
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=12G
#SBATCH --requeue
#SBATCH --open-mode=append
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
srun --kill-on-bad-exit=1 bash -c "accelerate launch --config_file training/config/accelerate/ddp.yaml \
    --num_machines $SLURM_NNODES --num_processes $((4 * SLURM_NNODES)) --machine_rank \$SLURM_NODEID \
    --main_process_ip $MASTER_ADDR --main_process_port $MASTER_PORT \
    -m training.launch name=mose3 data_dir=data"
