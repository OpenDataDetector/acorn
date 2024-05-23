#!/bin/bash
#SBATCH -A m3443
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -c 32
#SBATCH --gpu-bind=none
#SBATCH -L scratch,cfs
#SBATCH -o logs/%x-%j.out
#SBATCH --mail-type=ALL
#SBATCH --time=24:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks-per-node=1
#SBATCH -N 1
#SBATCH -J ML
#SBATCH --signal=SIGUSR1@120
#SBATCH --requeue

mkdir -p logs

# other GPU version: gpu&hbm80g
# #SBATCH --signal=SIGUSR1@120, #SBATCH --requeue

# https://lightning.ai/docs/fabric/stable/guide/multi_node/slurm.html

# Debugging flags (optional)
export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

# On your cluster you might need this:
# export NCCL_SOCKET_IFNAME=^docker0,lo

which python
cd /pscratch/sd/x/xju/ITk/ForFinalPaper/acorn/examples/CHEP2024

# acorn train metric_learning_train.yaml --checkpoint_resume_dir /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning --load_only_model_parameters True
# acorn train metric_learning_train.yaml  -c "/pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning/artifacts/best-25841287-f1=0.005645-epoch=9.ckpt" --load_only_model_parameters True
acorn train "$@"
