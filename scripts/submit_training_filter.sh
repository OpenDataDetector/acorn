#!/bin/bash
#SBATCH -A m3443
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH --cpus-per-task=32
#SBATCH --gpu-bind=none
#SBATCH -L scratch,cfs
#SBATCH -o logs/%x-%j.out
#SBATCH --mail-type=ALL
#SBATCH --time=24:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -N 1
#SBATCH -J Filter
#SBATCH --signal=SIGUSR1@120
#SBATCH --requeue

mkdir -p logs

# other GPU version: gpu&hbm80g
# #SBATCH --signal=SIGUSR1@120, #SBATCH --requeue

# https://lightning.ai/docs/fabric/stable/guide/multi_node/slurm.html

# Debugging flags (optional)
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export TORCH_DISTRIBUTED_DEBUG=INFO
export PYTHONFAULTHANDLER=1
export SLURM_CPU_BIND="cores"

# On your cluster you might need this:
# export NCCL_SOCKET_IFNAME=^docker0,lo

which python
cd /pscratch/sd/x/xju/ITk/ForFinalPaper/acorn/examples/CHEP2024

srun acorn train "$@"
