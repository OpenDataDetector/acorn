#!/bin/bash

#SBATCH -A m2616_g -q regular
#SBATCH -C gpu&hbm80g 
#SBATCH -t 8:00:00
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH -c 32
#SBATCH -o slurm_logs/%x-%j.out
#SBATCH -J GNN-train
#SBATCH --requeue
#SBATCH --gpu-bind=none
#SBATCH --signal=SIGUSR1@180

# This is a generic script for submitting training jobs to Cori-GPU.
# You need to supply the config file with this script.

# Setup
# eval "$(conda shell.bash hook)"

# conda activate gnn4itk

export SLURM_CPU_BIND="cores"
echo -e "\nStarting training\n"

# Single GPU training
srun -u g4i-train $@