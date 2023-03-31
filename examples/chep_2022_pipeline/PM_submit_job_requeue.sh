#!/bin/bash

<<<<<<<< HEAD:PM_submit_job_requeue.sh
#SBATCH -A m2616_g -q regular
#SBATCH -C gpu&hbm80g 
#SBATCH -t 8:00:00
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
========
#SBATCH -A m3443 -q regular
#SBATCH -C gpu
#SBATCH -t 4:00:00
#SBATCH -n 4
#SBATCH --ntasks-per-node=4
>>>>>>>> origin/chep2022_pipeline:examples/chep_2022_pipeline/PM_submit_job_requeue.sh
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

<<<<<<<< HEAD:PM_submit_job_requeue.sh
# conda activate gnn4itk
========
conda activate gnn4itk-test
>>>>>>>> origin/chep2022_pipeline:examples/chep_2022_pipeline/PM_submit_job_requeue.sh

export SLURM_CPU_BIND="cores"
echo -e "\nStarting training\n"

# Single GPU training
srun -u g4i-train $@