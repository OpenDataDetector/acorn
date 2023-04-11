#!/bin/bash

#SBATCH -A m3443 -q regular
#SBATCH -C gpu
#SBATCH -t 0:01:00
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 1
#SBATCH -o logs/%x-%j.out
#SBATCH --job-name=test-loop

srun -u python python_test.py $@