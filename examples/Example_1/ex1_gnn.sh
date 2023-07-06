#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=commonframework_example1_gnn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=03:00:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/gnn_job.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/gnn_job.err

source /u/jareddb2/GNN4ITk/commonframework/begin_env.sh
g4i-train gnn_train.yaml
