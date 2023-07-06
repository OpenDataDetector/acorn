#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=commonframework_example1_filter
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=01:30:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/filter_job.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/filter_job.err

source /u/jareddb2/GNN4ITk/commonframework/begin_env.sh
g4i-train filter_train.yaml

#source run_filter.sh /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/filter_gpu_report.csv /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1/filter_time_report.txt
