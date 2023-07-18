#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=commonframework_example1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.err

source /u/jareddb2/GNN4ITk/commonframework/begin_env.sh
#g4i-eval module_map_eval.yaml
#g4i-infer gnn_infer.yaml
#g4i-eval gnn_eval.yaml
#g4i-infer track_building_infer.yaml
g4i-eval track_building_eval.yaml
