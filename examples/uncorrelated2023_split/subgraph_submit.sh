#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=commonframework_uncorrelated2023
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job.err

source /u/jareddb2/GNN4ITk/commonframework/begin_env_v2.sh
python /u/jareddb2/GNN4ITk/commonframework/gnn4itk_cf/stages/graph_construction/subgraph_construction_stage_new.py
