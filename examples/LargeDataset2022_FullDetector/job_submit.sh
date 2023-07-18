#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=GNN4ITk_LargeDataset2022_FullDetector
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=32g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=8:00:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/LargeDataset2022_FullDetector/job.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/LargeDataset2022_FullDetector/job.err

source /u/jareddb2/GNN4ITk/commonframework/begin_env.sh

## Data Reader
start=`date +%s`
g4i-infer data_reader.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "data_reader.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/LargeDataset2022_FullDetector/job.out

## Module Map Inference
start=`date +%s`
g4i-infer module_map_infer.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "module_map_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/LargeDataset2022_FullDetector/job.out

## Skip these for now
#g4i-eval module_map_eval.yaml
#g4i-train gnn_train.yaml
#g4i-infer gnn_infer.yaml
#g4i-eval gnn_eval.yaml
#g4i-infer track_building_infer.yaml
#g4i-eval track_building_eval.yaml 
