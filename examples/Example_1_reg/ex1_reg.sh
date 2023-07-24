#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=commonframework_example1_split16
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=8:00:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.err

source /u/jareddb2/GNN4ITk/commonframework/begin_env.sh

## Data Reader
#start=`date +%s`
#g4i-infer data_reader.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "data_reader.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out

## Module Map Inference
#start=`date +%s`
#g4i-infer module_map_infer.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "module_map_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out

## Module Map Eval
start=`date +%s`
g4i-eval module_map_eval.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "module_map_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out

## GNN Train
#start=`date +%s`
#srun g4i-train gnn_train.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "gnn_train.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out

## GNN Infer
start=`date +%s`
g4i-infer gnn_infer.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "gnn_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out

## GNN Eval
start=`date +%s`
g4i-eval gnn_eval.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "gnn_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out

## Track Building Infer
start=`date +%s`
g4i-infer track_building_infer.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "track_building_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out

## Track Building Eval
start=`date +%s`
g4i-eval track_building_eval.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "track_building_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split16/job.out
