#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=commonframework_example1_split32
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=8:00:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32_overlap10/job.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32_overlap10/job.err

source /u/jareddb2/GNN4ITk/commonframework/begin_env.sh

## Module Map Eval
#start=`date +%s`
#g4i-eval module_map_eval.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "module_map_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32_overlap10/job.out

## GNN Infer
#start=`date +%s`
#g4i-infer gnn_infer.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "gnn_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32_overlap10/job.out

## GNN Eval
#start=`date +%s`
#g4i-eval gnn_eval.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "gnn_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32_overlap10/job.out

## Track Building Infer
#start=`date +%s`
#g4i-infer track_building_infer.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "track_building_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32_overlap10/job.out

## Track Building Eval
start=`date +%s`
g4i-eval track_building_eval.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "track_building_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/Example_1_split32_overlap10/job.out
