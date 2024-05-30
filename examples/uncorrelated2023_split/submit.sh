#!/bin/bash
#SBATCH --account=bbhj-delta-gpu
#SBATCH --job-name=commonframework_uncorrelated2023
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128g
#SBATCH --partition=gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --time=4:00:00
#SBATCH -o /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job_testfull.out
#SBATCH -e /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job_testfull.err

source /u/jareddb2/GNN4ITk/acorn/begin_env.sh

## Data Reader
#start=`date +%s`
#acorn infer data_reader_test.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "data_reader.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job_testfull.out

## Module Map Inference
#start=`date +%s`
#acorn infer module_map_infer.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "module_map_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job_testfull.out

## Module Map Eval
#start=`date +%s`
#acorn eval module_map_eval.yaml -d testset 
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "module_map_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job.out

## GNN Train
#start=`date +%s`
#srun g4i-train gnn_train_CTD2023.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "gnn_train.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated_split1x2_o1/job_gnn_train.out

# GNN Infer
start=`date +%s`
acorn infer gnn_infer.yaml --checkpoint=/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023/gnn_layer_CTD2023/artifacts/best--val_loss=0.000419-epoch=0.ckpt
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "gnn_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job_testfull.out

# GNN Eval
#start=`date +%s`
#acorn eval gnn_eval.yaml --checkpoint=/scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023/gnn_layer_CTD2023/artifacts/best--val_loss=0.000419-epoch=0.ckpt -d testset
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "gnn_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job.out

## Track Building Infer
#start=`date +%s`
#g4i-infer track_building_infer.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "track_building_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job_track.out

## Track Building Eval
#start=`date +%s`
#g4i-eval track_building_eval.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "track_building_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> /scratch/bbhj/jareddb2/GNN4ITk/commonframework_data_output/uncorrelated2023_split_testRegion/job.out

