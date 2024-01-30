#!/bin/bash
#SBATCH -J SMALL_GNN       # job name to display in squeue
#SBATCH -t 2880                     # maximum runtime in minutes
#SBATCH -c 32                      # request 2 cpus
#SBATCH -G 1                      # request 1 gpu a100
#SBATCH --mem=500gb                # request 32gb memory
#SBATCH -o log%J.txt

module load dev spack conda
module load cuda-11.4.4-gcc-10.3.0-ctldo35 cudnn-8.2.4.15-11.4-gcc-10.3.0-eluwegp
conda activate acorn

#srun acorn infer data_reader.yaml
#srun acorn infer module_map_infer.yaml
#srun acorn eval module_map_eval.yaml
srun acorn train gnn_train_jared.yaml -c /scratch/users/santoshp/uiuc/gnn/artifacts/last--v4.ckpt
#srun acorn infer gnn_infer.yaml
#srun acorn eval gnn_eval.yaml
#srun acorn infer track_building_infer.yaml
#srun acorn eval track_building_eval.yaml

