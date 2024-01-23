#!/bin/bash
#SBATCH -J GNN       # job name to display in squeue
#SBATCH -t 500                     # maximum runtime in minutes
#SBATCH -c 20                     # request 2 cpus
#SBATCH -G 1                      # request 1 gpu a100
#SBATCH --mem=120gb                # request 32gb memory
#SBATCH -o log%J.txt

module load dev spack conda
module load cuda-11.4.4-gcc-10.3.0-ctldo35 cudnn-8.2.4.15-11.4-gcc-10.3.0-eluwegp
conda activate gnn4itk

#start=`date +%s`
#srun g4i-infer data_reader.yaml
#time srun g4i-train gnn_small_train.yaml
#end=`date +%s`
#time_diff=$(($end-$start-18*3600))
#echo "gnn_train.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> log_time.txt




#srun g4i-infer data_reader.yaml
#srun g4i-infer module_map_infer.yaml
#srun g4i-eval module_map_eval.yaml
#time srun g4i-train gnn_small_train.yaml
#srun g4i-train gnn_train.yaml
#srun g4i-infer gnn_infer.yaml
#srun g4i-eval gnn_eval.yaml
#srun g4i-infer track_building_infer.yaml
#srun g4i-eval track_building_eval.yaml

start=`date +%s`
srun g4i-train gnn_train.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "srun g4i-train gnn_train.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> job.out

start=`date +%s`
srun g4i-infer gnn_infer.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "srun g4i-infer gnn_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> job.out

start=`date +%s`
srun g4i-eval gnn_eval.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "srun g4i-eval gnn_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> job.out

start=`date +%s`
srun g4i-infer track_building_infer.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "srun g4i-infer track_building_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> job.out

start=`date +%s`
srun g4i-eval track_building_eval.yaml
end=`date +%s`
time_diff=$(($end-$start-18*3600))
echo "srun g4i-eval track_building_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> job.out