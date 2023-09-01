#!/bin/bash
#SBATCH -A m3443_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -c 32
#SBATCH --gpu-bind=none
#SBATCH -o logs/%x-%j.out
#SBATCH -J small_graph
#SBATCH --mail-type=ALL
#SBATCH --signal=SIGUSR1@90
#SBATCH --time=24:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks-per-node=1
#SBATCH -N 1

mkdir -p logs

# debugging flags (optional)
# export NCCL_DEBUG=INFO
# export PYTHONFAULTHANDLER=1

# Other
# export NCCL_SOCKET_IFNAME=^docker0,lo

export SLURM_CPU_BIND="cores"
export CUDA_LAUNCH_BLOCKING=1

#srun -u g4i-train metric_learning_train-nonoise.yaml
# srun -u g4i-train filter_train-perm.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/filtering_permuInv_v1/artifacts/best-13194852.ckpt
#
#srun -u g4i-train gnn_train.yaml  -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/directionalGNN_v1/artifacts/best-13366960.ckpt
#srun -u g4i-train gnn_train.yaml  -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/directionalGNN_v1/artifacts/best-13415481.ckpt

#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-13787927.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-13830313.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-13853333.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-13896297.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-13944324.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-14006719.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-14051477.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-14099133.ckpt
#srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-14153979.ckpt
# srun -u g4i-train gnn_train.yaml -c /pscratch/sd/x/xju/ITk/ForFinalPaper/Results/Training/v1/RecurrentIGNN_v1/artifacts/saved_models/best-14358070.ckpt

## v2
#srun -u g4i-train gnn_train.yaml


## v3, use Tuan's inputs
WANDB__SERVICE_WAIT=300 srun -u g4i-train gnn_train.yaml

