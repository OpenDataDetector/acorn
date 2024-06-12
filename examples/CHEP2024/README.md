
## Submit Trainings

```bash
sbatch scripts/submit_training.sh metric_learning_train.yaml --checkpoint_resume_dir /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning_v1 --load_only_model_parameters True

sbatch scripts/submit_training.sh metric_learning_train.v2.yaml --checkpoint_resume_dir /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning_v2 --load_only_model_parameters True

cd scripts && ./scan_knn.py /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning_v2/hpc_ckpt_4.ckpt

# metric learning inference
sbatch scripts/submit_infer.sh metric_learning_infer.v2.yaml

## Filter training.
sbatch scripts/submit_training_filter.sh filter_train.yaml --checkpoint_resume_dir /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/filtering_v2v1 --load_only_model_parameters True

sbatch scripts/submit_infer.sh filter_infer.yaml

./scripts/count_node_edges.py /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/filtering_v2v1/trainset -s 0.2


## GNN Training
sbatch scripts/submit_training_gnn.sh gnn_train.yaml --checkpoint_resume_dir /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/gnn_v2v1v1 --load_only_model_parameters True
```

Did a KNN scan with `/pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning_v2/hpc_ckpt_4.ckpt` checkpoint file and got the following results:

```text
Optimal radius: 0.11, Max neighbors: 300.0, Efficiency: 0.9952852562278255, Num edges: 3,719,953

"best-26050052-f1=0.006212-epoch=118.ckpt":
Optimal radius: 0.11, Max neighbors: 250.0, Efficiency: 0.9955732625055335, Num edges: 3,012,746
```

```bash

```
