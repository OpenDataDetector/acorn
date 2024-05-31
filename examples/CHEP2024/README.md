
## Submit Trainings

```bash
sbatch scripts/submit_training.sh metric_learning_train.yaml --checkpoint_resume_dir /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning_v1 --load_only_model_parameters True

sbatch scripts/submit_training.sh metric_learning_train.v2.yaml --checkpoint_resume_dir /pscratch/sd/x/xju/ITk/ForFinalPaper/CHEP2024_data_noCuts/metric_learning_v2 --load_only_model_parameters True
sbatch scripts/submit_infer.sh metric_learning_train.v2.yaml

```

Next is to train the Filtering stage. Try the PermutationInvariantFilter Model.
