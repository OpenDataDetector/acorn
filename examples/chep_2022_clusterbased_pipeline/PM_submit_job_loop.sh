#!/bin/bash

# Initial checkpoint file (for the first job)
checkpoint_path="/global/cfs/cdirs/m3443/data/GNN4ITK/CommonFrameworkExamples/chep_2022_pipeline_clusterbased/metric_learning/artifacts/last-"
initial_model_id="7079142"

# First submit a job with no dependencies, that simply runs the training on the initial ID
echo "Submitting first job"
command="PM_submit_job_requeue.sh metric_learning_train_clusters_4GPU.yaml -c ${checkpoint_path}${initial_model_id}.ckpt"
job_id=$(sbatch $command | awk '{print $4}')
echo "Submitted job ${job_id}"

# Loop through commands and submit each job with a dependency on the previous job
for i in {1..5}
do
    # Print the job ID
    echo "Submitting job dependent on ${job_id}"

    # Construct the command with the current checkpoint file, which has structure prev_checkpoint-job_id.ckpt
    command="PM_submit_job_requeue.sh metric_learning_train_clusters_4GPU.yaml -c ${checkpoint_path}${job_id}.ckpt"

    # Submit the job and get its job ID
    job_id=$(sbatch --dependency=afterany:${job_id} $command | awk '{print $4}')

    # Print the job ID
    echo "Submitted job ${job_id}"
done