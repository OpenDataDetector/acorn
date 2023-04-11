#!/bin/bash

# Parse command line arguments
subdirectory=$1
initial_model_id=$2

# Checkpoint file directory
checkpoint_path="/global/cfs/cdirs/m3443/data/GNN4ITK/CommonFrameworkExamples/chep_2022_pipeline/${subdirectory}/artifacts/last-"

# First submit a job with no dependencies, that simply runs the training on the initial ID
echo "Submitting first job"

# If initial_model_id is not set, then the command is just to train without the checkpoint
if [ -z "$initial_model_id" ]
then
    command="PM_submit_job_requeue.sh ${subdirectory}_train_4GPU.yaml"
else
    command="PM_submit_job_requeue.sh ${subdirectory}_train_4GPU.yaml -c ${checkpoint_path}${initial_model_id}.ckpt"
fi

job_id=$(sbatch $command | awk '{print $4}')
echo "Submitted job ${job_id}"

# Loop through commands and submit each job with a dependency on the previous job
for i in {1..5}
do
    # Print the job ID
    echo "Submitting job dependent on ${job_id}"

    # Construct the command with the current checkpoint file, which has structure prev_checkpoint-job_id.ckpt
    command="PM_submit_job_requeue.sh ${subdirectory}_train_4GPU.yaml -c ${checkpoint_path}${job_id}.ckpt"

    # Submit the job and get its job ID
    job_id=$(sbatch --dependency=afterany:${job_id} $command | awk '{print $4}')

    # Print the job ID
    echo "Submitted job ${job_id}"
done