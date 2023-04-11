#!/bin/bash

# A script that loops over the script_test.sh script and submits with dependencies

# Initial checkpoint file (for the first job)
job_id=""

# If job_id is empty, then first submit a job with no dependencies
if [ -z "$job_id" ]
then
    # Print the job ID
    echo "Submitting first job"

    # Construct the command with the current checkpoint file, which has structure prev_checkpoint-job_id.ckpt
    command="script_test.sh 321"

    # Submit the job and get its job ID
    job_id=$(sbatch $command | awk '{print $4}')

    # Print the job ID
    echo "Submitted job ${job_id}"
fi

# Loop through commands and submit each job with a dependency on the previous job
for i in {1..3}
do
    # Print the job ID
    echo "Submitting job dependent on ${job_id}"

    # Construct the command, passing the job_id to the script
    command="script_test.sh ${job_id}"

    # Submit the job and get its job ID
    job_id=$(sbatch --dependency=afterany:${job_id} $command | awk '{print $4}')

    # Print the job ID
    echo "Submitted job ${job_id}"
done