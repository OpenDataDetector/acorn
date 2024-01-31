"""
This script is the partner to split_uncorrelated notebook. The notebook has produced a map of where to find all uncorrelated events.
This script takes that map and does two things:
    1. Copies all the files for each uncorrelated event into a single directory, as well as a random number of extra files
    2. After the feature store building, it redistributes those files into train, val and test according to the map
"""

import os
import re
import concurrent.futures
from tqdm import tqdm
import numpy as np
import pandas as pd
import glob

map_file = "Exatrkx_L2IT_Map.csv"
map_df = pd.read_csv(map_file)


def copy_events(
    row,
    input_dir="/global/cfs/cdirs/m3443/data/ITk-upgrade/ReDumpped2022Data/v1_processed",
    output_dir="/global/cfs/cdirs/m3443/data/GNN4ITK/CommonFrameworkExamples/chep_2022_pipeline/raw_inputs",
    file_suffix=".dat",
):

    job_id = str(row.Job_ID)
    row_id = str(row.Row_ID)

    # Job directory is e.g. input_dir/J001, where 001 is the job ID padded to three digits
    job_dir = os.path.join(input_dir, f"J{int(job_id):03d}")

    # Find files in the job directory that match the row_id
    event_files = glob.glob(os.path.join(job_dir, f"*_evt{row_id}{file_suffix}"))

    # Copy the files to the output directory
    for event_file in event_files:
        new_file_name = event_file.replace(job_dir, output_dir)
        new_file_name = new_file_name.replace(f"_evt{row_id}", f"_evt{row.Athena_ID}")
        if os.path.exists(new_file_name):
            print("File already exists:", new_file_name)
            continue
        os.system(f"cp {event_file} {new_file_name}")


def label_and_combine():
    print("Copying files...")
    # Define the input and output directories
    input_dir = (
        "/global/cfs/cdirs/m3443/data/ITk-upgrade/ReDumpped2022Data/v1_processed"
    )
    output_dir = "/global/cfs/cdirs/m3443/data/GNN4ITK/CommonFrameworkExamples/chep_2022_pipeline/raw_inputs"
    file_suffix = ".dat"

    test_length = None
    extra_files = 2400
    num_threads = 16

    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Get list of files to copy: all map_df rows with uncorrelated == True, plus extra_files random files
    if test_length:
        uncorrelated_events_to_copy = map_df[map_df["Uncorrelated"]].sample(
            n=test_length, random_state=42
        )
    else:
        uncorrelated_events_to_copy = map_df[map_df["Uncorrelated"]]
    random_events_to_copy = map_df[~map_df["Uncorrelated"]].sample(
        n=extra_files, random_state=42
    )
    events_to_copy = pd.concat([uncorrelated_events_to_copy, random_events_to_copy])

    # Create a thread pool and map the process_directory function to each row in events_to_copy
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [
            executor.submit(copy_events, row, input_dir, output_dir, file_suffix)
            for _, row in events_to_copy.iterrows()
        ]
        for futures in tqdm(
            concurrent.futures.as_completed(futures), total=len(futures)
        ):
            pass


def shuffle_feature_store():

    # Define feature store directory
    feature_store_dir = "/global/cfs/cdirs/m3443/data/GNN4ITK/CommonFrameworkExamples/chep_2022_pipeline/feature_store_large"

    train_dir = os.path.join(feature_store_dir, "trainset")
    val_dir = os.path.join(feature_store_dir, "valset")
    test_dir = os.path.join(feature_store_dir, "testset")

    # Loop through validation events and move from train to val directory
    # File names are event0000{Athena_ID padded to 5 digits} followed by a suffix
    print("Moving VAL files...")
    for _, row in tqdm(map_df[map_df["Split"] == "Val"].iterrows()):
        event_files = glob.glob(
            os.path.join(train_dir, f"event0000{row.Athena_ID:05d}*")
        )
        for event_file in event_files:
            new_file_name = event_file.replace(train_dir, val_dir)
            print(f"Moving {event_file} to {new_file_name}")
            os.system(f"mv {event_file} {new_file_name}")

    # Loop through test events and move from train to test directory
    print("Moving TEST files...")
    for _, row in tqdm(map_df[map_df["Split"] == "Test"].iterrows()):
        event_files = glob.glob(
            os.path.join(train_dir, f"event0000{row.Athena_ID:05d}*")
        )
        for event_file in event_files:
            new_file_name = event_file.replace(train_dir, test_dir)
            print(f"Moving {event_file} to {new_file_name}")
            os.system(f"mv {event_file} {new_file_name}")
