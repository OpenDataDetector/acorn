"""
This script takes the dumped files in directories [J001, J002, ..., J200] and combines them into a single directory.
Repeated filenames are made unique by concatenating the event ID with the subdirectory ID. E.g. Event 1 in J001 becomes 1001, and event 1 in J002 becomes 2001, etc.
Filenames are particles_evt#.dat, clusters_evt#.dat, and spacepoints_evt#.dat, where # is the event ID.
"""

import os
import re
import concurrent.futures
from tqdm import tqdm

# Define the input and output directories
input_dir = (
    "/global/cfs/cdirs/m3443/data/ITk-upgrade/BugFixedNewTtbarSamples/v1_processed"
)
output_dir = "/global/cfs/cdirs/m3443/data/GNN4ITK/CommonFrameworkExamples/chep_2023_pipeline/raw_inputs"
file_suffix = ".dat"
num_directories = 20
num_threads = 8

# Create the output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)


def process_directory(dir_name):
    if not os.path.isdir(os.path.join(input_dir, dir_name)):
        return

    print(f"Processing directory {dir_name}...")

    # Loop over each file in the directory, if it ends with the file suffix
    for file_name in tqdm(sorted(os.listdir(os.path.join(input_dir, dir_name)))):
        if not file_name.endswith(file_suffix):
            continue

        # Skip non-file entries
        if not os.path.isfile(os.path.join(input_dir, dir_name, file_name)):
            continue

        # Skip if file already exists
        if os.path.exists(os.path.join(output_dir, file_name)):
            continue

        # Get the new event ID, given that each filename is of the formal particles_evt#.dat, clusters_evt#.dat, and spacepoints_evt#.dat
        evt_id = re.findall("[0-9]+", file_name)[-1]

        # Get the new evt_id, which is the directory name as an int, and the event ID padded by zeros
        new_evt_id = f"{int(dir_name[1:])}{int(evt_id):03d}"

        # Get the new file name
        new_file_name = file_name.replace(evt_id, new_evt_id)

        # Copy the file to the output directory
        os.system(
            f"cp {os.path.join(input_dir, dir_name, file_name)} {os.path.join(output_dir, new_file_name)}"
        )


# Create a thread pool and map the process_directory function to each directory
with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
    executor.map(process_directory, sorted(os.listdir(input_dir))[:num_directories])
