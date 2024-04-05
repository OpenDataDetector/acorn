import os
import yaml
import logging
from acorn.core.infer_stage import infer as acorn_infer
import pytest


def check_data_availability(input_dir):
    assert os.path.exists(input_dir), f"Data directory {input_dir} does not exist."
    logging.info(f"Data directory {input_dir} is available.")


@pytest.fixture
def config_path():
    return "stages/pipeline/test_ctd_pipeline_config.yaml"


def test_run_inference_pipeline(config_path):
    logging.basicConfig(level=logging.DEBUG)

    # Load config to check data/artifact availability
    with open(config_path, "r") as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    # Check data/artifact availability
    check_data_availability(config["input_dir"])

    # Assuming acorn_infer function can be directly used for running the pipeline
    # This is a placeholder for the actual inference call
    # Replace with actual function call or mock as needed
    acorn_infer(config_file=config_path, verbose=True, checkpoint=None)
