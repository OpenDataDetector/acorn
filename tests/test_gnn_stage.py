from pathlib import Path

def test_stage_load():
    """
    Test the model to ensure it is of the right format and loaded correctly.
    """
    from gnn4itk_cf.core.train_stage import train

    train(Path(__file__).parent / "test_gnn_config.yaml")

    



