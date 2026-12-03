"""Legacy training entrypoint routed through leakage-safe orchestration."""

from pathlib import Path

from tabular_ml.config import load_config
from tabular_ml.data.loader import load_data
from tabular_ml.models.orchestration import orchestrate_training, save_training_metadata


def run_full_training(config_path: str = "configs/default.yaml"):
    """Run grouped primary and secondary chronological training workflows."""
    config = load_config(config_path)
    dataframe = load_data(config["data"]["raw_path"])
    run = orchestrate_training(dataframe, config, seed=42)
    metadata_path = Path(config["pipeline"]["artifact_dir"]) / "training_metadata.json"
    save_training_metadata(run, metadata_path)
    return run


if __name__ == "__main__":
    run_full_training()
