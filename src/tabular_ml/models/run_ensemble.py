"""Legacy ensemble entrypoint routed through corrected full orchestration."""

from tabular_ml.models.train_all import run_full_training


def run_ensemble(config_path: str = "configs/default.yaml"):
    """Run the corrected workflow; ensembles are selected only on tune data."""
    return run_full_training(config_path)


if __name__ == "__main__":
    run_ensemble()
