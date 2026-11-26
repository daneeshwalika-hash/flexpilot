"""MLflow setup shared by all training scripts."""

from __future__ import annotations

import os

import mlflow

from flexpilot.data.loaders import PROJECT_ROOT

EXPERIMENT = "flexpilot"


def setup_mlflow(experiment: str = EXPERIMENT) -> None:
    """Local tracking store mlruns/mlflow.db (git-ignored) unless MLFLOW_TRACKING_URI is set."""
    if "MLFLOW_TRACKING_URI" not in os.environ:
        store = PROJECT_ROOT / "mlruns"
        store.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{store / 'mlflow.db'}")
    mlflow.set_experiment(experiment)
