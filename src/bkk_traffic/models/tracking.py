"""MLflow setup shared by all training scripts.

MLflow 3 refuses the plain-folder store (./mlruns), so runs go to a SQLite database and
artifacts to a folder, both at the project root and both git-ignored:
    mlflow.db       runs, params, metrics
    mlartifacts/    files logged with each run

View the runs:
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   ->  http://localhost:5000
"""

from __future__ import annotations

import os

os.environ.setdefault(
    "MLFLOW_DISABLE_AGENT_HINT", "1"
)  # before importing mlflow: silences its startup hint

import os
import subprocess

import mlflow

from bkk_traffic.config import project_root


def setup(experiment: str) -> str:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    root = project_root()
    uri = (
        os.environ.get("MLFLOW_TRACKING_URI")
        or f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    )
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment, artifact_location=(root / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(experiment)
    return uri


def git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=project_root(),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return None
