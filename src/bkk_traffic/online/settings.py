"""Paths and values of the online ML system (configs/config.yaml -> online)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from bkk_traffic.config import load_config, project_root

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

CFG = load_config()
O = CFG["online"]
ROOT = project_root()

SOURCE_DB = ROOT / O["source_db"]
DB = ROOT / O["db"]
STATE = ROOT / O["state_dir"]
MLFLOW_DB = ROOT / O["mlflow_uri"]
MLFLOW_URI = "sqlite:///" + MLFLOW_DB.as_posix()
ARTIFACTS = MLFLOW_DB.parent / "mlartifacts"
EXPERIMENT = "bkk-online"
MODEL_NAME = O["model_name"]

START = datetime.fromisoformat(O["start"])  # first day the system serves
END = datetime.fromisoformat(O["end"]) + timedelta(days=1)  # exclusive
TICK = timedelta(minutes=15)
DELAY = timedelta(minutes=int(O["label_delay_minutes"]))
LEARN_LAG = DELAY + TICK  # a row with ts is learnable once ts + 75 min <= now
EVAL_HOURS = tuple(CFG["transform"]["itic"]["eval_hours"])
SEED = int(CFG["project"]["seed"])
TOP_K = int(O["top_k"])
TABLE = "src.gold.ml_features_15m"  # the source gold table, attached read-only as `src`


def nightly_time() -> tuple[int, int]:
    h, m = O["nightly_at"].split(":")
    return int(h), int(m)


def ensure_dirs() -> None:
    for p in (DB.parent, STATE, ARTIFACTS):
        p.mkdir(parents=True, exist_ok=True)


def ts_literal(t: datetime) -> str:
    """SQL literal for a validated datetime (never user text)."""
    return f"TIMESTAMP '{t:%Y-%m-%d %H:%M:%S}'"
