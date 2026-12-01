"""Load configs/config.yaml and resolve project paths.

Works both on a laptop (uv run ...) and inside the Airflow container, where the project
folders are mounted under /opt/airflow. The project root is the first parent directory that
contains configs/config.yaml, unless BKK_PROJECT_ROOT is set.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_RELPATH = Path("configs") / "config.yaml"


def project_root() -> Path:
    env = os.environ.get("BKK_PROJECT_ROOT")
    if env:
        return Path(env)
    for parent in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (parent / CONFIG_RELPATH).exists():
            return parent
    raise FileNotFoundError(
        f"ไม่พบ {CONFIG_RELPATH} ในโฟลเดอร์แม่ใด ๆ ให้ตั้ง BKK_PROJECT_ROOT"
    )


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with open(project_root() / CONFIG_RELPATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Absolute path for an entry under `paths:` in the config, e.g. path("bronze")."""
    return project_root() / load_config()["paths"][key]
