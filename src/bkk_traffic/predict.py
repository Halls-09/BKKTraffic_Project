"""Use the saved LightGBM: "which roads will be congested 1 hour after `ts`?" + SHAP reasons.

Only timestamps in the valid/test period are supported: train-period rows carry
out-of-fold profiles (and were seen in training), so they are not a fair forecast.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from bkk_traffic.config_2 import FEATURES_TABLE, MODELS_DIR, TARGET_CLS
from bkk_traffic.data import connect
from bkk_traffic.features_2 import load_features, to_pandas_X

OUT_COLS = [
    "seg_id",
    "ts",
    "target_ts",
    "district",
    "lat",
    "lon",
    "ratio",
    "is_congested",
    TARGET_CLS,
]


def feature_group(name: str) -> str:
    """Coarse family of a model feature, for readable SHAP summaries."""
    if name.startswith("hist_") or name in ("ratio_vs_hist_t", "speed_vs_hist_t"):
        return "historical profile"
    if name in ("speed_kmh", "ratio", "congestion_level", "is_congested", "n_obs"):
        return "current state"
    if (
        any(k in name for k in ("_lag_", "_diff_", "_roll_"))
        or name == "congested_slots_last_1h"
    ):
        return "last-hour dynamics"
    if name.startswith(("downstream_", "district_")) or name == "n_downstream":
        return "neighbours & district now"
    if name.startswith(("precip", "rain_", "is_rain")) or name == "temp_c":
        return "weather"
    if name.startswith(("traffy_", "train_flood", "train_traffic")):
        return "citizen reports"
    if name in (
        "free_flow_kmh",
        "length_m",
        "lat",
        "lon",
        "inbound_outbound",
        "district",
        "weather_point",
    ):
        return "road & location"
    return "calendar & time"


class CongestionForecaster:
    def __init__(self, model_dir: Path = MODELS_DIR):
        self.meta = json.loads((model_dir / "lgbm_cls.json").read_text())
        self.booster = lgb.Booster(model_file=str(model_dir / "lgbm_cls.txt"))
        self.features: list[str] = self.meta["features"]
        self.levels: dict[str, list[str]] = self.meta["category_levels"]
        self.threshold: float = self.meta["threshold_f1_valid"]

    def _rows_at(self, ts: str | datetime) -> pl.DataFrame:
        ts = datetime.fromisoformat(
            str(ts)
        )  # validates the input before it reaches SQL
        lit = f"TIMESTAMP '{ts:%Y-%m-%d %H:%M:%S}'"
        splits = [
            r[0]
            for r in connect()
            .sql(f"SELECT DISTINCT split FROM {FEATURES_TABLE} WHERE ts = {lit}")
            .fetchall()
        ]
        if not splits:
            raise ValueError(
                f"no data at {ts} (data is on a 15-minute grid, Jun–Sep 2022)"
            )
        if splits != ["valid"] and splits != ["test"]:
            raise ValueError(
                f"{ts} is in split {splits}; use a valid/test timestamp "
                "(2022-08-24 onwards) for an honest forecast"
            )
        return load_features(
            splits[0],
            hist=self.meta["hist_mode"],
            labeled_only=False,
            where_extra=f"ts = {lit}",
            columns=OUT_COLS + self.features,
        )

    def predict_at(self, ts: str | datetime, top_k: int | None = None) -> pl.DataFrame:
        """All segments observed at `ts`, ranked by P(congested at ts + 1 h).

        `target_congested` is the actual outcome (NULL when the t+60 slot had no probe).
        """
        df = self._rows_at(ts)
        p = self.booster.predict(to_pandas_X(df, self.features, self.levels))
        out = (
            df.select(OUT_COLS)
            .with_columns(pl.Series("p_congested", p, dtype=pl.Float32))
            .with_columns((pl.col("p_congested") >= self.threshold).alias("alert"))
            .sort("p_congested", descending=True)
            .with_row_index("rank", offset=1)
        )
        return out.head(top_k) if top_k else out

    def shap(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """TreeSHAP contributions in log-odds: (contribs [n, n_features], base value [n])."""
        c = self.booster.predict(
            to_pandas_X(df, self.features, self.levels), pred_contrib=True
        )
        return c[:, :-1], c[:, -1]

    def explain_at(
        self, ts: str | datetime, seg_ids: list[str], top_n: int = 5
    ) -> pl.DataFrame:
        """Top SHAP drivers for chosen segments at `ts` (positive = pushes towards a jam)."""
        df = self._rows_at(ts).filter(pl.col("seg_id").is_in(seg_ids))
        contrib, base = self.shap(df)
        rows = []
        for i, seg in enumerate(df["seg_id"]):
            order = np.argsort(-np.abs(contrib[i]))[:top_n]
            for j in order:
                f = self.features[j]
                v = df[f][i]
                rows.append(
                    {
                        "seg_id": seg,
                        "feature": f,
                        "group": feature_group(f),
                        "value": f"{v:.3g}" if isinstance(v, float) else str(v),
                        "shap_logodds": float(contrib[i, j]),
                        "base_logodds": float(base[i]),
                    }
                )
        return pl.DataFrame(rows)
