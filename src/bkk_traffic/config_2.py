"""Project paths and dataset constants for the modules copied from Desktop/bkk (notebooks in experiments/notebooks).

Named config_2 because bkk_traffic.config already exists (YAML loader for configs/config.yaml).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "duck"  # BKKTraffic_Project: DuckDB files live in data/duck
DB_PATH = DATA_DIR / "bkk_traffic_features_clean.duckdb"
DERIVED_DB_PATH = (
    DATA_DIR / "derived_2b.duckdb"
)  # built by bkk_traffic.derived (Phase 2b)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

FEATURES_TABLE = "gold.ml_features_15m"
HIST_PROFILE_TABLE = "gold.hist_segment_profile_train"
CLEANING_LOG_TABLE = "gold.cleaning_log"

HORIZON_MIN = 60  # target_ts - ts
CONGESTED_RATIO = 0.5  # is_congested <=> speed / free_flow < 0.5

TARGET_CLS = "target_congested"
TARGET_REG = "target_ratio"

# Columns that are identifiers, targets, or derived from the future -> never model inputs.
NON_FEATURES = {
    "seg_id",
    "ts",
    "date",
    "target_ts",
    "split",
    "event_time",
    "available_time",
    "target_speed_kmh",
    "target_ratio",
    "target_congested",
    "new_onset",
    "flag_ratio_gt_1_2",
    "flag_jump_gt_60",
    "flag_incomplete_day",
    "is_school_term",  # constant TRUE over the whole period (EDA §7)
}
# NOTE: dow / is_weekend / day_type / target_hour describe the TARGET time (dow: Mon=0).
# That is legitimate: the calendar 1 h ahead is known at prediction time.
CATEGORICAL = ["day_type", "rain_bin", "inbound_outbound", "district", "weather_point"]
