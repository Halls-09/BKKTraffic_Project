"""Forecast congestion for ANY future date/time, from what is known in advance only.

The 1-hour model needs the road's current state, which does not exist for a future date. This
forecaster uses only inputs known ahead of time:

    road        static attributes (free-flow, length, location, district, direction, ...)
    history     % of days the road was jammed in that 15-min slot and day type (+ mean ratio / speed)
    calendar    hour of the target, day of week, day type, holiday, payday, Friday / payday evening
    weather     a SCENARIO set by the user (rain now / last 3 h / last 6 h, temperature)

Calendar features are rebuilt with exactly the formulas of the gold table (checked in train.py).
"""

from __future__ import annotations

import calendar as cal
import math
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"

STATIC = ["free_flow_kmh", "length_m", "lat", "lon", "n_downstream", "train_flood_reports",
          "train_flood_per_sq_km", "train_traffic_per_sq_km"]  # fmt: skip
HISTORY = ["hist_pct_congested_t60", "hist_avg_ratio_t60", "hist_avg_speed_t60"]
CALENDAR = ["target_hour", "target_minute", "target_hour_sin", "target_hour_cos", "dow", "dow_sin", "dow_cos",
            "is_weekend", "is_friday", "is_holiday", "is_bank_holiday", "is_working_day", "is_payday",
            "is_friday_evening", "is_payday_evening"]  # fmt: skip
WEATHER = [
    "precip_mm",
    "precip_3h_mm",
    "precip_6h_mm",
    "temp_c",
    "is_rainy_gt_1mm",
    "is_rain_x_rush",
]
CATEGORICAL = ["inbound_outbound", "district", "weather_point", "day_type", "rain_bin"]
FEATURES = STATIC + HISTORY + CALENDAR + WEATHER + CATEGORICAL

EVENING = range(16, 21)  # 16:00-20:59 (gold: is_friday_evening / is_payday_evening)
RUSH = {7, 8, 9, 16, 17, 18, 19}  # gold: is_rain_x_rush
RAIN_BINS = [(0.0, "0_none"), (0.5, "0_0.5_trace"), (2.0, "0.5_2"), (5.0, "2_5"), (10.0, "5_10"),
             (math.inf, "10_20")]  # fmt: skip

# rain scenarios offered in the app: (mm in the hour, last 3 h, last 6 h)
SCENARIOS = {
    "ไม่มีฝน": (0.0, 0.0, 0.0),
    "ฝนเล็กน้อย (~1 มม./ชม.)": (1.0, 2.0, 2.5),
    "ฝนปานกลาง (~4 มม./ชม.)": (4.0, 7.0, 9.0),
    "ฝนหนัก (~10 มม./ชม.)": (10.0, 18.0, 22.0),
}


def rain_bin(mm: float) -> str:
    if mm <= 0:
        return "0_none"
    return next(name for upper, name in RAIN_BINS[1:] if mm <= upper)


def last_working_day(d: date) -> date:
    last = date(d.year, d.month, cal.monthrange(d.year, d.month)[1])
    while last.weekday() >= 5:
        last = last.replace(day=last.day - 1)
    return last


def calendar_features(
    t: datetime,
    holiday: bool = False,
    bank_holiday: bool = False,
    payday: bool | None = None,
) -> dict:
    """Calendar of the TARGET time, same formulas as the gold table.

    holiday: a public holiday on a weekday (a holiday on Sat/Sun stays "weekend", as in gold).
    payday: None = the last working day of the month (the team calendar has ~3 paydays a month).
    """
    dow = t.weekday()  # Monday = 0
    weekend = dow >= 5
    hol = bool(holiday) and not weekend
    pay = (t.date() == last_working_day(t.date())) if payday is None else bool(payday)
    frac = (t.hour + t.minute / 60) / 24
    return {
        "target_hour": t.hour, "target_minute": t.minute,
        "target_hour_sin": math.sin(2 * math.pi * frac), "target_hour_cos": math.cos(2 * math.pi * frac),
        "dow": dow, "dow_sin": math.sin(2 * math.pi * dow / 7), "dow_cos": math.cos(2 * math.pi * dow / 7),
        "is_weekend": weekend, "is_friday": dow == 4, "is_holiday": hol,
        "is_bank_holiday": hol and bool(bank_holiday), "is_working_day": not weekend and not hol,
        "is_payday": pay, "is_friday_evening": dow == 4 and t.hour in EVENING,
        "is_payday_evening": pay and t.hour in EVENING,
        "day_type": "holiday" if hol else ("weekend" if weekend else "workday"),
    }  # fmt: skip


def weather_features(
    t: datetime, mm: float, mm3: float, mm6: float, temp_c: float
) -> dict:
    rainy = mm > 1.0
    return {"precip_mm": mm, "precip_3h_mm": mm3, "precip_6h_mm": mm6, "temp_c": temp_c,
            "rain_bin": rain_bin(mm), "is_rainy_gt_1mm": rainy, "is_rain_x_rush": rainy and t.hour in RUSH}  # fmt: skip


def build_rows(
    times: list[datetime],
    segments: pd.DataFrame,
    profile: pd.DataFrame,
    *,
    holiday: bool,
    payday: bool | None,
    scenario: tuple[float, float, float],
    temp_by_hour: dict[int, float],
) -> pd.DataFrame:
    """One row per (segment, target time) with every model feature."""
    parts = []
    for t in times:
        c = calendar_features(t, holiday=holiday, bank_holiday=holiday, payday=payday)
        w = weather_features(t, *scenario, temp_c=float(temp_by_hour.get(t.hour, 28.0)))
        df = segments.copy()
        for k, v in {**c, **w}.items():
            df[k] = v
        df["target_time"] = t
        parts.append(df)
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.merge(profile, how="left", left_on=["seg_id", "target_hour", "target_minute", "day_type"],
                      right_on=["seg_id", "h", "m", "day_type"]).drop(columns=["h", "m"])  # fmt: skip
    return rows


def to_X(rows: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    X = rows[FEATURES].copy()
    for c in FEATURES:
        if c in levels:
            X[c] = pd.Categorical(X[c].astype("string"), categories=levels[c])
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float32)
    return X
