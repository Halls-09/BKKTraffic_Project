"""Tests for bkk_traffic.models.evaluate (metrics shared by every model)."""

import numpy as np
import pandas as pd
import pytest

from bkk_traffic.models import evaluate as ev


def frame(y_ratio, pred_ratio, hours, onset=None, rain=None) -> pd.DataFrame:
    y_ratio = np.asarray(y_ratio, dtype=float)
    pred = np.asarray(pred_ratio, dtype=float)
    n = len(y_ratio)
    return pd.DataFrame(
        {
            "y_ratio": y_ratio,
            "y_congested": (y_ratio < 0.5).astype(float),
            "is_onset": np.asarray(
                onset if onset is not None else [0] * n, dtype=float
            ),
            "target_ts": pd.to_datetime([f"2022-09-07 {h:02d}:00" for h in hours]),
            "rain_1h": np.asarray(rain if rain is not None else [0.0] * n, dtype=float),
            "pred_ratio": pred,
            "score": -pred,
        }
    )


def test_best_threshold_separates_perfectly() -> None:
    y = np.array([1, 1, 0, 0], dtype=bool)
    thr, f1 = ev.best_f1_threshold(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert f1 == pytest.approx(1.0) and 0.2 < thr <= 0.8


def test_metrics_on_known_example() -> None:
    # 4 rows at 08:00 (eval + peak hour); truth: 2 congested; prediction gets 1 right, 1 false alarm
    f = frame(
        [0.3, 0.4, 0.8, 0.9], [0.3, 0.7, 0.4, 0.9], [8, 8, 8, 8], onset=[1, 1, 0, 0]
    )
    m = ev.evaluate(f, threshold=-0.5)  # congested when pred_ratio < 0.5
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["recall_onset"] == pytest.approx(0.5)
    assert m["mae"] == pytest.approx((0 + 0.3 + 0.4 + 0) / 4)
    assert m["f1_peak"] == pytest.approx(0.5) and m["n_peak"] == 4


def test_headline_metrics_use_eval_hours_only() -> None:
    # 03:00 is outside [06, 22): counted in *_allhours only
    f = frame([0.3, 0.3], [0.3, 0.9], [3, 10])
    m = ev.evaluate(f, threshold=-0.5)
    assert m["n"] == 1 and m["recall"] == 0.0
    assert m["n_allhours"] == 2 and m["recall_allhours"] == pytest.approx(0.5)


def test_classifier_has_no_mae_and_rain_slice() -> None:
    f = frame([0.3, 0.9], [np.nan, np.nan], [9, 9], rain=[5.0, 0.0])
    f["score"] = [0.8, 0.1]
    m = ev.evaluate(f, threshold=0.5, prefix="test_")
    assert "test_mae" not in m and m["test_f1"] == pytest.approx(1.0)
    assert m["test_n_rain"] == 1 and m["test_f1_rain"] == pytest.approx(1.0)


def test_by_hour_table() -> None:
    f = frame([0.3, 0.9, 0.3], [0.3, 0.9, 0.9], [8, 8, 17])
    t = ev.by_hour(f, threshold=-0.5).set_index("target_hour")
    assert (
        list(t.index) == [8, 17]
        and t.loc[8, "f1"] == pytest.approx(1.0)
        and t.loc[17, "recall"] == 0.0
    )
