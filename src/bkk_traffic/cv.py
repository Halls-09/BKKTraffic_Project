"""Rolling (expanding-window) time-series CV over train+valid, for Phase 2b model selection.

Test (7–30 Sep) was already used once in Phase 3, so choices are made on these folds only.
Each fold rebuilds the historical profile from its OWN fit days, so no profile ever
contains evaluation-day targets.

    CV1  fit 1 Jun – 26 Jul (56 d)   eval 27 Jul – 9 Aug  (14 d)
    CV2  fit 1 Jun –  9 Aug (70 d)   eval 10 Aug – 23 Aug (14 d)
    CV3  fit 1 Jun – 23 Aug (84 d)   eval 24 Aug – 6 Sep  (14 d)  == notebook-03 train/valid
    FINAL fit 1 Jun – 6 Sep (98 d)   scores test 7 – 30 Sep
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl

from bkk_traffic.features_2 import load_rows


@dataclass(frozen=True)
class Fold:
    name: str
    fit_start: date
    eval_start: date  # first evaluation day == first day NOT allowed in fit/profile
    eval_end: date  # last evaluation day (inclusive)

    @property
    def _cut(self) -> str:
        return f"TIMESTAMP '{self.eval_start}'"

    @property
    def profile_where(self) -> str:
        return f"target_ts >= TIMESTAMP '{self.fit_start}' AND target_ts < {self._cut}"

    @property
    def fit_where(self) -> str:  # target must also land before the eval window (purge)
        return f"ts >= TIMESTAMP '{self.fit_start}' AND target_ts < {self._cut}"

    @property
    def eval_where(self) -> str:
        return (
            f"ts >= {self._cut} AND "
            f"target_ts < TIMESTAMP '{self.eval_end}' + INTERVAL 1 DAY"
        )

    def load_fit(self, sample_frac: float, **kw) -> pl.DataFrame:
        return load_rows(
            self.fit_where,
            fit=True,
            profile_where=self.profile_where,
            sample_frac=sample_frac,
            **kw,
        )

    def load_eval(self, sample_frac: float | None = None, **kw) -> pl.DataFrame:
        return load_rows(
            self.eval_where,
            fit=False,
            profile_where=self.profile_where,
            sample_frac=sample_frac,
            **kw,
        )


START = date(2022, 6, 1)
FOLDS = [
    Fold("CV1", START, date(2022, 7, 27), date(2022, 8, 9)),
    Fold("CV2", START, date(2022, 8, 10), date(2022, 8, 23)),
    Fold("CV3", START, date(2022, 8, 24), date(2022, 9, 6)),
]
FINAL = Fold("FINAL", START, date(2022, 9, 7), date(2022, 9, 30))  # eval window == test
