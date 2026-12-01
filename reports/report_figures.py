"""Figures for the written report (Thai labels, no internal run codes), drawn from saved experiment outputs.

uv run python reports/report_figures.py      # -> reports/figures/report/*.png  (~10 s, reads CSV only)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "experiments/07_benchmark/outputs/20261122-224038"
OUT = ROOT / "reports/figures/report"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Leelawadee UI", "Tahoma"], "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#888", "axes.grid": True, "grid.color": "#e6e6e6",
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
})  # fmt: skip
BLUE, GRAY, ORANGE, INK = "#2A78D6", "#B5B5AE", "#E8692F", "#1B2533"

NAMES = {
    "v2 LGBM+XGB ensemble": "LightGBM + XGBoost (ensemble)",
    "v1 LightGBM (oof hist)": "LightGBM",
    "B3 logistic regression": "Logistic regression",
    "B2 historical profile": "ค่าเฉลี่ยในอดีต (baseline)",
    "B1c persistence (1-ratio)": "เหมือนตอนนี้: ความเร็ว (baseline)",
    "B1 persistence": "เหมือนตอนนี้: ติด/ไม่ติด (baseline)",
    "B0 prior (random)": "สุ่ม (baseline)",
}
BEST, HIST = "v2 LGBM+XGB ensemble", "B2 historical profile"


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name)


def leaderboard() -> None:
    lb = pd.read_csv(BENCH / "leaderboard_06_22.csv", encoding="utf-8-sig")
    lb = lb[lb["model"].isin(NAMES)].sort_values("pr_auc")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = [GRAY if k == "baseline" else BLUE for k in lb["kind"]]
    ax.barh([NAMES[m] for m in lb["model"]], lb["pr_auc"], color=colors, height=0.65)
    for y, v in enumerate(lb["pr_auc"]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=10)
    ax.axvline(lb["base_rate"].iloc[0], ls="--", color=INK, lw=1)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("PR-AUC (test 7–30 ก.ย. 2022, เวลาเป้าหมาย 06:00–22:00)")
    ax.grid(axis="y", visible=False)
    save(fig, "f_leaderboard.png")


def delta_ci() -> None:
    bs = pd.read_csv(BENCH / "bootstrap_vs_B2.csv", encoding="utf-8-sig")
    bs = bs[(bs["metric"] == "pr_auc") & bs["model"].isin(NAMES)].sort_values(
        "mean_delta"
    )
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(bs))
    col = [BLUE if d > 0 else GRAY for d in bs["mean_delta"]]
    ax.errorbar(bs["mean_delta"], y, xerr=[bs["mean_delta"] - bs["ci_low"], bs["ci_high"] - bs["mean_delta"]],
                fmt="none", ecolor=INK, capsize=3, lw=1)  # fmt: skip
    ax.scatter(bs["mean_delta"], y, color=col, zorder=3, s=40)
    for yy, (d, w) in enumerate(zip(bs["mean_delta"], bs["days_won"], strict=True)):
        ax.text(d, yy + 0.28, f"{d:+.3f} · ชนะ {w}/24 วัน", ha="center", fontsize=9)
    ax.axvline(0, color=INK, lw=1)
    ax.set_ylim(-0.5, len(bs) - 0.2)
    ax.set_yticks(y, [NAMES[m] for m in bs["model"]])
    ax.set_xlabel("ส่วนต่าง PR-AUC เทียบค่าเฉลี่ยในอดีต (95% CI, paired day-block bootstrap)")
    ax.grid(axis="y", visible=False)
    save(fig, "f_delta_ci.png")


def subsets() -> None:
    s = pd.read_csv(BENCH / "by_subset_pr_auc.csv", encoding="utf-8-sig").set_index(
        "subset"
    )
    th = {"rush": "ช่วงเร่งด่วน", "off-peak": "นอกเวลาเร่งด่วน", "weekday": "วันธรรมดา", "weekend": "เสาร์–อาทิตย์",
          "free now (onset)": "ตอนนี้ยังไม่ติด (เริ่มติดใหม่)", "jammed now": "ตอนนี้ติดอยู่",
          "rain > 1mm": "ฝน > 1 มม./ชม.", "dry": "ไม่มีฝน"}  # fmt: skip
    s = s.loc[list(th)]
    d = (s[BEST] - s[HIST]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([th[i] for i in d.index], d, color=BLUE, height=0.6)
    for y, i in enumerate(d.index):
        ax.text(
            d[i] + 0.001,
            y,
            f"+{d[i]:.3f}  ({s.loc[i, BEST]:.3f} vs {s.loc[i, HIST]:.3f})",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, d.max() * 1.6)
    ax.set_xlabel("PR-AUC ของ ensemble ลบ PR-AUC ค่าเฉลี่ยในอดีต")
    ax.grid(axis="y", visible=False)
    save(fig, "f_subsets.png")


def by_hour() -> None:
    h = pd.read_csv(BENCH / "by_hour_pr_auc.csv", encoding="utf-8-sig")
    fig, ax1 = plt.subplots(figsize=(8, 3.4))
    ax1.bar(
        h["target_hour"], h["base_rate"], color="#e3ecf8", label="อัตราติดจริง (แกนซ้าย)"
    )
    ax1.plot(
        h["target_hour"],
        h[BEST],
        color=BLUE,
        lw=2.2,
        marker="o",
        ms=3,
        label="ensemble",
    )
    ax1.plot(
        h["target_hour"], h[HIST], color=ORANGE, lw=1.6, ls="--", label="ค่าเฉลี่ยในอดีต"
    )
    ax1.plot(
        h["target_hour"],
        h["B1c persistence (1-ratio)"],
        color=GRAY,
        lw=1.6,
        label="เหมือนตอนนี้: ความเร็ว",
    )
    ax1.set_xticks(range(0, 24, 3))
    ax1.set_xlabel("ชั่วโมงของเวลาเป้าหมาย")
    ax1.set_ylabel("PR-AUC / อัตราติด")
    ax1.legend(fontsize=9, ncol=2, loc="upper left", frameon=False)
    ax1.set_ylim(0, 1)
    save(fig, "f_by_hour.png")


def daily() -> None:
    d = pd.read_csv(
        BENCH / "daily_pr_auc.csv", encoding="utf-8-sig", parse_dates=["date"]
    )
    fig, ax = plt.subplots(figsize=(8, 3))
    for m, c, ls in [
        (BEST, BLUE, "-"),
        (HIST, ORANGE, "--"),
        ("B1c persistence (1-ratio)", GRAY, "-"),
    ]:
        x = d[d["model"] == m].sort_values("date")
        ax.plot(
            x["date"],
            x["pr_auc"],
            color=c,
            ls=ls,
            marker="o",
            ms=3,
            lw=1.8,
            label=NAMES[m],
        )
    ax.set_ylabel("PR-AUC รายวัน")
    ax.legend(
        fontsize=9,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
    )
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d/%m"))
    save(fig, "f_daily.png")


def precision_k() -> None:
    lb = pd.read_csv(BENCH / "leaderboard_06_22.csv", encoding="utf-8-sig").set_index(
        "model"
    )
    ms = [BEST, HIST, "B1c persistence (1-ratio)", "B0 prior (random)"]
    ks = ["p_at_20", "p_at_50", "p_at_100"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    w = 0.2
    for i, (m, c) in enumerate(zip(ms, [BLUE, ORANGE, GRAY, "#dddddd"], strict=True)):
        vals = lb.loc[m, ks].to_numpy(float)
        ax.bar(np.arange(3) + (i - 1.5) * w, vals, w, color=c, label=NAMES[m])
        for j, v in enumerate(vals):
            ax.text(j + (i - 1.5) * w, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
    ax.set_xticks(range(3), ["20 ถนนเสี่ยงสุด", "50 ถนนเสี่ยงสุด", "100 ถนนเสี่ยงสุด"])
    ax.set_ylabel("สัดส่วนที่ติดจริง (precision@K)")
    ax.set_ylim(0, 1.05)
    ax.legend(
        fontsize=8,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )
    ax.grid(axis="x", visible=False)
    save(fig, "f_precision_k.png")


def shap_groups() -> None:
    g = {"รูปแบบเวลา × ถนน (ค่าเฉลี่ยในอดีต)": 47, "สภาพ 1 ชั่วโมงล่าสุด": 15, "เวลาและปฏิทิน": 12,
         "ถนนและตำแหน่ง": 10, "ถนนข้างเคียงและเขต": 6, "สภาพตอนนี้": 5, "ฝนและอากาศ": 4, "รายงาน Traffy": 1}  # fmt: skip
    s = pd.Series(g).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(
        s.index,
        s.values,
        color=[BLUE if v == s.max() else "#8fb5e6" for v in s.values],
        height=0.6,
    )
    for y, v in enumerate(s.values):
        ax.text(v + 0.5, y, f"{v}%", va="center", fontsize=10)
    ax.set_xlabel("สัดส่วน |SHAP| เฉลี่ยต่อการทาย (LightGBM, 50,000 แถวจาก test)")
    ax.grid(axis="y", visible=False)
    save(fig, "f_shap_groups.png")


def families() -> None:
    r = {"Extra trees": 0.655, "LightGBM (regression)": 0.651, "HistGradientBoosting": 0.648, "Random forest": 0.648,
         "Ridge / OLS": 0.645, "Lasso / Elastic Net": 0.645, "MLP": 0.645, "Decision tree": 0.637,
         "ค่าเฉลี่ยในอดีต (baseline)": 0.634, "KNN": 0.607, "เหมือนตอนนี้ (baseline)": 0.495}  # fmt: skip
    s = pd.Series(r).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(
        s.index,
        s.values,
        color=[GRAY if "baseline" in i else BLUE for i in s.index],
        height=0.65,
    )
    for y, v in enumerate(s.values):
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.4, 0.7)
    ax.set_xlabel("PR-AUC (ทาย ratio แล้วตัดเป็นติด/ไม่ติด · test sample 1 ล้านแถวชุดเดียวกัน)")
    ax.grid(axis="y", visible=False)
    save(fig, "f_families.png")


def ceiling() -> None:
    mins, f1 = [60, 45, 30, 15], [0.553, 0.560, 0.568, 0.640]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(range(4), f1, color=INK, marker="o", lw=2)
    for i, v in enumerate(f1):
        ax.text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(0.629, color=BLUE, ls="--", lw=1.4)
    ax.text(0, 0.632, "โมเดลเต็ม (LightGBM) F1 0.629", color=BLUE, fontsize=9)
    ax.axhline(0.618, color=ORANGE, ls=":", lw=1.6)
    ax.text(0, 0.608, "ค่าเฉลี่ยในอดีต F1 0.618", color=ORANGE, fontsize=9)
    ax.set_xticks(range(4), [f"{m} นาที" for m in mins])
    ax.set_xlabel("ผู้ทายสมมติรู้สภาพจริงของถนนกี่นาทีก่อนเวลาเป้าหมาย")
    ax.set_ylabel("F1 บน test")
    ax.set_ylim(0.53, 0.66)
    save(fig, "f_ceiling.png")


def calendar_effects() -> None:
    e = {"วันก่อนวันหยุด": 8.2, "เย็นวันศุกร์": -2.9, "เสาร์–อาทิตย์": -13.5, "วันหยุดนักขัตฤกษ์": -15.7,
         "วันเงินเดือนออก": 0.0}  # fmt: skip
    s = pd.Series(e)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh(s.index[::-1], s.values[::-1], color=[BLUE if v > 0 else ORANGE if v < 0 else GRAY for v in s.values[::-1]],
            height=0.6)  # fmt: skip
    for y, (k, v) in enumerate(list(s.items())[::-1]):
        lab = "ไม่มีผล (p = 0.64)" if k == "วันเงินเดือนออก" else f"{v:+.1f} จุด"
        ax.text(
            v + (0.4 if v >= 0 else -0.4),
            y,
            lab,
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=9,
        )
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(-20, 12)
    ax.set_xlabel("ส่วนต่างสัดส่วนช่วงที่ติด ช่วงเย็น 16–20 น. เทียบวันปกติ (จุดเปอร์เซ็นต์)")
    ax.grid(axis="y", visible=False)
    save(fig, "f_calendar.png")


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    boxes = [
        (0.1, "แหล่งข้อมูล", "iTIC ความเร็ว 10 นาที\nOpen-Meteo ฝน\nLocation Table · 50 เขต\nปฏิทิน · Traffy"),
        (2.1, "Raw", "CSV 35 GB อ่านอย่างเดียว\nตรวจ header\nSHA-256 manifest"),
        (4.1, "Bronze", "Parquet รายวัน 2.0 GB\nแก้ header ที่สลับ\nกำหนด type · ไม่ตัดข้อมูล"),
        (6.1, "Silver", "16 กฎตรวจคุณภาพ\nquarantine แถวเสีย\nsegment × 15 นาที"),
        (8.1, "Gold", "feature + label\nfree-flow / hist จาก train\nDuckDB → โมเดล"),
    ]  # fmt: skip
    for x, title, body in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.7),
                1.75,
                2.3,
                boxstyle="round,pad=0.04",
                fc="#eef4fc",
                ec=BLUE,
                lw=1.4,
            )
        )
        ax.text(
            x + 0.875,
            2.75,
            title,
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
            color=INK,
        )
        ax.text(
            x + 0.875,
            1.75,
            body,
            ha="center",
            va="center",
            fontsize=9,
            color=INK,
            linespacing=1.5,
        )
    for x in [1.9, 3.9, 5.9, 7.9]:
        ax.annotate(
            "",
            xy=(x + 0.2, 1.85),
            xytext=(x, 1.85),
            arrowprops={"arrowstyle": "-|>", "color": INK},
        )
    ax.text(5, 0.3, "Airflow 4 DAG: bkk_itic_daily · bkk_reference · bkk_segment_stats · bkk_gold     "
            "+ ระบบออนไลน์: tick ทุก 15 นาที · nightly 01:30", ha="center", fontsize=9, color="#4A5568")  # fmt: skip
    save(fig, "f_pipeline.png")


if __name__ == "__main__":
    for f in (pipeline, leaderboard, delta_ci, subsets, by_hour, daily, precision_k, shap_groups, families, ceiling,
              calendar_effects):  # fmt: skip
        f()
