"""Generate experiments/01_itic_eda/01_itic_eda.ipynb from the summary tables (run 01-03 first).

Run from project root:
  uv run python experiments/01_itic_eda/scripts/04_make_notebook.py
  uv run jupyter nbconvert --to notebook --execute --inplace experiments/01_itic_eda/01_itic_eda.ipynb
"""

import json
from pathlib import Path

import nbformat as nbf

HERE = Path("experiments/01_itic_eda")
FINDINGS = json.loads((HERE / "scripts" / "findings.json").read_text(encoding="utf-8"))
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
find = lambda key: md("**สิ่งที่พบ**\n" + "\n".join(f"- {x}" for x in FINDINGS[key]))

md(FINDINGS["_intro"])

code(r"""
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

ROOT = Path.cwd()
while not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
EXP = ROOT / "experiments" / "01_itic_eda"
OUT, FIG = EXP / "outputs", EXP / "figures"
FIG.mkdir(exist_ok=True)
rd = lambda n: pd.read_parquet(OUT / f"{n}.parquet")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
    "font.family": ["Tahoma", "Leelawadee UI", "Thonburi", "Noto Sans Thai", "DejaVu Sans"],
})
SPLITS = {"val": pd.Timestamp("2022-08-24"), "test": pd.Timestamp("2022-09-07")}

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")

def mark_splits(ax, label=True):
    for k, d in SPLITS.items():
        ax.axvline(d, color=INK, lw=1)
        if label:
            ax.text(d, 1.0, f" {k}", transform=ax.get_xaxis_transform(), fontsize=9, va="top")

def month_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
""")

# ------------------------------------------------------------------ 1
md("## 1. ข้อมูลที่มี")
code(r"""
raw = ROOT / "data" / "raw" / "real"
inv = []
for p in sorted(raw.rglob("*.csv")):
    group = p.relative_to(raw).parts[0]
    inv.append((group, p.stat().st_size))
inv = pd.DataFrame(inv, columns=["dataset", "bytes"]).groupby("dataset").agg(files=("bytes", "size"), size_mb=("bytes", lambda s: round(s.sum() / 1e6, 1)))
inv
""")
find("inventory")

# ------------------------------------------------------------------ 2
md("## 2. Data Quality: iTIC Historical Traffic")
md(FINDINGS["_quality_intro"])
code(r"""
fs = pd.read_csv(OUT / "file_stats.csv")
fs["date"] = pd.to_datetime(fs.file.str.extract(r"(\d{4}-\d{2}-\d{2})")[0])
total_rows = fs.n_rows.sum()
checks = pd.DataFrame([
    ("Schema", "header ทุกไฟล์เหมือนกัน (16 คอลัมน์)", True, "122/122 ไฟล์"),
    ("Schema", "event_time / event_id ตรงกับ header", False, "สลับกันทุกไฟล์ → rename ตอนอ่าน"),
    ("Validity", "speed อยู่ในช่วง 0–150 กม./ชม.", fs.n_speed_out_of_range.sum() == 0, f"ช่วงจริง 3–120 กม./ชม. · นอกช่วง {int(fs.n_speed_out_of_range.sum())} แถว"),
    ("Validity", "quantity ∈ {1, 2, 3}", fs.n_bad_quantity.sum() == 0, f"ผิด {int(fs.n_bad_quantity.sum())} แถว"),
    ("Validity", "event_code / quant_type มีค่าเดียว", fs.event_codes.nunique() == 1 and fs.quant_types.nunique() == 1, f"{fs.event_codes.unique()[0]} / {fs.quant_types.unique()[0]} → ตัดทิ้งได้"),
    ("Completeness", "ไม่มีค่าว่างใน speed / เขต", fs.n_null_speed.sum() + fs.n_null_district.sum() == 0, "0 แถว"),
    ("Completeness", "ครบ 144 snapshot/วัน", (fs.n_snapshots == 144).all(), f"ครบ {int((fs.n_snapshots == 144).sum())}/122 วัน · ขาดรวม {int((144 - fs.n_snapshots).sum())} snapshot"),
    ("Uniqueness", "event_id ไม่ซ้ำ", fs.n_dup_event_id.sum() == 0, f"ซ้ำ {int(fs.n_dup_event_id.sum())}"),
    ("Uniqueness", "ไม่มีแถวซ้ำทุกคอลัมน์ (ยกเว้น id)", fs.n_exact_dup.sum() == 0, f"{int(fs.n_exact_dup.sum()):,} แถว ({fs.n_exact_dup.sum() / total_rows:.3%}) → ลบตอน aggregate"),
    ("Timeliness", "event_time ≤ snapshot_time", fs.n_event_after_snapshot.sum() == 0, f"{int(fs.n_event_after_snapshot.sum()):,} แถว ({fs.n_event_after_snapshot.sum() / total_rows:.2%}) event_time มาหลัง snapshot ≤ 1 วินาที (clock skew)"),
    ("Timeliness", "event_time ห่าง snapshot ไม่เกิน 1 นาที", fs.max_lag_s.max() <= 60, f"median 6 วินาที · max {fs.max_lag_s.max():.0f} วินาที"),
    ("Validity", "event_time parse ได้", fs.n_bad_event_time.sum() == 0, f"parse ไม่ได้ {int(fs.n_bad_event_time.sum())} แถว"),
], columns=["dimension", "rule", "passed", "detail"])
print(f"{len(fs)} ไฟล์ · {total_rows:,} แถว · ผ่าน {checks.passed.sum()}/{len(checks)} กฎ")
checks
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].bar(fs.date, fs.n_rows / 1e6, color=BLUE, width=0.8)
ax[0].set(title="จำนวนแถวต่อวัน", ylabel="ล้านแถว"); month_axis(ax[0])
ax[1].bar(fs.date, fs.n_snapshots, color=BLUE, width=0.8)
ax[1].axhline(144, color=INK2, ls="--", lw=1); ax[1].text(fs.date.min(), 145, "ควรมี 144 (ทุก 10 นาที)", fontsize=9, color=INK2)
ax[1].set(title="จำนวน snapshot ต่อวัน", ylabel="snapshot", ylim=(fs.n_snapshots.min() - 15, 150)); month_axis(ax[1])
save(fig, "f01_rows_snapshots_per_day")
fs.nsmallest(5, "n_snapshots")[["date", "n_snapshots", "n_rows", "first_snapshot", "last_snapshot"]]
""")
find("rows_snapshots")

code(r"""
cs = rd("cov_snapshot")
cs["date"] = pd.to_datetime(cs.date)
grid = cs.pivot_table(index="minute_of_day", columns="date", values="n_segments")
grid = grid.reindex(index=range(0, 1440, 10), columns=pd.date_range("2022-06-01", "2022-09-30"))
fig, ax = plt.subplots(figsize=(12, 4.2))
im = ax.imshow(grid.values, aspect="auto", cmap="Blues", interpolation="nearest",
               extent=[mdates.date2num(grid.columns[0]), mdates.date2num(grid.columns[-1] + pd.Timedelta("1D")), 24, 0])
ax.xaxis_date(); month_axis(ax); ax.grid(False)
ax.set(title="จำนวน segment ที่รายงานในแต่ละ snapshot (ช่องขาว = snapshot หาย)", ylabel="เวลาของวัน (ชม.)", yticks=range(0, 25, 3))
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("segment ที่รายงาน", color=INK2)
save(fig, "f02_coverage_heatmap")
missing = grid.isna().sum().sum()
print(f"snapshot ที่หาย: {missing} จาก {grid.size} ({missing / grid.size:.1%})")
""")
find("coverage_heatmap")

code(r"""
ch, cseg, sl = rd("cov_hour"), rd("cov_segment"), rd("sublinks")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].bar(ch.hr, ch.share_segments_reporting * 100, color=BLUE, width=0.75)
ax[0].set(title="สัดส่วน segment ที่มีข้อมูล ตามชั่วโมง", xlabel="ชั่วโมง", ylabel="% ของ segment ทั้งหมด", xticks=range(0, 24, 3))
ax[1].hist(cseg.completeness * 100, bins=50, color=BLUE)
for thr in (50, 80):
    ax[1].axvline(thr, color=INK2, ls="--", lw=1)
    ax[1].text(thr + 1, ax[1].get_ylim()[1] * 0.92, f"{(cseg.completeness * 100 >= thr).mean():.0%} ≥ {thr}%", fontsize=9, color=INK2)
ax[1].set(title="ความครบของแต่ละ segment (ทั้ง 4 เดือน)", xlabel="% ของ snapshot ที่มีข้อมูล", ylabel="จำนวน segment")
save(fig, "f03_completeness")
print(f"segment ทั้งหมด {len(cseg):,} · median completeness {cseg.completeness.median():.1%}")
print(f"sub-link ต่อ segment-snapshot: median {np.repeat(sl.n_sublinks, sl.n).median():.0f}, max {sl.n_sublinks.max()}")
""")
find("completeness")

# ------------------------------------------------------------------ 3
md("## 3. Distribution: ความเร็ว, free-flow และ congestion ratio")
code(r"""
ds, ff, dr, lv = rd("dist_speed"), rd("dist_ff"), rd("dist_ratio"), rd("speed_by_level").sort_values("level_max")
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
a = ax[0, 0]; a.bar(ds.speed, ds.n / ds.n.sum() * 100, color=BLUE, width=1)
a.set(title="ความเร็วราย segment × 15 นาที", xlabel="กม./ชม.", ylabel="% ของ segment-ช่วง", xlim=(0, 125))
a = ax[0, 1]
for i, r in enumerate(lv.itertuples()):
    q = r.q
    a.plot([q[0], q[4]], [i, i], color=INK2, lw=1); a.plot([q[1], q[3]], [i, i], color=BLUE, lw=9, solid_capstyle="butt")
    a.plot(q[2], i, "o", color=BG, ms=6, mec=INK, mew=1.5)
a.set(yticks=range(len(lv)), yticklabels=[f"ระดับ {int(x)}" for x in lv.level_max], title="ความเร็วตามระดับจราจร (ราย snapshot 10 นาที)", xlabel="กม./ชม. (เส้น = p5–p95, แท่ง = IQR, จุด = median)")
a = ax[1, 0]; f = ff[ff.n_train_snaps >= 1000]
a.hist(f.ff_speed, bins=50, color=BLUE)
a.set(title=f"free-flow speed ต่อ segment (p90 ช่วง train, n = {len(f):,})", xlabel="กม./ชม.", ylabel="จำนวน segment")
a = ax[1, 1]; a.bar(dr.ratio_bin, dr.n / dr.n.sum() * 100, color=np.where(dr.ratio_bin < 0.5, ORANGE, BLUE), width=0.018)
a.axvline(0.5, color=INK, lw=1); a.text(0.48, a.get_ylim()[1] * 0.9, "ติด ←", ha="right", fontsize=9); a.text(0.52, a.get_ylim()[1] * 0.9, "→ ไม่ติด", fontsize=9)
a.set(title="congestion ratio = speed / free-flow", xlabel="ratio (ตัดที่ 2)", ylabel="% ของ segment-ช่วง", xlim=(0, 1.6))
save(fig, "f04_distributions")
share_cong = dr[dr.ratio_bin < 0.5].n.sum() / dr.n.sum()
print(f"segment ที่ใช้ได้ (≥1,000 ช่วง 15 นาทีใน train): {len(f):,}/{len(ff):,} · free-flow median {f.ff_speed.median():.0f} กม./ชม.")
print(f"สัดส่วน segment-ช่วงที่ 'ติด' (ratio < 0.5): {share_cong:.1%} · ratio > 1.2: {dr[dr.ratio_bin > 1.2].n.sum() / dr.n.sum():.1%}")
""")
find("distributions")

# ------------------------------------------------------------------ 4
md("## 4. Temporal patterns")
code(r"""
hp, dh = rd("hourly_profile"), rd("dow_hour")
names = {"workday": "วันทำงาน", "weekend": "เสาร์–อาทิตย์", "holiday": "วันหยุดธนาคาร"}
colors = {"workday": BLUE, "weekend": ORANGE, "holiday": AQUA}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for dt, g in hp.groupby("day_type"):
    g = g.sort_values("hr")
    ax[0].plot(g.hr, g.share_congested * 100, color=colors[dt], label=names[dt])
ax[0].axvspan(7, 9, color=GRID, alpha=0.6, lw=0); ax[0].axvspan(16, 19, color=GRID, alpha=0.6, lw=0)
ax[0].set(title="สัดส่วน 'ติด' ตามชั่วโมง", xlabel="ชั่วโมง (แถบเทา = ช่วงเร่งด่วน)", ylabel="% ของ segment ที่ติด", xticks=range(0, 24, 3)); ax[0].legend()
piv = dh.pivot(index="dow", columns="hr", values="share_congested").reindex([1, 2, 3, 4, 5, 6, 0]) * 100
ax[1].grid(False)
im = ax[1].imshow(piv.values, aspect="auto", cmap="Blues")
ax[1].set(title="% ติด: วันในสัปดาห์ × ชั่วโมง", xlabel="ชั่วโมง", xticks=range(0, 24, 3), yticks=range(7), yticklabels=["จ", "อ", "พ", "พฤ", "ศ", "ส", "อา"])
fig.colorbar(im, ax=ax[1], pad=0.01).set_label("% ติด", color=INK2)
save(fig, "f05_hourly_dow")
peak = hp.loc[hp[hp.day_type == "workday"].share_congested.idxmax()]
print(f"พีควันทำงาน: {int(peak.hr)}:00 ติด {peak.share_congested:.1%}")
hp.pivot(index="hr", columns="day_type", values="share_congested").loc[[3, 8, 12, 18]].mul(100).round(1)
""")
find("temporal")

code(r"""
dl, dr_ = rd("daily"), rd("daily_rain")
dl["date"] = pd.to_datetime(dl.date); dr_["date"] = pd.to_datetime(dr_.date)
rain_d = dr_.groupby("date").rain_mm.mean()
fig, ax = plt.subplots(2, 1, figsize=(12, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
dl = dl.sort_values("date")
ax[0].plot(dl.date, dl.share_congested_eve * 100, color=BLUE, lw=1.5)
we = dl[dl.day_type != "workday"]
ax[0].scatter(we.date, we.share_congested_eve * 100, s=22, color=ORANGE, zorder=3, edgecolor=BG, linewidth=1, label="เสาร์–อาทิตย์ / วันหยุด")
ax[0].set(title="% ติดช่วง 16–20 น. รายวัน", ylabel="% ติด"); ax[0].legend(loc="upper right"); mark_splits(ax[0])
ax[1].bar(rain_d.index, rain_d.values, color=BLUE, width=0.8)
ax[1].set(title="ฝนรวมรายวัน (เฉลี่ย 3 จุด)", ylabel="มม."); mark_splits(ax[1], label=False); month_axis(ax[1])
for d in ["2022-07-21", "2022-09-11"]:
    d = pd.Timestamp(d); v = dl.set_index("date").share_congested_eve[d] * 100
    ax[0].annotate(d.strftime("%d %b"), (d, v), xytext=(4, 6), textcoords="offset points", fontsize=8, color=INK2)
save(fig, "f06_daily_timeseries")
wd = dl[dl.day_type == "workday"].set_index("date").share_congested_eve.mul(100)
print(f"วันทำงาน % ติดช่วงเย็น: mean {wd.mean():.1f}%  min {wd.min():.1f}% ({wd.idxmin():%d %b})  max {wd.max():.1f}% ({wd.idxmax():%d %b})")
print("ตามเดือน (วันทำงาน):", wd.groupby(wd.index.month).mean().round(1).to_dict())
""")
find("daily")

# ------------------------------------------------------------------ 5
md("## 5. Relationships: ฝนกับรถติด (ควบคุมชั่วโมงแล้ว)")
code(r"""
rh = rd("rain_hour")
rh["rain_grp"] = pd.cut(rh.rain_mm, [-0.01, 0, 1, 5, 100], labels=["ไม่ตก", "0–1 มม.", "1–5 มม.", "> 5 มม."])
tab = rh.groupby(["hr", "rain_grp"], observed=True).apply(lambda g: np.average(g.share_congested, weights=g.n), include_groups=False).unstack() * 100
cnt = rh.groupby(["hr", "rain_grp"], observed=True).size().unstack()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for col, c in zip(["ไม่ตก", "1–5 มม.", "> 5 มม."], [BLUE, ORANGE, AQUA]):
    s = tab[col].where(cnt[col] >= 5)
    ax[0].plot(s.index, s.values, color=c, label=col, marker="o" if col == "> 5 มม." else None, ms=4)
ax[0].set(title="% ติด ตามชั่วโมงและฝนในชั่วโมงนั้น (วันทำงาน)", xlabel="ชั่วโมง", ylabel="% ติด", xticks=range(0, 24, 3)); ax[0].legend()
lift = (tab["1–5 มม."] - tab["ไม่ตก"]).where(cnt["1–5 มม."] >= 5)
ax[1].bar(lift.index, lift.values, color=np.where(lift.values > 0, ORANGE, BLUE), width=0.75)
ax[1].axhline(0, color=INK2, lw=1)
ax[1].set(title="ฝน 1–5 มม. ทำให้ % ติดเพิ่มขึ้นกี่จุด (เทียบชั่วโมงเดียวกันที่ฝนไม่ตก)", xlabel="ชั่วโมง", ylabel="จุดเปอร์เซ็นต์", xticks=range(0, 24, 3))
save(fig, "f07_rain_effect")
print("จำนวนชั่วโมง-จุดฝน ต่อกลุ่ม:", cnt.sum().to_dict())
print(f"ผลเฉลี่ย 06–21 น.: ฝน 1–5 มม. +{lift.loc[6:21].mean():.1f} จุด, ฝน >5 มม. +{(tab['> 5 มม.'] - tab['ไม่ตก']).where(cnt['> 5 มม.'] >= 5).loc[6:21].mean():.1f} จุด")
""")
find("rain")

# ------------------------------------------------------------------ 6
md("## 6. Spatial: ถนนและเขตที่ติดที่สุด")
code(r"""
sp, dp = rd("seg_profile").dropna(subset=["lat", "cong_eve_rush"]), rd("district_profile")
fig, ax = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.25, 1]})
sp = sp.sort_values("cong_eve_rush")
sc = ax[0].scatter(sp.lon, sp.lat, c=sp.cong_eve_rush * 100, cmap="Blues", s=6, vmin=0, vmax=80, linewidths=0)
ax[0].set(title="% ติดช่วง 17–20 น. วันทำงาน ราย segment", xlabel="longitude", ylabel="latitude"); ax[0].set_aspect("equal")
fig.colorbar(sc, ax=ax[0], shrink=0.7, pad=0.01).set_label("% ติด", color=INK2)
top = dp[dp.n_segments >= 20].nlargest(15, "cong_eve_rush").iloc[::-1]
ax[1].barh(top.district, top.cong_eve_rush * 100, color=BLUE, height=0.65)
ax[1].set(title="15 เขตที่ติดที่สุด (17–20 น. วันทำงาน)", xlabel="% ของ segment-snapshot ที่ติด")
save(fig, "f08_spatial")
roads = sp[sp.n >= 3000].groupby("road_name").agg(cong=("cong_eve_rush", "mean"), n_seg=("n", "size"))
roads[roads.n_seg >= 5].nlargest(10, "cong").round(3)
""")
find("spatial")

# ------------------------------------------------------------------ 7
md("## 7. Persistence และ 'เริ่มติดใหม่': baseline จะเก่งแค่ไหน")
code(r"""
ps, ob, oh = rd("persistence").sort_values("lag_min"), rd("onset_by_split"), rd("onset_by_hour").sort_values("hr")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(ps.lag_min, ps.corr_ratio, color=BLUE, marker="o", ms=6)
for r in ps.itertuples():
    ax[0].annotate(f"{r.corr_ratio:.2f}", (r.lag_min, r.corr_ratio), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK2)
ax[0].set(title="ratio ช่วงนี้ กับ ratio อีก k นาที (corr)", xlabel="k (นาที)", ylabel="Pearson r", xticks=[15, 30, 60, 120], ylim=(0, 1.05))
ax[1].plot(oh.hr, oh.p_onset * 100, color=ORANGE)
ax[1].set(title="P(ติดใน 60 นาที | ตอนนี้ไม่ติด) ตามชั่วโมง", xlabel="ชั่วโมง", ylabel="%", xticks=range(0, 24, 3))
save(fig, "f09_persistence")
ps.round(3)
""")
code(r"""
ob.assign(split=pd.Categorical(ob.split, ["train", "val", "test"])).sort_values("split").round(4)
""")
find("persistence")

# ------------------------------------------------------------------ 8
md("## 8. Outliers และความสมเหตุสมผล")
code(r"""
sj, fl = rd("speed_jumps"), rd("flat_segments")
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(sj.dv_bin, sj.n, color=np.where(sj.dv_bin.abs() > 60, ORANGE, BLUE), width=4.5)
ax.set_yscale("log"); ax.axvline(60, color=INK2, ls="--", lw=1); ax.axvline(-60, color=INK2, ls="--", lw=1)
ax.set(title="ความเร็วเปลี่ยนระหว่างช่วง 15 นาทีที่ติดกัน (segment เดียวกัน)", xlabel="Δ speed (กม./ชม.)", ylabel="จำนวน (log)")
save(fig, "f10_speed_jumps")
n_big = sj[sj.dv_bin.abs() > 60].n.sum()
print(f"|Δspeed| > 60 กม./ชม. ระหว่างช่วงติดกัน: {n_big:,} ครั้ง ({n_big / sj.n.sum():.4%})")
print(f"segment ที่ความเร็วแทบไม่เปลี่ยน (sd < 1, ≥1,000 ช่วง): {len(fl)}")
fl.head()
""")
find("outliers")

# ------------------------------------------------------------------ 9
md("## 9. Event study: วันน้ำท่วมจาก Traffy Fondue")
code(r"""
ev = rd("event_days"); ev["date"] = pd.to_datetime(ev.date)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, (d, label) in zip(ax, [("2022-07-21", "พฤหัสบดี 21 ก.ค."), ("2022-09-11", "อาทิตย์ 11 ก.ย.")]):
    d = pd.Timestamp(d)
    same = ev[ev.dow == d.day_of_week + 1 if d.day_of_week < 6 else ev.dow == 0]
    other = same[same.date != d].groupby("hr").share_congested
    m, lo, hi = other.mean() * 100, other.quantile(0.1) * 100, other.quantile(0.9) * 100
    a.fill_between(m.index, lo, hi, color=GRID, lw=0, label="วันเดียวกันอื่น ๆ (p10–p90)")
    a.plot(m.index, m.values, color=INK2, lw=1.5, label="ค่าเฉลี่ยวันเดียวกันอื่น ๆ")
    e = same[same.date == d].sort_values("hr")
    a.plot(e.hr, e.share_congested * 100, color=ORANGE, label=label)
    a.set(title=label, xlabel="ชั่วโมง", xticks=range(0, 24, 3)); a.legend(loc="upper left", fontsize=8)
ax[0].set_ylabel("% ติด")
save(fig, "f11_event_study")
""")
find("event")

# ------------------------------------------------------------------ 10
md("## 10. วิธีแปลง snapshot 10 นาทีเป็นช่วง 15 นาที")
code(r"""
bb = rd("bucket_balance").sort_values("bucket_minute")
naive = pd.DataFrame({"bucket_minute": [0, 15, 30, 45], "naive_snaps": [2, 1, 2, 1]})
bb.merge(naive).assign(share_two_snaps=lambda d: (d.share_two_snaps * 100).round(1)).rename(columns={
    "bucket_minute": "ช่วงเริ่มนาที", "naive_snaps": "snapshot ต่อช่วง (แบ่งตรง ๆ)", "avg_snaps": "snapshot เฉลี่ย (ถ่วงน้ำหนัก)",
    "avg_covered_min": "นาทีที่มีข้อมูลเฉลี่ย (จาก 15)", "share_two_snaps": "% ช่วงที่ได้ครบ 2 snapshot", "n": "แถว"}).round(2)
""")
find("bucket")

md(FINDINGS["_summary"])

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {
    "name": "python3",
    "display_name": "Python 3",
    "language": "python",
}
nbf.write(nb, HERE / "01_itic_eda.ipynb")
print("written", len(cells), "cells")
