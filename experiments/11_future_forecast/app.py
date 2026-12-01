"""Future congestion forecast: pick any date / time and a rain scenario, see which roads are likely to jam.

    uv run streamlit run experiments/11_future_forecast/app.py

Needs experiments/11_future_forecast/artifacts/ from train.py.
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast as fc

st.set_page_config(page_title="พยากรณ์รถติดล่วงหน้า · BKK", page_icon="🔮", layout="wide")
BLUE, INK, SOFT = "#2A78D6", "#1B2533", "#4A5568"
SEQ = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#2a78d6",
    "#1c5cab",
    "#104281",
    "#0d366b",
]


@st.cache_resource(show_spinner="โหลดโมเดล ...")
def resources():
    if not (fc.ART / "model_final.txt").exists():
        return None
    meta = json.loads((fc.ART / "meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(fc.ART / "model_final.txt"))
    seg = pd.read_parquet(fc.ART / "segments.parquet")
    prof = pd.read_parquet(fc.ART / "profile.parquet")
    return meta, booster, seg, prof


res = resources()
if res is None:
    st.error(
        "ยังไม่มีโมเดล — รัน `uv run python experiments/11_future_forecast/train.py` ก่อน"
    )
    st.stop()
meta, booster, seg, prof = res
TEMP = {int(k): v for k, v in meta["temp_by_hour"].items()}
THR = float(meta["threshold"])
FEATS_SEG = seg[["seg_id", *fc.STATIC, "inbound_outbound", "district", "weather_point"]]


@st.cache_data(show_spinner="กำลังพยากรณ์ ...")
def predict(
    times: tuple[datetime, ...],
    holiday: bool,
    payday: bool | None,
    scenario: tuple[float, float, float],
):
    rows = fc.build_rows(list(times), FEATS_SEG, prof, holiday=holiday, payday=payday, scenario=scenario,
                         temp_by_hour=TEMP)  # fmt: skip
    rows["p"] = booster.predict(fc.to_X(rows, meta["levels"]))
    return rows[["seg_id", "target_time", "p", "hist_pct_congested_t60"]]


# ------------------------------------------------------------------------------- inputs
with st.sidebar:
    st.header("เลือกเวลาในอนาคต")
    d = st.date_input(
        "วันที่", value=date.today() + timedelta(days=1), min_value=date(2022, 10, 1)
    )
    slots = [time(h, m) for h in range(24) for m in (0, 15, 30, 45)]
    tt = st.select_slider(
        "เวลา",
        options=slots,
        value=time(17, 0),
        format_func=lambda x: x.strftime("%H:%M"),
    )
    holiday = st.checkbox(
        "วันหยุดนักขัตฤกษ์", value=False, help="ถ้าตรงกับเสาร์–อาทิตย์ จะนับเป็นวันหยุดสุดสัปดาห์"
    )
    pay_auto = fc.last_working_day(d) == d
    payday = st.checkbox(
        "วันเงินเดือนออก", value=pay_auto, help="ค่าเริ่มต้น: วันทำงานสุดท้ายของเดือน"
    )
    rain_name = st.radio("สถานการณ์ฝน", list(fc.SCENARIOS), index=0)
    k = st.slider("จำนวนถนนที่แสดงในรายชื่อ", 10, 200, 50, step=10)

target = datetime.combine(d, tt)
scenario = fc.SCENARIOS[rain_name]
day_type = fc.calendar_features(target, holiday=holiday)["day_type"]
now = predict((target,), holiday, payday, scenario).merge(seg, on="seg_id", how="left")
dry = (
    predict((target,), holiday, payday, fc.SCENARIOS["ไม่มีฝน"])
    if scenario != fc.SCENARIOS["ไม่มีฝน"]
    else now
)

# ------------------------------------------------------------------------------- header
st.title("🔮 พยากรณ์ถนนที่จะรถติด ณ วันเวลาในอนาคต")
TH_DAY = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]
TH_DAY_TYPE = {
    "workday": "วันทำงาน",
    "weekend": "วันหยุดสุดสัปดาห์",
    "holiday": "วันหยุดนักขัตฤกษ์",
}
st.markdown(f"**วัน{TH_DAY[target.weekday()]}ที่ {target:%d/%m/%Y} เวลา {target:%H:%M}–"
            f"{target + timedelta(minutes=15):%H:%M}** · {TH_DAY_TYPE[day_type]} · {rain_name}")  # fmt: skip
m = meta["metrics"]
c = st.columns(4)
n_alert = int((now["p"] >= THR).sum())
c[0].metric(
    "ถนนที่คาดว่าจะติด",
    f"{n_alert:,} / {len(now):,}",
    f"{n_alert / len(now):.0%} ของช่วงถนน",
    delta_color="off",
)
c[1].metric("โอกาสติดเฉลี่ย", f"{now['p'].mean():.0%}")
if scenario != fc.SCENARIOS["ไม่มีฝน"]:
    d_alert = n_alert - int((dry["p"] >= THR).sum())
    c[2].metric("ผลของฝน", f"{d_alert:+,} ถนน", "เทียบกรณีไม่มีฝน", delta_color="off")
else:
    c[2].metric("ผลของฝน", "—", "เลือกสถานการณ์ฝนเพื่อเทียบ", delta_color="off")
c[3].metric("ความแม่นบน test (PR-AUC)", f"{m['future_model']['pr_auc']:.3f}",
            f"ค่าเฉลี่ยในอดีต {m['historical_average']['pr_auc']:.3f}", delta_color="off")  # fmt: skip

# ------------------------------------------------------------------------------- map + list
left, right = st.columns([1.5, 1])
with left:
    fig = px.scatter_map(now.sort_values("p"), lat="lat", lon="lon", color="p", range_color=(0, 1),
                         color_continuous_scale=SEQ, hover_name="road_name_th",
                         hover_data={"district": True, "p": ":.0%", "lat": False, "lon": False},
                         zoom=10, center={"lat": 13.75, "lon": 100.55}, height=560, map_style="carto-positron")  # fmt: skip
    fig.update_traces(marker={"size": 7})
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        coloraxis_colorbar={"title": "P(ติด)", "thickness": 10},
    )
    st.plotly_chart(fig, width="stretch")
with right:
    top = now.sort_values("p", ascending=False).head(k)
    st.markdown(f"**{k} ถนนที่เสี่ยงสุด**")
    st.dataframe(
        top[["road_name_th", "district", "p", "hist_pct_congested_t60"]].rename(columns={
            "road_name_th": "ถนน", "district": "เขต", "p": "โอกาสติด", "hist_pct_congested_t60": "ค่าเฉลี่ยในอดีต"}),
        hide_index=True, height=520, width="stretch",
        column_config={"โอกาสติด": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.0f%%"),
                       "ค่าเฉลี่ยในอดีต": st.column_config.NumberColumn(format="%.2f")},
    )  # fmt: skip

# ------------------------------------------------------------------------------- whole day
day_times = tuple(datetime.combine(d, s) for s in slots)
day = predict(day_times, holiday, payday, scenario)
curve = (
    day.groupby("target_time")
    .agg(share=("p", lambda s: float((s >= THR).mean())), mean_p=("p", "mean"))
    .reset_index()
)
fig = go.Figure()
fig.add_scatter(x=curve["target_time"], y=curve["share"], mode="lines", line={"color": BLUE, "width": 3},
                name="สัดส่วนถนนที่คาดว่าติด")  # fmt: skip
fig.add_vline(x=target, line_dash="dot", line_color=SOFT)
fig.update_layout(height=300, margin={"l": 10, "r": 10, "t": 40, "b": 10}, plot_bgcolor="#fcfcfb",
                  title=f"ทั้งวัน {target:%d/%m/%Y}: สัดส่วนถนนที่คาดว่าติด (สถานการณ์เดียวกันทั้งวัน)",
                  yaxis={"tickformat": ".0%", "rangemode": "tozero"}, showlegend=False)  # fmt: skip
st.plotly_chart(fig, width="stretch")

with st.expander("โมเดลนี้ทำงานอย่างไร และข้อจำกัด"):
    st.markdown(f"""
- **ข้อมูลที่ใช้ (รู้ล่วงหน้าได้ทั้งหมด):** รูปแบบในอดีตของถนน ณ ช่วงเวลาและประเภทวันนั้น · ปฏิทิน · ข้อมูลถนน · ฝนตามสถานการณ์ที่เลือก
- **ไม่ใช้สภาพถนนปัจจุบัน** เพราะไม่มีสำหรับวันในอนาคต จึงต่างจากโมเดลล่วงหน้า 1 ชม. ในรายงาน (PR-AUC {m["reference_1h_model_pr_auc"]:.3f})
- **ความแม่นบน test (7–30 ก.ย. 2022, 06:00–22:00):** PR-AUC {m["future_model"]["pr_auc"]:.3f} · F1 {m["future_model"]["f1"]:.3f}
  · ค่าเฉลี่ยในอดีตอย่างเดียว PR-AUC {m["historical_average"]["pr_auc"]:.3f}
- **"คาดว่าจะติด"** = โอกาสติด ≥ {THR:.2f} (threshold ที่ให้ F1 สูงสุดบน validation)
- **ข้อจำกัด:** เรียนจากข้อมูล มิ.ย.–ก.ย. 2022 เท่านั้น (ฤดูฝน · ไม่รู้ถนนใหม่ งานก่อสร้าง อุบัติเหตุ หรือรูปแบบที่เปลี่ยนไปหลังปี 2022)
  · วันเงินเดือนออกและวันหยุดต้องติ๊กเอง · ฝนใช้ค่าเดียวกันทั้งเมือง
""")
