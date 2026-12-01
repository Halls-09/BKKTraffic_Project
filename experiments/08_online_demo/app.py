"""Online ML demo: replay Sep 2022 one 15-minute tick at a time; the online models learn live.

    uv run streamlit run experiments/08_online_demo/app.py

Needs experiments/08_online_demo/data/ from prepare.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import online as ol

st.set_page_config(page_title="Online ML · BKK traffic", page_icon="🚦", layout="wide")
MIN15 = pd.Timedelta(minutes=15)


@st.cache_resource(
    show_spinner="โหลด stream และ warm-start โมเดล (ครั้งแรก ~20-40 วินาที) ..."
)
def resources():
    if not (ol.DATA / "stream.parquet").exists():
        return None
    stream = ol.load_stream()
    prior = ol.Profile.load()
    warm = ol.load_warm()
    sgd, prep = ol.fit_warm(warm)
    return stream, prior, sgd, prep, len(warm)


res = resources()
if res is None:
    st.error(
        "ยังไม่มีข้อมูล stream — รัน `uv run python experiments/08_online_demo/prepare.py` ก่อน"
    )
    st.stop()
stream, prior, sgd, prep, N_WARM = res

# ------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ตั้งค่า")
    eta = st.select_slider(
        "learning rate ของ online SGD", options=[0.0005, 0.001, 0.002, 0.005, 0.01, 0.02],
        value=float(ol.P["online_sgd"]["online_eta0"]),
        help="สูง = ปรับตัวไวแต่แกว่ง · ต่ำ = นิ่งแต่ปรับช้า · เปลี่ยนแล้วจะเริ่มใหม่",
    )  # fmt: skip
    k_top = st.slider(
        "จำนวนถนนที่แจ้งเตือน (K)", 10, 200, int(ol.P["evaluate"]["top_k"]), step=10
    )
    speed = st.select_slider(
        "ความเร็วตอนเล่น (รอบ 15 นาที ต่อวินาที)", options=[1, 2, 4, 8, 16, 32], value=4
    )
    map_model = st.radio("สีบนแผนที่", ["sgd_online", "v1_static", "profile_online"],
                         format_func=ol.MODELS.get)  # fmt: skip
    reset = st.button("เริ่มใหม่", width="stretch")

if reset or "replay" not in st.session_state or st.session_state.get("eta") != eta:
    st.session_state.replay = ol.Replay(stream, prior, sgd, prep, eta_online=eta)
    st.session_state.eta = eta
    st.session_state.playing = False

# ------------------------------------------------------------------------------- header
st.title("🚦 Online ML: ทายถนนที่จะติดในอีก 1 ชั่วโมง แล้วเรียนจากผลจริงทันทีที่มาถึง")
st.caption(
    "replay ข้อมูลจริง 7–30 ก.ย. 2022 ทีละรอบ 15 นาที · ทุกรอบ: (1) ผลจริงของการพยากรณ์เมื่อ 1 ชม. ก่อนมาถึง → "
    "โมเดล online อัปเดต (2) ทายรอบใหม่ด้วยสิ่งที่เรียนมาถึงตอนนี้เท่านั้น · "
    "คู่เทียบ: โมเดลเดียวกันที่ไม่อัปเดต (frozen) และ v1 LightGBM ที่เทรนถึง 23 ส.ค."
)

c = st.columns([1.2, 1, 1, 1, 1.4])
rp: ol.Replay = st.session_state.replay
if c[0].button(
    "⏸ หยุด" if st.session_state.playing else "▶ เล่น", type="primary", width="stretch"
):
    st.session_state.playing = not st.session_state.playing
    st.rerun()
if c[1].button("+15 นาที", width="stretch"):
    rp.run(1)
if c[2].button("+1 ชั่วโมง", width="stretch"):
    rp.run(4)
if c[3].button("+1 วัน", width="stretch"):
    with st.spinner("กำลังเล่น 1 วัน ..."):
        rp.run(96)
c[4].progress(rp.k / stream.n_ticks, text=f"รอบ {rp.k:,} / {stream.n_ticks:,}")


# ------------------------------------------------------------------------------- live view
def kpis(rp: ol.Replay) -> None:
    k = rp.k - 1
    t_issue = pd.Timestamp(stream.tick_ts[k]) + MIN15
    t_target = pd.Timestamp(stream.tick_ts[k]) + 4 * MIN15
    h = rp.history_frame()
    cols = st.columns(5)
    cols[0].metric("เวลาออกพยากรณ์", f"{t_issue:%a %d %b %H:%M}")
    cols[1].metric("ทายสภาพช่วง", f"{t_target:%H:%M}–{t_target + MIN15:%H:%M}")
    cols[2].metric(
        "label ที่โมเดลเรียนแล้ว", f"{rp.n_labels:,}", f"+{rp.last_batch:,} รอบนี้"
    )
    if not h.empty and np.isfinite(h["ap_sgd_online"].iloc[-1]):
        on, st_, v1 = (
            h[f"ap_{m}"].iloc[-1] for m in ("sgd_online", "sgd_static", "v1_static")
        )
        cols[3].metric(
            "PR-AUC online (1 วันล่าสุด)", f"{on:.3f}", f"{on - st_:+.3f} vs frozen"
        )
        cols[4].metric("PR-AUC v1 LightGBM (frozen)", f"{v1:.3f}", f"{on - v1:+.3f} online − v1",
                       delta_color="off")  # fmt: skip
    else:
        cols[3].metric("PR-AUC online (1 วันล่าสุด)", "รอผล")
        cols[4].metric("PR-AUC v1 LightGBM (frozen)", "รอผล")


def live_map(rp: ol.Replay, model: str) -> None:
    df = rp.tick_frame(rp.k - 1)
    fig = px.scatter_map(
        df, lat="lat", lon="lon", color=model, range_color=(0, 1), color_continuous_scale=ol.SEQ_BLUE,
        hover_name="road_name_th", hover_data={"district": True, model: ":.2f", "now_jammed": True,
                                               "lat": False, "lon": False},
        zoom=10, center={"lat": 13.75, "lon": 100.55}, height=520, map_style="carto-positron",
    )  # fmt: skip
    fig.update_traces(marker={"size": 7})
    fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      coloraxis_colorbar={"title": "P(ติด)", "thickness": 10})  # fmt: skip
    st.plotly_chart(fig, width="stretch", key="map")


def top_list(rp: ol.Replay, k_top: int) -> None:
    df = rp.tick_frame(rp.k - 1).sort_values("sgd_online", ascending=False).head(k_top)
    st.markdown(f"**{k_top} ถนนที่ online model ทายว่าเสี่ยงสุด** (ผลจริงจะมาใน 1 ชม.)")
    st.dataframe(
        df[["road_name_th", "district", "sgd_online", "v1_static", "now_jammed"]].rename(columns={
            "road_name_th": "ถนน", "district": "เขต", "sgd_online": "P online", "v1_static": "P v1",
            "now_jammed": "ติดตอนนี้"}),
        hide_index=True, height=480, width="stretch",
        column_config={"P online": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                       "P v1": st.column_config.NumberColumn(format="%.2f")},
    )  # fmt: skip


def just_revealed(rp: ol.Replay, k_top: int) -> None:
    j = rp.n_released - 1
    if j < 0:
        st.info("ยังไม่มีผลจริงมาถึง (label มาช้า 1 ชม. = 4 รอบ)")
        return
    df = rp.tick_frame(j)
    t = pd.Timestamp(stream.tick_ts[j]) + 4 * MIN15
    rows = []
    for m, label in ol.MODELS.items():
        top = df.nlargest(k_top, m)
        rows.append(
            {"โมเดล": label, f"ถูกใน top-{k_top}": f"{top['jammed_in_1h'].mean():.0%}"}
        )
    st.markdown(
        f"**ผลจริงเพิ่งมาถึง: สภาพ {t:%H:%M}** — ใน {k_top} ถนนที่แต่ละโมเดลเตือน ติดจริงกี่ %"
    )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def learning_curve(rp: ol.Replay) -> None:
    h = rp.history_frame()
    if h.empty:
        st.info("กราฟจะเริ่มเมื่อมีผลจริงในช่วง 06:00–22:00")
        return
    fig = go.Figure()
    for m, label in ol.MODELS.items():
        fig.add_scatter(x=h["ts"] + 4 * MIN15, y=h[f"ap_{m}"], name=label, mode="lines",
                        line={"color": ol.COLOR[m], "width": 2})  # fmt: skip
    fig.update_layout(height=320, margin={"l": 10, "r": 10, "t": 30, "b": 10}, hovermode="x unified",
                      title="PR-AUC รายรอบ (เฉลี่ยเคลื่อนที่ 1 วัน, ช่วง 06:00–22:00)",
                      yaxis={"range": [0.3, 0.9], "title": "PR-AUC"}, legend={"orientation": "h", "y": -0.2},
                      plot_bgcolor="#fcfcfb")  # fmt: skip
    st.plotly_chart(fig, width="stretch", key="curve")


def weights(rp: ol.Replay) -> None:
    cf = rp.coef_frame()
    cf["change"] = cf["online now"] - cf["warm start"]
    cf = cf.reindex(cf["change"].abs().sort_values().index)
    fig = go.Figure()
    fig.add_bar(y=cf["feature"], x=cf["warm start"], name="ตอนเริ่ม (warm start)", orientation="h",
                marker_color=ol.COLOR["sgd_static"])  # fmt: skip
    fig.add_bar(y=cf["feature"], x=cf["online now"], name="ตอนนี้ (online)", orientation="h",
                marker_color=ol.COLOR["sgd_online"])  # fmt: skip
    fig.update_layout(barmode="group", height=560, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      xaxis_title="น้ำหนัก (standardized, + = ดันไปทางติด)", legend={"orientation": "h"})  # fmt: skip
    st.plotly_chart(fig, width="stretch", key="weights")


@st.fragment(run_every=1.0 if st.session_state.playing else None)
def live() -> None:
    rp: ol.Replay = st.session_state.replay
    if st.session_state.playing:
        rp.run(speed)
        if rp.done:
            st.session_state.playing = False
    if rp.k == 0:
        st.info("กด **▶ เล่น** หรือ **+15 นาที** เพื่อเริ่ม replay")
        return
    kpis(rp)
    left, right = st.columns([1.6, 1])
    with left:
        live_map(rp, map_model)
    with right:
        top_list(rp, k_top)
    a, b = st.columns([1.6, 1])
    with a:
        learning_curve(rp)
    with b:
        just_revealed(rp, k_top)
    with st.expander("โมเดล online เรียนรู้อะไรไปแล้ว (น้ำหนักของ logistic SGD)"):
        weights(rp)


live()

with st.expander("วิธีทำงาน"):
    st.markdown(f"""
- **รอบ** = ทุก 15 นาที ข้อมูลช่วง `[ts, ts+15)` พร้อมใช้ที่ `ts+15` → ทายว่าช่วง `[ts+60, ts+75)` จะติด (ความเร็ว < 50% ของ free-flow) ไหม
- **label มาช้า:** ผลจริงของช่วง `[ts+60, ts+75)` รู้ที่ `ts+75` = ช้ากว่าเวลาออกพยากรณ์ 1 ชม. (4 รอบ)
  ณ แต่ละรอบ โมเดลจึงเรียนได้เฉพาะแถวที่ `ts ≤ ตอนนี้ − {ol.P["stream"]["label_delay_minutes"]} นาที` (ไม่มี label รั่ว)
- **Logistic SGD (online):** warm start บน train ({N_WARM:,} แถว, historical profile แบบ out-of-fold)
  แล้ว `partial_fit` ทุกครั้งที่ผลจริงมาถึง ด้วย feature ชุดเดียวกับที่ใช้ทายจริง
- **Profile (online):** % ที่ถนนนี้ติดในช่วงเวลาเดียวกัน + ประเภทวันเดียวกัน นับเพิ่มทุกครั้งที่ผลจริงมาถึง
- **frozen** = โมเดลเดียวกันที่ไม่อัปเดตเลย ส่วนต่าง online − frozen คือผลของการเรียนจาก stream
- ตัวเลขทั้งช่วงสำหรับรายงาน: `uv run python experiments/08_online_demo/simulate.py`
""")
