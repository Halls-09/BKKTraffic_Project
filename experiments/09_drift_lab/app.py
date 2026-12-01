"""Online drift lab: the stream advances 15 minutes at a time; models learn, drift monitors fire and
Champion / Challenger competitions open and close live.

    uv run streamlit run experiments/09_drift_lab/app.py

Needs experiments/09_drift_lab/data_online/ from prepare.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import online_lab as ol

st.set_page_config(
    page_title="Online drift lab · BKK traffic", page_icon="📡", layout="wide"
)
D, C = ol.D, ol.C
ALARMS = {"feature": "Feature drift", "prediction": "Prediction drift", "label": "Label drift",
          "performance": "Performance drift"}  # fmt: skip
STATE_TEXT = {
    "MONITORING": "🟢 เฝ้าดู",
    "COMPETING": "🟠 กำลังแข่ง",
    "COOLDOWN": "⚪ พักหลังตัดสิน",
}


@st.cache_resource(show_spinner="โหลด stream + warm start (ครั้งแรก ~30-60 วินาที) ...")
def resources():
    if not (ol.DATA / "stream.parquet").exists():
        return None
    return ol.load_stream(), ol.Profile.load(), ol.fit_warm()


res = resources()
if res is None:
    st.error("ยังไม่มีข้อมูล — รัน `uv run python experiments/09_drift_lab/prepare.py` ก่อน")
    st.stop()
stream, prior, warm = res

with st.sidebar:
    st.header("ตั้งค่า")
    speed = st.select_slider(
        "ความเร็วตอนเล่น (รอบ 15 นาที ต่อวินาที)", options=[4, 8, 16, 32, 64, 96], value=16
    )
    if st.button("เริ่มใหม่", width="stretch") or "lab" not in st.session_state:
        st.session_state.lab = ol.Lab(stream, prior, warm)
        st.session_state.playing = False
    st.divider()
    st.markdown(f"""
**เกณฑ์เตือน** (`params.yaml` → `drift`)
- feature: PSI 7 วัน ≥ {D["psi_major"]} อย่างน้อย {D["min_major_features"]} ตัว หรือ ≥ {D["any_psi"]} ตัวเดียว
- prediction: PSI คะแนนที่ทาย ≥ {D["score_psi"]}
- label: |อัตราติด 7 วัน − reference| > {D["label_shift"]}
- performance: Page-Hinkley > {D["ph_lambda"]}

**gate** (`competition`): เก็บผลจริง {C["days"]} วัน · ΔPR-AUC ≥ {C["min_delta_pr_auc"]} ·
ชนะ ≥ {C["min_days_won"]}/{C["days"]} วัน · onset และ Brier ไม่แย่ลง · พัก {C["cooldown_days"]} วัน
""")

lab: ol.Lab = st.session_state.lab
st.title(
    "📡 Online drift lab — โมเดลเรียนสด ๆ, drift ถูกตรวจทุก 15 นาที, การแข่งเปิดเมื่อมีสัญญาณ"
)
st.caption("stream ข้อมูลจริง 27 ก.ค. – 30 ก.ย. 2022 · ทายว่าถนนจะติดในอีก 1 ชม. · ผลจริงมาถึงหลังพยากรณ์ 1 ชม. "
           "แล้วโมเดล online เรียนทันที · warm start ด้วย 1 มิ.ย. – 26 ก.ค.")  # fmt: skip

c = st.columns([1.2, 1, 1, 1, 1.6])
if c[0].button(
    "⏸ หยุด" if st.session_state.playing else "▶ เล่น", type="primary", width="stretch"
):
    st.session_state.playing = not st.session_state.playing
    st.rerun()
if c[1].button("+1 ชั่วโมง", width="stretch"):
    lab.run(4)
if c[2].button("+1 วัน", width="stretch"):
    with st.spinner("เดินหน้า 1 วัน ..."):
        lab.run(96)
if c[3].button("+1 สัปดาห์", width="stretch"):
    with st.spinner("เดินหน้า 1 สัปดาห์ ..."):
        lab.run(96 * 7)
c[4].progress(
    lab.k / stream.n_ticks,
    text=f"{lab.now():%a %d %b %Y %H:%M} · รอบ {lab.k:,}/{stream.n_ticks:,}",
)


# ------------------------------------------------------------------------------ panels
def status(lab: ol.Lab) -> None:
    cols = st.columns(5)
    cols[0].metric("Champion ที่ให้บริการ", lab.labels[lab.champion])
    if lab.state == "COMPETING":
        got, need = len(lab.comp["ticks"]), C["days"] * ol.TPD
        cols[1].metric("สถานะ", STATE_TEXT[lab.state], f"{lab.comp['id']} · ผลจริง {got / ol.TPD:.1f}/{C['days']} วัน",
                       delta_color="off")  # fmt: skip
        cols[1].progress(min(got / need, 1.0))
    else:
        cols[1].metric("สถานะ", STATE_TEXT[lab.state])
    cols[2].metric("label ที่เรียนแล้ว", f"{lab.n_labels:,}", f"+{lab.last_batch:,} รอบนี้")
    n_open = sum(e["type"] == "OPEN" for e in lab.events)
    n_prom = sum(e["type"] == "PROMOTE" for e in lab.events)
    cols[3].metric("การแข่ง / promote", f"{n_open} / {n_prom}")
    h = lab.history_frame()
    col = f"ap_{lab.champion}"
    if not h.empty and col in h and np.isfinite(h[col].iloc[-1]):
        cols[4].metric("PR-AUC Champion (1 วันล่าสุด)", f"{h[col].iloc[-1]:.3f}",
                       f"{h[col].iloc[-1] - h['ap_b2_frozen'].iloc[-1]:+.3f} vs B2 frozen")  # fmt: skip
    else:
        cols[4].metric("PR-AUC Champion (1 วันล่าสุด)", "รอผล")


def alarm_lights(lab: ol.Lab) -> None:
    cols = st.columns(4)
    for col, (kind, name) in zip(cols, ALARMS.items(), strict=True):
        on = kind in lab.active
        col.markdown(f"{'🔴' if on else '🟢'} **{name}**  \n<small>{lab.active.get(kind, 'ปกติ')}</small>",
                     unsafe_allow_html=True)  # fmt: skip


def skill_chart(lab: ol.Lab) -> None:
    h = lab.history_frame()
    if h.empty:
        st.info("กราฟจะเริ่มเมื่อผลจริงชุดแรกมาถึง (หลังพยากรณ์ 1 ชม.)")
        return
    fig = go.Figure()
    for m in lab.labels:
        col = f"ap_{m}"
        if col in h:
            champ = m == lab.champion
            fig.add_scatter(x=h["time"], y=h[col], name=lab.labels[m] + (" ★" if champ else ""), mode="lines",
                            line={"color": lab.colors[m], "width": 3.5 if champ else 1.8})  # fmt: skip
    for e in lab.events:
        if e["type"] in ("OPEN", "PROMOTE", "KEEP"):
            fig.add_vline(x=e["time"], line_dash="dot" if e["type"] == "OPEN" else "solid",
                          line_color="#2a78d6" if e["type"] == "PROMOTE" else "#8a8985", line_width=1)  # fmt: skip
    fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 36, "b": 10}, hovermode="x unified",
                      title="PR-AUC รายรอบ (เฉลี่ยเคลื่อนที่ 1 วัน, 06:00–22:00) · ┆ เปิดแข่ง │ ตัดสิน",
                      yaxis={"range": [0.3, 0.9]}, legend={"orientation": "h", "y": -0.22}, plot_bgcolor="#fcfcfb")  # fmt: skip
    st.plotly_chart(fig, width="stretch", key="skill")


def psi_bars(lab: ol.Lab) -> None:
    t = lab.psi_frame()
    if t.empty:
        st.info(f"PSI เริ่มคำนวณเมื่อมีข้อมูล {D['min_window_days']} วัน")
        return
    t = t[t["top"]].sort_values("psi")
    fig = go.Figure(go.Bar(x=t["psi"], y=t["feature"], orientation="h",
                           marker_color=["#2a78d6" if v >= D["psi_major"] else "#86b6ef" if v >= D["psi_moderate"]
                                         else "#cde2fb" for v in t["psi"]],
                           text=[f"{v:.2f}" for v in t["psi"]], textposition="outside"))  # fmt: skip
    for x, dash in ((D["psi_moderate"], "dot"), (D["psi_major"], "dash")):
        fig.add_vline(x=x, line_dash=dash, line_color="#52514e")
    fig.update_layout(height=360, margin={"l": 10, "r": 30, "t": 36, "b": 10},
                      title=f"Feature drift ตอนนี้ (PSI 7 วันล่าสุด · คะแนนที่ทาย {lab.score_psi:.2f})",
                      xaxis={"range": [0, max(0.6, float(t['psi'].max()) * 1.15)]})  # fmt: skip
    st.plotly_chart(fig, width="stretch", key="psi")


def drift_timeline(lab: ol.Lab) -> None:
    d = pd.DataFrame(lab.drift_hist)
    if d.empty:
        return
    fig = go.Figure()
    fig.add_scatter(
        x=d["time"],
        y=d["max_top_psi"],
        name="PSI สูงสุด (feature สำคัญ)",
        line={"color": "#2a78d6"},
    )
    fig.add_scatter(
        x=d["time"], y=d["score_psi"], name="PSI คะแนนที่ทาย", line={"color": "#1baf7a"}
    )
    fig.add_scatter(x=d["time"], y=d["ph"] / D["ph_lambda"] * D["psi_major"],
                    name="Page-Hinkley (สเกลให้เกณฑ์อยู่ที่เส้นประ)", line={"color": "#eb6834", "dash": "dot"})  # fmt: skip
    fig.add_hline(y=D["psi_major"], line_dash="dash", line_color="#52514e")
    fig.update_layout(height=280, margin={"l": 10, "r": 10, "t": 36, "b": 10}, title="สัญญาณ drift ตามเวลา",
                      legend={"orientation": "h", "y": -0.3}, plot_bgcolor="#fcfcfb")  # fmt: skip
    st.plotly_chart(fig, width="stretch", key="drift_tl")
    fig = go.Figure()
    fig.add_scatter(
        x=d["time"], y=d["jam_rate_7d"], name="อัตราติด 7 วัน", line={"color": "#2a78d6"}
    )
    fig.add_hline(
        y=lab.label_ref,
        line_dash="dash",
        line_color="#8a8985",
        annotation_text="reference",
    )
    fig.update_layout(height=220, margin={"l": 10, "r": 10, "t": 36, "b": 10}, title="Label drift",
                      plot_bgcolor="#fcfcfb", showlegend=False)  # fmt: skip
    st.plotly_chart(fig, width="stretch", key="label_tl")


def gate_table(t: pd.DataFrame) -> None:
    if t.empty:
        return
    v = t.copy()
    for g in ("gate_delta", "gate_days", "gate_onset", "gate_brier"):
        v[g] = v[g].map(lambda x: "" if pd.isna(x) else ("✅" if x else "❌"))
    v["วัน"] = v["days_won"].astype(str) + "/" + v["n_days"].astype(str)
    v["label"] = np.where(v["champion"], v["label"] + " ★", v["label"])
    st.dataframe(v[["label", "pr_auc", "delta_pr_auc", "วัน", "onset_pr_auc", "brier", "gate_delta", "gate_days",
                    "gate_onset", "gate_brier"]].rename(columns={
        "label": "โมเดล", "pr_auc": "PR-AUC", "delta_pr_auc": "Δ vs ★", "onset_pr_auc": "onset", "brier": "Brier",
        "gate_delta": f"Δ≥{C['min_delta_pr_auc']}", "gate_days": "ชนะรายวัน", "gate_onset": "onset ok",
        "gate_brier": "Brier ok"}), hide_index=True, width="stretch",
        column_config={k: st.column_config.NumberColumn(format="%.4f") for k in ("PR-AUC", "Δ vs ★", "onset", "Brier")})  # fmt: skip


def competition(lab: ol.Lab) -> None:
    if lab.state == "COMPETING":
        st.markdown(f"**{lab.comp['id']} กำลังแข่ง** — เปิดเมื่อ {lab.comp['opened']:%d %b %H:%M} เพราะ "
                    f"{', '.join(lab.comp['reasons'])} · ตารางชั่วคราวจากผลจริงที่เก็บได้แล้ว")  # fmt: skip
        gate_table(lab.live_competition())
    elif lab.decisions:
        d = lab.decisions[-1]
        (st.success if d["decision"] == "PROMOTE" else st.info)(
            f"**{d['id']} · {d['decision']}** ({d['decided']:%d %b %H:%M}) — ตัวที่ดีสุด {d['best']} "
            f"ΔPR-AUC {d['delta_pr_auc']:+.4f}"
        )
        gate_table(d["table"])
    else:
        st.info("ยังไม่มีการแข่ง — จะเปิดเองเมื่อสัญญาณ drift ด้านบนเป็นสีแดง")


@st.fragment(run_every=1.0 if st.session_state.playing else None)
def live() -> None:
    lab: ol.Lab = st.session_state.lab
    if st.session_state.playing:
        lab.run(speed)
        if lab.done:
            st.session_state.playing = False
    if lab.k == 0:
        st.info("กด **▶ เล่น** หรือ **+1 วัน** เพื่อเริ่ม stream")
        return
    status(lab)
    alarm_lights(lab)
    a, b = st.columns([1.5, 1])
    with a:
        skill_chart(lab)
    with b:
        psi_bars(lab)
    a, b = st.columns([1, 1.2])
    with a:
        drift_timeline(lab)
    with b:
        st.markdown("#### การแข่ง Champion / Challenger")
        competition(lab)
        st.markdown("#### บันทึกเหตุการณ์")
        ev = pd.DataFrame(lab.events[-20:][::-1])
        if not ev.empty:
            ev["time"] = ev["time"].dt.strftime("%d %b %H:%M")
            st.dataframe(ev.rename(columns={"time": "เวลา", "type": "ประเภท", "text": "รายละเอียด"}),
                         hide_index=True, width="stretch", height=260)  # fmt: skip


live()

with st.expander("วิธีทำงาน"):
    st.markdown(f"""
- **ทุก 15 นาที**: (1) ผลจริงของการพยากรณ์เมื่อ 1 ชม. ก่อนมาถึง → โมเดล online เรียน, ตัวตรวจที่ต้องใช้ label อัปเดต
  (2) ทุกโมเดลทายรอบใหม่ (3) ตัวตรวจที่ไม่ต้องใช้ label (PSI ของ feature และคะแนนที่ทาย) อัปเดต
- **โมเดล**: SGD frozen = Champion เริ่มต้น (ไม่เรียนเพิ่ม) · SGD online ช้า/เร็ว = `partial_fit` ทุกรอบ ·
  Profile online = นับ % ติดเพิ่มทุก label · Profile ลืมของเก่า = น้ำหนักลดครึ่งทุก {ol.M["recent_half_life_days"]} วัน ·
  B2 frozen = ตารางเวลาจาก warm start · **Refit** = สร้างใหม่ทุกครั้งที่เปิดแข่ง จากผลจริง {ol.M["refit_days"]} วันล่าสุด
- **Drift 4 แบบ**: feature (P(X) เปลี่ยน) · prediction (คะแนนที่ทายเปลี่ยน) · label (P(y) เปลี่ยน) ·
  performance (Page-Hinkley บน log loss ของ Champion − log loss ของ B2: แย่ลงต่อเนื่องโดย feature ไม่ drift = สงสัย concept drift)
- **หลัง promote**: reference ของ PSI และ label เปลี่ยนเป็นช่วงล่าสุด (โมเดลใหม่ปรับเข้ากับช่วงนี้แล้ว)
- feature ปฏิทิน ({", ".join(D["exclude"])}) ไม่นับเป็น drift เพราะเปลี่ยนตามวัน/เวลาอยู่แล้ว
""")
