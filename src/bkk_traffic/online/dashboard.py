"""Monitor of the online ML system (read-only).

    uv run streamlit run src/bkk_traffic/online/dashboard.py

Reads data/online/online.duckdb and the MLflow registry; the system keeps running while it is open
(it reconnects when the writer releases the DB).
"""

from __future__ import annotations

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bkk_traffic.online import models, store
from bkk_traffic.online import settings as S

st.set_page_config(
    page_title="Online ML monitor · BKK traffic", page_icon="🛰️", layout="wide"
)
ROLE = {"champion": ("Champion", "#2a78d6"), "challenger": ("Challenger (shadow)", "#eb6834"),
        "sgd": ("SGD online (shadow)", "#1baf7a"), "profile": ("ค่าเฉลี่ยในอดีต", "#b8b7b0")}  # fmt: skip
NAMES_DB = S.ROOT / "data" / "duck" / "bkk_traffic.duckdb"


@st.cache_data(ttl=30, show_spinner=False)
def load() -> dict:
    with store.connect(read_only=True, retries=10, wait=1.0) as con:
        q = lambda sql, p=None: con.execute(sql, p or []).df()
        out = {
            "ticks": q("SELECT * FROM ticks ORDER BY issue_time"),
            "metrics": q("SELECT * FROM daily_metrics ORDER BY day, role"),
            "drift": q("SELECT * FROM daily_drift ORDER BY day"),
            "events": q("SELECT * FROM events ORDER BY time DESC"),
            "alerts": q("""SELECT * FROM predictions WHERE issue_time = (SELECT max(issue_time) FROM predictions)
                           ORDER BY p_champion DESC LIMIT ?""", [S.TOP_K]),
        }  # fmt: skip
        try:
            con.execute(f"ATTACH '{NAMES_DB.as_posix()}' AS names (READ_ONLY)")
            out["names"] = q(
                "SELECT seg_id, road_name_th, district FROM names.silver.dim_segment"
            )
        except duckdb.Error:
            out["names"] = pd.DataFrame(columns=["seg_id", "road_name_th", "district"])
    sgd = models.OnlineSGD.load()
    out["sgd_learned"] = sgd.n_learned if sgd else 0
    return out


try:
    R = load()
except (FileNotFoundError, duckdb.IOException) as e:
    st.error(f"เปิดฐานข้อมูลของระบบไม่ได้: {e}")
    st.info(
        "รัน `uv run python -m bkk_traffic.online.replay` หรือ DAG `bkk_online_bootstrap` ก่อน"
    )
    st.stop()

t, m, ev = R["ticks"], R["metrics"], R["events"]
st.title("🛰️ Online ML monitor — ทายถนนที่จะติดในอีก 1 ชั่วโมง")
if t.empty:
    st.info("ยังไม่มี tick")
    st.stop()
last = t.iloc[-1]
c = st.columns(5)
c[0].metric("เวลาออกพยากรณ์ล่าสุด", f"{pd.Timestamp(last['issue_time']):%d %b %H:%M}")
c[1].metric("Champion", f"v{last['champion']}")
c[2].metric(
    "Challenger (shadow)",
    f"v{last['challenger']}" if pd.notna(last["challenger"]) else "—",
)
c[3].metric("label ที่ SGD เรียนแล้ว", f"{R['sgd_learned']:,}")
c[4].metric(
    "tick ทั้งหมด",
    f"{len(t):,}",
    f"{t['seconds'].tail(96).mean():.2f} s/tick",
    delta_color="off",
)
st.caption("ทุก 15 นาที: ผลจริงที่เพิ่งมาถึง → SGD เรียน → ทายช่วงที่เพิ่งจบ · ทุกคืน 01:30: วัดผล + drift → gate → "
           "อัปเดต historical profile → retrain ทุก 7 วันหรือเมื่อมีสัญญาณ")  # fmt: skip

tab = st.tabs(["แจ้งเตือนล่าสุด", "ผลรายวัน", "Drift", "เหตุการณ์", "Registry"])

with tab[0]:
    a = R["alerts"].merge(R["names"], on="seg_id", how="left")
    st.markdown(f"**{S.TOP_K} ถนนที่ champion ทายว่าเสี่ยงสุด** · ออกพยากรณ์ {pd.Timestamp(last['issue_time']):%d %b %H:%M} "
                f"· ทายสภาพ {pd.Timestamp(last['issue_time']) + pd.Timedelta(minutes=45):%H:%M}–"
                f"{pd.Timestamp(last['issue_time']) + pd.Timedelta(minutes=60):%H:%M}")  # fmt: skip
    st.dataframe(a[["road_name_th", "district", "seg_id", "p_champion", "alert", "p_challenger", "p_sgd", "p_profile"]]
                 .rename(columns={"road_name_th": "ถนน", "district": "เขต", "p_champion": "P champion", "alert": "เตือน",
                                  "p_challenger": "P challenger", "p_sgd": "P SGD", "p_profile": "ค่าเฉลี่ยในอดีต"}),
                 hide_index=True, width="stretch", height=520,
                 column_config={"P champion": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})  # fmt: skip

with tab[1]:
    if m.empty:
        st.info("ผลรายวันเกิดหลังงานกลางคืนครั้งแรก")
    else:
        for metric, title in (
            ("pr_auc", "PR-AUC รายวัน (06:00–22:00)"),
            ("p_at_k", f"Precision@{S.TOP_K} รายวัน"),
        ):
            fig = go.Figure()
            for role, (name, col) in ROLE.items():
                d = m[m["role"] == role]
                if len(d):
                    fig.add_scatter(
                        x=d["day"],
                        y=d[metric],
                        name=name,
                        mode="lines+markers",
                        line={"color": col},
                    )
            for e in ev[ev["type"].isin(["PROMOTE", "REJECT", "TRAIN"])].itertuples():
                fig.add_vline(
                    x=e.time,
                    line_dash="solid" if e.type == "PROMOTE" else "dot",
                    line_color="#8a8985",
                )
            fig.update_layout(title=title, height=330, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                              legend={"orientation": "h"}, plot_bgcolor="#fcfcfb")  # fmt: skip
            st.plotly_chart(fig, width="stretch")
        st.dataframe(m, hide_index=True, width="stretch")

with tab[2]:
    dr = R["drift"]
    if dr.empty:
        st.info("drift รายวันเกิดหลังงานกลางคืนครั้งแรก")
    else:
        top = dr[dr["top"] | (dr["feature"] == "__score__")]
        h = top.pivot_table(index="feature", columns="day", values="psi")
        fig = go.Figure(go.Heatmap(z=h.to_numpy(), x=[str(x) for x in h.columns], y=h.index, zmin=0, zmax=0.5,
                                   colorscale=[[0, "#f4f8fe"], [0.5, "#6da7ec"], [1, "#0d366b"]],
                                   colorbar={"title": "PSI"}))  # fmt: skip
        fig.update_layout(height=40 * len(h) + 120, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                          title=f"PSI เทียบข้อมูลที่ champion ใช้เทรน (≥ {S.O['drift']['psi_major']} = เปลี่ยนมาก)")  # fmt: skip
        st.plotly_chart(fig, width="stretch")
        ch = m[m["role"] == "champion"]
        if len(ch):
            fig = go.Figure(
                go.Scatter(
                    x=ch["day"],
                    y=ch["jam_rate"],
                    mode="lines+markers",
                    line={"color": "#2a78d6"},
                )
            )
            fig.update_layout(title="อัตราติดจริงรายวัน (label drift)", height=260,
                              margin={"l": 10, "r": 10, "t": 40, "b": 10})  # fmt: skip
            st.plotly_chart(fig, width="stretch")

with tab[3]:
    st.dataframe(ev, hide_index=True, width="stretch", height=560)

with tab[4]:
    try:
        from mlflow import MlflowClient

        models._mlflow()
        client = MlflowClient()
        rows = []
        for mv in client.search_model_versions(f"name = '{S.MODEL_NAME}'"):
            run = client.get_run(mv.run_id)
            rows.append({"version": int(mv.version), "aliases": ", ".join(mv.aliases),
                         "cutoff": run.data.params.get("cutoff"), "holdout_pr_auc": run.data.metrics.get("holdout_pr_auc"),
                         "threshold": run.data.params.get("threshold"), "n_fit": run.data.params.get("n_fit")})  # fmt: skip
        st.dataframe(
            pd.DataFrame(rows).sort_values("version", ascending=False),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"MLflow UI: `uv run mlflow ui --backend-store-uri {S.MLFLOW_URI} --port 5001`"
        )
    except Exception as e:  # noqa: BLE001 - the registry is optional for this page
        st.warning(f"อ่าน MLflow registry ไม่ได้: {e}")
