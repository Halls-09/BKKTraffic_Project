# ระบบ online ML: ทายถนนที่จะติดในอีก 1 ชั่วโมง ทุก 15 นาที

ระบบจริง (ไม่ใช่ demo replay ใน `experiments/08`, `09`) ที่ทำงานต่อเนื่อง: ทายทุก 15 นาที เรียนจากผลจริงทันทีที่มาถึง
ตรวจ drift ทุกคืน เทรนโมเดลใหม่ ทดสอบแบบ shadow แล้ว promote ผ่าน MLflow Model Registry เมื่อผ่าน gate เท่านั้น

โค้ดทั้งหมด: [src/bkk_traffic/online/](../src/bkk_traffic/online/) · ค่าตั้ง + เหตุผล: `configs/config.yaml` → `online`

## สถาปัตยกรรม

```
                ┌──────────── ทุก 15 นาที: DAG bkk_online_tick ─────────────┐
 gold (clean)   │ 1. ผลจริงของรอบเมื่อ 75 นาทีก่อนมาถึง → SGD partial_fit     │
 อ่านอย่างเดียว ──▶│ 2. แถวของช่วง 15 นาทีที่เพิ่งจบ + historical profile ปัจจุบัน │──▶ predictions
                │ 3. ทาย: champion · challenger · SGD online · ค่าเฉลี่ยในอดีต  │    (+ top-50 แจ้งเตือน)
                └─────────────────────────────────────────────────────────┘
                ┌──────────── ทุกคืน 01:30: DAG bkk_online_nightly ─────────┐
                │ 1. วัดผลของเมื่อวานทุก role      2. PSI drift + label drift   │──▶ daily_metrics, daily_drift
 MLflow  ◀──────│ 3. challenger shadow ครบ 3 วัน → gate → PROMOTE / REJECT    │──▶ events
 registry       │ 4. อัปเดต historical profile ด้วยผลที่รู้แล้วทั้งหมด            │──▶ profile
 (champion /    │ 5. ครบ 7 วัน หรือมีสัญญาณ → เทรน LightGBM ใหม่ → challenger │
  challenger)   └─────────────────────────────────────────────────────────┘
                 dashboard (Streamlit, อ่านอย่างเดียว) ◀── data/online/online.duckdb
```

| ส่วน | ที่เก็บ |
|---|---|
| predictions, ticks, daily_metrics, daily_drift, events, profile | `data/online/online.duckdb` |
| โมเดล LightGBM ทุกเวอร์ชัน + alias `champion` / `challenger` | MLflow registry `data/online/mlflow.db` (+ `mlartifacts/`) |
| SGD online learner | `data/online/state/sgd.joblib` |

## "online" อยู่ตรงไหน

| ระดับ | ความถี่ | ทำอะไร |
|---|---|---|
| **SGD online learner** | ทุก 15 นาที | `partial_fit` บนผลจริงที่เพิ่งมาถึง ทายคู่ champion ในฐานะ shadow |
| **Historical profile** | ทุกคืน | นับ % ติดของ (ถนน × ช่วง 15 นาที × ประเภทวัน) ใหม่ด้วยผลทั้งหมดที่รู้แล้ว — champion ใช้ทันที |
| **Champion / Challenger** | ทุก 7 วัน หรือเมื่อมี drift | เทรน LightGBM แบบ expanding → shadow 3 วัน → gate → promote ผ่าน registry |

เหตุผลของความถี่: drift lab แบบ batch (10 สัปดาห์) retrain ทุกสัปดาห์ได้ PR-AUC 0.670 vs ไม่ retrain 0.660
และ historical profile คือ feature ที่สำคัญที่สุด (SHAP 47%) จึงอัปเดตทุกคืน

## กันข้อมูลรั่ว (ทดสอบใน `tests/test_online.py`)

- `now` = เวลาออกพยากรณ์ tick ที่ `now` ทายแถวที่ `ts = now − 15 นาที` (ช่วงที่เพิ่งจบ)
- เรียนได้เฉพาะแถวที่ `ts + 75 นาที ≤ now` (ผลของช่วง `[ts+60, ts+75)` จบแล้ว)
- historical profile นับเฉพาะผลที่ `target_ts + 15 นาที ≤ เวลาที่อัปเดต`; คอลัมน์ `hist_*` ของ gold ถูกแทนด้วย profile ของระบบทุกครั้ง
- โมเดลใหม่เทรนด้วยผลที่รู้แล้วเท่านั้น และใช้ profile แบบ out-of-fold (`features_2.load_rows`); 3 วันท้ายเป็น holdout
- gate ตัดสินบน shadow predictions ที่ออกไปแล้วจริง (ไม่ใช่ข้อมูลที่ใช้เทรน)

## Gate (ต้องผ่านครบทุกข้อ)

ΔPR-AUC ≥ 0.005 · ชนะรายวัน ≥ 2 จาก 3 วัน · onset PR-AUC ไม่แย่ลงเกิน 0.005 · Brier ไม่แย่ลงเกิน 0.002 → ไม่ผ่าน = REJECT, champion เดิมทำงานต่อ

## วิธีรัน

### A. replay ทั้งช่วงในโปรเซสเดียว (เร็ว, ไม่ต้องใช้ Airflow)

```powershell
uv run python -m bkk_traffic.online.replay --reset                 # 24 ส.ค. - 30 ก.ย. จาก 0
uv run python -m bkk_traffic.online.replay --to 2022-08-31         # สั้นลง / หยุดแล้วรันต่อได้ (resume)
uv run streamlit run src/bkk_traffic/online/dashboard.py           # monitor
uv run mlflow ui --backend-store-uri sqlite:///data/online/mlflow.db --port 5001   # registry
uv run pytest tests/test_online.py                                 # leakage tests
```

### B. Airflow (ระบบจริง)

```powershell
docker compose build                       # requirements-airflow.txt เพิ่ม lightgbm, scikit-learn, mlflow
docker compose up -d
docker compose exec airflow-scheduler airflow pools set online_db 1 "online DuckDB: one writer at a time"
docker compose exec airflow-scheduler airflow dags trigger bkk_online_bootstrap
# เล่นย้อนหลัง (หรือ unpause แล้วให้ scheduler เดินตามเวลา)
docker compose exec airflow-scheduler airflow backfill create --dag-id bkk_online_tick --from-date 2022-08-24 --to-date 2022-09-30
docker compose exec airflow-scheduler airflow backfill create --dag-id bkk_online_nightly --from-date 2022-08-25 --to-date 2022-10-01
```

- `bkk_online_tick`: `*/15 * * * *`, `max_active_runs=1` (SGD ต้องเรียนตามลำดับเวลา)
- `bkk_online_nightly`: `30 1 * * *`, รอ (retry) จนกว่า tick ของเมื่อวานครบ 96 รอบ จึง backfill พร้อม tick ได้
- ทุก task ใช้ pool `online_db` ขนาด 1 เพราะ DuckDB เขียนได้ทีละโปรเซส

## ข้อควรรู้

- **อย่าสลับ A กับ B บนข้อมูลชุดเดียวกัน:** MLflow เก็บ path ของ artifact แบบเต็ม (`C:\...` ในเครื่อง vs `/opt/airflow/...` ใน container) ใช้ `--reset` เมื่อเปลี่ยน
- query แถวของ 1 tick ใช้ ~7 วินาที (scan ไฟล์ 3 GB) · replay โหลดทีละวัน · การเทรน LightGBM แต่ละครั้งใช้หลายนาที
- evidently 0.4.36 ที่อยู่ใน dependency ใช้กับ pandas 3 ไม่ได้ (import พัง) จึงคำนวณ PSI เอง (`online/monitor.py`)
- SGD online learner ไม่ถูก promote อัตโนมัติ (ใช้ feature คนละชุดกับ LightGBM) — ดูผลเทียบใน dashboard แท็บ "ผลรายวัน"
- ข้อมูลเป็นข้อมูลย้อนหลัง: "เวลาปัจจุบัน" คือเวลาของ DAG run ระบบไม่เคยอ่านคอลัมน์ผลลัพธ์ของแถวที่ผลยังไม่จบ
