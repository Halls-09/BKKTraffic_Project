# Experiments

| โฟลเดอร์ | เนื้อหา |
|---|---|
| [01_itic_eda/](01_itic_eda/) | EDA ข้อมูลจริง (iTIC + อากาศ + วันหยุด) |
| [02_data_inspect/](02_data_inspect/) | notebook เปิดดูข้อมูลทุกชั้น bronze → silver → gold |
| [03_gold_csv/](03_gold_csv/) | export gold เป็น CSV |
| [04_train_models/](04_train_models/) | notebook เทรนทุกโมเดลในที่เดียว (โหลดข้อมูลครั้งเดียว) + กราฟเทียบ |
| [05_traffic_maps/](05_traffic_maps/) | แผนที่สภาพจราจร: ถนนติดประจำ, รายชั่วโมง, interactive, ผลของฝน, รายเขต vs Traffy |
| [06_congestion_1h/](06_congestion_1h/) | ตอบคำถาม "พยากรณ์ได้ไหมว่าถนนช่วงใดจะติดในอีก 1 ชม." (classifier vs baseline, precision@K, ราย segment) จาก `data/duck/bkk_traffic_features.duckdb` |
| [07_benchmark/](07_benchmark/) | **benchmark รวม**: ทุกโมเดลเทียบ baseline บน test แถวเดียวกัน (PR-AUC, Δ vs B2 + bootstrap CI, precision@K, onset) |
| [08_online_demo/](08_online_demo/) | **demo online ML** (Streamlit): replay ก.ย. 2022 ทีละ 15 นาที โมเดลเรียนจากผลจริงทันทีที่มาถึง เทียบ frozen / v1 |
| [09_drift_lab/](09_drift_lab/) | **online drift lab** (Streamlit): stream ทีละ 15 นาที, PSI / label / Page-Hinkley แบบ streaming, เปิดแข่ง Champion vs Challenger เมื่อมีสัญญาณ + gate |
| [10_slide_figures/](10_slide_figures/) | กราฟสำหรับสไลด์ (พื้นโปร่งใส) จากผลการทดลอง |
| [11_future_forecast/](11_future_forecast/) | **demo พยากรณ์วันเวลาในอนาคต** (Streamlit): เลือกวัน เวลา ฝน วันหยุด → แผนที่ + ถนนเสี่ยง (โมเดลที่ใช้เฉพาะข้อมูลที่รู้ล่วงหน้า) |
| [notebooks/](notebooks/) | ชุด Phase 1–2b (EDA → baselines → LightGBM out-of-fold hist → test → SHAP → rolling CV + ensemble) ผลดีที่สุด PR-AUC test 0.667 |
| [hypotheses/](hypotheses/) | การทดลองของ H1–H5 (notebook ละ hypothesis, รัน H1 ก่อน) |
| **โมเดล** | |
| [baselines/](baselines/) | B0 persistence, B1 historical average (proposal 9.1) |
| [linear/](linear/) | Ridge (ratio), Logistic (ติด/ไม่ติด) |
| [lightgbm/](lightgbm/) | LightGBM: โมเดลหลักของ proposal (B2) |
| [hist_gbm/](hist_gbm/) | scikit-learn HistGradientBoosting (boosting อีกตัว ไว้เทียบกับ LightGBM) |
| [random_forest/](random_forest/) | Random forest (tree แบบ bagging) |
| [mlp/](mlp/) | Neural network (MLP) |
| [compare/](compare/) | รวมผลล่าสุดของทุกโมเดลเป็นตารางเดียว + ตรวจ H1 |

## โมเดลทุกตัวใช้ขั้นตอนเดียวกัน

ทุก `train.py` เรียก [src/bkk_traffic/models/runner.py](../src/bkk_traffic/models/runner.py) โมเดลต่างกันแค่วิธี `fit` / `predict`
ผลจึงเทียบกันได้ตรง ๆ:

1. สุ่ม train ตามจำนวน `--train-rows` (hash ได้แถวเดิมทุกครั้ง) + สุ่ม val 300k แถวไว้ tune / early stopping
2. fit บน train
3. ทาย **val และ test เต็ม** ทีละวัน
4. เลือก threshold "ติด" บน val (F1 สูงสุด) แล้วใช้ค่าเดิมกับ test
5. metric ตาม proposal 9.2 ([evaluate.py](../src/bkk_traffic/models/evaluate.py)): F1, recall เริ่มติดใหม่, MAE, F1 ช่วงเร่งด่วน, F1 ช่วงฝน, แยกรายชั่วโมง
   (metric หลักใช้ target ช่วง 06:00–22:00)
6. บันทึก `experiments/<model>/outputs/<เวลา>/` และ MLflow experiment `bkk-models`

## รันทุกโมเดล (จาก root ของโปรเจกต์)

```powershell
uv run python experiments/baselines/train.py        # ~3 นาที
uv run python experiments/linear/train.py           # ~10 นาที
uv run python experiments/lightgbm/train.py         # ~15-25 นาที
uv run python experiments/hist_gbm/train.py         # ~15 นาที
uv run python experiments/random_forest/train.py    # ~15 นาที
uv run python experiments/mlp/train.py              # ~20 นาที
uv run python experiments/compare/compare.py        # ตารางเทียบ -> experiments/compare/outputs/
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # http://localhost:5000
```

เวลาเป็นค่าประมาณ ส่วนใหญ่หมดไปกับการโหลดข้อมูลและทาย val/test เต็ม (~10M แถว)
**รันทีละตัว** อย่ารันพร้อมกัน เพราะแต่ละตัวใช้ RAM 2–5 GB

## ตัวเลือกที่ใช้ได้กับทุกโมเดล

| ตัวเลือก | ผล |
|---|---|
| `--train-rows N` | จำนวนแถว train (ค่าเริ่มต้นต่างกันตามโมเดล ดูใน README ของแต่ละโฟลเดอร์) ลดลงถ้าเจอ `MemoryError` |
| `--tune-rows N` | จำนวนแถว val ที่ใช้ tune / early stopping (300k) |
| `--drop-groups rain` | ablation: ตัดกลุ่ม feature (current, history, time, calendar, rain, neighbours, road, traffy) |
| `--groups current,history` | ใช้เฉพาะกลุ่มที่ระบุ |
| `--tag ข้อความ` | ติดป้ายให้ run (เช่น `--tag ablation-no-rain`); `compare.py` ข้าม run ที่มี tag เว้นแต่ใส่ `--include-tagged` |
| `--max-eval-days 1` | ทดสอบเร็วว่ารันผ่าน (ประเมินแค่ 1 วัน; `compare.py` จะไม่นับ) |
| `--no-mlflow` | ไม่บันทึกลง MLflow |

ทดสอบว่ารันผ่านก่อนรันจริง (~30 วินาทีต่อโมเดล):

```powershell
uv run python experiments/lightgbm/train.py --train-rows 20000 --tune-rows 10000 --max-eval-days 1 --no-mlflow
```

## ไฟล์ผลลัพธ์ของแต่ละ run

`experiments/<model>/outputs/<YYYYMMDD-HHMMSS>/`

| ไฟล์ | เนื้อหา |
|---|---|
| `summary.csv` | metric หลักของแต่ละโมเดลใน run นี้ |
| `<model>_metrics.json` | metric ทั้งหมด (val + test, ทั้งวัน, ช่วงเร่งด่วน, ช่วงฝน) |
| `<model>_test_by_hour.csv` | F1 / MAE แยกตามชั่วโมงของ target (error analysis) |
| `<model>_explain.csv` | สัมประสิทธิ์ (linear) หรือ feature importance (LightGBM, random forest) |
| `meta.json` | seed, จำนวนแถว, feature ที่ใช้, hyper-parameter, git commit, เวอร์ชัน gold |

## อ่านผล

- `threshold`: โมเดลที่ทาย ratio (B0, B1, ridge, tree, mlp) ทายว่า "ติด" เมื่อ ratio ที่ทาย **<** threshold;
  โมเดลที่ทายความน่าจะเป็น (logistic, `lightgbm --objective binary`) ทายว่าติดเมื่อ P(ติด) **≥** threshold
- **H1 (proposal 5):** โมเดลต้องชนะ **B1_hist** บน test ทั้ง F1 และ recall เริ่มติดใหม่ (`compare.py` เช็คให้ในคอลัมน์ `H1_pass`)
