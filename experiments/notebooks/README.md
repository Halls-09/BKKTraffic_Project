# notebooks · ชุดทดลอง Phase 1–2b (ย้ายมาจาก `Desktop\bkk`)

ตอบคำถาม "พยากรณ์ได้หรือไม่ว่าถนนช่วงใดในกรุงเทพฯ จะรถติดในอีก 1 ชั่วโมงข้างหน้า" แบบ binary classification
บน `data/duck/bkk_traffic_features_clean.duckdb` → `gold.ml_features_15m`

| Notebook | เนื้อหา | ผลหลัก (test 3,339,280 แถว, ทุกชั่วโมง) |
|---|---|---|
| [01_eda](01_eda.ipynb) | สำรวจข้อมูล, transition ตอนนี้ → อีก 1 ชม. | ไม่ติด → ติด 17.5%, ติด → หาย 51% |
| [02_baselines](02_baselines.ipynb) | B0 prior, B1 persistence, B2 historical, B3 logistic (valid) | B2 0.653 / B3 0.664 PR-AUC บน valid |
| [03_lightgbm](03_lightgbm.ipynb) | LightGBM + hist out-of-fold, hyper-parameter, regression vs classification | valid PR-AUC 0.680 |
| [04_test_evaluation](04_test_evaluation.ipynb) | ประเมิน test ครั้งเดียว + bootstrap รายวัน | **v1 PR-AUC 0.656** (B2 0.630, B3 0.642) |
| [05_insights](05_insights.ipynb) | precision@K, แผนที่, SHAP, อธิบายรายถนน | P@50 64%; hist 47% ของ SHAP |
| [06_phase2b](06_phase2b.ipynb) | rolling CV + smoothed / recent / anomaly features + XGBoost ensemble | **v2 PR-AUC 0.667** (+0.011, CI +0.010 ถึง +0.012) |

## ไฟล์ที่ย้ายมาพร้อมกัน (คัดลอก ต้นฉบับยังอยู่ที่ `C:\Users\babxk\Desktop\bkk`)

| ต้นทาง | ปลายทาง | หมายเหตุ |
|---|---|---|
| `src/bkk_traffic/config.py` | [src/bkk_traffic/config_2.py](../../src/bkk_traffic/config_2.py) | ชื่อซ้ำกับ `config.py` เดิม · `DATA_DIR` แก้เป็น `data/duck` |
| `src/bkk_traffic/features.py` | [src/bkk_traffic/features_2.py](../../src/bkk_traffic/features_2.py) | ชื่อซ้ำกับ package `features/` เดิม |
| `src/bkk_traffic/{data,evaluate,baselines,cv,derived,predict,viz}.py` | `src/bkk_traffic/` ชื่อเดิม | import เปลี่ยนเป็น `config_2` / `features_2` |
| `tests/test_evaluate.py` | `tests/test_evaluate_2.py` | ชื่อซ้ำกับ test เดิม |
| `tests/test_{cv,data,features}.py` | `tests/` ชื่อเดิม | |
| `scripts/predict.py` | `scripts/predict.py` | |
| `models/*` | `models/` | `lgbm_cls.*` = v1, `v2*` = Phase 2b |
| `reports/*.csv`, `*.parquet` | `reports/` | notebook ถัดไปอ่านผลของ notebook ก่อนหน้าจากที่นี่ |
| `data/derived_2b.duckdb` | `data/duck/derived_2b.duckdb` | สร้างจาก `bkk_traffic.derived.build()` |
| `data/bkk_traffic_features_clean.duckdb` | ใช้ไฟล์เดิมใน `data/duck/` | ไฟล์เดียวกัน (ขนาดและเวลาตรงกัน) |

เพิ่ม dependency `xgboost` ใน `pyproject.toml` (ใช้ใน 06_phase2b)

## วิธีรัน

```powershell
uv run jupyter lab experiments/notebooks/
uv run python scripts/predict.py --ts "2022-09-22 16:00" --top 20 --explain 3
uv run pytest tests/test_data.py tests/test_evaluate_2.py tests/test_features.py tests/test_cv.py
```

รันตามลำดับ 01 → 06 เพราะ notebook ถัดไปอ่าน `reports/` และ `models/` ของ notebook ก่อนหน้า
