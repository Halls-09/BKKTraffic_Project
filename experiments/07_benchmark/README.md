# 07 · Benchmark: ทุกโมเดลเทียบ baseline

[07_benchmark.ipynb](07_benchmark.ipynb) วัดทุกโมเดลที่มี prediction บน test **ด้วยโค้ดเดียวกัน บนแถวเดียวกัน**
(3,339,280 แถว, 7–30 ก.ย. 2022) โดย**ไม่เทรนอะไรใหม่** อ่านแค่ไฟล์ prediction ที่บันทึกไว้

## โมเดลที่เทียบ

| ชื่อ | ประเภท | แหล่ง | threshold มาจาก |
|---|---|---|---|
| B0 prior (random) | baseline | ค่าคงที่ = อัตราติดของ train | valid (notebooks/02) |
| B1 persistence | baseline | ติดตอนนี้ → ทายว่าติด | valid |
| B1c persistence (1-ratio) | baseline | 1 − ratio ตอนนี้ (จาก 06) | valid |
| **B2 historical profile** | baseline **(อ้างอิง)** | % วันที่ติดในช่วงเวลาเดียวกันของ train | valid |
| B3 logistic regression | model | notebooks/02, 38 feature | valid |
| 06 logistic now+hist | model | 06, 6 feature | val ของ run |
| 06 LightGBM (hist raw / oof) | model | 06 run ล่าสุดของแต่ละ `hist` mode | val ของ run |
| v1 LightGBM (oof hist) | model | notebooks/03–04 | valid |
| v2 LGBM+XGB ensemble | model | notebooks/06 | CV3 |

## ตัววัด

- ตัวหลัก **PR-AUC** (target 06:00–22:00) + `lift` (กี่เท่าของการสุ่ม) + Δ เทียบ B2 พร้อม **95% CI แบบ bootstrap ทีละวัน**
- ใช้งานจริง: precision / recall / F1 ที่ threshold จาก valid, precision@20/50/100 ต่อ timestamp
- การติดใหม่: onset PR-AUC, onset recall · การหาย: clear recall
- ความน่าจะเป็น: Brier, log loss, ECE, Brier skill เทียบ B2
- แยกตามบริบท (เร่งด่วน, ฝน, วันหยุด, ติดอยู่ / ไม่ติด) และรายชั่วโมง
- ตาราง "ทุกชั่วโมง" ใช้ตรวจว่าตัวเลขตรงกับ notebooks 04 / 06

## วิธีรัน

```powershell
uv run jupyter lab experiments/07_benchmark/07_benchmark.ipynb
```

Run All (~3–6 นาที, RAM ~2 GB) ผลอยู่ที่ `outputs/<YYYYMMDD-HHMMSS>/`:
`summary.md`, `leaderboard_06_22.csv`, `leaderboard_all_hours.csv`, `bootstrap_vs_B2.csv`, `daily_pr_auc.csv`,
`by_subset_pr_auc.csv`, `by_hour_pr_auc.csv`, `models.csv`, `meta.json`, `figures/01-04_*.png`

ถ้ารัน 06 แบบ `hist: oof` เสร็จ (มี `test_predictions.parquet`) ให้รัน notebook นี้ใหม่ จะมีแถว `06 LightGBM (hist oof)` เพิ่มเอง

## ข้อควรระวัง

- v2 เทรนบน train + valid (98 วัน) ส่วนตัวอื่นใช้ 84 วัน และ test ถูกดูเป็นครั้งที่สอง (ไม่มีการเลือกอะไรจาก test)
- ไม่รวมโมเดล regression ใน `experiments/<model>/` / `04_train_models` เพราะใช้ตาราง `data/gold/itic_features` (คนละชุดแถว)
