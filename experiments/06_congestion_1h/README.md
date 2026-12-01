# 06 · เราพยากรณ์ได้หรือไม่ว่าถนนช่วงใดในกรุงเทพฯ จะรถติดในอีก 1 ชั่วโมงข้างหน้า

**ข้อมูล:** `data/duck/bkk_traffic_features.duckdb` → `gold.ml_features_15m` (23.8M แถว, 4,067 segment, เปิดแบบ read-only)
**โค้ด:** [06_congestion_1h.ipynb](06_congestion_1h.ipynb) · **ค่าที่ใช้ + เหตุผล:** [params.yaml](params.yaml) (ค่าที่ทีมใช้ร่วมกันอ่านจาก `configs/config.yaml`)

## ตีความคำถาม

| คำในคำถาม | นิยามที่ใช้ |
|---|---|
| ถนนช่วงใด | iTIC segment (`seg_id`) เทียบชื่อถนนจาก `silver.dim_segment` |
| รถติด | `target_congested` = ความเร็ว ÷ free-flow < 0.5 (`configs/config.yaml` → `target.congestion_threshold`) |
| อีก 1 ชั่วโมง | feature ของช่วง `[ts, ts+15)` รู้ค่าที่ `available_time = ts+15` แล้วทายช่วง `target_ts = ts+60` (ตรวจแล้วทุกแถว) |
| พยากรณ์ได้หรือไม่ | ต้องดีกว่าวิธีที่ไม่ต้องใช้โมเดล: **B0** "เหมือนตอนนี้" และ **B1** "เหมือนปกติช่วงเวลานี้" บน test ที่ไม่เคยแตะ |

งานนี้ทำเป็น **classification (ติด / ไม่ติด)** โดยตรง ไม่เหมือน `experiments/test/model2.ipynb` ที่ทาย ratio แล้วตัด threshold
เพราะคำถามถามว่า "จะติดหรือไม่"

## แบ่งคำถามเป็น 4 ข้อ

| ข้อ | คำถามย่อย | วัดด้วย |
|---|---|---|
| Q1 | ภาพรวมชนะ baseline ไหม | PR-AUC, ROC-AUC, F1 (threshold เลือกบน val), Brier skill เทียบ B1, **bootstrap CI ระดับวัน** (24 วัน test) |
| Q2 | ถ้าทุก 15 นาทีแจ้งเตือน K ถนนที่เสี่ยงสุด จะติดจริงกี่ % | precision@K, K = 50/100/200/500 จากถนนที่มีข้อมูล ~1,780 เส้นต่อรอบ |
| Q3 | ทายการติด **ใหม่** / ติดผิดปกติได้ไหม (ส่วนที่ตารางเวลาเดิมรู้ไม่ได้) | metric เฉพาะกลุ่ม `now_free` (ตอนนี้ไม่ติด), `usually_free` (ช่วงเวลานี้ปกติติด < 20% ของวัน) |
| Q4 | ถนนไหนทายได้ ถนนไหนทายไม่ได้ | AUC และ Brier skill ราย segment → จัดกลุ่ม + แผนที่ + สรุปรายเขต |

### โมเดลที่เทียบ

| ชื่อ | score (สูง = น่าจะติด) | ความหมาย |
|---|---|---|
| `B0_persist` | −ratio ตอนนี้ | "ตอนนี้เป็นยังไง อีกชั่วโมงก็เป็นอย่างนั้น" |
| `B1_hist` | `hist_pct_congested_t60` | % วันที่ติดใน train ที่ segment + ช่วงเวลา + ประเภทวันเดียวกัน (ตารางเวลา) |
| `B2_logit` | logistic regression 6 feature | ตอนนี้ + ปกติ เท่านั้น: วัดว่า feature อื่นช่วยจริงไหม |
| `lightgbm` | P(ติด) จาก feature ทั้งหมด 78 ตัว | โมเดลหลัก (`objective: binary`, early stopping บน val) |

### กันข้อมูลรั่ว (leakage)
- ตัด `target_*` (ยกเว้น `target_hour`, `target_minute`, `target_hour_sin/cos` ที่รู้ล่วงหน้า), `new_onset`, คีย์ / เวลา และ `flag_*` ทั้งหมด
  `flag_incomplete_day` คำนวณจากความครบของ**ทั้งวัน** ซึ่งรวมช่วงหลังเวลาพยากรณ์
- threshold และ early stopping ใช้ val เท่านั้น ส่วน test ใช้ครั้งเดียวตอนประเมิน
- `hist_*` ใน gold เป็น in-sample บน train (label ของแถวตัวเองอยู่ใน feature) จึงคำนวณใหม่แบบ **out-of-fold**
  (บล็อก 7 วัน × 5 fold) ด้วย `bkk_traffic.features_2.build_sql` ซึ่งเป็น SQL เดียวกับ [experiments/notebooks](../notebooks/)
  ตั้งค่าได้ที่ `data.hist` ใน `params.yaml` (`raw` = แบบเดิม)
  - รันแรก `20261122-183224` ใช้ `raw`: LightGBM หยุดที่ 51 รอบ, hist มี gain 85%, PR-AUC test ทุกชั่วโมง 0.644
    เทียบกับ 0.656 ของ notebooks/04 ที่ใช้ out-of-fold บนแถว test ชุดเดียวกัน

### ทำความสะอาดข้อมูลที่ทำในสคริปต์
ไฟล์นี้ยังไม่ผ่าน `experiments/test/clean.ipynb` จึงตัดแถวที่ `ratio` หรือ `target_ratio` > 3 เท่านั้น (เป็นไปไม่ได้ทางกายภาพ)
และใช้แถวที่มี target (~73% ของแถว) ส่วน null ใน lag / downstream เก็บไว้ เพราะ LightGBM รับ NaN ได้
ถ้าจะใช้ไฟล์ clean ให้แก้ `data.db` ใน `params.yaml`

## เกณฑ์ตัดสิน (ตั้งไว้ก่อนรัน)

| ข้อ | ตอบ "ได้" เมื่อ |
|---|---|
| ทายได้ (Q1) | PR-AUC ของ LightGBM − B1 **และ** − B0 มี 95% CI ระดับวันที่ต่ำสุด > 0 |
| ทายการติดใหม่ได้ (Q3) | PR-AUC ในกลุ่ม `now_free` ของ LightGBM − B1 มี CI ต่ำสุด > 0 และ recall เริ่มติดใหม่ไม่แย่กว่า B1 (guardrail H1 ใน proposal) |
| คุ้มที่จะใช้ feature เพิ่ม | LightGBM − B2 มี CI ต่ำสุด > 0 ถ้าไม่ผ่าน = "ตอนนี้ + ปกติ" ก็พอ |
| ถนนไหนทายได้ (Q4) | segment ที่ติดบ้างไม่ติดบ้าง (5–80% ของเวลา) และ AUC ≥ 0.80 = `predictable`; 0.70–0.80 = `partly_predictable`; < 0.70 = `hard_to_predict` |

segment ที่ติด < 5% หรือ ≥ 80% ของเวลาแยกเป็น `rarely_jammed` / `mostly_jammed` เพราะทายค่าคงที่ก็ถูกเกือบหมด
จึงไม่นับเป็นหลักฐานว่าโมเดลทายได้

## วิธีรัน (จาก root ของโปรเจกต์)

```powershell
uv run jupyter lab experiments/06_congestion_1h/06_congestion_1h.ipynb
```

1. ตั้ง `SMOKE = True` ใน cell CONFIG แล้ว Run All เพื่อเช็คว่ารันผ่าน (~2–3 นาที: train 50k แถว, test 1 วัน, ผลไปที่ `outputs/<เวลา>-smoke/`)
2. เปลี่ยนเป็น `SMOKE = False` แล้ว Run All (~25–45 นาที, RAM สูงสุด ~3 GB)

ถ้าเจอ `MemoryError` ให้ลด `sample.train_rows` ใน `params.yaml` เป็น 1,000,000 และอย่ารันพร้อม notebook / โมเดลอื่น

## ผลลัพธ์ `outputs/<YYYYMMDD-HHMMSS>/`

| ไฟล์ | เนื้อหา |
|---|---|
| `summary.md` | **อ่านไฟล์นี้ก่อน** ตารางหลักของ Q1–Q4 + คำตอบตามเกณฑ์ด้านบน + รายชื่อถนนที่ทายได้ / ทายยาก |
| `metrics_test.csv`, `metrics_val.csv` | ทุกโมเดล × ทุกกลุ่ม (`all_06_22`, `now_free`, `now_jammed`, `usually_free`, `usually_jammed`, `peak`, `rain`, `all_hours`) |
| `bootstrap_vs_baselines.csv` | ส่วนต่าง LightGBM − baseline (เฉลี่ยรายวัน) + 95% CI + จำนวนวันที่ชนะ |
| `daily_metrics.csv` | metric รายวันของ test |
| `precision_at_k.csv` | Q2 |
| `by_hour.csv`, `calibration.csv` | PR-AUC / F1 รายชั่วโมงของ target, ความน่าจะเป็นที่ทายเทียบกับที่เกิดจริง |
| `segments.csv` | Q4: 1 แถวต่อ segment (ชื่อถนน เขต พิกัด อัตราติด AUC ของทุกโมเดล Brier skill กลุ่ม) |
| `segments_by_district.csv` | สัดส่วน segment ที่ทายได้ / ทายยากรายเขต |
| `feature_importance.csv`, `lightgbm_model.txt` | gain ของแต่ละ feature, ตัวโมเดล |
| `test_predictions.parquet` | ค่าที่ทายทุกแถวของ test (ใช้ทำแผนที่ใน `05_traffic_maps` ต่อได้) |
| `figures/01-09_*.png` | PR curve, PR-AUC รายกลุ่ม, precision@K, รายชั่วโมง, รายวัน, calibration, แผนที่กลุ่ม segment, AUC vs อัตราติด, feature importance |
| `meta.json` | seed, จำนวนแถว, feature, threshold, git commit, เวลาที่ใช้ |

## อ่านผล

- **PR-AUC** เหมาะกว่า accuracy เพราะติดแค่ ~26% ของเวลา ถ้าสุ่มจะได้ PR-AUC เท่ากับอัตราติด (คอลัมน์ `pr_auc_lift` = กี่เท่าของการสุ่ม)
- **`now_free` recall** = recall เริ่มติดใหม่ เป็นส่วนที่ยากที่สุดและมีประโยชน์ที่สุด เพราะถ้ารู้แค่ว่า "ตอนนี้ติด" ก็ไม่ต้องใช้โมเดล
- **`usually_free`** = ติดในช่วงที่ปกติไม่ติด (เช่น ฝนตก อุบัติเหตุ) ถ้า LightGBM ไม่ชนะ B1 ตรงนี้
  แปลว่าโมเดลส่วนใหญ่แค่จำตารางเวลา
- **Brier skill (`bss_vs_B1`)** > 0 = ความน่าจะเป็นที่ทายแม่นกว่าตารางเวลาเดิม
- ราย segment: AUC วัดว่า **ภายใน segment เดียว** ทายได้ไหมว่าช่วงไหนจะติด จึงต่ำกว่า AUC รวมเป็นธรรมดา
  (AUC รวมได้ประโยชน์จากการแยก "ถนนที่ติดบ่อย" กับ "ถนนโล่ง" ซึ่งง่าย)
- target เป็น probe ช่วง 15 นาทีเดียวจึงมี noise สูง: ในข้อมูล test ถนนที่ติดตอนนี้ยังติดต่ออีก 1 ชม. แค่ ~49%
  ส่วนถนนที่ยังไม่ติดจะติดใน 1 ชม. ~17.5% เพดานของ metric จึงต่ำกว่า 1 มาก
  (ดู `experiments/hypotheses/H0_noise_ceiling`)
