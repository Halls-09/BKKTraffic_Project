# 02 · เปิดดูข้อมูลทุกชั้น (bronze → silver → gold)

[02_data_inspect.ipynb](02_data_inspect.ipynb) ใช้เปิดดูข้อมูลที่ pipeline สร้างไว้ ไม่ได้สร้างหรือแก้ข้อมูล

```powershell
uv run jupyter lab experiments/02_data_inspect/02_data_inspect.ipynb
```

เลือก kernel **"BKK Traffic (3.12)"** แล้วแก้ค่าใน cell "ตั้งค่า" (`DAY`, `ROAD`, `SEGMENT`) แล้วรันทั้ง notebook (ประมาณ 30 วินาที)

ต้องรัน pipeline ให้ครบก่อน ตามลำดับนี้:

```powershell
uv run python -m bkk_traffic.ingest.itic 2022-06-01 2022-09-30
uv run python -m bkk_traffic.ingest.reference
uv run python -m bkk_traffic.validate.itic 2022-06-01 2022-09-30
uv run python -m bkk_traffic.transform.itic_15min 2022-06-01 2022-09-30   # + segment stats
uv run python -m bkk_traffic.transform.segments
uv run python -m bkk_traffic.features.gold --artifacts
uv run python -m bkk_traffic.features.gold 2022-06-01 2022-09-30
```

| ส่วน | ดูอะไร |
|---|---|
| 1 Bronze | profile รายวัน, ตัวอย่าง event ดิบ, ตารางอ้างอิง 10 ชุด, join coverage |
| 2 Silver | quality log, แถวที่ถูกกัน + เหตุผล, segment dimension, ถนนข้างเคียง, segment × 15 นาที, snapshot ที่หาย |
| 3 Gold | สรุปต่อ split, กลุ่ม feature + ค่าว่าง, free-flow, แถวของ segment ที่เลือก, baseline B0/B1 บนทุก split |
| 4 | ตัวอย่างโหลดข้อมูลไปเทรน (เลือกคอลัมน์, category, subsample) |

ทุก cell ใช้ DuckDB query Parquet ตรง ๆ และดึงมาเฉพาะส่วนที่ต้องการ จึงไม่ต้องใช้ RAM มาก
ยกเว้น cell baseline (3.6) ที่สแกน gold ทั้งชุด 4 คอลัมน์ (ใช้เวลาราว 5–10 วินาที)
