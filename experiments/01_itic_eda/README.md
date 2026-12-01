# 01 · EDA ข้อมูลจริง (iTIC + Open-Meteo + BOT holidays + Location Table)

EDA และ data quality ของข้อมูลใน `data/raw/real/` ช่วง 1 มิ.ย.–30 ก.ย. 2022
ผลทั้งหมดอยู่ใน [01_itic_eda.ipynb](01_itic_eda.ipynb)

## รันซ้ำ

รันจาก root ของโปรเจกต์ตามลำดับ (ใช้พื้นที่ดิสก์ว่างประมาณ 6 GB)

```powershell
uv run python experiments/01_itic_eda/scripts/01_convert_and_profile.py   # ~10 นาที: CSV 37 GB → Parquet + file_stats.csv
uv run python experiments/01_itic_eda/scripts/02_build_segment_dim.py     # ~3 นาที: ตาราง segment (ชื่อถนน, เขต, พิกัด)
uv run python experiments/01_itic_eda/scripts/02b_build_seg15.py          # ~1 นาที: snapshot 10 นาที → ช่วง 15 นาที (ถ่วงน้ำหนัก)
uv run python experiments/01_itic_eda/scripts/03_build_summaries.py       # ~1 นาที: ตารางสรุปใน outputs/
uv run python experiments/01_itic_eda/scripts/04_make_notebook.py         # สร้าง notebook จาก findings.json
uv run jupyter nbconvert --to notebook --execute --inplace experiments/01_itic_eda/01_itic_eda.ipynb
```

สคริปต์ 01 ข้ามวันที่แปลงไปแล้ว ถ้าหยุดกลางทางก็รันต่อได้ทันที

## โครงสร้าง

| path | เนื้อหา |
|---|---|
| `scripts/01_convert_and_profile.py` | อ่าน CSV ด้วย DuckDB, แก้ header ที่สลับกัน, เขียน Parquet รายวัน, เก็บสถิติคุณภาพรายไฟล์ |
| `scripts/02_build_segment_dim.py` | สร้าง 1 แถวต่อ segment พร้อมพิกัดจาก TMC table |
| `scripts/02b_build_seg15.py` | แปลง segment × snapshot 10 นาที เป็น segment × 15 นาที (ถ่วงน้ำหนักตามเวลาซ้อนทับ, มี `available_time`) |
| `scripts/03_build_summaries.py` | นิยาม free-flow / ratio / ติด และคำนวณตารางสรุปทั้งหมด |
| `scripts/04_make_notebook.py` + `findings.json` | สร้าง notebook (โค้ดกราฟ + ข้อความสิ่งที่พบ) |
| `outputs/` | ตารางสรุป (Parquet) และ `file_stats.csv` |
| `figures/` | กราฟ f01–f11 (PNG) |

ไฟล์ที่ถูกสร้างไว้นอกโฟลเดอร์นี้ (อยู่ใน `.gitignore`):
- `data/interim/itic_events/`, `data/interim/itic_seg_snap/`, `data/interim/itic_segments.parquet` ใช้ต่อใน pipeline
- `data/interim/eda.duckdb` (3.5 GB) เป็นแค่ cache ของสคริปต์ 03 ลบทิ้งได้

## ถ้าจะแก้ข้อความหรือกราฟ
- แก้ข้อความ "สิ่งที่พบ": แก้ใน `scripts/findings.json` แล้วรันสองคำสั่งสุดท้ายใหม่
- แก้กราฟ: แก้ใน `scripts/04_make_notebook.py` หรือแก้ใน notebook โดยตรงก็ได้ แต่ถ้ารัน `04` ใหม่ notebook จะถูกเขียนทับ
