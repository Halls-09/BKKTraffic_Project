# 08 · Online ML demo

replay ข้อมูลจริงช่วง test (7–30 ก.ย. 2022) ทีละรอบ 15 นาที ทุกรอบโมเดล online **ทายก่อน แล้วค่อยเรียนจากผลจริงที่เพิ่งมาถึง**
(prequential / test-then-train) เทียบกับโมเดลเดียวกันที่ไม่อัปเดต และ v1 LightGBM

## ไฟล์

| ไฟล์ | หน้าที่ |
|---|---|
| [params.yaml](params.yaml) | ค่าทั้งหมด + เหตุผล |
| [online.py](online.py) | engine: `Stream`, `Profile` (นับ online), `fit_warm` (SGD warm start), `Replay.step()` |
| [prepare.py](prepare.py) | อ่าน DuckDB ครั้งเดียว → `data/` (stream, profile จาก train, warm-start sample, ชื่อถนน) |
| [app.py](app.py) | **demo**: Streamlit เล่น / หยุด / +15 นาที / +1 ชม. / +1 วัน, แผนที่, top-K, กราฟการเรียนรู้, น้ำหนักโมเดล |
| [simulate.py](simulate.py) | replay ครบ 24 วันแบบไม่มี UI → ตัวเลขสำหรับรายงาน + bootstrap online vs frozen |

## โมเดลใน demo

| ชื่อ | เรียนจาก stream? | คืออะไร |
|---|---|---|
| **Logistic SGD (online)** | ✅ `partial_fit` ทุกรอบ + profile online | โมเดล online หลัก (feature 21 ตัว) |
| Logistic SGD (frozen) | ❌ | โมเดลเดียวกันหลัง warm start → ส่วนต่างกับตัวบน = ผลของ online learning |
| Profile (online) | ✅ นับเพิ่มทุก label | "ช่วงเวลานี้ถนนนี้ติดกี่ %" ที่อัปเดตตลอด = online ML แบบง่ายที่สุด |
| B2 profile (frozen) | ❌ | profile จาก train เท่านั้น (= B2 ใน benchmark 07) |
| v1 LightGBM (frozen) | ❌ | โมเดล batch ที่ดีที่สุดแบบไม่รวม valid (อ่านคะแนนจาก `reports/test_predictions.parquet`) |

## กันข้อมูลรั่ว (สำคัญที่สุดของ online)

- ผลจริงของช่วง `[ts+60, ts+75)` รู้ที่ `ts+75` แต่การพยากรณ์ออกที่ `ts+15` → **label มาช้า 60 นาที (4 รอบ)**
- ณ รอบ `ts_k` โมเดลเรียนได้เฉพาะแถวที่ `ts ≤ ts_k − 60 นาที` (`Replay.step`: release ก่อน แล้วค่อยทาย)
- SGD เรียนจาก feature ชุดเดียวกับที่ใช้ทายจริงตอนนั้น (เก็บไว้ใน `pending` จนผลมาถึง)
- warm start ใช้ historical profile แบบ **out-of-fold** (`bkk_traffic.features_2`) ส่วน profile ของ stream เริ่มจาก train แล้วนับเพิ่มเฉพาะ label ที่มาถึงแล้ว
- score ทุกตัวถูกบันทึก ณ เวลาที่ทาย จึงเป็นการพยากรณ์นอกตัวอย่างจริงทั้งหมด

## วิธีรัน (จาก root ของโปรเจกต์)

```powershell
# 1) เตรียมข้อมูลครั้งเดียว (~3-6 นาที) -> experiments/08_online_demo/data/
uv run python experiments/08_online_demo/prepare.py

# 2) demo
uv run streamlit run experiments/08_online_demo/app.py

# 3) ตัวเลขทั้งช่วงสำหรับรายงาน (~2-5 นาที) -> outputs/<เวลา>/summary.md
uv run python experiments/08_online_demo/simulate.py
uv run python experiments/08_online_demo/simulate.py --eta 0.005   # ลอง learning rate อื่น
```

แผนที่ใช้ tile `carto-positron` ต้องต่ออินเทอร์เน็ต · `data/` และ `outputs/` ไม่ถูก commit (`.gitignore`)

## ใช้ demo

1. กด **+1 วัน** สัก 2–3 ครั้งให้มีผลจริงพอ แล้วกด **▶ เล่น** (ปรับความเร็วใน sidebar)
2. ดู KPI "PR-AUC online (1 วันล่าสุด)" กับตัวเลขเทียบ frozen / v1
3. "ผลจริงเพิ่งมาถึง" = ใน K ถนนที่แต่ละโมเดลเตือนเมื่อ 1 ชม. ก่อน ติดจริงกี่ %
4. เปิด "โมเดล online เรียนรู้อะไรไปแล้ว" เพื่อดูน้ำหนักที่เปลี่ยนจาก warm start
5. ลองเปลี่ยน learning rate ใน sidebar (เริ่มใหม่อัตโนมัติ) — สูงเกินจะเห็นเส้นแกว่ง
