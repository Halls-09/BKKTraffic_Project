# 09 · Online drift lab

stream ข้อมูลจริง **27 ก.ค. – 30 ก.ย. 2022 ทีละ 15 นาที** ทุกรอบ: ผลจริงที่เพิ่งมาถึง → โมเดล online เรียนทันที →
ทายรอบใหม่ → ตัวตรวจ drift อัปเดต → ถ้ามีสัญญาณ **เปิดการแข่ง Champion / Challenger ตอนนั้นเลย** →
เก็บผลจริง 3 วัน → gate → promote / keep · ไม่มีการรันล่วงหน้า ทุกอย่างเกิดใน app

แนวคิด champion / challenger และ gate มาจาก ML Drift Teaching Lab (warin.me) แต่ทำแบบ online บนข้อมูลจราจร และ UI เป็นของเราเอง

## ไฟล์

| ไฟล์ | หน้าที่ |
|---|---|
| [params.yaml](params.yaml) | เกณฑ์ทั้งหมด + เหตุผล |
| [prepare.py](prepare.py) | เตรียมข้อมูลครั้งเดียว (ไม่เทรนโมเดล) → `data_online/` |
| [online_lab.py](online_lab.py) | engine: `Lab.step()` = release → learn → issue → ตรวจ drift → state machine ของการแข่ง |
| [app.py](app.py) | Streamlit: เล่น / หยุด / +1 ชม. / +1 วัน / +1 สัปดาห์ |

## โมเดลที่แข่งกัน (ทุกตัวทายทุกรอบ)

| โมเดล | เรียนจาก stream | หมายเหตุ |
|---|---|---|
| **SGD frozen (v001)** | ❌ | Champion เริ่มต้น: logistic SGD warm start บน 1 มิ.ย. – 26 ก.ค. |
| SGD online · ช้า / เร็ว | ✅ `partial_fit` ทุกรอบ (eta 0.001 / 0.01) | ปรับตัวระดับสัปดาห์ / ชั่วโมง |
| Profile online | ✅ นับเพิ่มทุก label | "ช่วงนี้ถนนนี้ติดกี่ %" ที่อัปเดตตลอด |
| Profile ลืมของเก่า | ✅ + น้ำหนักลดครึ่งทุก 7 วัน | ปรับตามช่วงใหม่ได้เร็วกว่า |
| B2 frozen | ❌ | ตารางเวลาจาก warm start (baseline) |
| **Refit #n** | ✅ | สร้างใหม่ตอนเปิดการแข่ง: เทรนจากผลจริง 7 วันล่าสุด แล้วเรียนต่อ online |

## ตัวตรวจ drift (streaming)

| ชนิด | วิธี | ต้องรอ label |
|---|---|---|
| Feature drift — P(X) | PSI ของ 7 วันล่าสุดเทียบ reference, feature สำคัญ 10 ตัว (ไม่นับ feature ปฏิทิน) | ไม่ |
| Prediction drift | PSI ของคะแนนที่ Champion ทาย | ไม่ |
| Label drift — P(y) | อัตราติด 7 วันล่าสุด vs reference | ใช่ |
| Performance / concept drift | **Page-Hinkley** บน log loss(Champion) − log loss(B2) ต่อรอบ | ใช่ |

## วงจรการแข่ง

```
MONITORING ──(สัญญาณใดก็ได้)──▶ COMPETING: สร้าง Refit + เก็บผลจริง 3 วัน
     ▲                                   │ gate: ΔPR-AUC ≥ 0.005 · ชนะ ≥ 2/3 วัน · onset / Brier ไม่แย่ลง
     └──── COOLDOWN 2 วัน ◀──────── PROMOTE (ตัวใหม่ให้บริการทันที, reference ของ drift = ช่วงล่าสุด) / KEEP
```

## กันข้อมูลรั่ว

- ผลของ `[ts+60, ts+75)` รู้ที่ `ts+75` → ณ รอบ `ts_k` เรียนได้เฉพาะแถวที่ `ts ≤ ts_k − 60 นาที`
- SGD เรียนจาก feature ชุดเดียวกับที่ใช้ทายจริง (เก็บไว้จนผลมาถึง)
- warm start ใช้ profile แบบ out-of-fold (`features_2.load_rows`) ส่วน profile เริ่มต้นของ stream นับเฉพาะผลที่จบก่อน stream เริ่ม
- การแข่งใช้เฉพาะผลจริงที่มาหลังเปิดการแข่ง (ทุกตัวทายแบบนอกตัวอย่าง)

## วิธีรัน (จาก root ของโปรเจกต์)

```powershell
uv run python experiments/09_drift_lab/prepare.py       # ครั้งเดียว ~3-6 นาที -> data_online/
uv run streamlit run experiments/09_drift_lab/app.py    # demo
```

ใน app: กด **+1 สัปดาห์** หนึ่งครั้ง (ให้ PSI มีข้อมูลครบหน้าต่าง) แล้วกด **▶ เล่น** ปรับความเร็วใน sidebar
ลองเกณฑ์อื่น: แก้ `drift` / `competition` ใน `params.yaml` แล้วกด "เริ่มใหม่" (ต้องรีสตาร์ต streamlit ถ้าแก้ไฟล์)

## ข้อควรรู้

- `data/` (ไฟล์รายสัปดาห์จากเวอร์ชัน batch เดิม 772 MB) ไม่ได้ใช้แล้ว ลบได้
- ข้อมูลมี drift จริง: ก.ย. อัตราติดขึ้นเป็น 0.25–0.28 จาก ~0.23 ตอน warm start (label drift น่าจะเตือนก่อน)
- ช่วง 7–30 ก.ย. คือ test ของโปรเจกต์ demo นี้เป็นการจำลองการใช้งาน ไม่ใช่การเลือกโมเดลสำหรับรายงานผล test
