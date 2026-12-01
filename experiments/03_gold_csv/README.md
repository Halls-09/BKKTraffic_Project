# 03 · Export gold เป็น CSV

[export_gold_csv.py](export_gold_csv.py) แปลง gold table (`data/gold/itic_features/`, Parquet) เป็น CSV
สำหรับเครื่องมือที่อ่าน Parquet ไม่ได้ หรือส่งต่อให้คนอื่น

```powershell
uv run python experiments/03_gold_csv/export_gold_csv.py          # ทั้งหมด แยกไฟล์ตาม split (~18 นาที)
```

ผลลัพธ์อยู่ที่ `data/export/gold_csv/` (อยู่ใน `.gitignore` ไม่ถูก commit)

| ไฟล์ | เนื้อหา |
|---|---|
| `train.csv.gz` / `val.csv.gz` / `test.csv.gz` | ข้อมูลแยกตาม split (gzip) |
| `columns.csv` | ทุกคอลัมน์ + type + role (`feature` + กลุ่ม / `label` / `meta`) |
| `manifest.json` | จำนวนแถวต่อไฟล์, ตัวเลือกที่ใช้, เวลาที่ export |

## ตัวเลือก

| ตัวเลือก | ผล |
|---|---|
| `--by all` | รวมเป็นไฟล์เดียว `gold_all.csv.gz` |
| `--by day` | 1 ไฟล์ต่อวันที่ออกพยากรณ์ (122 ไฟล์) |
| `--split val` | เฉพาะ split ที่ระบุ (ใส่ซ้ำได้ เช่น `--split val --split test`) |
| `--columns model` | เฉพาะ key + label + 74 feature (ตัดคอลัมน์ meta อื่นออก) |
| `--no-compress` | CSV ธรรมดา **~24 GB** สคริปต์จะตรวจพื้นที่ดิสก์ก่อน ถ้าไม่พอจะหยุดโดยไม่เขียนอะไร |
| `--out <dir>` | เปลี่ยนโฟลเดอร์ปลายทาง |

## อ่านกลับ

```python
import pandas as pd

val = pd.read_csv(
    "data/export/gold_csv/val.csv.gz", parse_dates=["ts", "issue_time", "target_ts"]
)
cols = pd.read_csv("data/export/gold_csv/columns.csv")
features = cols.loc[cols.role == "feature", "column"].tolist()
for c in ["road_class", "from_point_type", "to_point_type"]:
    val[c] = val[c].astype("category")
```

## ข้อควรรู้

- **ขนาด:** gzip ทั้งหมด ~4.8 GB; ถ้าไม่บีบอัดจะ ~24 GB
- **RAM:** `train.csv.gz` มี 22.6M แถว ถ้าอ่านด้วย pandas ทั้งไฟล์ต้องใช้ RAM >10 GB
  ให้ใช้ `usecols=` / `chunksize=` หรืออ่าน Parquet ใน `data/gold` ตรง ๆ ซึ่งเร็วกว่าและประหยัดกว่ามาก
- **ค่าว่าง** เป็นช่องว่างใน CSV (pandas อ่านเป็น `NaN`) คอลัมน์ bool ที่มีค่าว่าง เช่น `is_onset` จะได้ dtype `object`
- **Excel เปิดได้ไม่เกิน 1,048,576 แถว** ใช้ `--by day` ถ้าจะเปิดดูบางวันใน Excel
- CSV เป็น**สำเนา** แหล่งข้อมูลหลักยังเป็น Parquet ใน `data/gold` ถ้ารัน gold ใหม่ต้อง export ใหม่
