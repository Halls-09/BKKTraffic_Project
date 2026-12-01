# Note: หน่วยเวลา 15 นาที และ Data Engineering สัปดาห์ที่ 2

เอกสารนี้อธิบายงาน 2 ส่วนที่เพิ่งทำ ให้ทุกคนในทีมอ่านแล้วรันต่อได้ และ**อธิบายให้อาจารย์ฟังได้** (regulation ข้อ 15)

1. เปลี่ยนหน่วยวิเคราะห์เป็น **segment × 15 นาที** และวิธีแปลงจากข้อมูลดิบที่ออกทุก 10 นาที
2. เริ่ม pipeline ด้วย Airflow: **ingest iTIC จาก raw ไปเป็น bronze** (สัปดาห์ที่ 2 ข้อ 1–2 ในแผน DE)

---

## 1. หน่วยเวลา 15 นาที

### ปัญหา
iTIC ออก snapshot ทุก 10 นาที (นาทีที่ 0, 10, 20, 30, 40, 50) ถ้าแบ่งเป็นช่วง 15 นาทีแบบตรง ๆ ตาม `snapshot_time` จะได้แบบนี้

| ช่วง | snapshot ที่ตกในช่วง | จำนวน |
|---|---|---|
| :00–:15 | :00, :10 | 2 |
| :15–:30 | :20 | **1** |
| :30–:45 | :30, :40 | 2 |
| :45–:00 | :50 | **1** |

ช่วงที่มีแค่ 1 snapshot จะมี noise มากกว่าช่วงที่มี 2 snapshot อย่างเป็นระบบ โมเดลอาจเรียนรู้ว่า "นาทีที่ 15 กับ 45 แกว่งกว่า" ซึ่งไม่ใช่พฤติกรรมของจราจรจริง

### วิธีแก้: ถ่วงน้ำหนักตามเวลาที่ซ้อนทับ
ให้ snapshot ที่เวลา `s` แทนสภาพจราจรช่วง `[s, s+10 นาที)` คือสภาพเดิมคงอยู่จนกว่าจะมี snapshot ถัดไป แล้วเฉลี่ยถ่วงน้ำหนักตามจำนวนนาทีที่ซ้อนกับช่วง 15 นาที

```
นาที     0    5    10   15   20   25   30   35   40   45   50   55   60
snap     |--:00----|--:10----|--:20----|--:30----|--:40----|--:50----|
ช่วง     |----:00-------|----:15-------|----:30-------|----:45-------|
```

| ช่วง 15 นาที | snapshot (น้ำหนัก = นาทีที่ซ้อนทับ) |
|---|---|
| :00–:15 | :00 × 10 + :10 × 5 |
| :15–:30 | :10 × 5 + :20 × 10 |
| :30–:45 | :30 × 10 + :40 × 5 |
| :45–:00 | :40 × 5 + :50 × 10 |

`speed_15 = Σ(speed × นาทีที่ซ้อนทับ) / Σ(นาทีที่ซ้อนทับ)`

**ผล:** ทุกช่วงใช้ 2 snapshot เท่ากัน ตรวจกับข้อมูลจริงแล้วทั้ง 4 ช่วงได้ค่าเฉลี่ย 1.56 snapshot และข้อมูลครอบคลุม 11.7 นาทีเท่ากันหมด ที่ได้ไม่ถึง 2 เพราะบาง segment ไม่ได้รายงานทุกรอบ

### ทำไมไม่มี leakage
snapshot ทุกตัวที่ใช้ในช่วง `[T, T+15)` ออก**ก่อน** `T+15` เสมอ (snapshot ช้าสุดคือ T+10) ค่าของช่วงนี้จึงรู้ได้ที่เวลา `T+15` และเก็บไว้ในคอลัมน์ `available_time = T + 15 นาที`

**กฎสำหรับ feature:** ถ้าพยากรณ์ที่เวลา t ให้ใช้ได้เฉพาะช่วงที่ `available_time ≤ t` ช่วงที่ยังไม่จบ (`T < t < T+15`) **ห้ามใช้**

### คอลัมน์คุณภาพที่เก็บไว้ด้วย
- `n_snaps`: จำนวน snapshot ที่ใช้จริง (1 หรือ 2)
- `covered_min`: จำนวนนาทีที่มีข้อมูลจริง (5, 10 หรือ 15) ใช้กรองหรือเป็น feature ได้

### ไฟล์ที่เกี่ยวข้อง
- โค้ดต้นแบบ: [experiments/01_itic_eda/scripts/02b_build_seg15.py](experiments/01_itic_eda/scripts/02b_build_seg15.py) จะย้ายไปไว้ที่ `src/bkk_traffic/transform/itic_15min.py` ในสัปดาห์ที่ 3
- EDA ทั้งชุดคำนวณใหม่ที่ระดับ 15 นาทีแล้ว: [experiments/01_itic_eda/01_itic_eda.ipynb](experiments/01_itic_eda/01_itic_eda.ipynb)
- ตัวเลขหลักหลังเปลี่ยนเป็น 15 นาที: % ติด = 23.7%, corr ระหว่างช่วงติดกัน = 0.61, พีควันทำงาน 17:00 (45%)

---

## 2. Data Engineering: raw → bronze

### ภาพรวมสถาปัตยกรรม (data lake 4 ชั้น)

```
data/raw/real/         ข้อมูลดิบ ห้ามแก้ (read-only)
      │  register_raw: ตรวจ header + SHA-256 → manifest
      ▼
data/bronze/itic/      Parquet รายวัน: type ถูกต้อง, แก้ header, ยังไม่ตัดข้อมูล    ← ทำแล้ว
      │  validate + transform (สัปดาห์ 3)
      ▼
data/silver/           segment × 15 นาที ที่สะอาดและมี flag
      │  features (สัปดาห์ 4)
      ▼
data/gold/             feature table พร้อมเทรน
```

**ทำไมแยกเป็นชั้น:**
- ถ้า logic การทำความสะอาดผิด แก้แล้วรันใหม่จาก bronze ได้เลย ไม่ต้องอ่าน CSV 37 GB ใหม่
- ตอบคำถามได้เสมอว่าข้อมูลแต่ละแถวมาจากไฟล์ไหน (lineage)
- เป็นโครงสร้าง data lake ที่ regulation ข้อ 4 ยกตัวอย่างไว้

**ทำไมใช้ Parquet + DuckDB ไม่ใช้ PostgreSQL:**
- ข้อมูลเป็น time series 202 ล้านแถวที่อ่านทีละคอลัมน์ Parquet ลดขนาดได้ราว 20 เท่า (300 MB → 17 MB ต่อวัน)
- DuckDB รัน SQL บน Parquet ได้ตรง ๆ ไม่ต้องตั้ง server และงาน aggregate ทั้งชุดเสร็จในไม่ถึง 1 นาที
- งานนี้ไม่มีผู้ใช้หลายคนเขียนข้อมูลพร้อมกัน จึงไม่ต้องใช้ความสามารถเด่นของ PostgreSQL

### ไฟล์ที่สร้างหรือแก้

| ไฟล์ | หน้าที่ |
|---|---|
| [configs/config.yaml](configs/config.yaml) | ค่ากลางทั้งหมด: path, วันที่ split, threshold, header ที่คาดหวังของ iTIC, memory ของ DuckDB |
| [src/bkk_traffic/config.py](src/bkk_traffic/config.py) | อ่าน config และหา root ของโปรเจกต์ ใช้ได้ทั้งบนเครื่องและใน Airflow container |
| [src/bkk_traffic/ingest/itic.py](src/bkk_traffic/ingest/itic.py) | logic ทั้งหมด: `register_raw`, `to_bronze`, `ingest_day` และ CLI |
| [dags/bkk_itic_daily.py](dags/bkk_itic_daily.py) | Airflow DAG: 1 run = 1 วัน ทำหน้าที่แค่เรียกฟังก์ชันใน `itic.py` |
| [tests/test_itic_ingest.py](tests/test_itic_ingest.py) | 6 tests บนข้อมูลจำลอง ไม่ต้องใช้ข้อมูลจริง |
| [pyproject.toml](pyproject.toml) | เพิ่ม `[build-system]` ทำให้ `uv sync` ติดตั้ง `bkk_traffic` แล้ว import ได้จากทุกที่ |

### การตัดสินใจในการออกแบบ (และเหตุผล)

**1. bronze ไม่ตัดข้อมูลทิ้งเลย**
เก็บครบทุกแถวและทุกคอลัมน์ (รวม `description`, `event_code` ที่มีค่าเดียว) แค่แปลง type ให้ถูก ส่วนการตัดหรือ flag เป็นหน้าที่ของ validate/silver เพราะถ้าตัดผิดตั้งแต่ bronze จะกู้คืนไม่ได้โดยไม่กลับไปอ่าน CSV

**2. แก้ header ที่สลับกันตอนอ่าน**
ไฟล์ดิบเขียน header เป็น `event_time, event_id` แต่ค่าจริงคือ `id (I637...)` กับ `เวลา` จึงอ่านด้วยชื่อคอลัมน์ที่สลับแล้ว ควบคุมด้วย `itic.swap_event_time_and_id: true` ใน config ถ้า iTIC แก้ไฟล์ในอนาคตก็แค่ปิดค่านี้

**3. ตรวจ header ก่อนทำอะไรทั้งนั้น (Schema gate)**
ถ้า header ไม่ตรงกับ `itic.expected_columns` จะ raise `SchemaError` แล้ว DAG หยุดทันที ข้อมูลผิดรูปแบบจะไม่หลุดเข้า bronze

**4. Checksum manifest เพื่อให้ raw เป็น read-only จริง**
ingest ครั้งแรกจะบันทึก SHA-256 ของไฟล์ไว้ที่ `data/bronze/_manifest/itic/date=YYYY-MM-DD.json` ถ้ารันซ้ำแล้ว checksum ไม่ตรง จะ raise `RawFileChangedError` แทนที่จะทับข้อมูลเงียบ ๆ (proposal: "raw immutable storage" และ "data snapshot checksum")

**5. Lineage columns**
ทุกแถวใน bronze มี `_source_file`, `_source_sha256`, `_ingested_at` ใช้ตอบได้ว่าแถวนี้มาจากไฟล์ไหน ฉบับไหน และ ingest เมื่อไร

**6. Idempotent + atomic write**
เขียนไปที่ `part.parquet.tmp` ก่อน แล้วค่อย rename ทับ `part.parquet` รันซ้ำวันเดิมกี่ครั้งก็ได้ผลเท่าเดิม ถ้า task พังกลางทางก็ไม่ทิ้งไฟล์ที่เขียนไม่ครบไว้

**7. Profile ทุกวัน**
`to_bronze` นับสถิติคุณภาพ (แถว, snapshot, แถวซ้ำ, ค่าผิดช่วง ฯลฯ) แล้วเก็บไว้ที่ `data/bronze/_profile/itic/date=YYYY-MM-DD.json` สัปดาห์ที่ 3 จะใช้ไฟล์เหล่านี้สร้าง Data Quality Report (D2)

**8. DAG บาง, logic อยู่ใน `src/`**
DAG แค่ต่อ task เข้าด้วยกัน (`register_raw → to_bronze → log_profile`) โค้ดจริงอยู่ใน `src/` ทำให้เทสด้วย pytest ได้โดยไม่ต้องเปิด Airflow และรันด้วยมือได้ผ่าน CLI

**9. ใช้ backfill แทน catchup**
ข้อมูลเป็นอดีต (2022) จึงตั้ง `catchup=False` แล้วเติมข้อมูลด้วย `airflow backfill create` ซึ่งสั่งช่วงวันที่ได้ชัดเจนกว่า และใช้สาธิตตอนนำเสนอได้ นอกจากนี้จำกัด `max_active_runs=2` เพราะแต่ละ run ใช้ RAM ประมาณ 1 วันของข้อมูล

---

## 3. วิธีรัน

### บนเครื่อง (ไม่ต้องใช้ Airflow)

```powershell
uv sync                                              # ครั้งแรก หรือหลัง pull
uv run pytest                                        # 6 tests
uv run python -m bkk_traffic.ingest.itic 2022-06-01              # 1 วัน
uv run python -m bkk_traffic.ingest.itic 2022-06-01 2022-09-30   # ทั้งช่วง (~8–10 นาที)
```

### ผ่าน Airflow (Docker)

```powershell
docker compose --env-file .env.airflow build          # ครั้งแรก หรือเมื่อแก้ requirements-airflow.txt
docker compose --env-file .env.airflow up airflow-init
docker compose --env-file .env.airflow up -d

# ทดสอบ 1 วัน โดยไม่ต้องรอ scheduler
docker compose exec airflow-scheduler airflow dags test bkk_itic_daily 2022-06-01

# เติมข้อมูลครบ 122 วัน
docker compose exec airflow-scheduler airflow backfill create --dag-id bkk_itic_daily --from-date 2022-06-01 --to-date 2022-09-30
```

ดูความคืบหน้าได้ที่ <http://localhost:8080> → DAG `bkk_itic_daily` → Grid

### ผลที่ได้

```
data/bronze/itic/date=2022-06-01/part.parquet        ข้อมูล (~17 MB/วัน)
data/bronze/_manifest/itic/date=2022-06-01.json      checksum ของไฟล์ raw
data/bronze/_profile/itic/date=2022-06-01.json       สถิติคุณภาพของวันนั้น
```

---

## 4. ผลการทดสอบ

- `pytest`: ผ่าน 7/7 ข้อ ได้แก่ สลับ header กลับถูกต้อง, profile แปลงเป็น JSON ได้, รันซ้ำได้ผลเท่าเดิม, ปฏิเสธไฟล์ raw ที่ถูกแก้, ปฏิเสธ header ผิด, วันที่ไม่มีไฟล์, checksum ใน manifest ถูกต้อง
- รันผ่าน CLI กับข้อมูลจริง 2 วัน (1–2 มิ.ย.) ใช้เวลาประมาณ 4 วินาทีต่อวัน และ profile ตรงกับตัวเลขตอน EDA (วันที่ 1 มิ.ย. มี 1,574,066 แถว, 130 snapshot, 6,371 segment)
- **Airflow 3.1.0 (Docker):** โหลด DAG ได้โดยไม่มี import error และ `airflow dags test bkk_itic_daily 2022-06-03` ผ่านครบ 3 task (1,740,076 แถว, 144 snapshot, ประมาณ 14 วินาที)
- **บั๊กที่เจอตอนรันใน Airflow:** รอบแรก task `to_bronze` ล้ม เพราะ profile มีค่า `pandas.Timestamp` ซึ่ง Airflow แปลงเป็น XCom (JSON) ไม่ได้ แก้แล้วด้วยการแปลงทุกค่าเป็นชนิดพื้นฐานของ Python ก่อน return (`_plain()` ใน `itic.py`) และเพิ่ม test `test_profile_is_json_serializable` กันไม่ให้เกิดซ้ำ **บทเรียน:** ทุกฟังก์ชันที่ DAG เรียกต้อง return ค่าที่แปลงเป็น JSON ได้

---

## 5. งานถัดไป

**สัปดาห์ 2 ที่เหลือ**
- [ ] รัน backfill ให้ครบ 122 วัน
- [ ] `ingest/weather.py` ดึงจาก Open-Meteo API ตรง ๆ แล้วสร้าง DAG `bkk_weather`
- [ ] `ingest/traffy.py` ดึง JSON ดิบจาก GitHub แล้วสร้าง DAG `bkk_traffy`
- [ ] `ingest/reference.py` สำหรับ Location Table, เขต และปฏิทิน แล้วสร้าง DAG `bkk_reference`

**สัปดาห์ 3**
- [ ] task `validate`: pandera contract + SQL checks จาก profile → `quality_log` และ quarantine
- [ ] `transform/itic_15min.py` (ย้ายจาก `02b`) + unit test ของการถ่วงน้ำหนัก → `data/silver/`
- [ ] `docs/data_contract.md`

**เรื่องที่ทีมต้องตัดสินใจ** (รายละเอียดอยู่ในแผน DE)
1. ปฏิทินวันหยุด: BOT (5 วัน) หรือราชการ (7 วัน)
2. target: ratio ช่วงเดียวที่ t+60 หรือค่าเฉลี่ย 3 ช่วงรอบ t+60
3. ข้อมูล Traffic Incidents ของ iTIC ยังไม่มี

---

## 6. คำถามที่อาจารย์อาจถาม (เตรียมคำตอบ)

| คำถาม | คำตอบสั้น |
|---|---|
| ทำไมไม่แบ่ง 15 นาทีตรง ๆ | ช่วง :15 กับ :45 จะได้แค่ 1 snapshot ทำให้ noise ไม่เท่ากัน |
| การถ่วงน้ำหนักทำให้เกิด leakage ไหม | ไม่ snapshot ที่ใช้ทุกตัวออกก่อนสิ้นสุดช่วง และใช้ค่าได้หลัง `available_time` เท่านั้น |
| ถ้าเปลี่ยนเป็น 30 นาทีจะเกิดอะไรขึ้น | noise ลดลง (ใช้ 3 snapshot) แต่จับการเริ่มติดได้ช้าลง และ horizon 60 นาทีจะเหลือแค่ 2 step |
| ทำไม bronze ไม่ลบแถวซ้ำเลย | bronze ต้องเหมือน raw ที่สุด การลบเป็นการตัดสินใจทางธุรกิจ จึงทำใน silver ที่ตรวจสอบย้อนหลังได้ |
| ถ้ามีคนแก้ไฟล์ raw จะเกิดอะไรขึ้น | checksum ไม่ตรงกับ manifest แล้ว DAG จะหยุดด้วย `RawFileChangedError` |
| ทำไมใช้ Airflow ไม่ใช้ script ธรรมดา | ได้ retry อัตโนมัติ, รันทีละวันขนานกันได้, backfill ช่วงวันที่ได้ และเห็นสถานะของแต่ละวันใน UI |
| ทำไม `max_active_runs=2` | แต่ละ run โหลดข้อมูล 1 วัน (~1.6 ล้านแถว) เข้า DuckDB ถ้ารันพร้อมกันมากเกินไป container ที่ RAM จำกัดจะ out of memory |
