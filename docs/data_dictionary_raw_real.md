# Data Dictionary — `data/raw/real`

เอกสารอธิบายชุดข้อมูลดิบทั้งหมดใน `data/raw/real/` : โครงสร้างไฟล์ จำนวนข้อมูล หน่วย และความหมายของแต่ละคอลัมน์

> ตัวเลขทั้งหมดได้จากการ profile ข้อมูลจริงด้วย DuckDB (พ.ย. 2026)
> สัญลักษณ์: ✅ ควรใช้ · ⚪ ใช้ประกอบ / อ้างอิง · ❌ ไม่มีประโยชน์ (ว่างทั้งหมด หรือค่าคงที่)

---

## ภาพรวม

| โฟลเดอร์ | เนื้อหา | ไฟล์ | ขนาด | จำนวนแถว | ช่วงเวลา |
|---|---|---|---|---|---|
| `iTIC_Historical_Traffic/` | สภาพจราจรรายช่วงถนน ทุก 10 นาที | 122 | ~35 GB | 202,216,745 | 2022-06-01 → 2022-09-30 |
| `iTIC_Location_Table/` | ตารางตำแหน่ง TMC (พิกัด/ถนน/ทางแยก) | 24 | ~11 MB | 23,239 จุด (ทั้งประเทศ) | — |
| `Bkk_districts/` | ขอบเขต 50 เขตของกรุงเทพฯ | 1 | ~1.4 MB | 50 | valid_on 2022-01-22 |
| `Open-Meteo/` | อากาศรายชั่วโมง 3 จุด | 1 | ~544 KB | 8,784 | 2022-06-01 → 2022-09-30 |
| `Bot_holidays/` | วันหยุดสถาบันการเงิน (ธปท.) | 1 | ~4 KB | 20 | ปี 2022 |

ทุกไฟล์เป็น CSV, UTF-8 **มี BOM** → อ่านด้วย `encoding="utf-8-sig"`

### ความสัมพันธ์ระหว่างชุดข้อมูล

```
iTIC_Historical_Traffic
 ├─ from_loc / to_loc ─────────────► bkk_location_codes.loc_code  (fallback: location_table_en_TMC."LOCATION CODE")
 ├─ adm2_pcode ────────────────────► bkk_districts_adm2.adm2_pcode
 ├─ floor(snapshot_time, 1h) + จุดอากาศที่ใกล้สุด ─► openmeteo_hourly.time / point
 └─ date(snapshot_time) ───────────► holidays_th_2022.date
```

---

## 1. `iTIC_Historical_Traffic/` — ข้อมูลจราจร

### โครงสร้างไฟล์

```
iTIC_Historical_Traffic/
├── 6-jun/  itic_bkk_2022-06-01.csv … itic_bkk_2022-06-30.csv
├── 7-jul/  itic_bkk_2022-07-01.csv … itic_bkk_2022-07-31.csv
├── 8-aug/  itic_bkk_2022-08-01.csv … itic_bkk_2022-08-31.csv
└── 9-sep/  itic_bkk_2022-09-01.csv … itic_bkk_2022-09-30.csv
```

1 ไฟล์ = 1 วัน, ~280–290 MB/ไฟล์ (~1.5–1.7 ล้านแถว)

### จำนวนข้อมูล

| รายการ | จำนวน |
|---|---|
| แถวทั้งหมด | **202,216,745** |
| Snapshot (ทุก 10 นาที) | **16,351** จากที่ควรมี 17,568 (122 วัน × 144) → **ขาด 1,217 (~6.9%)** |
| แถวต่อ snapshot | min 266 · เฉลี่ย 12,367 · max 24,832 |
| ช่วงถนนไม่ซ้ำ (`from_loc`→`to_loc`) | 4,068 |
| รหัส loc ไม่ซ้ำ (from ∪ to) | 4,047 |
| ชื่อถนนไม่ซ้ำ | 966 |
| เขต | 50 (ครบทุกเขต) |
| ค่า null | 0 ทุกคอลัมน์ (แต่ชื่อถนนใน `description` ว่าง 2,930,003 แถว) |

| เดือน | แถว | Snapshot | Snapshot ที่ขาด | วัน |
|---|---|---|---|---|
| 2022-06 | 50,139,120 | 4,067 | 253 | 30 |
| 2022-07 | 50,981,767 | 4,133 | 331 | 31 |
| 2022-08 | 51,990,678 | 4,169 | 295 | 31 |
| 2022-09 | 49,105,180 | 3,982 | 338 | 30 |

### คอลัมน์ (16)

| คอลัมน์ | ชนิด | หน่วย / รูปแบบ | ความหมาย | |
|---|---|---|---|---|
| `snapshot_time` | datetime | `YYYY-MM-DD HH:MM`, ทุก 10 นาที | เวลาที่ระบบเก็บ snapshot — **แกนเวลาหลัก** | ✅ |
| `event_time` ⚠️ | string | เช่น `I637454779923` | **ชื่อหัวสลับ** — ที่จริงคือ *รหัส event*; ไม่ซ้ำกันทุกแถว (ไม่ใช่ ID ที่คงอยู่ข้าม snapshot) | ❌ |
| `event_id` ⚠️ | datetime | `YYYY-MM-DD HH:MM:SS` | **ชื่อหัวสลับ** — ที่จริงคือ *เวลาเกิด event*; ห่างจาก `snapshot_time` −1 ถึง 13 วินาที (median 6 s) | ⚪ |
| `from_loc` | int | TMC location code | จุดเริ่มของช่วงถนน | ✅ |
| `from_offset` | int | **เมตร** (0 – ~10,000) | ระยะจาก `from_loc` ถึงจุดเริ่มของช่วงที่รายงาน | ✅ |
| `from_dir` | category | `positive` / `negative` | ทิศของ offset ตามลำดับจุดใน TMC (POSITIVE/NEGATIVE OFFSET) | ✅ |
| `to_loc` | int | TMC location code | จุดสิ้นสุดของช่วงถนน (82% เป็นจุดติดกัน — รหัสต่างกัน 1) | ✅ |
| `to_offset` | int | **เมตร** (0 – ~10,340) | ระยะจาก `to_loc` ถึงจุดสิ้นสุดของช่วงที่รายงาน | ✅ |
| `to_dir` | category | `positive` / `negative` | ทิศของ offset ฝั่งปลาย | ✅ |
| `event_code` | string | — | ค่าเดียว `A12` ทั้งชุด | ❌ |
| `quant_type` | int | — | ค่าเดียว `51` ทั้งชุด | ❌ |
| `quantity` | int | ระดับ 1 / 2 / 3 | ระดับความติดขัด: 1 = L (คล่อง), 2 = M (ปานกลาง), 3 = H (ติดหนัก) | ✅ target |
| `link_speed` | int | **km/h** (3 – 120) | ความเร็วเฉลี่ยบนช่วงถนน | ✅ target |
| `adm2_pcode` | string | OCHA P-code `TH10xx` | รหัสเขต | ✅ |
| `adm2_name` | string | อังกฤษ | ชื่อเขต | ⚪ |
| `description` | string | `ถนน,L/M/H,จุดเริ่ม,จุดสิ้นสุด` (4 ส่วนเสมอ) | ข้อความอธิบาย; ส่วนที่ 2 ซ้ำกับ `quantity` | ⚪ |

### การกระจายของค่า

**`link_speed` (km/h)** — min 3 · P25 21 · median 32 · mean 35.6 · P75 46 · max 120

**`quantity`**

| ค่า | ระดับ | แถว | สัดส่วน | ความเร็ว min / mean / max (km/h)* |
|---|---|---|---|---|
| 1 | L — คล่อง | 138,634,811 | 68.6% | 14 / 43.8 / 120 |
| 2 | M — ปานกลาง | 25,612,812 | 12.7% | 7 / 27.4 / 57 |
| 3 | H — ติดหนัก | 37,969,122 | 18.8% | 3 / 12.3 / 28 |

\* คำนวณจากวันที่ 2022-06-01

**`from_dir` / `to_dir`**

| from_dir | to_dir | แถว |
|---|---|---|
| negative | positive | 139,938,334 |
| positive | negative | 42,595,016 |
| positive | positive | 18,017,338 |
| negative | negative | 1,666,057 |

**Top 5 เขต (แถว):** Min Buri 10.5M · Khlong Sam Wa 9.0M · Chatuchak 8.7M · Lat Krabang 8.4M · Nong Chok 8.2M

**Top 5 ถนน (แถว):** Phetkasem 4.4M · Phahon Yothin 4.3M · Ramkhamhaeng 3.9M · Ram Inthra 3.6M · Ratchada Phisek 3.5M

### ข้อควรระวัง

1. **หัวคอลัมน์ `event_time` ↔ `event_id` สลับกัน** — ต้อง rename ตอน ingest
2. **Event-based ไม่ใช่ panel** — ช่วงถนนเดียวกันใน 1 snapshot มีได้หลายแถว (เฉลี่ย 6.3, สูงสุด 274) ตาม offset ย่อย; ต้อง aggregate ก่อนถ้าต้องการ 1 ค่า/ถนน/เวลา
3. **Snapshot ขาด ~6.9%** — ต้อง reindex / เติมช่องว่างก่อนทำ time series
4. ถ้า target = `link_speed` **ห้ามใช้ `quantity` หรือ L/M/H ใน `description` เป็น feature** (target leakage)

---

## 2. `iTIC_Location_Table/` — ตารางตำแหน่ง TMC

ตาราง TMC (ISO 14819) ของประเทศไทย: Country ID `227`, Table `19`, Version `3.2` ("FC4 expansion in 8 cities")
ใช้แปลรหัส `from_loc` / `to_loc` เป็นพิกัด ชื่อถนน ประเภทจุด และความเชื่อมโยงของถนน

### Coverage กับข้อมูลจราจร (รหัส loc 4,047 รหัส)

| ตาราง | Match | % |
|---|---|---|
| `bkk_location_codes.csv` | 3,932 | 97.2% |
| `location_table_en_TMC.csv` | 4,022 | 99.4% |
| ไม่พบในตารางใดเลย | 25 | 0.6% |

### 2.1 `bkk_location_codes.csv` — 4,174 แถว (ตารางหลักที่ควรใช้)

จุด TMC เฉพาะกรุงเทพฯ: 961 ถนน, 50 เขต, lat 13.519–13.955, lon 100.333–100.934

| คอลัมน์ | ชนิด | หน่วย | ความหมาย | |
|---|---|---|---|---|
| `loc_code` | int | TMC code | รหัสจุด (unique) — join กับ `from_loc`/`to_loc` | ✅ |
| `adm2_pcode` | string | P-code | เขตที่จุดตั้งอยู่ | ✅ |
| `adm2_name` | string | อังกฤษ | ชื่อเขต | ⚪ |
| `lat` | float | องศา (WGS84) | ละติจูด | ✅ |
| `lon` | float | องศา (WGS84) | ลองจิจูด | ✅ |
| `road_name` | string | — | ชื่อถนน (ว่าง 19 แถว) | ✅ |
| `first_name` | string | — | ชื่อจุด (ซอย / ทางแยก / สถานที่) | ⚪ |
| `second_name` | string | — | ว่างทั้งหมด | ❌ |

### 2.2 `location_table_en_TMC.csv` / `location_table_th_TMC.csv` — 23,239 แถว

ตาราง TMC เต็มทั้งประเทศ (โครงสร้างเหมือนกัน ต่างแค่ภาษาของชื่อ: อังกฤษ / ไทย)
แบ่งตาม class: **P** (จุด) 19,059 · **L** (เส้นทาง) 4,101 · **A** (พื้นที่) 79

| คอลัมน์ | หน่วย / รูปแบบ | ความหมาย | |
|---|---|---|---|
| `LOCATION CODE` | int | รหัสจุด (unique, key) | ✅ |
| `(SUB)TYPE` | `Class+Type.Subtype` เช่น `P1.11` | ประเภทจุด (ดูตารางด้านล่าง) | ✅ |
| `ROAD NUMBER` | int | หมายเลขทางหลวง (เช่น 1 = พหลโยธิน, 3 = สุขุมวิท) | ⚪ |
| `ROAD NAME` | string | ชื่อถนน | ✅ |
| `FIRST NAME` | string | ชื่อจุด / ชื่อต้นทางของถนน | ⚪ |
| `SECOND NAME` | string | ชื่อปลายทางของถนน (เฉพาะ class L) | ⚪ |
| `AREA REFERENCE` | location code | พื้นที่ปกครอง (จังหวัด) ที่สังกัด | ⚪ |
| `LINEAR REFERENCE` | location code | ถนน (class L) ที่จุดนี้อยู่ | ✅ |
| `NEGATIVE OFFSET` | location code | จุดถัดไปบนถนนเดียวกันในทิศลบ | ✅ |
| `POSITIVE OFFSET` | location code | จุดถัดไปบนถนนเดียวกันในทิศบวก | ✅ |
| `LATITUDE` / `LONGITUDE` | องศา (WGS84) | พิกัด (เฉพาะ class P) | ✅ |
| `CC`, `CID`, `VERSION NR`, `TABLE` | — | ค่าคงที่ 2 / 227 / 3.2 / 19 | ❌ |
| `URBAN`, `ISOLATED` | 0/1 | ค่าคงที่ 0 ทุกแถว | ❌ |
| `IN+`, `OUT+`, `IN-`, `OUT-`, `PRESENT+`, `PRESENT-` | 0/1 | ค่าคงที่ 1 ทุกแถว | ❌ |
| `JUNCTION NUMBER`, `INTERSECTION REFS`, `INTERRUPT` | — | ว่างทั้งหมด | ❌ |

**`(SUB)TYPE` ที่พบบ่อย**

| Code | ความหมาย | จำนวน |
|---|---|---|
| `P1.11` | cross-roads (สี่แยก) | 16,568 |
| `L1.3` | 2nd class road | 2,001 |
| `L1.4` | 3rd class road | 1,649 |
| `P1.13` | intermediate node | 425 |
| `L1.2` | 1st class road | 344 |
| `P1.5` | motorway entrance | 336 |
| `P1.4` | motorway exit | 329 |
| `P2.1` | distance marker | 311 |
| `P1.12` | T-junction (สามแยก) | 279 |
| `P3.14` | border/frontier | 162 |
| `P3.16` | toll plaza (ด่านเก็บเงิน) | 140 |
| `P1.8` | roundabout | 134 |

### 2.3 `location_table_ltef_*.csv` — 21 ไฟล์

ตาราง TMC เดียวกันในรูปแบบ normalized (LTEF) — ข้อมูลซ้ำกับ 2.2 **โดยทั่วไปไม่ต้องใช้**

คอลัมน์ร่วม: `CID` = ประเทศ (227) · `TABCD` = ตาราง (19) · `LCD` = location code · `CLASS`/`TCD`/`STCD` = class/type/subtype · `NID`, `N1ID`, `N2ID`, `RNID` = รหัสชื่อ → `NAMES`

| ไฟล์ | แถว | เนื้อหา |
|---|---|---|
| `POINTS` | 19,059 | จุด: `ROA_LCD` (ถนน), `POL_LCD` (จังหวัด), `XCOORD`/`YCOORD` = lon/lat **× 10⁵** (เช่น `+10082404` = 100.82404°) |
| `POFFSETS` | 19,059 | `NEG_OFF_LCD` / `POS_OFF_LCD` = จุดก่อน / ถัดไป |
| `ROADS` | 4,101 | ถนน: `ROADNUMBER`, `RNID`, `N1ID`/`N2ID`, `POL_LCD`, `RDID` |
| `ADMINISTRATIVEAREA` | 79 | พื้นที่ปกครอง (ทวีป / ประเทศ / จังหวัด) |
| `NAMES` | 10,515 | `NID` → `NAME` (ไทย, `LID`=1) |
| `NAMETRANSLATIONS` | 10,515 | `NID` → `NTRANSLATION` (อังกฤษ, `LID`=2) |
| `LOCATIONCODES` | 63,487 | `LCD` + `ALLOCATED` (1 = ใช้แล้ว, 0 = ว่าง) |
| `TYPES` | 25 | `CLASS`+`TCD` → `TDESC` |
| `SUBTYPES` | 31 | `CLASS`+`TCD`+`STCD` → `SDESC` |
| `CLASSES` | 3 | A, L, P |
| `COUNTRIES` | 1 | 227 / F3 / 2 / Thailand |
| `LANGUAGES` | 2 | 1 = Thai, 2 = English |
| `LOCATIONDATASETS` | 1 | version 3.2 |
| `README` | 1 | metadata (iTIC, UTF-8, format 2.1) |
| `SEGMENTS`, `SOFFSETS`, `INTERSECTIONS`, `OTHERAREAS`, `EUROROADNO`, `ERNO_BELONGS_TO_CO`, `SEG_HAS_ERNO`, `SUBTYPETRANSLATION`, `ROAD_NETWORK_LEVEL_TYPES` | 0 | **ว่าง (มีแต่ header)** |

---

## 3. `Bkk_districts/bkk_districts_adm2.csv` — ขอบเขตเขต

50 แถว = 50 เขต, 29 คอลัมน์ · พื้นที่รวม 1,571 ตร.กม. (เล็กสุด 1.41, ใหญ่สุด 237.52 ตร.กม.) · geometry เป็น `POLYGON` ทั้งหมด

| คอลัมน์ | หน่วย / รูปแบบ | ความหมาย | |
|---|---|---|---|
| `adm2_pcode` | `TH1001`–`TH1050` | รหัสเขต — **join key** | ✅ |
| `adm2_name` | อังกฤษ | ชื่อเขต | ✅ |
| `adm2_name1` | ไทย | ชื่อเขต | ✅ |
| `adm2_ref_name` | อังกฤษ | ชื่ออ้างอิง (= `adm2_name`) | ⚪ |
| `area_sqkm` | **ตร.กม.** | พื้นที่เขต | ✅ |
| `center_lat` / `center_lon` | องศา (WGS84) | จุดกึ่งกลางที่ต้นทางกำหนด | ⚪ |
| `centroid_lat` / `centroid_lon` | องศา (WGS84) | centroid ของ polygon | ✅ |
| `geometry_wkt` | WKT `POLYGON`, lon lat | ขอบเขตเขต | ✅ |
| `adm1_name` / `adm1_name1` / `adm1_pcode` | — | ค่าคงที่ Bangkok / กรุงเทพมหานคร / TH10 | ❌ |
| `adm0_name` / `adm0_name1` / `adm0_pcode` | — | ค่าคงที่ Thailand / ประเทศไทย / TH | ❌ |
| `valid_on` | date | ค่าคงที่ 2022-01-22 | ❌ |
| `version` | — | ค่าคงที่ v01 | ❌ |
| `lang` / `lang1` | — | ค่าคงที่ en / th | ❌ |
| `adm*_name2`, `adm*_name3`, `lang2`, `lang3`, `valid_to` | — | ว่างทั้งหมด | ❌ |

---

## 4. `Open-Meteo/openmeteo_hourly_2022-06_09.csv` — สภาพอากาศ

8,784 แถว = **3 จุด × 2,928 ชั่วโมง** (122 วัน × 24) · ครบทุกชั่วโมง · ไม่มี null

| คอลัมน์ | ชนิด | หน่วย | ความหมาย | |
|---|---|---|---|---|
| `point` | string | — | ชื่อจุดวัด | ✅ |
| `latitude` | float | องศา | ละติจูดของ grid cell | ✅ |
| `longitude` | float | องศา | ลองจิจูดของ grid cell | ✅ |
| `time` | datetime | `YYYY-MM-DDTHH:MM`, รายชั่วโมง | เวลา (**ไม่ระบุ timezone** — ต้องตรวจว่าเป็น Asia/Bangkok หรือ GMT) | ✅ |
| `precipitation` | float | **มม.** (ต่อชั่วโมง) | ปริมาณฝน (0 – 14.5, P99 = 6.4) | ✅ |
| `temperature_2m` | float | **°C** | อุณหภูมิอากาศที่ความสูง 2 ม. | ✅ |

| จุด | Lat, Lon | ฝนรวม (มม.) | ชั่วโมงที่ฝนตก | อุณหภูมิ min / mean / max (°C) |
|---|---|---|---|---|
| `central_rattanakosin` | 13.75, 100.50 | 1,076.9 | 1,059 | 23.5 / 27.8 / 36.5 |
| `east_bangkapi_latkrabang` | 13.75, 100.70 | 1,082.2 | 1,124 | 23.2 / 27.8 / 36.1 |
| `north_chatuchak_donmueang` | 13.85, 100.57 | 1,129.1 | 1,083 | 23.0 / 27.6 / 35.8 |

**การใช้งาน:** map แต่ละ loc / เขต ไปยังจุดที่ใกล้สุด แล้ว join ด้วย `floor(snapshot_time, 1 hour)`

---

## 5. `Bot_holidays/holidays_th_2022.csv` — วันหยุด

20 แถว = วันหยุดสถาบันการเงินปี 2022 (ธนาคารแห่งประเทศไทย, พ.ศ. 2565)

| คอลัมน์ | ชนิด | ความหมาย | |
|---|---|---|---|
| `date` | date `YYYY-MM-DD` | วันหยุด | ✅ |
| `holiday_name` | string (อังกฤษ) | ชื่อวันหยุด | ⚪ |
| `weekday` | string | วันในสัปดาห์ (คำนวณจาก `date` ได้) | ⚪ |
| `source` | string | แหล่งที่มา (ค่าคงที่) | ❌ |

**วันหยุดในช่วงข้อมูลจราจร (มิ.ย.–ก.ย.) — 5 วัน**

| วันที่ | วัน | วันหยุด |
|---|---|---|
| 2022-06-03 | ศุกร์ | วันเฉลิมพระชนมพรรษาสมเด็จพระราชินี |
| 2022-07-13 | พุธ | วันอาสาฬหบูชา |
| 2022-07-28 | พฤหัสบดี | วันเฉลิมพระชนมพรรษา ร.10 |
| 2022-07-29 | ศุกร์ | วันหยุดพิเศษ |
| 2022-08-12 | ศุกร์ | วันแม่แห่งชาติ |

**ข้อควรระวัง:** เป็นวันหยุด *ธนาคาร* — ไม่มีวันเข้าพรรษา (2022-07-14) ซึ่งเป็นวันหยุดราชการ อาจต้องเพิ่มเอง

---

## สรุปสิ่งที่ต้องจัดการก่อนใช้งาน

| # | ประเด็น | ชุดข้อมูล |
|---|---|---|
| 1 | Rename `event_time` ↔ `event_id` (หัวคอลัมน์สลับ) | Traffic |
| 2 | ตัดคอลัมน์ค่าคงที่ `event_code`, `quant_type` | Traffic |
| 3 | Aggregate หลายแถวต่อช่วงถนนต่อ snapshot | Traffic |
| 4 | Reindex snapshot ที่ขาด 1,217 ครั้ง (~6.9%) | Traffic |
| 5 | กัน target leakage (`quantity` / L-M-H ↔ `link_speed`) | Traffic |
| 6 | เติม loc ที่ไม่มีใน `bkk_location_codes` (115) จากตาราง TMC เต็ม; เหลือ 25 ที่ไม่พบเลย | Location |
| 7 | ยืนยัน timezone ของ `time` | Open-Meteo |
| 8 | พิจารณาเพิ่มวันหยุดราชการที่ไม่อยู่ในรายการ ธปท. | Holidays |
| 9 | อ่านไฟล์ด้วย `encoding="utf-8-sig"` (มี BOM) | ทุกชุด |
