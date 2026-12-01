# Hypotheses H1–H5

Research question: เราพยากรณ์ได้หรือไม่ว่าถนนช่วงใดในกรุงเทพฯ จะรถติดในอีก 1 ชั่วโมงข้างหน้า และปัจจัยใดมีผลต่อการเกิดรถติดมากที่สุด

| โฟลเดอร์ | Hypothesis | (P) พยากรณ์ | (E) อธิบาย | เวลาโดยประมาณ |
|---|---|---|---|---|
| [H0_noise_ceiling/](H0_noise_ceiling/) | (อ้างอิง) ป้ายแกว่งแค่ไหน และถ้ารู้สภาพจริง 15 นาทีก่อนเวลาเป้าหมาย ทายได้ F1 เท่าไร | เพดานอ้างอิงเทียบ B0 / B1 / M6 | - | 5–10 นาที |
| [H1_feature_value/](H1_feature_value/) | ข้อมูลหลายแหล่ง > สภาพปัจจุบัน / ค่าเฉลี่ยในอดีต | บันได M1–M6 x 3 seed + leave-one-group-out | - | 60–90 นาที |
| [H1b_model_improvement/](H1b_model_improvement/) | (ต่อจาก H1) MAE ของทุกโมเดล + ลองปรับโมเดล 5 วิธี เลือกบน val แล้ววัด test ครั้งเดียวด้วยเกณฑ์ H1 เดิม | MAE (guardrail ตาม proposal 9.2) + F1 / recall_onset vs B1 | - | 40–60 นาที |
| [H2_rain/](H2_rain/) | ผลของฝน และฝนช่วยพยากรณ์ตอนฝนตกมากกว่าไหม | DiD ของ F1 (ฝน vs แห้ง), oracle rain, SHAP | FE regression แบบ dose–response | 25–35 นาที |
| [H3_neighbours_onset/](H3_neighbours_onset/) | ถนนข้างหน้าช่วยจับ "เริ่มติดใหม่" ได้ก่อนไหม | recall_onset + PR-AUC, placebo ไม่มีถนนข้างหน้า | event study รอบเวลาเริ่มติด | 15–25 นาที |
| [H4_flood_districts/](H4_flood_districts/) | เขตน้ำท่วมบ่อย (Traffy) ช้าลงตอนฝนตกมากกว่าไหม | - | FE interaction, two-step + permutation | 10–20 นาที |
| [H5_calendar/](H5_calendar/) | payday / เย็นวันศุกร์ / วันหยุด ทำให้เย็นติดกว่าปกติไหม | ablation แยกตามประเภทวัน (หลักฐานเสริม) | residual รายวัน + permutation | 5–10 นาที |

## ลำดับการรัน

1. **H1 ก่อน** เพราะ H2 (ส่วน B), H3 (ส่วน A), H5 (ส่วน B) อ่าน `H1_feature_value/outputs/<ล่าสุด>/test_predictions.parquet`
2. H0, H1b และ H2–H5 รันลำดับไหนก็ได้ ทีละ notebook (แต่ละตัวใช้ RAM 3–8 GB)
3. ทุก notebook มี `SMOKE = True` ไว้เช็คว่ารันผ่าน (ใช้ข้อมูลน้อย, ผลไม่มีความหมาย, outputs ลงท้าย `-smoke` และ H2–H5 จะไม่อ่าน H1 แบบ smoke ถ้าไม่ได้ตั้ง SMOKE เอง)

```powershell
uv run jupyter lab experiments/hypotheses
```

เวลาในตารางเป็นค่าประมาณจากขนาดข้อมูล ยังไม่ได้วัดจริง

## สิ่งที่ใช้ร่วมกัน ([hyp_common.py](hyp_common.py))

- **โหลด gold** ด้วย hash sample แบบเดียวกับ `bkk_traffic.models.dataset` และเพิ่ม feature 2 ชุดที่ gold ยังไม่มี:
  `traffy_hourly` (รายงาน Traffy ของเขตใน 1/3/6 ชม. ที่ `available_time <= issue_time`) และ `rain_target_oracle` (ฝนช่วง target, ใช้เฉพาะ H2 ส่วน C)
- **โมเดล** = `LightGBMModel` จาก `experiments/lightgbm/train.py` (ค่าเริ่มต้นเดิม), threshold เลือกบน val เต็ม (max F1)
- **Paired day-block bootstrap** (`DayBoot`): สุ่มวันของ test แบบใส่คืน ทุกโมเดลใช้ชุดสุ่มเดียวกัน จึงเทียบกันแบบ paired ได้
- **FE regression** (`fe_ols`): within transformation (หลาย FE ใช้ alternating projections) + CR1 cluster SE, p-value จาก t(G−1)
- **Holm correction** สำหรับการทดสอบหลายตัวใน hypothesis เดียวกัน

## เหตุผลของค่าที่เลือก

| ค่า | เหตุผล |
|---|---|
| LightGBM regression สำหรับ ablation | โมเดลหลักของ proposal (B2), รับ NaN ได้, ใช้ `pred_contrib` (SHAP) ได้ |
| train 2M / tune 300k | เท่ากับ `experiments/lightgbm` ผลจึงเทียบกับ `compare.py` ได้ |
| 3 seed ในบันได, 1 seed ใน LOGO | วัดว่าโมเดลแกว่งตาม seed แค่ไหน แต่ไม่ให้ LOGO 9 รุ่นใช้เวลาเพิ่มเป็น 3 เท่า |
| bootstrap ทีละวัน | แถวในวันเดียวกันสัมพันธ์กันสูงมาก ถ้า bootstrap ทีละแถว CI จะแคบเกินจริง |
| สุ่ม segment (ไม่ใช่แถว) ใน (E) | FE ต่อ segment ต้องใช้ time series ของ segment ครบ |
| ratio cap 1.5 ใน (E) | ความเร็วที่เป็นไปไม่ได้ไม่กี่ค่าไม่ควรดึง OLS (config flag ที่ 1.2) |
| H5 หน่วยวิเคราะห์ = วัน | flag ปฏิทินแปรผันระดับวัน มีแค่ 122 วัน และ payday 12 วัน จึงทดสอบด้วย permutation ระดับวัน |
| H4 cluster ตามเขต + permutation ภายในโซนฝน | flood density แปรผันระดับเขต (50 เขต) และฝนวัดได้แค่ 3 โซน |
