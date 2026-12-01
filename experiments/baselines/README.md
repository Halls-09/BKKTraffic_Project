# Baselines: B0 persistence, B1 historical average

| โมเดล | ทายว่าอีก 1 ชม. ratio = |
|---|---|
| `B0_persistence` | ratio ตอนนี้ (`ratio_lag0`; ถ้าว่างใช้ `last_ratio` → `hist_ratio` → ค่าเฉลี่ย train) |
| `B1_hist` | ค่าเฉลี่ยในอดีตของ segment × ช่วง 15 นาที × ประเภทวัน (`hist_ratio`, จาก train เท่านั้น) |

ไม่มีการเรียนรู้ ใช้เป็นเกณฑ์ที่โมเดลอื่นต้องชนะ (H1 เทียบกับ B1)

```powershell
uv run python experiments/baselines/train.py
```
