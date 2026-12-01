# Linear: Ridge + Logistic

| โมเดล | target | เลือก hyper-parameter บน val sample |
|---|---|---|
| `ridge` | `y_ratio` | `alpha` ที่ MAE ต่ำสุด |
| `logistic` | `y_congested` | `C` ที่ F1 สูงสุด |

Preprocess ([preprocess.py](../../src/bkk_traffic/models/preprocess.py)): ตัดค่าสุดโต่ง → เติมค่าว่าง + คอลัมน์บอกว่าเคยว่าง → standardize;
one-hot ประเภทถนน / จุด, ชั่วโมง, วันในสัปดาห์ และ ชั่วโมง × วันทำงาน

```powershell
uv run python experiments/linear/train.py                       # train 500k แถว, ~10 นาที
uv run python experiments/linear/train.py --models ridge --alphas 1,10,100
```

`ridge_explain.csv` / `logistic_explain.csv` = ค่าสัมประสิทธิ์เรียงตามขนาด (feature ถูก standardize แล้ว จึงเทียบขนาดกันได้)
