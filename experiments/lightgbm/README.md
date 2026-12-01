# LightGBM (proposal B2)

LightGBM regression บน `y_ratio` early stopping บน val sample (metric L1)
ไม่ต้อง scale / เติมค่าว่าง: LightGBM จัดการ NaN และ category (`road_class`, ประเภทจุด) เอง

```powershell
uv run python experiments/lightgbm/train.py                          # train 2M แถว, ~15-25 นาที
uv run python experiments/lightgbm/train.py --train-rows 4000000     # ข้อมูลมากขึ้น (RAM เพิ่ม)
uv run python experiments/lightgbm/train.py --objective binary       # classifier บน y_congested
uv run python experiments/lightgbm/train.py --drop-groups rain --tag ablation-no-rain   # ablation (H2)
```

| ตัวเลือก | ค่าเริ่มต้น |
|---|---|
| `--objective` | `regression` (หรือ `regression_l1`, `huber`, `binary`) |
| `--learning-rate` / `--num-leaves` / `--min-data-in-leaf` | 0.05 / 127 / 200 |
| `--feature-fraction` / `--bagging-fraction` / `--lambda-l2` | 0.8 / 0.8 / 1.0 |
| `--rounds` / `--early-stop` | 3000 / 100 |

`lightgbm_explain.csv` = feature importance (gain และจำนวน split) · SHAP ทำแยกทีหลัง
