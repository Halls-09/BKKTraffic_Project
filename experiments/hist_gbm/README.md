# HistGradientBoosting (scikit-learn)

Gradient boosting อีกตัว ไว้เช็คว่าผลของ LightGBM ไม่ได้ขึ้นกับเครื่องมือ
จัดการ NaN และ category เอง; early stopping ใช้ 10% ของ train (ของ sklearn เอง)

```powershell
uv run python experiments/hist_gbm/train.py                     # train 2M แถว
uv run python experiments/hist_gbm/train.py --loss absolute_error
```

ตัวเลือก: `--learning-rate 0.1`, `--max-iter 1000`, `--max-leaf-nodes 127`, `--min-samples-leaf 200`, `--l2 1.0`
