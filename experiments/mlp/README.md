# MLP (neural network)

`MLPRegressor` ของ scikit-learn บน `y_ratio` ใช้ preprocess ร่วมแบบ scale; early stopping บน 10% ของ train
ใช้ CPU เท่านั้น จึงจำกัดขนาด train ไว้ที่ 1M แถว

```powershell
uv run python experiments/mlp/train.py
uv run python experiments/mlp/train.py --hidden 256,128,64 --max-iter 60
```

ตัวเลือก: `--hidden 128,64`, `--alpha 1e-4`, `--learning-rate 1e-3`, `--batch-size 2048`, `--max-iter 40` (epoch)
