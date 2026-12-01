# Random forest

Tree แบบ bagging (คนละตระกูลกับ boosting) ต้องใช้ข้อมูลไม่มีค่าว่าง จึงใช้ preprocess ร่วม (ไม่ scale)
ต้นไม้ลึกใช้ RAM มาก ค่าเริ่มต้นจึงใช้ train แค่ 300k แถว

```powershell
uv run python experiments/random_forest/train.py
uv run python experiments/random_forest/train.py --n-estimators 300 --train-rows 500000
```

ตัวเลือก: `--n-estimators 150`, `--max-depth 20`, `--min-samples-leaf 50`, `--max-features 0.33`, `--max-samples 0.5`
`random_forest_explain.csv` = feature importance (impurity)
