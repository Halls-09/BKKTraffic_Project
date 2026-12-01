# 04 · เทรนหลายโมเดลใน notebook เดียว

[04_train_models.ipynb](04_train_models.ipynb) เทรนและเทียบ 9 โมเดลบน `data/gold/itic_features`:
`B0_persistence`, `B1_hist`, `ridge`, `logistic`, `lightgbm`, `lightgbm_binary`, `hist_gbm`, `random_forest`, `mlp`

ใช้คลาสโมเดลจาก `experiments/<model>/train.py` และ `bkk_traffic.models` (dataset / preprocess / evaluate) ตัวเดียวกับสคริปต์
ผลจึงเทียบกับ `compare.py` ได้ ต่างกันที่ notebook **โหลด train ครั้งเดียว** (2M แถว) แล้วสุ่มย่อยให้แต่ละโมเดลตามขนาดเริ่มต้นของสคริปต์

## วิธีรัน

```powershell
uv run jupyter lab experiments/04_train_models/04_train_models.ipynb
```

1. ตั้ง `SMOKE = True` ใน cell CONFIG แล้ว Run All เพื่อเช็คว่ารันผ่าน (~1–2 นาที, ไม่บันทึก MLflow / model)
2. เปลี่ยนเป็น `SMOKE = False` แล้ว Run All (~60–90 นาที, RAM สูงสุด ~6–8 GB)
   ถ้า RAM ไม่พอ ลด `TRAIN_ROWS` หรือเอา `random_forest` / `mlp` ออกจาก `MODELS`

## ผลลัพธ์

`outputs/<YYYYMMDD-HHMMSS>/` ไฟล์เหมือน `runner.py` (`summary.csv`, `<model>_metrics.json`, `<model>_test_by_hour.csv`,
`<model>_explain.csv`, `meta.json`) และเพิ่ม `models/*.joblib` (`SAVE_MODELS`), `test_predictions.parquet` (`SAVE_TEST_PREDICTIONS`)
ถ้า `USE_MLFLOW = True` จะบันทึกลง experiment `bkk-models` พร้อม tag `source=notebook-04`
