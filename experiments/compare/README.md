# Compare: รวมผลทุกโมเดล + ตรวจ H1

อ่าน run ล่าสุดของแต่ละโมเดลจาก `experiments/<model>/outputs/` (เฉพาะ run เต็ม ไม่มี `--max-eval-days` และไม่มี `--tag`)
แล้วเขียนตารางเรียงตาม test F1

```powershell
uv run python experiments/compare/compare.py
uv run python experiments/compare/compare.py --include-tagged    # รวม run ablation ด้วย
```

ผลลัพธ์: `outputs/comparison.csv` และ `outputs/comparison.md`

คอลัมน์ `H1_pass` = ชนะ `B1_hist` บน test ทั้ง F1 และ recall เริ่มติดใหม่ (ต้องรัน baselines ก่อน)
