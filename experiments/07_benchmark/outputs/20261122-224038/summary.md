# 07 · Benchmark: ทุกโมเดลเทียบ baseline

run `20261122-224038` · test 3,339,280 แถว (24 วัน) · ตัวเลขหลัก target 06:00–22:00 · baseline อ้างอิง = B2 historical profile · threshold ทุกตัวจาก valid / CV

## Leaderboard

| model | kind | pr_auc | lift | d_pr_auc_vs_B2 | roc_auc | f1 | precision | recall | onset_pr_auc | onset_recall | p_at_50 | brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 LGBM+XGB ensemble | model | 0.6827 | 2.3171 | 0.0360 | 0.8293 | 0.6363 | 0.5559 | 0.7440 | 0.5396 | 0.5820 | 0.8546 | 0.1463 |
| v1 LightGBM (oof hist) | model | 0.6714 | 2.2786 | 0.0246 | 0.8235 | 0.6297 | 0.5418 | 0.7517 | 0.5219 | 0.5888 | 0.8426 | 0.1488 |
| 06 LightGBM (hist oof) | model | 0.6700 | 2.2738 | 0.0232 | 0.8226 | 0.6295 | 0.5478 | 0.7400 | 0.5203 | 0.5718 | 0.8404 | 0.1492 |
| 06 LightGBM (hist raw) | model | 0.6599 | 2.2395 | 0.0131 | 0.8154 | 0.6241 | 0.5586 | 0.7072 | 0.5114 | 0.5443 | 0.8222 | 0.1516 |
| B3 logistic regression | model | 0.6580 | 2.2331 | 0.0112 | 0.8144 | 0.6210 | 0.5335 | 0.7429 | 0.5108 | 0.5944 | 0.8259 | 0.1545 |
| 06 logistic now+hist (raw) | model | 0.6567 | 2.2287 | 0.0099 | 0.8125 | 0.6199 | 0.5399 | 0.7277 | 0.5095 | 0.5789 | 0.8301 | 0.1556 |
| 06 logistic now+hist (oof) | model | 0.6527 | 2.2150 | 0.0059 | 0.8100 | 0.6182 | 0.5389 | 0.7249 | 0.4978 | 0.5483 | 0.8240 | 0.1545 |
| B2 historical profile | baseline | 0.6468 | 2.1951 | 0.0000 | 0.8065 | 0.6154 | 0.5411 | 0.7131 | 0.5036 | 0.5880 | 0.8153 | 0.1552 |
| B1c persistence (1-ratio) | baseline | 0.4950 | 1.6800 | -0.1518 | 0.6988 | 0.5291 | 0.4483 | 0.6453 | 0.2708 | 0.2831 | 0.5912 |  |
| B1 persistence | baseline | 0.4027 | 1.3669 | -0.2440 | 0.6507 | 0.5069 | 0.5086 | 0.5052 | 0.2061 | 0.0000 | 0.5160 |  |
| B0 prior (random) | baseline | 0.2946 | 1.0000 | -0.3521 | 0.5000 | 0.4552 | 0.2946 | 1.0000 | 0.2061 | 1.0000 | 0.4067 | 0.2121 |

## ส่วนต่าง PR-AUC จาก B2 (bootstrap ทีละวัน)

| model | mean_delta | ci_low | ci_high | days_won | n_days | significant |
|---|---|---|---|---|---|---|
| v2 LGBM+XGB ensemble | 0.0328 | 0.0280 | 0.0379 | 24 | 24 | better |
| v1 LightGBM (oof hist) | 0.0222 | 0.0167 | 0.0282 | 24 | 24 | better |
| 06 LightGBM (hist oof) | 0.0207 | 0.0153 | 0.0264 | 24 | 24 | better |
| 06 LightGBM (hist raw) | 0.0108 | 0.0082 | 0.0135 | 24 | 24 | better |
| 06 logistic now+hist (raw) | 0.0095 | 0.0079 | 0.0113 | 24 | 24 | better |
| B3 logistic regression | 0.0094 | 0.0076 | 0.0114 | 24 | 24 | better |
| 06 logistic now+hist (oof) | 0.0054 | 0.0013 | 0.0099 | 15 | 24 | better |
| B1c persistence (1-ratio) | -0.1544 | -0.1657 | -0.1427 | 0 | 24 | worse |
| B1 persistence | -0.2427 | -0.2533 | -0.2321 | 0 | 24 | worse |
| B0 prior (random) | -0.3456 | -0.3563 | -0.3343 | 0 | 24 | worse |

## ทุกชั่วโมง (เทียบกับ notebooks 04 / 06)

| model | pr_auc | roc_auc | f1 | onset_pr_auc | p_at_50 |
|---|---|---|---|---|---|
| v2 LGBM+XGB ensemble | 0.6672 | 0.8428 | 0.6234 | 0.5193 | 0.6487 |
| v1 LightGBM (oof hist) | 0.6561 | 0.8378 | 0.6169 | 0.5024 | 0.6367 |
| 06 LightGBM (hist oof) | 0.6546 | 0.8369 | 0.6166 | 0.5008 | 0.6351 |
| 06 LightGBM (hist raw) | 0.6437 | 0.8294 | 0.6104 | 0.4909 | 0.6208 |
| B3 logistic regression | 0.6420 | 0.8289 | 0.6079 | 0.4903 | 0.6214 |
| 06 logistic now+hist (raw) | 0.6405 | 0.8268 | 0.6065 | 0.4888 | 0.6252 |
| 06 logistic now+hist (oof) | 0.6367 | 0.8242 | 0.6048 | 0.4777 | 0.6186 |
| B2 historical profile | 0.6300 | 0.8208 | 0.6018 | 0.4825 | 0.6144 |
| B1c persistence (1-ratio) | 0.4691 | 0.7138 | 0.5083 | 0.2465 | 0.4397 |
| B1 persistence | 0.3703 | 0.6573 | 0.4899 | 0.1752 | 0.3842 |
| B0 prior (random) | 0.2557 | 0.5000 | 0.4073 | 0.1752 | 0.2814 |

## สรุป

- โมเดลที่ดีที่สุด: **v2 LGBM+XGB ensemble** PR-AUC 0.683 (2.3 เท่าของการสุ่ม), ดีกว่า B2 +0.036 (CI +0.028 ถึง +0.038, ชนะ 24/24 วัน)
- โมเดลที่ดีกว่า B2 อย่างมีนัยสำคัญ: B3 logistic regression, 06 logistic now+hist (raw), 06 LightGBM (hist raw), 06 logistic now+hist (oof), 06 LightGBM (hist oof), v1 LightGBM (oof hist), v2 LGBM+XGB ensemble
- แย่กว่า B2 อย่างมีนัยสำคัญ: B0 prior (random), B1 persistence, B1c persistence (1-ratio)
