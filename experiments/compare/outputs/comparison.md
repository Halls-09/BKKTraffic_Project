# Model comparison (test split, target 06:00-22:00)

| model | family | val_f1 | test_f1 | test_precision | test_recall | test_recall_onset | test_mae | test_f1_peak | test_f1_rain | threshold | train_rows | beats_B1_f1 | beats_B1_onset | H1_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic | linear | 0.6438 | 0.6295 | 0.5379 | 0.7587 | 0.6165 |  | 0.6739 | 0.6577 | 0.2716 | 500000 | True | False | False |
| lightgbm | tree | 0.645 | 0.6288 | 0.54 | 0.7526 | 0.6115 | 0.1519 | 0.6736 | 0.6558 | 0.6045 | 2000000 | True | False | False |
| random_forest | tree | 0.6425 | 0.6277 | 0.5412 | 0.7472 | 0.5951 | 0.1528 | 0.6733 | 0.6581 | 0.6056 | 300000 | True | False | False |
| ridge | linear | 0.6414 | 0.626 | 0.5339 | 0.7567 | 0.6296 | 0.153 | 0.6711 | 0.6541 | 0.605 | 500000 | True | True | True |
| hist_gbm | tree | 0.6414 | 0.6258 | 0.5368 | 0.7502 | 0.6124 | 0.1525 | 0.6712 | 0.6529 | 0.6043 | 2000000 | True | False | False |
| mlp | neural | 0.6378 | 0.6243 | 0.5373 | 0.745 | 0.5966 | 0.1536 | 0.6706 | 0.6531 | 0.6081 | 1000000 | True | False | False |
| B1_hist | baseline | 0.6331 | 0.618 | 0.5333 | 0.7347 | 0.6234 | 0.1556 | 0.6653 | 0.6483 | 0.6093 | 200000 |  |  |  |
| B0_persistence | baseline | 0.5461 | 0.5364 | 0.4562 | 0.6509 | 0.3047 | 0.2177 | 0.5868 | 0.5763 | 0.59 | 200000 |  |  |  |

threshold: ratio models = congested when predicted ratio < threshold; classifiers = when P(ติด) >= threshold. Chosen on validation (max F1).
