# RetinaInsight Model Comparison Report

This report summarizes measured validation performance across transfer learning architectures evaluated on the stratified APTOS 2019 validation split ($N = 540$).

## Validation Benchmark Summary

| architecture   | split      |   num_samples |   accuracy |   quadratic_weighted_kappa |   macro_f1 |   weighted_f1 |   macro_precision |   macro_recall |   roc_auc_macro |   epochs_completed |   training_time_seconds |   inference_latency_ms_per_sample |
|:---------------|:-----------|--------------:|-----------:|---------------------------:|-----------:|--------------:|------------------:|---------------:|----------------:|-------------------:|------------------------:|----------------------------------:|
| mobilenetv2    | validation |           540 |     0.8019 |                     0.8557 |     0.6319 |        0.8022 |            0.6342 |         0.6345 |          0.9314 |                 15 |                  598.86 |                             17.18 |

## Validation Leader

- **Top Evaluated Architecture (Validation):** `mobilenetv2`
- **Quadratic Weighted Kappa (QWK):** 0.8557
- **Macro F1-Score:** 0.6319
- **Accuracy:** 0.8019
- **Macro ROC-AUC:** 0.9314

## Pending Architectures

The following supported architectures have not yet been trained and evaluated:

- `efficientnetb0` — run `python -m src.training.train --architecture efficientnetb0`
- `resnet50` — run `python -m src.training.train --architecture resnet50`
