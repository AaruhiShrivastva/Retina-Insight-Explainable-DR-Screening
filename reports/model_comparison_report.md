# RetinaInsight Model Comparison Report

This report summarizes measured validation performance across transfer learning architectures evaluated on the stratified APTOS 2019 validation split ($N = 540$).

## Validation Benchmark Summary

| architecture   | split      |   num_samples |   accuracy |   quadratic_weighted_kappa |   macro_f1 |   weighted_f1 |   macro_precision |   macro_recall |   roc_auc_macro |   epochs_completed |   training_time_seconds |   inference_latency_ms_per_sample |
|:---------------|:-----------|--------------:|-----------:|---------------------------:|-----------:|--------------:|------------------:|---------------:|----------------:|-------------------:|------------------------:|----------------------------------:|
| resnet50       | validation |           540 |     0.8093 |                     0.8747 |     0.6283 |        0.8027 |            0.6458 |         0.617  |          0.9368 |                 12 |                 1966.09 |                             40.77 |
| mobilenetv2    | validation |           540 |     0.8185 |                     0.8591 |     0.6437 |        0.8072 |            0.6888 |         0.6303 |          0.9377 |                 15 |                  629.53 |                             16.21 |
| efficientnetb0 | validation |           540 |     0.8148 |                     0.8518 |     0.6704 |        0.8182 |            0.6727 |         0.6879 |          0.9421 |                 14 |                  915.15 |                             27.8  |

## Validation Leader

- **Top Evaluated Architecture (Validation):** `resnet50`
- **Quadratic Weighted Kappa (QWK):** 0.8747
- **Macro F1-Score:** 0.6283
- **Accuracy:** 0.8093
- **Macro ROC-AUC:** 0.9368

## Final Untouched Test Split Evaluation

- **Selected Architecture:** `resnet50`
- **Test Samples:** 539
- **Accuracy:** 0.8015
- **Quadratic Weighted Kappa (QWK):** 0.8588
- **Macro F1-Score:** 0.6303
- **Weighted F1-Score:** 0.7943
- **Macro ROC-AUC:** 0.919
