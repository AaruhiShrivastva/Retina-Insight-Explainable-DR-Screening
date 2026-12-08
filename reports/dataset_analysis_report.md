# RetinaInsight Dataset Analysis

This report summarizes the supplied, labeled APTOS retinal images using the local validation and analysis workflow. All counts and findings below are computed from the files present in `data/raw/`.

## Dataset overview

The source contains **3,662 labeled records** across 3 supplied partitions and **3,662 image files**. The original partition is retained in the metadata for traceability. The new manifests below are generated from the complete labeled pool.

## Data validation

| check                        |   result |
|:-----------------------------|---------:|
| Original csv records         |     3662 |
| Total image files found      |     3662 |
| Valid readable images        |     3662 |
| Invalid or unreadable images |        0 |
| Missing image files          |        0 |
| Orphan image files           |        0 |
| Exact duplicate groups       |      123 |
| Conflicting duplicate groups |       30 |
| Conflicting duplicate rows   |       62 |
| Validation errors recorded   |        0 |
| Final modelling images       |     3600 |
| Training images              |     2521 |
| Validation images            |      540 |
| Testing images               |      539 |
| Duplicate csv image ids      |        0 |
| Invalid or missing labels    |        0 |

## Diagnosis distribution

Source labels (all records):

|   diagnosis | diagnosis_name   |   image_count |   percentage |
|------------:|:-----------------|--------------:|-------------:|
|           0 | No DR            |          1805 |     49.29    |
|           1 | Mild             |           370 |     10.1038  |
|           2 | Moderate         |           999 |     27.2802  |
|           3 | Severe           |           193 |      5.27034 |
|           4 | Proliferative DR |           295 |      8.05571 |

Clean modelling candidates after unresolved label conflicts are held aside:

|   diagnosis | diagnosis_name   |   image_count |   percentage |
|------------:|:-----------------|--------------:|-------------:|
|           0 | No DR            |          1801 |     50.0278  |
|           1 | Mild             |           360 |     10       |
|           2 | Moderate         |           976 |     27.1111  |
|           3 | Severe           |           180 |      5       |
|           4 | Proliferative DR |           283 |      7.86111 |

The source is imbalanced: grade 0 is the majority category, while grade 3 is the smallest. Preserve the natural distribution during data exploration; consider class-weighted loss or other documented imbalance methods during model development rather than changing this source dataset.

## Image properties

| property          |   minimum |         median |           mean |        maximum |
|:------------------|----------:|---------------:|---------------:|---------------:|
| Width             |       474 | 2144           | 2015.18        | 4288           |
| Height            |       358 | 1536           | 1526.83        | 2848           |
| File size (bytes) |    221737 |    1.93495e+06 |    2.34928e+06 |    7.67429e+06 |
| Aspect ratio      |         1 |    1.333       |    1.284       |    1.506       |

Image formats:

| format   |   count |
|:---------|--------:|
| PNG      |    3662 |

Color modes:

| color_mode   |   count |
|:-------------|--------:|
| RGB          |    3662 |

All valid images are plotted in `image_dimensions.png`, `image_properties.png`, and `sample_images.png`. The class count charts are saved as `class_distribution.png` and `class_distribution_pie.png`.

## Duplicate and label audit

SHA-256 found **123 exact-duplicate groups**. Of these, **30 groups (62 records)** contain the same image bytes with different diagnosis labels; **11 conflicting groups** cross the source partitions. Their original rows and files are preserved in `image_metadata.csv` and `conflicting_duplicate_review.csv`. Since the correct label cannot be established from the image hash, these records are held out of `clean_metadata.csv` and the split manifests pending verification; no label was changed and no source file was deleted.

The remaining 93 exact-duplicate groups with consistent labels are kept together when assigning splits. Hashing only finds byte-identical files; visually identical images with different encoding or metadata may remain undetected.

## Split manifests

| split      |   images |   percentage |
|:-----------|---------:|-------------:|
| train      |     2521 |        70.03 |
| validation |      540 |        15    |
| test       |      539 |        14.97 |

The split procedure uses stratification with `random_state=42` after grouping exact image hashes, so the proportions are approximate by image count. Hash and image-ID overlap checks across the three manifests returned zero. The standard APTOS labels do not include reliable patient identifiers; patient-level separation and patient leakage checks therefore cannot be guaranteed.

## Limits and next steps

The 62 conflicting-label records need a trusted label source or expert adjudication before they can be considered for modelling. Image readability and file metadata do not establish diagnostic correctness. Later preprocessing should document resizing, normalization, and any quality exclusions, while preserving these source files and this audit trail.
