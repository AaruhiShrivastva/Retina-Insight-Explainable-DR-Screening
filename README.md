# RetinaInsight — Transfer Learning for Explainable Diabetic Retinopathy Screening

**Project ID:** SIH26038  
**Domain:** Deep Learning, Medical Computer Vision, Explainable AI (XAI), Healthcare Data Engineering  
**Dataset:** APTOS 2019 Blindness Detection  
**Framework:** TensorFlow 2.21 / Keras 3.15, Streamlit, SQLite  

---

## 1. Project Overview & Problem Statement

Diabetic Retinopathy (DR) is a leading cause of preventable blindness worldwide. Early detection via color fundus photography enables timely clinical intervention, yet manual grading across large screening programs is resource-intensive and requires specialized ophthalmologists.

**RetinaInsight** is an end-to-end, reproducible deep learning screening-support application that classifies retinal fundus images into five clinical severity categories:

| Grade | Clinical Severity | Description |
|:---:|:---|:---|
| **0** | **No DR** | No visible diabetic retinal lesions |
| **1** | **Mild** | Microaneurysms only |
| **2** | **Moderate** | More than microaneurysms, less than severe NPDR |
| **3** | **Severe** | Extensive intraretinal hemorrhages, venous beading, or IRMA |
| **4** | **Proliferative DR** | Neovascularization or vitreous/preretinal hemorrhage |

To combine predictive modeling with interpretability and data engineering, RetinaInsight integrates:
- A verified, duplicate-aware image audit and `tf.data` preprocessing pipeline.
- Controlled two-stage transfer learning across **EfficientNetB0**, **ResNet50**, and **MobileNetV2**.
- Multi-metric clinical validation including **Quadratic Weighted Kappa (QWK)**, Macro/Weighted F1, and One-vs-Rest ROC-AUC.
- **Grad-CAM** visual saliency overlays highlighting influential retinal regions.
- A relational **SQLite** database (`retinainsight.db`) for prediction audit logging and model benchmark persistence.
- A multi-tab **Streamlit** interface for interactive screening, history inspection, analytics, and model comparison.

---

## 2. Repository Structure

```text
Diabetic Retinol Screening/
├── app/
│   └── app.py                          # Multi-tab Streamlit screening & analytics application
├── configs/
│   ├── __init__.py
│   └── training_config.py              # Centralized paths, hyperparameters, seeds, and constants
├── data/
│   ├── raw/                            # APTOS 2019 CSVs and PNG images (git-ignored)
│   ├── processed/                      # Processed artifacts directory
│   ├── metadata/                       # Audit CSVs and train/validation/test manifests (git-ignored)
│   └── database/                       # Local SQLite database (retinainsight.db, git-ignored)
├── models/
│   ├── checkpoints/                    # Best stage-1 and stage-2 .keras checkpoints (git-ignored)
│   └── saved/                          # Final trained .keras models (git-ignored)
├── outputs/
│   ├── figures/                        # Training curves, confusion matrices, comparison plots
│   ├── predictions/                    # Saved Grad-CAM overlay images and uploads (git-ignored)
│   └── reports/                        # Evaluation JSONs, training histories, comparison CSV/JSON
├── reports/
│   ├── dataset_analysis_report.md      # Factual dataset validation and duplicate audit report
│   ├── model_comparison_report.md      # Objective benchmark report across evaluated models
│   └── *.png                           # Exploratory dataset visualizations
├── src/
│   ├── data/
│   │   ├── dataset_analysis.py         # Image validation, SHA-256 deduplication, stratified split
│   │   └── dataset_loader.py           # tf.data input pipeline, augmentation, class weighting
│   ├── models/
│   │   └── transfer_models.py          # EfficientNetB0, ResNet50, MobileNetV2 model factory
│   ├── training/
│   │   └── train.py                    # Two-stage training loop, callbacks, and artifact export
│   ├── evaluation/
│   │   ├── metrics.py                  # Accuracy, QWK, Precision, Recall, F1, ROC-AUC, latency
│   │   ├── visualizer.py               # Learning curves, confusion matrix, comparison bar charts
│   │   ├── evaluate.py                 # Standalone validation/test split evaluator CLI
│   │   └── compare_models.py           # Multi-model aggregator, SQLite sync, and test evaluator
│   ├── explainability/
│   │   └── gradcam.py                  # Target-layer Grad-CAM heatmap and overlay generator
│   └── database/
│       ├── schema.py                   # SQLite DDL for predictions and model_evaluations tables
│       └── db_manager.py               # Context-managed SQLite CRUD and analytics queries
├── tests/                              # Automated unit test suite (unittest)
├── run_analysis.py                     # Dataset validation and manifest generation entry point
├── requirements.txt                    # Python package dependencies
└── README.md
```

---

## 3. Dataset Audit & Preprocessing Pipeline

### 3.1 APTOS 2019 Validation & Duplicate Segregation
The source dataset in `data/raw/` contains **3,662 labeled records** across three partitions (`train_1.csv`, `valid.csv`, `test.csv`) and **3,662 PNG RGB images**. Running `run_analysis.py` performs full verification:

- **Image Integrity:** All 3,662 files matched their IDs, passed `PIL.Image.verify()`, and decoded cleanly as RGB PNGs (widths 474–4,288 px; heights 358–2,848 px; aspect ratios 1.000–1.506).
- **Cryptographic Deduplication (SHA-256):** Hashing detected **123 exact-duplicate groups**. Of those, **30 groups (62 records)** shared identical image bytes but carried contradictory diagnosis labels (with 11 groups crossing source partitions).
- **Leakage Prevention:** Those 62 conflicting records are quarantined in `data/metadata/conflicting_duplicate_review.csv` and excluded from `clean_metadata.csv` and all modeling splits. The remaining 93 consistent duplicate groups are assigned atomically so identical bytes never cross train/validation/test boundaries.

### 3.2 Stratified Split Manifests (3,600 Clean Records)
Generated with `random_state=42` in `data/metadata/`:

| Manifest | Records | Share | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `train_metadata.csv` | 2,521 | 70.03% | 1,260 | 250 | 687 | 126 | 198 |
| `validation_metadata.csv` | 540 | 15.00% | 271 | 56 | 144 | 28 | 41 |
| `test_metadata.csv` | 539 | 14.97% | 270 | 54 | 145 | 26 | 44 |
| **Total** | **3,600** | **100.0%** | **1,801** | **360** | **976** | **180** | **283** |

All three manifests share 19 verified audit columns (`image_id`, `source_partition`, `image_path`, `diagnosis`, `diagnosis_name`, `diagnosis_valid`, `image_id_duplicate`, `file_exists`, `readable`, `image_width`, `image_height`, `image_format`, `color_mode`, `file_size_bytes`, `aspect_ratio`, `sha256`, `validation_error`, `duplicate_group_size`, `duplicate_label_conflict`).

### 3.3 Class Imbalance Strategy
Grade 0 represents **50.0%** of training images while Grade 3 represents only **5.0%** (a 10:1 ratio). Rather than oversampling or generating synthetic retinal images, balanced class weights are computed strictly from `train_metadata.csv`:

$$w_j = \frac{N_{\text{total}}}{K \cdot N_j}$$

Resulting training weights: Grade 0 (`0.400`), Grade 1 (`2.017`), Grade 2 (`0.734`), Grade 3 (`4.002`), Grade 4 (`2.546`). Validation and test labels are never used to compute weights.

### 3.4 Input Pipeline & Architecture-Specific Normalization
Implemented in `src/data/dataset_loader.py` using `tf.data.Dataset` with parallel mapping (`tf.data.AUTOTUNE`), batching (`BATCH_SIZE = 32`), and prefetching:
- Images are decoded to 3-channel RGB, resized to `224 × 224`, and cast to `float32`.
- **Training-only augmentation:** Random horizontal flip, random vertical flip, subtle brightness adjustment (`max_delta=0.06`), and contrast variation (`[0.95, 1.05]`), clipped to `[0, 255]`. Validation and test datasets are never augmented.
- **Model-specific preprocessing:**
  - `efficientnetb0`: `tf.keras.applications.efficientnet.preprocess_input` (preserves `[0, 255]` input scale expected by EfficientNet's built-in rescaling layer, avoiding double scaling).
  - `resnet50`: `tf.keras.applications.resnet50.preprocess_input` (RGB-to-BGR conversion and ImageNet channel zero-centering).
  - `mobilenetv2`: `tf.keras.applications.mobilenet_v2.preprocess_input` (scales pixel values to `[-1, 1]`).

---

## 4. Model Architectures & Training Methodology

### 4.1 Standardized Classifier Head
All three ImageNet-pretrained convolutional backbones (`include_top=False`) in `src/models/transfer_models.py` share an identical classification head for unbiased architectural comparison:

```text
Input (224, 224, 3)
  └── Pretrained Backbone (EfficientNetB0 / ResNet50 / MobileNetV2)
        └── GlobalAveragePooling2D (head_gap)
              └── BatchNormalization (head_bn)
                    └── Dense(256, activation="relu", name="head_dense")
                          └── Dropout(0.3, name="head_dropout")
                                └── Dense(5, activation="softmax", name="predictions")
```

### 4.2 Two-Stage Transfer Learning Schedule
Configured in `configs/training_config.py` and executed by `src/training/train.py` with fixed random seed (`42`):

1. **Feature Extraction Stage (5 epochs):** Backbone frozen (`training=False` to preserve ImageNet BatchNormalization statistics); classifier head trained using `Adam(lr=1e-3)` and categorical cross-entropy with class weights.
2. **Controlled Fine-Tuning Stage (10 epochs):** Top 20 backbone layers unfrozen while keeping all backbone `BatchNormalization` layers frozen; recompiled with `Adam(lr=1e-4)` to adapt high-level features without destabilizing pretrained statistics.
3. **Callbacks & Checkpointing:** `ModelCheckpoint` (monitoring minimum `val_loss`), `EarlyStopping(patience=4, restore_best_weights=True)`, and `ReduceLROnPlateau(factor=0.2, patience=2)`.

---

## 5. Evaluation & Current Experimental Results

All models are selected exclusively on the validation split ($N = 540$); the test split ($N = 539$) remains held out for final evaluation of the selected model.

Measured validation results stored in `outputs/reports/`:

| Architecture | Validation Status | Epochs | Accuracy | QWK | Macro F1 | Weighted F1 | Macro ROC-AUC | Train Time (s) | Latency (ms/img) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenetv2` | Evaluated | 15 | 0.8019 | 0.8557 | 0.6319 | 0.8022 | 0.9314 | 598.86 | 17.18 |
| `efficientnetb0` | Pending training | — | — | — | — | — | — | — | — |
| `resnet50` | Pending training | — | — | — | — | — | — | — | — |

Run `python -m src.training.train --architecture <arch>` for `efficientnetb0` and `resnet50`, followed by `python -m src.evaluation.compare_models`, to populate all three rows and update `outputs/reports/model_comparison.csv`, `outputs/figures/model_comparison.png`, and `reports/model_comparison_report.md`.

---

## 6. Explainable AI (Grad-CAM)

Implemented in `src/explainability/gradcam.py` using `tf.GradientTape` on the target convolutional feature maps of each backbone:

| Architecture | Target Convolutional Layer |
|:---|:---|
| `efficientnetb0` | `top_activation` |
| `resnet50` | `conv5_block3_out` |
| `mobilenetv2` | `out_relu` |

1. Gradients of the target class score with respect to the target layer's activations are globally averaged across spatial dimensions to compute channel importance weights ($\alpha_k^c$).
2. A weighted linear combination is passed through ReLU and normalized to $[0, 1]$.
3. The resulting heatmap is bilinearly resized to `224 × 224`, color-mapped (`jet`), and alpha-blended onto the original retinal image.

---

## 7. Database Design

`src/database/schema.py` and `src/database/db_manager.py` manage a local SQLite database at `data/database/retinainsight.db` (designed with standard relational types for straightforward migration to PostgreSQL via SQLAlchemy/psycopg if deployed remotely).

- **`predictions` table:** Stores `prediction_uid` (UUID), `timestamp`, `image_name`, `image_path`, `model_name`, `predicted_grade`, `predicted_severity`, `confidence`, per-class probabilities (`prob_grade_0` through `prob_grade_4`), `overlay_path`, and `execution_time_ms`. No personally identifiable patient data is collected.
- **`model_evaluations` table:** Stores validation and test benchmark metrics (`architecture`, `split`, `accuracy`, `quadratic_weighted_kappa`, `macro_f1`, `weighted_f1`, `macro_precision`, `macro_recall`, `roc_auc`, `num_samples`, `evaluated_at`).
- Indexed on `timestamp`, `predicted_grade`, `model_name`, and `(architecture, split)` for fast dashboard queries.

---

## 8. Streamlit Application

`app/app.py` provides five interactive tabs:
1. **Screening & Grad-CAM:** Checks whether trained weights exist for the selected architecture (preventing silent predictions from untrained weights), supports image upload or validated test sample selection, renders side-by-side fundus + Grad-CAM overlay with live $\alpha$-slider adjustment (without duplicate DB writes), displays severity recommendations, and plots class probabilities.
2. **Screening History:** Displays logged predictions from SQLite with CSV export.
3. **Analytics Dashboard:** Aggregates total screenings, mean confidence, high-risk case share (Grades 3–4), severity distribution, and model utilization.
4. **Model Comparison:** Displays readiness status across all three architectures, validation benchmark tables, multi-metric Altair charts, per-class precision/recall/F1 breakdowns, learning curves, confusion matrices, and untouched test-split results when available.
5. **Ethics & Limitations:** Documents research boundaries and dataset constraints.

---

## 9. Installation & Execution (Windows PowerShell)

### Environment Setup

```powershell
git clone https://github.com/AaruhiShrivastva/Retina-Insight-Explainable-DR-Screening.git
cd "Retina-Insight-Explainable-DR-Screening"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> **Hardware Note:** Native Windows TensorFlow (`>= 2.11`) executes on CPU (`Available GPUs: []`); GPU acceleration on Windows requires WSL2. Training parameters (`BATCH_SIZE=32`, `224×224` resolution, two-stage checkpointing) are tuned for practical CPU execution.

### Dataset Validation & Manifests (Optional — already generated)

```powershell
python run_analysis.py
```

### Automated Unit Tests

```powershell
python -m unittest discover tests
```

### Training & Evaluation Commands

```powershell
# Train each architecture (5 Stage-1 epochs + 10 Stage-2 epochs)
python -m src.training.train --architecture mobilenetv2
python -m src.training.train --architecture efficientnetb0
python -m src.training.train --architecture resnet50

# Quick verification run on a 5% stratified sample
python -m src.training.train --architecture efficientnetb0 --epochs-stage1 1 --epochs-stage2 1 --subsample 0.05

# Evaluate a specific split
python -m src.evaluation.evaluate --architecture mobilenetv2 --split validation

# Aggregate all evaluated models, sync SQLite benchmarks, and generate comparison report
python -m src.evaluation.compare_models

# Evaluate the top validation model on the untouched test split
python -m src.evaluation.compare_models --evaluate-best-on-test

# Generate a standalone Grad-CAM overlay
python -m src.explainability.gradcam --image-path "<path-to-image.png>" --architecture mobilenetv2
```

### Launch the Web Application

```powershell
streamlit run app/app.py
```

---

## 10. Scientific & Ethical Limitations

1. **Research Prototype Only:** RetinaInsight is an academic screening-support project, not a clinically validated or FDA-cleared medical diagnostic device.
2. **Dataset Generalization:** Models are trained solely on APTOS 2019 images. Differences in fundus cameras, dilation protocols, lighting, and patient demographics limit real-world generalization without external multi-center validation.
3. **Patient-Level Split Limitation:** APTOS 2019 metadata lacks reliable patient identifiers, so patient-level independence across splits cannot be verified (only exact SHA-256 image deduplication is guaranteed).
4. **Grad-CAM Interpretability:** Saliency overlays highlight mathematically influential pixel regions for a CNN decision and do not establish biological causality or clinical certainty.
5. **Clinical Oversight:** Qualified healthcare professionals must make all diagnostic and treatment decisions.
