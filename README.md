# GNSS-Detection

**Machine Learning-Based GNSS Spoofing and Jamming Detection**

## Project Overview

This research project investigates machine learning and hybrid deep learning approaches for detecting and classifying GNSS interference and spoofing attacks.

The project focuses on robust feature engineering, scenario-independent evaluation, temporal modeling, and comparative analysis of different detection architectures.

## Research Objectives

- Analyze GNSS measurement and receiver data.
- Develop reproducible preprocessing and feature engineering pipelines.
- Detect and classify jamming, spoofing, and combined attacks.
- Evaluate generalization across different scenarios.
- Compare classical machine learning and hybrid deep learning architectures.
- Investigate individual feature contributions through ablation studies.

## Datasets

### 1. GNSS Dataset (with Interference and Spoofing) Part III

**Source:** Mendeley Data  
**Version:** 3  
**DOI:** 10.17632/nxk9r22wd6.3  
**License:** CC BY 4.0

**Dataset Link:**  
https://data.mendeley.com/datasets/nxk9r22wd6/3

This dataset is used for GNSS interference and spoofing detection experiments.

It provides the data foundation for dataset inspection, measurement analysis, feature engineering, and machine learning experiments.

### 2. Jammertest 2024

**Full Name:** GNSS Dataset Under Jamming, Spoofing, and Meaconing Conditions (JammerTest 2024)

**Source:** Zenodo  
**Version:** 3  
**DOI:** 10.5281/zenodo.15911589

**Dataset Link:**  
https://zenodo.org/records/15911589

This dataset contains GNSS measurements collected during the Jammertest 2024 experimental campaign.

It includes GNSS receiver and signal monitoring data covering interference and manipulation scenarios, including jamming, spoofing, and meaconing.

The dataset contains 18 experimental scenarios.

The current research experiments focus on three classification classes:

- JAMMING
- SPOOFING
- JAMMING+SPOOFING

### Dataset Usage and Availability

Raw datasets, large intermediate files, and other bulky research artifacts are not stored in this repository.

Please refer to the original dataset sources above for access and licensing information.

## Feature Engineering

Two feature groups are investigated in the Jammertest experiments:

- **Group A:** 18 original MON-RF features.
- **Group B:** 14 non-constant MON-RF features.

Additional analyses include:

- Missing-value inspection.
- Timestamp consistency checks.
- Attack-window validation.
- Feature correlation analysis.
- Feature ablation experiments.

## Machine Learning and Hybrid Models

The research investigates the following models and architectures:

- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- AdaptiveReliability-Fusion
- TriFuse CNN-GRU
- TemporalResidual-Hybrid

## Validation Strategy

Scenario-independent evaluation is performed using **Leave-One-Scenario-Out (LOSO)** validation.

For Jammertest:

- 18 scenario-based folds.
- One scenario held out for testing in each fold.
- Pooled out-of-fold predictions used for primary evaluation.

## Evaluation Metrics

- Accuracy
- Balanced Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- ROC-AUC
- Average Precision

## Jammertest Baseline Results

The following results are from the current experiments.

Results are not directly comparable across models when their prediction units differ.

| Model | Prediction Unit | Accuracy | Balanced Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| AdaptiveReliability-Fusion | Record | 0.7931 | 0.8340 | 0.7969 |
| TriFuse + XGBoost | Window | 0.8016 | 0.8387 | 0.8146 |
| TemporalResidual-Hybrid | Window | 0.8241 | 0.8568 | 0.8404 |

TriFuse and TemporalResidual use the same 14,227 temporal windows.

AdaptiveReliability-Fusion uses record-level predictions and should be interpreted separately.

These results serve as baseline references for subsequent optimization experiments.

## Repository Structure

The repository keeps the two dataset research tracks in separate directories.

```text
GNSS-Detection/
│
├── GNSS_Dataset_Part_III/
│   └── GNSS Dataset Part III analysis and audit scripts
│
├── Jammertest_2024/
│   ├── src/
│   │   └── Jammertest analysis, feature engineering, and model scripts
│   └── reports/
│       └── Experiment reports and selected visualizations
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Reproducibility

Python dependencies are listed in `requirements.txt`.

Raw datasets, trained model weights, large prediction files, and intermediate checkpoints are excluded from version control.

Experiments should be conducted using the original datasets and documented preprocessing and validation procedures.

## Project Status

- Dataset inspection and preprocessing pipelines developed.
- Jammertest feature analysis and LOSO baseline experiments completed.
- Three hybrid model architectures evaluated on Jammertest.
- Feature ablation experiments conducted.
- Repository structure organized into separate dataset research tracks.
- Further model optimization and cross-dataset evaluation are ongoing.

## Research Scope

Jammertest is an external GNSS receiver experimentation benchmark.

Its results should not be interpreted as direct UAV field-performance measurements.

The broader research direction includes evaluating GNSS spoofing and jamming detection methods for UAV-related applications.

## Dataset References

1. GNSS Dataset (with Interference and Spoofing) Part III. Mendeley Data, Version 3.  
   https://doi.org/10.17632/nxk9r22wd6.3

2. GNSS Dataset Under Jamming, Spoofing, and Meaconing Conditions (JammerTest 2024). Zenodo, Version 3.  
   https://doi.org/10.5281/zenodo.15911589
