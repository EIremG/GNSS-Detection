# GNSS-Detection

**Machine Learning-Based GNSS Spoofing and Jamming Detection**

## Project Overview

This research project investigates machine learning and hybrid deep learning approaches for detecting and classifying GNSS interference and spoofing attacks.

The project focuses on robust feature engineering, scenario-independent evaluation, temporal modeling, and comparative analysis of different detection architectures across two GNSS datasets.

## Research Objectives

- Analyze GNSS measurement and receiver data.
- Develop reproducible preprocessing and feature engineering pipelines.
- Detect and classify jamming, spoofing, and combined attacks.
- Evaluate generalization across different scenarios.
- Compare classical machine learning and hybrid deep learning architectures.
- Investigate individual feature contributions through ablation studies.
- Explore the applicability of GNSS interference detection methods to UAV-related systems.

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

The original model implementations and experiments developed for this dataset are maintained separately under `GNSS_Dataset_Part_III/hybrid_models/`.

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

The subsequently developed and adapted Jammertest model implementations are maintained in `Jammertest_2024/src/jammertest/`.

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

The repository maintains separate implementations for the two dataset research tracks:

- **GNSS Dataset Part III:** Original model implementations and experiments in `GNSS_Dataset_Part_III/hybrid_models/`.
- **Jammertest 2024:** Subsequently developed and adapted implementations in `Jammertest_2024/src/jammertest/`.

These implementations belong to different experimental stages and datasets. They should not be treated as interchangeable versions.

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

The following results are from the current Jammertest experiments.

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

The repository keeps the two dataset research tracks in separate directories to maintain a clear distinction between their datasets, model implementations, and experimental workflows.

```text
GNSS-Detection/
│
├── GNSS_Dataset_Part_III/
│   ├── hybrid_models/
│   │   ├── 00_Common/
│   │   ├── 01_Baseline_Models/
│   │   ├── AdaptiveReliability_Fusion/
│   │   ├── TemporalResidual_Hybrid/
│   │   └── TriFuse_CNN_GRU/
│   │
│   └── Dataset inspection and audit scripts
│
├── Jammertest_2024/
│   ├── src/
│   │   └── jammertest/
│   │       ├── common/
│   │       ├── adaptive_reliability/
│   │       ├── temporal_residual/
│   │       └── trifuse/
│   │
│   └── reports/
│       └── Experiment reports and selected visualizations
│
├── data/
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
```

### Directory Responsibilities

**GNSS_Dataset_Part_III/**

Contains the inspection and audit scripts for GNSS Dataset Part III, together with the original model implementations developed for this dataset.

**GNSS_Dataset_Part_III/hybrid_models/**

Contains the original baseline and hybrid model implementations:

- `00_Common/`: Shared data loading and preprocessing utilities.
- `01_Baseline_Models/`: Classical machine learning models and baseline analyses.
- `AdaptiveReliability_Fusion/`: Adaptive reliability-based fusion architecture.
- `TemporalResidual_Hybrid/`: Temporal residual-based hybrid architecture and related analyses.
- `TriFuse_CNN_GRU/`: TriFuse CNN-GRU architecture and temporal window experiments.

**Jammertest_2024/**

Contains the research code and experiment reports developed for the Jammertest 2024 dataset.

**Jammertest_2024/src/jammertest/**

Contains the subsequently developed Jammertest implementations:

- `common/`: Shared utilities and data loading.
- `adaptive_reliability/`: Adaptive reliability-based model implementation.
- `temporal_residual/`: Temporal residual-based model implementation.
- `trifuse/`: TriFuse model implementation and related experiments.

**Jammertest_2024/reports/**

Contains experiment reports, evaluation summaries, and selected visualizations.

The `data/` and `docs/` directories are reserved for project data organization and documentation.

## Reproducibility

Python dependencies are listed in `requirements.txt`.

Raw datasets, trained model weights, large prediction files, and intermediate checkpoints are excluded from version control.

Experiments should be conducted using the original datasets and documented preprocessing and validation procedures.

## Project Status

- Dataset inspection and preprocessing pipelines developed.
- GNSS Dataset Part III original model implementations organized separately.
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
