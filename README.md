# GNSS-Detection

**Machine Learning-Based GNSS Spoofing and Jamming Classification**

## Project Overview

GNSS-Detection is a research project investigating classical machine learning and hybrid deep learning approaches for the classification of GNSS interference and signal manipulation scenarios.

The project focuses on receiver measurement analysis, feature engineering, temporal modeling, scenario-independent evaluation, and comparative assessment of different machine learning architectures across two GNSS datasets.

Two separate experimental tracks are maintained to preserve the distinction between the datasets, their evaluation protocols, and their model implementations.

## Research Objectives

- Analyze GNSS measurement and receiver data.
- Develop reproducible preprocessing and feature engineering pipelines.
- Classify GNSS jamming, spoofing, and combined attack scenarios.
- Evaluate model performance across independent experimental scenarios.
- Compare classical machine learning and hybrid deep learning architectures.
- Investigate feature contributions through ablation studies.
- Explore the applicability of GNSS interference classification methods to UAV-related systems.

## Datasets

### 1. GNSS Dataset (with Interference and Spoofing) Part III

**Source:** Mendeley Data  
**Version:** 3  
**DOI:** 10.17632/nxk9r22wd6.3  
**License:** CC BY 4.0

**Dataset:**  
https://data.mendeley.com/datasets/nxk9r22wd6/3

This dataset is used for GNSS interference and spoofing classification experiments.

It provides the data foundation for measurement analysis, feature engineering, preprocessing, and machine learning experiments.

The original model implementations and experiments developed for this dataset are maintained under:

`GNSS_Dataset_Part_III/hybrid_models/`

### 2. Jammertest 2024

**Full Name:** GNSS Dataset Under Jamming, Spoofing, and Meaconing Conditions (JammerTest 2024)

**Source:** Zenodo  
**Version:** 3  
**DOI:** 10.5281/zenodo.15911589

**Dataset:**  
https://zenodo.org/records/15911589

This dataset contains GNSS measurements collected during the Jammertest 2024 experimental campaign.

It includes receiver and signal monitoring data from experimental interference and manipulation scenarios, including jamming, spoofing, and meaconing.

The dataset contains 18 experimental scenarios.

The current research experiments use three classification classes:

- `JAMMING`
- `SPOOFING`
- `JAMMING+SPOOFING`

The Jammertest model implementations are maintained separately under:

`Jammertest_2024/src/jammertest/`

### Dataset Usage and Availability

Raw datasets, large intermediate files, trained model weights, and other bulky research artifacts are not stored in this repository.

Please refer to the original dataset sources for data access and licensing information.

**Important:** The datasets and experimental subsets used in the current research do not provide a verified normal/no-attack class. Therefore, the experiments focus on distinguishing attack types rather than detecting the presence or absence of an attack.

## Feature Engineering

Feature engineering and feature analysis are conducted separately for the two dataset research tracks.

For the Jammertest experiments, two feature groups are investigated:

- **Group A:** 18 original MON-RF features.
- **Group B:** 14 non-constant MON-RF features.

Additional analyses include:

- Missing-value inspection.
- Timestamp consistency checks.
- Attack-window validation.
- Feature correlation analysis.
- Feature ablation experiments.

## Machine Learning and Hybrid Models

The project investigates the following classical machine learning models and hybrid architectures:

- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- AdaptiveReliability-Fusion
- TriFuse CNN-GRU
- TemporalResidual-Hybrid

The repository maintains separate implementations for the two research tracks:

- **GNSS Dataset Part III:** Original model implementations and experiments under `GNSS_Dataset_Part_III/hybrid_models/`.
- **Jammertest 2024:** Subsequently developed and adapted implementations under `Jammertest_2024/src/jammertest/`.

These implementations belong to different experimental stages and datasets. They should not be considered interchangeable model versions.

## Validation Strategy

The evaluation protocols are designed according to the structure of each dataset.

### GNSS Dataset Part III

- Four-fold group-based cross-validation.
- Group-aware splitting to reduce leakage between related records.
- Out-of-fold predictions for model evaluation.

### Jammertest 2024

- Leave-One-Scenario-Out (LOSO) cross-validation.
- 18 scenario-based folds.
- One experimental scenario held out for testing in each fold.
- Pooled out-of-fold predictions used for primary evaluation.

These protocols are dataset-specific and are not directly interchangeable.

## Evaluation Metrics

Model performance is evaluated using the following metrics, where applicable:

- Accuracy
- Balanced Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- ROC-AUC
- Average Precision

## Jammertest Baseline Results

The following results correspond to the current Jammertest experiments.

| Model | Prediction Unit | Accuracy | Balanced Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| AdaptiveReliability-Fusion | Record | 0.7931 | 0.8340 | 0.7969 |
| TriFuse + XGBoost | Window | 0.8016 | 0.8387 | 0.8146 |
| TemporalResidual-Hybrid | Window | 0.8241 | 0.8568 | 0.8404 |

TriFuse and TemporalResidual use the same 14,227 temporal windows.

AdaptiveReliability-Fusion produces record-level predictions and is therefore evaluated at a different prediction unit.

Consequently, the reported metrics should not be interpreted as a direct ranking of all three architectures.

These results serve as baseline references for subsequent optimization and comparative experiments.

## Repository Structure

The repository separates the two dataset research tracks to maintain a clear distinction between their datasets, implementations, and experimental workflows.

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

Contains dataset inspection and audit scripts, together with the original model implementations developed for GNSS Dataset Part III.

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

Experiments should be conducted using the original datasets and the corresponding preprocessing and validation procedures.

The repository provides the research implementations and supporting experiment code. Reproducing the reported results may also require access to the original datasets and the relevant experimental configurations.

## Project Status

- Dataset inspection and preprocessing pipelines developed.
- GNSS Dataset Part III model implementations organized separately.
- Jammertest feature analysis and LOSO baseline experiments completed.
- Three hybrid model architectures evaluated on Jammertest.
- Feature ablation experiments conducted.
- Dataset-specific validation workflows established.
- Repository structure organized into separate research tracks.
- Further model optimization and cross-dataset evaluation are ongoing.

## Research Scope and Limitations

Jammertest is an external GNSS receiver experimentation benchmark. Its results should not be interpreted as direct UAV field-performance measurements.

The current experiments focus on attack-type classification because the evaluated datasets do not provide a verified normal/no-attack class.

Furthermore, cross-dataset generalization has not yet been established. Performance obtained on one dataset should not be assumed to transfer directly to another dataset or to operational UAV environments.

The broader research direction includes evaluating GNSS spoofing and jamming classification methods for UAV-related applications.

## Dataset References

1. GNSS Dataset (with Interference and Spoofing) Part III. Mendeley Data, Version 3.  
   https://doi.org/10.17632/nxk9r22wd6.3

2. GNSS Dataset Under Jamming, Spoofing, and Meaconing Conditions (JammerTest 2024). Zenodo, Version 3.  
   https://doi.org/10.5281/zenodo.15911589
