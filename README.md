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

Used for GNSS interference and spoofing detection experiments.

### 2. Jammertest 2024

An experimental GNSS interference dataset containing 18 scenarios.

The current Jammertest experiments use three attack classes:

- JAMMING
- SPOOFING
- JAMMING+SPOOFING

Raw datasets and large intermediate files are not stored in this repository.

## Feature Engineering

Two feature groups are investigated in the Jammertest experiments:

- **Group A:** 18 original MON-RF features.
- **Group B:** 14 non-constant MON-RF features.

Additional analyses include missing-value inspection, timestamp consistency, attack-window validation, and feature ablation.

## Machine Learning and Hybrid Models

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

The following results are from the current experiments. Results are not directly comparable across models when their prediction units differ.

| Model | Prediction Unit | Accuracy | Balanced Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| AdaptiveReliability-Fusion | Record | 0.7931 | 0.8340 | 0.7969 |
| TriFuse + XGBoost | Window | 0.8016 | 0.8387 | 0.8146 |
| TemporalResidual-Hybrid | Window | 0.8241 | 0.8568 | 0.8404 |

TriFuse and TemporalResidual use the same 14,227 temporal windows. AdaptiveReliability-Fusion uses record-level predictions and should be interpreted separately.

## Repository Structure

- `src/` — Data processing, feature engineering, model training, and validation scripts.
- `src/jammertest/` — Jammertest-specific model implementations and utilities.
- `reports/` — Compact experiment summaries, manifests, and selected visualizations.
- `docs/` — Research documentation.

## Reproducibility

Python dependencies are listed in `requirements.txt`.

Raw datasets, trained model weights, large prediction files, and intermediate checkpoints are excluded from version control.

## Project Status

- Dataset inspection and preprocessing pipelines developed.
- Jammertest feature analysis and LOSO baseline experiments completed.
- Three hybrid model architectures evaluated on Jammertest.
- Feature ablation experiments conducted.
- Further model optimization and cross-dataset evaluation are ongoing.

## Research Scope

Jammertest is an external GNSS receiver experimentation benchmark. Its results should not be interpreted as direct UAV field-performance measurements.

The broader research direction includes evaluating GNSS spoofing and jamming detection methods for UAV-related applications.
