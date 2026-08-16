# AI Methodology

## Objective

AI-assisted **screening** of abnormal movement/tremor patterns from wearable IMU time-series data.

This is **not** medical diagnosis. All metrics are labeled as experimental model metrics.

## Pipeline

```
Raw IMU time-series
  → cleaning (missing values, duplicates)
  → filtering (optional noise reduction)
  → normalization / scaling
  → windowing (configurable WINDOW_SIZE, OVERLAP, SAMPLING_RATE)
  → feature extraction (optional for baseline RF)
  → model (RF / 1D CNN / CNN-LSTM)
  → screening result + model probability
  → evaluation (accuracy, precision, recall, F1, confusion matrix, sensitivity, specificity)
```

## Models

| Model | Module | Status |
|-------|--------|--------|
| Random Forest baseline | `ai/training/train_baseline.py` | Framework planned |
| 1D CNN | `ai/training/train_cnn.py` | Architecture planned |
| CNN-LSTM | `ai/training/train_cnn_lstm.py` | Architecture planned |

**Training results:** Not evaluated yet.

## Data splitting

Use **participant-level splitting** when the dataset provides participant IDs. Do not randomly mix windows from the same participant across train and test sets (reduces data leakage).

## Hyperparameters

Window size, overlap, and sampling rate defaults are **configurable** and must be experimentally validated — no scientifically optimal values are assumed.

## Evaluation

Utilities in `ai/evaluation/` report experimental metrics only. Results are saved under `evaluation/results/` (gitignored).

## Dataset

Primary candidate: **Oxford 5-IMU Parkinson's dataset** (license and structure to be verified before use).

Place raw data in `ai/datasets/raw/` — see [dataset_notes.md](dataset_notes.md).

## Limitations

- Dataset sensors may differ from MPU6050
- No clinical validation
- Generalization to new populations not guaranteed
- Synthetic demo data is for software testing only
