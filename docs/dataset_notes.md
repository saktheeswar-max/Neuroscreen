# Dataset Notes

## Policy

- Do **not** fabricate dataset contents or labels.
- Do **not** download datasets automatically from unknown URLs.
- Inspect license, structure, and labels before use.
- Document differences between dataset hardware and our MPU6050.

## Primary candidate

**Oxford 5-IMU Parkinson's dataset** (candidate for movement/tremor analysis research)

### Before use — checklist

1. [ ] Inspect license
2. [ ] Inspect file structure
3. [ ] Identify sensor channels
4. [ ] Identify sampling rate
5. [ ] Identify participant information
6. [ ] Identify labels and activities
7. [ ] Map accelerometer/gyroscope channels to our pipeline

**Status:** Not downloaded — framework only until dataset is placed locally.

## Where to place data

```
NeuroScreen/ai/datasets/raw/
```

Example (after manual download):

```
ai/datasets/raw/oxford_5_imu/
```

## MPU6050 vs dataset sensors

| Aspect | MPU6050 (our hardware) | Dataset sensors |
|--------|------------------------|-----------------|
| Type | 6-axis IMU on ESP32 | TBD after inspection |
| Sampling rate | Configurable (typ. 50–100 Hz) | TBD |
| Mounting | Wrist/wearable (TBD) | Per dataset protocol |
| Labels | N/A (live stream) | Per dataset |

Differences must be documented in notebook `01_dataset_exploration.ipynb` after inspection.

## Synthetic data

`scripts/generate_sample_data.py` (Phase 6) produces **synthetic / demo data** for API and dashboard testing only. It is **not** clinical data.

## Notebook workflow

1. `01_dataset_exploration.ipynb` — inspect local dataset
2. `02_preprocessing.ipynb` — apply preprocessing pipeline
3. `03_baseline_model.ipynb` — Random Forest experiments
4. `04_cnn_model.ipynb` — 1D CNN experiments
5. `05_cnn_lstm_model.ipynb` — CNN-LSTM experiments

**Results:** Not evaluated yet.
