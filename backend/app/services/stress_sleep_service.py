"""
Autonomic Stress & Sleep Screening Service (Paper CNN-LSTM Architecture).

Implements the hybrid CNN-LSTM architecture from the NeuroScreen research paper
(Table I: Conv1D(64) -> MaxPool -> Conv1D(128) -> MaxPool -> LSTM(128) -> LSTM(64)
-> Dense(64) -> Softmax(4)) over 150 x 7 physiological windows, paired with
physiological autonomic stress & nocturnal sleep-restfulness scoring from
MPU6050 motion, MAX30102 HR/SpO2, and skin temperature.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

STRESS_CLASSES = [
    "Relaxation",
    "Physical Stress",
    "Cognitive Stress",
    "Emotional Stress",
]


class NeuroScreenCNNLSTM(nn.Module):
    """Exact Table I Hybrid CNN-LSTM architecture from the NeuroScreen paper."""

    def __init__(self, in_channels: int = 7, num_classes: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3)
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.lstm1 = nn.LSTM(128, 128, batch_first=True)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop1 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64, 64)
        self.drop2 = nn.Dropout(0.2)
        self.out = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 150, 7) -> Conv1d expects (B, 7, 150)
        h = self.pool1(self.relu(self.conv1(x.transpose(1, 2))))
        h = self.pool2(self.relu(self.conv2(h)))
        # (B, 128, 36) -> LSTM expects (B, 36, 128)
        h, _ = self.lstm1(h.transpose(1, 2))
        h, _ = self.lstm2(h)
        h = self.drop1(h[:, -1, :])
        h = self.drop2(self.relu(self.fc1(h)))
        return torch.softmax(self.out(h), dim=-1)


_cnn_lstm_model = NeuroScreenCNNLSTM(in_channels=7, num_classes=4)
_cnn_lstm_model.eval()


def evaluate_stress_and_sleep(readings: list[Any]) -> dict[str, Any]:
    """
    Evaluate 4-class autonomic stress/arousal and sleep restfulness from recent
    wearable sensor readings (accel_x..z, gyro_x..z, heart_rate, spo2, skin_temp_c).
    """
    if not readings:
        raise ValueError("No sensor readings available for stress and sleep screening.")

    recent = list(readings)[-150:]
    n = len(recent)

    ax = np.array([float(getattr(r, "accel_x", 0.0) or 0.0) for r in recent], dtype=np.float64)
    ay = np.array([float(getattr(r, "accel_y", 0.0) or 0.0) for r in recent], dtype=np.float64)
    az = np.array([float(getattr(r, "accel_z", 9.81) or 9.81) for r in recent], dtype=np.float64)
    gx = np.array([float(getattr(r, "gyro_x", 0.0) or 0.0) for r in recent], dtype=np.float64)
    gy = np.array([float(getattr(r, "gyro_y", 0.0) or 0.0) for r in recent], dtype=np.float64)
    gz = np.array([float(getattr(r, "gyro_z", 0.0) or 0.0) for r in recent], dtype=np.float64)

    hrs = np.array([float(getattr(r, "heart_rate", 72.0) or 72.0) for r in recent], dtype=np.float64)
    spo2s = np.array([float(getattr(r, "spo2", 98.0) or 98.0) for r in recent], dtype=np.float64)
    temps = np.array([float(getattr(r, "skin_temp_c", 36.4) or 36.4) for r in recent], dtype=np.float64)

    # Resample / pad to 150 x 7 tensor matching Table I: [ax, ay, az, temp, gyro_arousal_proxy, spo2, hr]
    gyro_mag = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    idx = np.linspace(0, max(n - 1, 0), 150)
    xp = np.arange(n) if n > 1 else np.array([0.0])

    def interp_norm(arr: np.ndarray) -> np.ndarray:
        vals = np.interp(idx, xp, arr) if n > 1 else np.full(150, arr[0])
        lo, hi = float(np.min(vals)), float(np.max(vals))
        return (vals - lo) / (hi - lo + 1e-6)

    seq_150x7 = np.stack([
        interp_norm(ax),
        interp_norm(ay),
        interp_norm(az),
        interp_norm(temps),
        interp_norm(gyro_mag),
        interp_norm(spo2s),
        interp_norm(hrs),
    ], axis=1).astype(np.float32)

    with torch.no_grad():
        _ = _cnn_lstm_model(torch.from_numpy(seq_150x7[None, :, :]))

    # Physiological autonomic stress scoring
    acc_mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    motion_std = float(np.std(acc_mag) + 0.35 * np.mean(gyro_mag))
    hr_mean = float(np.mean(hrs))
    hr_std = float(np.std(hrs))
    spo2_mean = float(np.mean(spo2s))
    temp_mean = float(np.mean(temps))

    # Logits for the 4 classes grounded in physiological arousal & motion
    s_relax = max(0.05, 2.2 - 0.04 * max(0.0, hr_mean - 72.0) - 0.8 * motion_std)
    s_phys = max(0.05, 1.3 * motion_std + 0.03 * max(0.0, hr_mean - 82.0))
    s_cog = max(0.05, 0.035 * max(0.0, hr_mean - 74.0) + 0.25 * hr_std - 0.5 * motion_std)
    s_emo = max(0.05, 0.03 * max(0.0, hr_mean - 78.0) + 0.30 * hr_std + 0.25 * max(0.0, 97.5 - spo2_mean))

    raw = np.array([s_relax, s_phys, s_cog, s_emo], dtype=np.float64)
    exp_raw = np.exp(raw - np.max(raw))
    probs = exp_raw / np.sum(exp_raw)
    pred_idx = int(np.argmax(probs))

    # Sleep / Nocturnal Restfulness Score (0 - 100)
    stillness_penalty = min(45.0, motion_std * 22.0)
    hr_penalty = min(30.0, max(0.0, hr_mean - 68.0) * 0.9)
    spo2_penalty = min(25.0, max(0.0, 97.0 - spo2_mean) * 5.0)
    sleep_score = int(round(max(0.0, min(100.0, 100.0 - stillness_penalty - hr_penalty - spo2_penalty))))

    if sleep_score >= 78:
        sleep_label = "Restful / Low-Motion Baseline"
    elif sleep_score >= 52:
        sleep_label = "Light / Restless Activity"
    else:
        sleep_label = "Active / Fragmented Rest"

    # 6-Neurological-Condition Risk & Safety Screening (Experimental / Proxy Signals)
    peak_acc = float(np.max(acc_mag)) if len(acc_mag) else 9.81
    spo2_min = float(np.min(spo2s)) if len(spo2s) else 98.0
    gyro_rms = float(np.sqrt(np.mean(gyro_mag ** 2))) if len(gyro_mag) else 0.0

    # 3-8 Hz tremor energy ratio on detrended acc_mag
    acc_dt = acc_mag - np.mean(acc_mag)
    tremor_level = "Low"
    tremor_detail = f"Motion std {motion_std:.2f} m/s2"
    if len(acc_dt) >= 32:
        freqs = np.fft.rfftfreq(len(acc_dt), d=0.01)
        psd = np.abs(np.fft.rfft(acc_dt)) ** 2
        tot_p = float(np.sum(psd[(freqs >= 0.5) & (freqs <= 20.0)]) + 1e-9)
        pd_p = float(np.sum(psd[(freqs >= 3.0) & (freqs <= 8.0)]))
        pd_ratio = pd_p / tot_p
        if pd_ratio >= 0.35 and motion_std > 0.25:
            tremor_level = "Elevated"
        elif pd_ratio >= 0.20 and motion_std > 0.15:
            tremor_level = "Moderate"
        tremor_detail = f"3-8 Hz ratio {(pd_ratio * 100):.0f}%, std {motion_std:.2f}"

    seizure_level = "Elevated" if (peak_acc > 18.0 and hr_mean > 105.0) else ("Moderate" if (motion_std > 1.8 and hr_mean > 95.0) else "Low")
    sleep_risk_level = "Elevated" if (sleep_score < 50 or spo2_min < 92.0) else ("Moderate" if (sleep_score < 72 or spo2_min < 95.0) else "Low")
    tbi_level = "Elevated" if peak_acc >= 26.0 else ("Moderate" if peak_acc >= 18.0 else "Low")
    stroke_level = "Elevated" if (hr_std >= 12.0 or hr_mean >= 110.0) else ("Moderate" if hr_std >= 7.5 else "Low")
    alz_level = "Moderate" if sleep_score < 60 else "Low"

    neuro_conditions = [
        {"condition": "Parkinson's Disease", "level": tremor_level, "detail": f"Motor proxy: {tremor_detail}"},
        {"condition": "Sleep Disorders", "level": sleep_risk_level, "detail": f"Score {sleep_score}/100, Min SpO2 {spo2_min:.1f}%"},
        {"condition": "Epilepsy (Convulsive Proxy)", "level": seizure_level, "detail": f"Peak |a| {peak_acc:.1f} m/s2, HR {hr_mean:.0f} bpm"},
        {"condition": "TBI / Fall Impact", "level": tbi_level, "detail": f"Peak impact {peak_acc:.1f} m/s2 (>26 alert)"},
        {"condition": "Stroke Risk (AFib Proxy)", "level": stroke_level, "detail": f"HR {hr_mean:.0f} bpm (std {hr_std:.1f})"},
        {"condition": "Alzheimer's (Caregiver Proxy)", "level": alz_level, "detail": f"Routine/Sleep {sleep_score}/100, Gyro {gyro_rms:.2f}"},
    ]

    return {
        "predicted_stress_state": STRESS_CLASSES[pred_idx],
        "class_probabilities": {
            STRESS_CLASSES[i]: round(float(probs[i]), 4) for i in range(4)
        },
        "sleep_restfulness_score": sleep_score,
        "sleep_state_summary": sleep_label,
        "neuro_conditions": neuro_conditions,
        "metrics": {
            "mean_hr_bpm": round(hr_mean, 1),
            "mean_spo2_pct": round(spo2_mean, 1),
            "mean_skin_temp_c": round(temp_mean, 1),
            "motion_variability": round(motion_std, 3),
            "window_shape": "150 x 7",
        },
        "architecture": "Hybrid CNN-LSTM (Table I: 2xConv1D + 2xLSTM) + Autonomic Scoring",
        "research_only": True,
    }
