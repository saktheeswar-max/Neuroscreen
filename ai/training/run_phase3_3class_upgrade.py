"""
NeuroScreen - Upgraded 3-Class Movement Disorder Pipeline (Zero Leakage)

Compares multiple upgraded architectures on the exact 5 patient-level PADS folds
(train + validation -> unseen test):
  1. XGBoost on 96 freq + 54 rich single-window signal features (no leakage)
  2. HistGradientBoostingClassifier on the same 150 rich features
  3. PyTorch Multi-Scale 1D-ResNet with Squeeze-and-Excitation (SE) on raw (512, 8) signals
  4. Hybrid Soft-Voting Ensemble (XGB + HGB + 1D-ResNet-SE)

All feature extraction operates strictly on a single (512, 6) window so any
winning model can be deployed directly in live single-watch backend inference.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

RANDOM_STATE = 42
FS = 100.0
CLASS_NAMES_3 = ["Healthy", "Parkinson's", "Non-PD Movement Disorders"]
METADATA_COLUMNS = ["sample_index", "patient_id", "true_class", "label", "task", "wrist"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PADS_DIR = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads"
FEAT_CSV = PADS_DIR / "ml_features" / "frequency_domain_features.csv"
RAW_NPY = PADS_DIR / "X_raw.npy"
FOLD_CSV = PADS_DIR / "patient_fold_assignments.csv"
RESULT_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results" / "phase3_3class_upgrade"


def map_6_to_3(label: int) -> int:
    if label == 0:
        return 0
    if label == 1:
        return 1
    return 2


def extract_rich_window_features_batch(X_raw: np.ndarray, fs: float = 100.0) -> tuple[np.ndarray, list[str]]:
    """
    Vectorized extraction of 54 rich single-window features from (N, 512, 6) [acc_xyz, gyro_xyz].
    Deterministic and fast (~3s for 42,210 windows).
    """
    N, T, _ = X_raw.shape
    acc = X_raw[:, :, :3].astype(np.float64)
    gyro = X_raw[:, :, 3:6].astype(np.float64)

    # Remove per-window mean (gravity orientation bias on acc, DC offset on gyro)
    acc_dt = acc - np.mean(acc, axis=1, keepdims=True)
    gyro_dt = gyro - np.mean(gyro, axis=1, keepdims=True)

    acc_mag = np.linalg.norm(acc_dt, axis=2)  # (N, T)
    gyro_mag = np.linalg.norm(gyro_dt, axis=2)  # (N, T)

    acc_jerk = np.diff(acc_dt, axis=1, prepend=acc_dt[:, :1, :]) * fs
    gyro_jerk = np.diff(gyro_dt, axis=1, prepend=gyro_dt[:, :1, :]) * fs
    acc_jerk_mag = np.linalg.norm(acc_jerk, axis=2)
    gyro_jerk_mag = np.linalg.norm(gyro_jerk, axis=2)

    eps = 1e-12
    feats: list[np.ndarray] = []
    names: list[str] = []

    def add_feat(name: str, arr: np.ndarray) -> None:
        names.append(name)
        feats.append(arr.astype(np.float32))

    # 1. Time-domain & nonlinear energy features on acc_mag, gyro_mag, jerk_mag
    for sig_name, sig in [
        ("acc_mag", acc_mag),
        ("gyro_mag", gyro_mag),
        ("acc_jerk_mag", acc_jerk_mag),
        ("gyro_jerk_mag", gyro_jerk_mag),
    ]:
        rms = np.sqrt(np.mean(sig ** 2, axis=1) + eps)
        std = np.std(sig, axis=1)
        q25, q75 = np.percentile(sig, [25, 75], axis=1)
        q05, q95 = np.percentile(sig, [5, 95], axis=1)
        iqr = q75 - q25
        p95_05 = q95 - q05
        # Teager-Kaiser Energy Operator (TKEO): x[n]^2 - x[n-1]*x[n+1]
        tkeo = sig[:, 1:-1] ** 2 - sig[:, :-2] * sig[:, 2:]
        tkeo_mean = np.mean(np.abs(tkeo), axis=1)
        tkeo_std = np.std(tkeo, axis=1)

        add_feat(f"{sig_name}_rms", rms)
        add_feat(f"{sig_name}_std", std)
        add_feat(f"{sig_name}_iqr", iqr)
        add_feat(f"{sig_name}_p95_05", p95_05)
        add_feat(f"{sig_name}_tkeo_mean", tkeo_mean)
        add_feat(f"{sig_name}_tkeo_std", tkeo_std)

    # 2. Lag-1, Lag-2 autocorrelation & zero-crossing rate on acc_mag / gyro_mag (mean-centered)
    for sig_name, sig in [("acc_mag", acc_mag), ("gyro_mag", gyro_mag)]:
        s0 = sig - np.mean(sig, axis=1, keepdims=True)
        var = np.sum(s0 ** 2, axis=1) + eps
        ac1 = np.sum(s0[:, :-1] * s0[:, 1:], axis=1) / var
        ac2 = np.sum(s0[:, :-2] * s0[:, 2:], axis=1) / var
        zcr = np.mean((s0[:, :-1] * s0[:, 1:]) < 0, axis=1)
        add_feat(f"{sig_name}_ac1", ac1)
        add_feat(f"{sig_name}_ac2", ac2)
        add_feat(f"{sig_name}_zcr", zcr)

    # 3. Accel-Gyro magnitude coupling (Pearson correlation)
    am0 = acc_mag - np.mean(acc_mag, axis=1, keepdims=True)
    gm0 = gyro_mag - np.mean(gyro_mag, axis=1, keepdims=True)
    ag_corr = np.sum(am0 * gm0, axis=1) / (
        np.sqrt(np.sum(am0 ** 2, axis=1) * np.sum(gm0 ** 2, axis=1)) + eps
    )
    add_feat("acc_gyro_mag_corr", ag_corr)

    # 4. Fine-grained spectral features on acc_mag & gyro_mag (Hann-windowed FFT)
    hann = np.hanning(T)[None, :]
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    bands = [
        ("b05_3", 0.5, 3.0),
        ("b3_4", 3.0, 4.0),
        ("b4_6", 4.0, 6.0),
        ("b6_8", 6.0, 8.0),
        ("b8_12", 8.0, 12.0),
        ("b12_20", 12.0, 20.0),
    ]
    valid_mask = (freqs >= 0.5) & (freqs <= 20.0)
    f_valid = freqs[valid_mask]

    for sig_name, sig in [("acc_mag", acc_mag), ("gyro_mag", gyro_mag)]:
        s0 = (sig - np.mean(sig, axis=1, keepdims=True)) * hann
        psd = (np.abs(np.fft.rfft(s0, axis=1)) ** 2) / T
        psd_valid = psd[:, valid_mask]
        total_p = np.sum(psd_valid, axis=1) + eps
        p_norm = psd_valid / total_p[:, None]

        # Spectral entropy, peak freq, peak sharpness
        spec_ent = -np.sum(p_norm * np.log(p_norm + eps), axis=1) / np.log(len(f_valid))
        peak_idx = np.argmax(psd_valid, axis=1)
        peak_freq = f_valid[peak_idx]
        peak_ratio = np.max(psd_valid, axis=1) / (np.mean(psd_valid, axis=1) + eps)

        add_feat(f"{sig_name}_spec_entropy", spec_ent)
        add_feat(f"{sig_name}_peak_freq", peak_freq)
        add_feat(f"{sig_name}_peak_sharpness", peak_ratio)

        band_powers = {}
        for bname, flo, fhi in bands:
            m = (freqs >= flo) & (freqs < fhi)
            bp = np.sum(psd[:, m], axis=1)
            band_powers[bname] = bp
            add_feat(f"{sig_name}_rel_{bname}", bp / total_p)

        # Clinical tremor ratios (PD 4-6Hz vs Essential/Postural 6-12Hz vs Slow 0.5-3Hz)
        p_pd = band_powers["b4_6"]
        p_et = band_powers["b6_8"] + band_powers["b8_12"]
        p_tremor = band_powers["b3_4"] + band_powers["b4_6"] + band_powers["b6_8"]
        p_slow = band_powers["b05_3"]
        add_feat(f"{sig_name}_pd_vs_et_ratio", np.log1p(p_pd / (p_et + eps)))
        add_feat(f"{sig_name}_tremor_vs_slow_ratio", np.log1p(p_tremor / (p_slow + eps)))

    # 5. Cross-axis variance anisotropy (max axis std / sum axis stds)
    acc_axis_std = np.std(acc_dt, axis=1)  # (N, 3)
    gyro_axis_std = np.std(gyro_dt, axis=1)  # (N, 3)
    add_feat("acc_axis_anisotropy", np.max(acc_axis_std, axis=1) / (np.sum(acc_axis_std, axis=1) + eps))
    add_feat("gyro_axis_anisotropy", np.max(gyro_axis_std, axis=1) / (np.sum(gyro_axis_std, axis=1) + eps))

    X_rich = np.column_stack(feats)
    X_rich = np.nan_to_num(X_rich, nan=0.0, posinf=0.0, neginf=0.0)
    return X_rich, names


def prepare_dl_tensor(X_raw: np.ndarray) -> np.ndarray:
    """
    Build 8-channel normalized waveform tensor (N, 8, 512):
    [acc_dt_xyz (3), gyro_dt_xyz (3), acc_mag (1), gyro_mag (1)]
    Per-window z-score on each channel? No: keep relative amplitude across windows
    with a global robust scale or log1p-compressed magnitude + per-channel std norm.
    We use log1p(abs(x))*sign(x) so extreme spikes don't crush normal tremor.
    """
    acc = X_raw[:, :, :3].astype(np.float32)
    gyro = X_raw[:, :, 3:6].astype(np.float32)
    acc_dt = acc - np.mean(acc, axis=1, keepdims=True)
    gyro_dt = gyro - np.mean(gyro, axis=1, keepdims=True)
    acc_mag = np.linalg.norm(acc_dt, axis=2, keepdims=True)
    gyro_mag = np.linalg.norm(gyro_dt, axis=2, keepdims=True)
    X_8 = np.concatenate([acc_dt, gyro_dt, acc_mag, gyro_mag], axis=2)  # (N, 512, 8)
    X_8 = np.sign(X_8) * np.log1p(np.abs(X_8))
    return np.transpose(X_8, (0, 2, 1)).astype(np.float32)  # (N, 8, 512)


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.SiLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + self.shortcut(x))


class MultiScaleResNet1D(nn.Module):
    def __init__(self, in_ch: int = 8, num_classes: int = 3) -> None:
        super().__init__()
        # Stride-2 multi-scale stem (kernel 3, 7, 15) halves 512->256 immediately for fast CPU training
        self.stem3 = nn.Sequential(nn.Conv1d(in_ch, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm1d(16), nn.SiLU())
        self.stem7 = nn.Sequential(nn.Conv1d(in_ch, 16, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(16), nn.SiLU())
        self.stem15 = nn.Sequential(nn.Conv1d(in_ch, 16, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(16), nn.SiLU())
        self.stage1 = ResBlock1D(48, 48, kernel_size=5, stride=2, dropout=0.15)
        self.stage2 = ResBlock1D(48, 96, kernel_size=5, stride=2, dropout=0.20)
        self.stage3 = ResBlock1D(96, 128, kernel_size=3, stride=2, dropout=0.25)
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(128 * 2, 96),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = torch.cat([self.stem3(x), self.stem7(x), self.stem15(x)], dim=1)
        h = self.stage3(self.stage2(self.stage1(s)))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(pooled)


def evaluate_patient_level(patient_ids: np.ndarray, y_true_win: np.ndarray, probs_win: np.ndarray) -> dict[str, float]:
    df = pd.DataFrame({
        "patient_id": patient_ids,
        "y": y_true_win,
        "p0": probs_win[:, 0],
        "p1": probs_win[:, 1],
        "p2": probs_win[:, 2],
    })
    pat = df.groupby("patient_id").agg({"y": "first", "p0": "mean", "p1": "mean", "p2": "mean"})
    yt = pat["y"].to_numpy(dtype=int)
    yp = np.argmax(pat[["p0", "p1", "p2"]].to_numpy(), axis=1)
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "y_true": yt,
        "y_pred": yp,
        "probs": pat[["p0", "p1", "p2"]].to_numpy(),
    }


def train_resnet_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    pids_val: np.ndarray,
    X_te: np.ndarray,
    epochs: int = 18,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(RANDOM_STATE)
    device = torch.device("cpu")

    # Channel-wise standardization fitted strictly on X_tr
    ch_mean = X_tr.mean(axis=(0, 2), keepdims=True)
    ch_std = X_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    X_tr_n = (X_tr - ch_mean) / ch_std
    X_val_n = (X_val - ch_mean) / ch_std
    X_te_n = (X_te - ch_mean) / ch_std

    counts = np.bincount(y_tr, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    model = MultiScaleResNet1D(in_ch=8, num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr.astype(np.int64))),
        batch_size=batch_size,
        shuffle=True,
    )

    best_score = -1.0
    best_state = None
    best_val_probs = None

    def predict_probs(arr: np.ndarray) -> np.ndarray:
        model.eval()
        out_list = []
        with torch.no_grad():
            for i in range(0, len(arr), 512):
                xb = torch.from_numpy(arr[i : i + 512]).to(device)
                logits = model(xb)
                out_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(out_list)

    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            # Lightweight time-shift + amplitude scale augmentation
            if np.random.rand() < 0.7:
                shift = np.random.randint(-24, 25)
                xb = torch.roll(xb, shifts=shift, dims=-1)
                scale = 0.85 + 0.30 * torch.rand((xb.size(0), 1, 1), device=device)
                xb = xb * scale
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_probs = predict_probs(X_val_n)
        val_m = evaluate_patient_level(pids_val, y_val, val_probs)
        score = 0.5 * val_m["accuracy"] + 0.5 * val_m["macro_f1"]
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = val_probs

    if best_state is not None:
        model.load_state_dict(best_state)
    te_probs = predict_probs(X_te_n)
    return best_val_probs, te_probs


def main() -> None:
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, torch.get_num_threads() or 4))

    print("Loading PADS frequency features & raw waveforms...")
    df = pd.read_csv(FEAT_CSV)
    folds = pd.read_csv(FOLD_CSV)
    freq_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    y_all = df["label"].astype(int).map(map_6_to_3).to_numpy()
    pids_all = df["patient_id"].to_numpy()

    X_raw = np.load(RAW_NPY, mmap_mode="r")
    print(f"Extracting 54 rich single-window features from {X_raw.shape}...")
    X_rich, rich_names = extract_rich_window_features_batch(np.asarray(X_raw), fs=FS)
    X_tab = np.hstack([df[freq_cols].to_numpy(dtype=np.float32), X_rich])
    X_dl = prepare_dl_tensor(np.asarray(X_raw))
    print(f"Feature matrix: {X_tab.shape}, DL tensor: {X_dl.shape} ({time.time() - t0:.1f}s)")

    models = ["XGB_RICH", "HGB_RICH", "RESNET1D_RAW", "HYBRID_BLEND"]
    fold_results: dict[str, list[dict[str, float]]] = {m: [] for m in models}
    pooled_true: dict[str, list[int]] = {m: [] for m in models}
    pooled_pred: dict[str, list[int]] = {m: [] for m in models}

    for fold_num in range(1, 6):
        ft0 = time.time()
        fsub = folds[folds["fold"] == fold_num]
        tr_pids = set(fsub[fsub["split"] == "train"]["patient_id"])
        va_pids = set(fsub[fsub["split"] == "validation"]["patient_id"])
        te_pids = set(fsub[fsub["split"] == "test"]["patient_id"])

        tr_mask = np.isin(pids_all, list(tr_pids))
        va_mask = np.isin(pids_all, list(va_pids))
        te_mask = np.isin(pids_all, list(te_pids))
        trva_mask = tr_mask | va_mask

        # 1. XGBoost on rich features (early-stop on val, refit on train+val)
        xgb_val = XGBClassifier(
            n_estimators=600,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=5,
            reg_lambda=3.0,
            reg_alpha=0.5,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            early_stopping_rounds=40,
            tree_method="hist",
            n_jobs=4,
            random_state=RANDOM_STATE,
            verbosity=0,
        )
        xgb_val.fit(
            X_tab[tr_mask],
            y_all[tr_mask],
            sample_weight=compute_sample_weight("balanced", y_all[tr_mask]),
            eval_set=[(X_tab[va_mask], y_all[va_mask])],
            verbose=False,
        )
        best_trees = max(50, int((xgb_val.best_iteration or 200) * 1.15))
        p_xgb_val = xgb_val.predict_proba(X_tab[va_mask])

        xgb_full = XGBClassifier(
            n_estimators=best_trees,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=5,
            reg_lambda=3.0,
            reg_alpha=0.5,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=4,
            random_state=RANDOM_STATE,
            verbosity=0,
        )
        xgb_full.fit(
            X_tab[trva_mask],
            y_all[trva_mask],
            sample_weight=compute_sample_weight("balanced", y_all[trva_mask]),
        )
        p_xgb_te = xgb_full.predict_proba(X_tab[te_mask])

        # 2. HistGradientBoostingClassifier on train+val
        hgb_val = HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=5,
            learning_rate=0.04,
            l2_regularization=2.0,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        )
        hgb_val.fit(X_tab[tr_mask], y_all[tr_mask], sample_weight=compute_sample_weight("balanced", y_all[tr_mask]))
        p_hgb_val = hgb_val.predict_proba(X_tab[va_mask])

        hgb_full = HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=5,
            learning_rate=0.04,
            l2_regularization=2.0,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        )
        hgb_full.fit(X_tab[trva_mask], y_all[trva_mask], sample_weight=compute_sample_weight("balanced", y_all[trva_mask]))
        p_hgb_te = hgb_full.predict_proba(X_tab[te_mask])

        # 3. PyTorch Multi-Scale 1D-ResNet-SE on raw (512, 8)
        p_dl_val, p_dl_te = train_resnet_fold(
            X_dl[tr_mask],
            y_all[tr_mask],
            X_dl[va_mask],
            y_all[va_mask],
            pids_all[va_mask],
            X_dl[te_mask],
            epochs=10,
            batch_size=512,
        )

        # 4. Select best blend weights strictly on validation fold
        best_w = (0.4, 0.3, 0.3)
        best_vscore = -1.0
        for w1 in [0.2, 0.35, 0.5, 0.6]:
            for w2 in [0.1, 0.25, 0.4]:
                w3 = round(1.0 - w1 - w2, 4)
                if w3 < 0:
                    continue
                pv = w1 * p_xgb_val + w2 * p_hgb_val + w3 * p_dl_val
                vm = evaluate_patient_level(pids_all[va_mask], y_all[va_mask], pv)
                sc = 0.5 * vm["accuracy"] + 0.5 * vm["macro_f1"]
                if sc > best_vscore:
                    best_vscore = sc
                    best_w = (w1, w2, w3)

        p_blend_te = best_w[0] * p_xgb_te + best_w[1] * p_hgb_te + best_w[2] * p_dl_te

        for m_name, p_te in [
            ("XGB_RICH", p_xgb_te),
            ("HGB_RICH", p_hgb_te),
            ("RESNET1D_RAW", p_dl_te),
            ("HYBRID_BLEND", p_blend_te),
        ]:
            ev = evaluate_patient_level(pids_all[te_mask], y_all[te_mask], p_te)
            fold_results[m_name].append({
                "fold": fold_num,
                "accuracy": ev["accuracy"],
                "macro_f1": ev["macro_f1"],
                "balanced_accuracy": ev["balanced_accuracy"],
            })
            pooled_true[m_name].extend(ev["y_true"].tolist())
            pooled_pred[m_name].extend(ev["y_pred"].tolist())

        print(
            f"Fold {fold_num} ({time.time() - ft0:.1f}s) | w={best_w} | "
            + " | ".join(
                f"{m}: {fold_results[m][-1]['accuracy']:.4f}/{fold_results[m][-1]['macro_f1']:.4f}"
                for m in models
            )
        )

    summary = {"baseline_reference": {"accuracy": 0.6480, "macro_f1": 0.5961, "balanced_accuracy": 0.6156}, "models": {}}
    for m in models:
        rep = classification_report(
            pooled_true[m], pooled_pred[m], target_names=CLASS_NAMES_3, output_dict=True, zero_division=0
        )
        summary["models"][m] = {
            "fold_mean": {
                "accuracy": round(float(np.mean([x["accuracy"] for x in fold_results[m]])), 4),
                "accuracy_std": round(float(np.std([x["accuracy"] for x in fold_results[m]])), 4),
                "macro_f1": round(float(np.mean([x["macro_f1"] for x in fold_results[m]])), 4),
                "macro_f1_std": round(float(np.std([x["macro_f1"] for x in fold_results[m]])), 4),
                "balanced_accuracy": round(float(np.mean([x["balanced_accuracy"] for x in fold_results[m]])), 4),
            },
            "per_class_recall": {c: round(float(rep[c]["recall"]), 4) for c in CLASS_NAMES_3},
            "per_class_precision": {c: round(float(rep[c]["precision"]), 4) for c in CLASS_NAMES_3},
            "folds": fold_results[m],
        }

    out_path = RESULT_DIR / "upgrade_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FINAL 5-FOLD SUMMARY ===")
    print(json.dumps({m: summary["models"][m]["fold_mean"] for m in models}, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
