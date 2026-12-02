"""
NeuroScreen - v4 Benchmark: Residual MLP on Fused [MiniRocket + Rich] + XGB + HGB

Tests whether a PyTorch LayerNorm Residual MLP on [151 Rich + 1920 MiniRocket]
(early-stopped on validation fold) + 3-way blend with HGB_RICH and XGB_RICH
beats v3 (68.02% Acc / 0.6268 Macro-F1 / 65.14% Bal Acc) on the exact 5 PADS folds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from run_phase3_3class_minirocket import extract_minirocket_features
from run_phase3_3class_upgrade import (
    CLASS_NAMES_3,
    FEAT_CSV,
    FOLD_CSV,
    FS,
    METADATA_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_NPY,
    evaluate_patient_level,
    extract_rich_window_features_batch,
    map_6_to_3,
    prepare_dl_tensor,
)

RESULT_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results" / "phase3_3class_upgrade"
MODEL_V4_DIR = PROJECT_ROOT / "ai" / "models" / "experiments" / "pads_3class_v4"


class ResidualTabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, num_classes: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        return self.head(h)


def train_resmlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    pids_va: np.ndarray,
    X_te: np.ndarray,
    epochs: int = 22,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, int]:
    torch.manual_seed(RANDOM_STATE)
    device = torch.device("cpu")

    counts = np.bincount(y_tr, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    model = ResidualTabularMLP(in_dim=X_tr.shape[1], hidden_dim=256, num_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.int64))),
        batch_size=batch_size,
        shuffle=True,
    )

    def pred(arr: np.ndarray) -> np.ndarray:
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), 1024):
                xb = torch.from_numpy(arr[i : i + 1024]).to(device)
                outs.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
        return np.vstack(outs)

    best_sc = -1.0
    best_ep = epochs // 2
    best_state = None
    best_va_probs = None

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        vp = pred(X_va)
        vm = evaluate_patient_level(pids_va, y_va, vp)
        sc = 0.5 * vm["accuracy"] + 0.5 * vm["macro_f1"]
        if sc > best_sc:
            best_sc = sc
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_va_probs = vp

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_va_probs, pred(X_te), best_ep


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, torch.get_num_threads() or 4))

    df = pd.read_csv(FEAT_CSV)
    folds = pd.read_csv(FOLD_CSV)
    freq_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    y_all = df["label"].astype(int).map(map_6_to_3).to_numpy()
    pids_all = df["patient_id"].to_numpy()

    X_raw = np.load(RAW_NPY, mmap_mode="r")
    X_rich, _ = extract_rich_window_features_batch(np.asarray(X_raw), fs=FS)
    X_tab = np.hstack([df[freq_cols].to_numpy(dtype=np.float32), X_rich])
    X_dl = prepare_dl_tensor(np.asarray(X_raw))

    t0 = time.time()
    X_mr, mr_cfg = extract_minirocket_features(X_dl)
    X_fused = np.hstack([X_tab, X_mr]).astype(np.float32)
    print(f"Fused matrix {X_fused.shape} ready in {time.time() - t0:.1f}s", flush=True)

    model_names = ["RESMLP_FUSED", "BLEND_MLP_HGB", "BLEND_3WAY_MLP_HGB_XGB"]
    fold_results = {m: [] for m in model_names}
    pooled_true = {m: [] for m in model_names}
    pooled_pred = {m: [] for m in model_names}
    best_epochs = []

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

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_fused[tr_mask]).astype(np.float32)
        X_va_s = sc.transform(X_fused[va_mask]).astype(np.float32)
        X_te_s = sc.transform(X_fused[te_mask]).astype(np.float32)

        _, p_mlp, best_ep = train_resmlp_fold(
            X_tr_s, y_all[tr_mask], X_va_s, y_all[va_mask], pids_all[va_mask], X_te_s
        )
        best_epochs.append(best_ep)

        y_trva = y_all[trva_mask]
        sw_trva = compute_sample_weight("balanced", y_trva)

        hgb = HistGradientBoostingClassifier(
            max_iter=260, max_depth=5, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
        )
        hgb.fit(X_tab[trva_mask], y_trva, sample_weight=sw_trva)
        p_hgb = hgb.predict_proba(X_tab[te_mask])

        xgb = XGBClassifier(
            n_estimators=260, max_depth=4, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_lambda=3.0, reg_alpha=0.5, objective="multi:softprob",
            num_class=3, eval_metric="mlogloss",
            tree_method="hist", n_jobs=4, random_state=RANDOM_STATE, verbosity=0,
        )
        xgb.fit(X_tab[trva_mask], y_trva, sample_weight=sw_trva)
        p_xgb = xgb.predict_proba(X_tab[te_mask])

        p_blend2 = 0.45 * p_mlp + 0.55 * p_hgb
        p_blend3 = 0.35 * p_mlp + 0.40 * p_hgb + 0.25 * p_xgb

        for m_name, p_te in [
            ("RESMLP_FUSED", p_mlp),
            ("BLEND_MLP_HGB", p_blend2),
            ("BLEND_3WAY_MLP_HGB_XGB", p_blend3),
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
            f"Fold {fold_num} ({time.time() - ft0:.1f}s, ep={best_ep}) | "
            + " | ".join(
                f"{m}: {fold_results[m][-1]['accuracy']:.4f}/{fold_results[m][-1]['macro_f1']:.4f}"
                for m in model_names
            ),
            flush=True,
        )

    summary = {"v3_reference": {"accuracy": 0.6802, "macro_f1": 0.6268, "balanced_accuracy": 0.6514}, "models": {}}
    for m in model_names:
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
        }

    (RESULT_DIR / "v4_resmlp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V4 RESMLP 5-FOLD SUMMARY ===", flush=True)
    print(json.dumps({m: summary["models"][m]["fold_mean"] for m in model_names}, indent=2), flush=True)


if __name__ == "__main__":
    main()
