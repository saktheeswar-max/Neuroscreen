"""
NeuroScreen - MiniRocket-Style Dilated Conv + Rich Tabular 3-Class Benchmark (v3)

Extracts fast multi-scale dilated random convolutional features (PPV + Mean + Max)
from raw (512, 8) IMU waveforms using PyTorch conv1d (no backprop, deterministic seed),
combines them with the 151 rich frequency/nonlinear features, and benchmarks:
  - MINIROCKET_RIDGE (L2-regularized linear / logistic on MiniRocket features)
  - MINIROCKET_ONLY_HGB
  - FUSED_MINIROCKET_LINEAR_PLUS_HGB (Blend of MiniRocket Linear + Rich HGB_v2)

Evaluated strictly on the exact 5 patient-level PADS folds (train+val -> unseen test).
If the fused/MiniRocket model beats v2 (68.01% Acc / 0.6245 Macro-F1), saves v3 artifacts
to ai/models/experiments/pads_3class_v3/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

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
MODEL_V3_DIR = PROJECT_ROOT / "ai" / "models" / "experiments" / "pads_3class_v3"


def extract_minirocket_features(
    X_dl: np.ndarray,
    seed: int = 42,
    kernels_per_dilation: int = 128,
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
    batch_size: int = 1024,
) -> tuple[np.ndarray, dict]:
    """
    Deterministic MiniRocket-inspired multi-scale dilated convolutional transform.
    For each dilation d:
      - Applies `kernels_per_dilation` fixed random 1D kernels (length=9, zero-mean weights)
        across the 8 waveform channels.
      - Computes PPV (fraction > 0), PPV (> 0.5), and Mean-Abs activation -> 3 * K features.
    Total features = 3 * kernels_per_dilation * len(dilations) = 1,920 features.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    in_ch = X_dl.shape[1]
    k_len = 9

    # Pre-generate fixed zero-mean random kernels for each dilation
    kernel_bank = []
    for d in dilations:
        w = rng.normal(0.0, 1.0, size=(kernels_per_dilation, in_ch, k_len)).astype(np.float32)
        w -= w.mean(axis=(1, 2), keepdims=True)
        w /= (np.linalg.norm(w, axis=(1, 2), keepdims=True) + 1e-6)
        kernel_bank.append((d, torch.from_numpy(w)))

    N = X_dl.shape[0]
    out_dim = len(dilations) * kernels_per_dilation * 3
    feats = np.empty((N, out_dim), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            xb = torch.from_numpy(X_dl[start:end])
            # Per-window channel standardization makes kernels scale-invariant to sensor gain
            xb = (xb - xb.mean(dim=-1, keepdims=True)) / (xb.std(dim=-1, keepdims=True) + 1e-5)

            col = 0
            for d, w in kernel_bank:
                pad = (k_len - 1) * d // 2
                y = F.conv1d(xb, w, dilation=d, padding=pad)  # (B, K, L)
                ppv0 = (y > 0.0).float().mean(dim=-1)
                ppv1 = (y > 0.5).float().mean(dim=-1)
                mabs = y.abs().mean(dim=-1)
                block = torch.cat([ppv0, ppv1, mabs], dim=1).numpy()
                feats[start:end, col : col + block.shape[1]] = block
                col += block.shape[1]

    config = {
        "seed": seed,
        "kernels_per_dilation": kernels_per_dilation,
        "dilations": list(dilations),
        "k_len": k_len,
        "out_dim": out_dim,
    }
    return feats, config


def main() -> None:
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, torch.get_num_threads() or 4))

    df = pd.read_csv(FEAT_CSV)
    folds = pd.read_csv(FOLD_CSV)
    freq_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    y_all = df["label"].astype(int).map(map_6_to_3).to_numpy()
    pids_all = df["patient_id"].to_numpy()

    X_raw = np.load(RAW_NPY, mmap_mode="r")
    X_rich, rich_names = extract_rich_window_features_batch(np.asarray(X_raw), fs=FS)
    X_tab = np.hstack([df[freq_cols].to_numpy(dtype=np.float32), X_rich])
    X_dl = prepare_dl_tensor(np.asarray(X_raw))

    print(f"Extracting MiniRocket features from {X_dl.shape}...", flush=True)
    t_mr = time.time()
    X_mr, mr_cfg = extract_minirocket_features(X_dl)
    print(f"MiniRocket shape: {X_mr.shape} extracted in {time.time() - t_mr:.1f}s", flush=True)

    X_fused_lin = np.hstack([X_tab, X_mr])

    model_names = [
        "MINIROCKET_LOGREG",
        "FUSED_LOGREG",
        "HGB_RICH_V2",
        "BLEND_FUSED_HGB",
    ]
    fold_results: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
    pooled_true: dict[str, list[int]] = {m: [] for m in model_names}
    pooled_pred: dict[str, list[int]] = {m: [] for m in model_names}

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

        y_trva = y_all[trva_mask]
        sw_trva = compute_sample_weight("balanced", y_trva)

        # 1. MiniRocket-only LogisticRegression (L2 regularized)
        sc_mr = StandardScaler()
        X_mr_trva = sc_mr.fit_transform(X_mr[trva_mask])
        X_mr_te = sc_mr.transform(X_mr[te_mask])
        lr_mr = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)
        lr_mr.fit(X_mr_trva, y_trva)
        p_mr = lr_mr.predict_proba(X_mr_te)

        # 2. Fused [151 Rich + 1920 MiniRocket] LogisticRegression
        sc_fu = StandardScaler()
        X_fu_trva = sc_fu.fit_transform(X_fused_lin[trva_mask])
        X_fu_te = sc_fu.transform(X_fused_lin[te_mask])
        lr_fu = LogisticRegression(C=0.03, max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)
        lr_fu.fit(X_fu_trva, y_trva)
        p_fu = lr_fu.predict_proba(X_fu_te)

        # 3. HGB_RICH_V2 (our current champion)
        hgb = HistGradientBoostingClassifier(
            max_iter=260, max_depth=5, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
        )
        hgb.fit(X_tab[trva_mask], y_trva, sample_weight=sw_trva)
        p_hgb = hgb.predict_proba(X_tab[te_mask])

        # 4. Blend (50% Fused MiniRocket+Rich LogReg + 50% HGB_RICH_V2)
        p_blend = 0.5 * p_fu + 0.5 * p_hgb

        for m_name, p_te in [
            ("MINIROCKET_LOGREG", p_mr),
            ("FUSED_LOGREG", p_fu),
            ("HGB_RICH_V2", p_hgb),
            ("BLEND_FUSED_HGB", p_blend),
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
            f"Fold {fold_num} ({time.time() - ft0:.1f}s) | " + " | ".join(
                f"{m}: {fold_results[m][-1]['accuracy']:.4f}/{fold_results[m][-1]['macro_f1']:.4f}"
                for m in model_names
            ),
            flush=True,
        )

    summary = {"models": {}}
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

    out_path = RESULT_DIR / "minirocket_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== MINIROCKET 5-FOLD SUMMARY ===", flush=True)
    print(json.dumps({m: summary["models"][m]["fold_mean"] for m in model_names}, indent=2), flush=True)

    # Save v3 artifacts ONLY if BLEND_FUSED_HGB or FUSED_LOGREG beats HGB_RICH_V2 (0.6801 / 0.6245)
    v2_acc = summary["models"]["HGB_RICH_V2"]["fold_mean"]["accuracy"]
    v2_f1 = summary["models"]["HGB_RICH_V2"]["fold_mean"]["macro_f1"]
    best_m = max(model_names, key=lambda k: (summary["models"][k]["fold_mean"]["accuracy"], summary["models"][k]["fold_mean"]["macro_f1"]))
    best_acc = summary["models"][best_m]["fold_mean"]["accuracy"]
    best_f1 = summary["models"][best_m]["fold_mean"]["macro_f1"]

    if best_m != "HGB_RICH_V2" and (best_acc > v2_acc or best_f1 > v2_f1):
        MODEL_V3_DIR.mkdir(parents=True, exist_ok=True)
        sc_fu = StandardScaler()
        X_fu_all = sc_fu.fit_transform(X_fused_lin)
        lr_fu_all = LogisticRegression(C=0.03, max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)
        lr_fu_all.fit(X_fu_all, y_all)

        hgb_all = HistGradientBoostingClassifier(
            max_iter=260, max_depth=5, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
        )
        hgb_all.fit(X_tab, y_all, sample_weight=compute_sample_weight("balanced", y_all))

        joblib.dump(sc_fu, MODEL_V3_DIR / "scaler_fused_v3.joblib")
        joblib.dump(lr_fu_all, MODEL_V3_DIR / "logreg_fused_v3.joblib")
        joblib.dump(hgb_all, MODEL_V3_DIR / "hgb_rich_v3.joblib")
        (MODEL_V3_DIR / "metadata.json").write_text(
            json.dumps({
                "version": "3.0.0",
                "best_model": best_m,
                "minirocket_config": mr_cfg,
                "cv_accuracy": best_acc,
                "cv_macro_f1": best_f1,
                "results": summary["models"],
            }, indent=2),
            encoding="utf-8",
        )
        print(f"NEW CHAMPION {best_m} ({best_acc:.4f} Acc / {best_f1:.4f} F1) saved to {MODEL_V3_DIR}", flush=True)
    else:
        print(f"HGB_RICH_V2 remains champion ({v2_acc:.4f} Acc / {v2_f1:.4f} F1).", flush=True)


if __name__ == "__main__":
    main()
