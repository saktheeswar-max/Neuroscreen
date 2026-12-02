"""
NeuroScreen - Fast 3-Class Tabular Ensemble & Artifact Builder (v2)

Benchmarks on the exact 5 patient-level PADS folds (train+val -> test):
  - XGB_RICH (150 features)
  - HGB_RICH (150 features)
  - ET_RICH (ExtraTrees on 150 features)
  - TAB_BLEND (0.5 * HGB_RICH + 0.5 * XGB_RICH)
  - HIER_2STAGE (2-stage binary HGB: Healthy vs Disorder, then PD vs Non-PD)

Trains the final full-dataset v2 ensemble and saves it to:
  ai/models/experiments/pads_3class_v2/
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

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
)

RESULT_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results" / "phase3_3class_upgrade"
MODEL_V2_DIR = PROJECT_ROOT / "ai" / "models" / "experiments" / "pads_3class_v2"


def main() -> None:
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_V2_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEAT_CSV)
    folds = pd.read_csv(FOLD_CSV)
    freq_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    y_all = df["label"].astype(int).map(map_6_to_3).to_numpy()
    pids_all = df["patient_id"].to_numpy()

    X_raw = np.load(RAW_NPY, mmap_mode="r")
    X_rich, rich_names = extract_rich_window_features_batch(np.asarray(X_raw), fs=FS)
    X_tab = np.hstack([df[freq_cols].to_numpy(dtype=np.float32), X_rich])
    all_feature_names = freq_cols + rich_names
    print(f"Loaded {X_tab.shape} in {time.time() - t0:.1f}s", flush=True)

    model_names = ["XGB_RICH", "HGB_RICH", "ET_RICH", "TAB_BLEND_XH", "HIER_2STAGE_HGB"]
    fold_results: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
    pooled_true: dict[str, list[int]] = {m: [] for m in model_names}
    pooled_pred: dict[str, list[int]] = {m: [] for m in model_names}

    for fold_num in range(1, 6):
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

        # 1. XGB_RICH (early-stop on val, refit on train+val)
        xgb_val = XGBClassifier(
            n_estimators=600, max_depth=4, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_lambda=3.0, reg_alpha=0.5, objective="multi:softprob",
            num_class=3, eval_metric="mlogloss", early_stopping_rounds=40,
            tree_method="hist", n_jobs=4, random_state=RANDOM_STATE, verbosity=0,
        )
        xgb_val.fit(
            X_tab[tr_mask], y_all[tr_mask],
            sample_weight=compute_sample_weight("balanced", y_all[tr_mask]),
            eval_set=[(X_tab[va_mask], y_all[va_mask])], verbose=False,
        )
        best_trees = max(60, int((xgb_val.best_iteration or 200) * 1.15))

        xgb_full = XGBClassifier(
            n_estimators=best_trees, max_depth=4, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
            reg_lambda=3.0, reg_alpha=0.5, objective="multi:softprob",
            num_class=3, eval_metric="mlogloss",
            tree_method="hist", n_jobs=4, random_state=RANDOM_STATE, verbosity=0,
        )
        xgb_full.fit(X_tab[trva_mask], y_trva, sample_weight=sw_trva)
        p_xgb = xgb_full.predict_proba(X_tab[te_mask])

        # 2. HGB_RICH
        hgb_full = HistGradientBoostingClassifier(
            max_iter=260, max_depth=5, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
        )
        hgb_full.fit(X_tab[trva_mask], y_trva, sample_weight=sw_trva)
        p_hgb = hgb_full.predict_proba(X_tab[te_mask])

        # 3. ExtraTrees_RICH
        et_full = ExtraTreesClassifier(
            n_estimators=300, max_depth=18, min_samples_leaf=8,
            class_weight="balanced", n_jobs=4, random_state=RANDOM_STATE,
        )
        et_full.fit(X_tab[trva_mask], y_trva)
        p_et = et_full.predict_proba(X_tab[te_mask])

        # 4. Blend (50% HGB + 50% XGB)
        p_blend = 0.5 * p_hgb + 0.5 * p_xgb

        # 5. 2-Stage Hierarchical HGB
        y_s1 = (y_trva > 0).astype(int)  # 0=Healthy, 1=Disorder
        s1 = HistGradientBoostingClassifier(
            max_iter=240, max_depth=5, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
        )
        s1.fit(X_tab[trva_mask], y_s1, sample_weight=compute_sample_weight("balanced", y_s1))
        dis_mask = y_trva > 0
        y_s2 = (y_trva[dis_mask] == 2).astype(int)  # 0=PD, 1=Non-PD
        s2 = HistGradientBoostingClassifier(
            max_iter=240, max_depth=5, learning_rate=0.04,
            l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
        )
        s2.fit(X_tab[trva_mask][dis_mask], y_s2, sample_weight=compute_sample_weight("balanced", y_s2))
        ps1 = s1.predict_proba(X_tab[te_mask])  # [P(Healthy), P(Disorder)]
        ps2 = s2.predict_proba(X_tab[te_mask])  # [P(PD|Dis), P(NonPD|Dis)]
        p_hier = np.column_stack([ps1[:, 0], ps1[:, 1] * ps2[:, 0], ps1[:, 1] * ps2[:, 1]])

        for m_name, p_te in [
            ("XGB_RICH", p_xgb),
            ("HGB_RICH", p_hgb),
            ("ET_RICH", p_et),
            ("TAB_BLEND_XH", p_blend),
            ("HIER_2STAGE_HGB", p_hier),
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
            f"Fold {fold_num} | " + " | ".join(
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

    # Train full-dataset v2 ensemble (HGB_RICH + XGB_RICH) for backend deployment
    sw_all = compute_sample_weight("balanced", y_all)
    xgb_prod = XGBClassifier(
        n_estimators=280, max_depth=4, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
        reg_lambda=3.0, reg_alpha=0.5, objective="multi:softprob",
        num_class=3, eval_metric="mlogloss",
        tree_method="hist", n_jobs=4, random_state=RANDOM_STATE, verbosity=0,
    )
    xgb_prod.fit(X_tab, y_all, sample_weight=sw_all)
    xgb_prod.save_model(str(MODEL_V2_DIR / "xgb_3class_v2.json"))

    hgb_prod = HistGradientBoostingClassifier(
        max_iter=260, max_depth=5, learning_rate=0.04,
        l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
    )
    hgb_prod.fit(X_tab, y_all, sample_weight=sw_all)
    joblib.dump(hgb_prod, MODEL_V2_DIR / "hgb_3class_v2.joblib")

    best_key = max(summary["models"].keys(), key=lambda k: (summary["models"][k]["fold_mean"]["macro_f1"], summary["models"][k]["fold_mean"]["accuracy"]))
    meta = {
        "version": "2.0.0",
        "classes": CLASS_NAMES_3,
        "num_features": len(all_feature_names),
        "freq_features_count": len(freq_cols),
        "rich_features_count": len(rich_names),
        "feature_names": all_feature_names,
        "best_cv_model": best_key,
        "cv_results": summary["models"],
    }
    (MODEL_V2_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (RESULT_DIR / "fast_ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== FAST ENSEMBLE 5-FOLD SUMMARY ===", flush=True)
    print(json.dumps({m: summary["models"][m]["fold_mean"] for m in model_names}, indent=2), flush=True)
    print(f"Best model: {best_key} | Artifacts saved to {MODEL_V2_DIR}", flush=True)


if __name__ == "__main__":
    main()
