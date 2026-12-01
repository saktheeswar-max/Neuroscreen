"""
NeuroScreen - 3-Class Movement Disorder Experiment (6-Class -> 3-Class)

Maps the 6 PADS classes into 3 well-populated clinical groups:
  0: Healthy (79 patients)
  1: Parkinson's (276 patients)
  2: Non-PD Movement Disorders (114 patients: ET + AP + MS + Other)

Saves results to ai/evaluation/results/phase3_3class/ and candidate model
to ai/models/experiments/pads_xgboost_3class_v1/ without overwriting any
existing production model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

RANDOM_STATE = 42
CLASS_NAMES_3 = ["Healthy", "Parkinson's", "Non-PD Movement Disorders"]
METADATA_COLUMNS = ["sample_index", "patient_id", "true_class", "label", "task", "wrist"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEAT_CSV = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads" / "ml_features" / "frequency_domain_features.csv"
FOLD_CSV = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads" / "patient_fold_assignments.csv"
RESULT_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results" / "phase3_3class"
MODEL_OUT_DIR = PROJECT_ROOT / "ai" / "models" / "experiments" / "pads_xgboost_3class_v1"


def map_6_to_3(label: int) -> int:
    if label == 0:
        return 0
    if label == 1:
        return 1
    return 2


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEAT_CSV)
    folds = pd.read_csv(FOLD_CSV)
    feature_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    df["label3"] = df["label"].astype(int).map(map_6_to_3)

    cfg = {
        "n_estimators": 250,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 2.0,
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": RANDOM_STATE,
        "verbosity": 0,
    }

    fold_metrics = []
    pooled_true, pooled_pred = [], []

    for fold_num in range(1, 6):
        fsub = folds[folds["fold"] == fold_num]
        tr_pids = set(fsub[fsub["split"] == "train"]["patient_id"])
        te_pids = set(fsub[fsub["split"] == "test"]["patient_id"])

        tr_df = df[df["patient_id"].isin(tr_pids)]
        te_df = df[df["patient_id"].isin(te_pids)]

        X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
        y_tr = tr_df["label3"].to_numpy(dtype=int)
        X_te = te_df[feature_cols].to_numpy(dtype=np.float32)

        clf = XGBClassifier(**cfg)
        clf.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
        probs = clf.predict_proba(X_te)

        eval_df = te_df[["patient_id", "label3"]].copy()
        for k in range(3):
            eval_df[f"p{k}"] = probs[:, k]
        pat_prob = eval_df.groupby("patient_id").agg(
            {"label3": "first", "p0": "mean", "p1": "mean", "p2": "mean"}
        )
        y_true = pat_prob["label3"].to_numpy(dtype=int)
        y_pred = np.argmax(pat_prob[["p0", "p1", "p2"]].to_numpy(), axis=1)

        fold_metrics.append(
            {
                "fold": fold_num,
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            }
        )
        pooled_true.extend(y_true.tolist())
        pooled_pred.extend(y_pred.tolist())

    # Fit full candidate model for artifact archival (in experiments/ only)
    X_all = df[feature_cols].to_numpy(dtype=np.float32)
    y_all = df["label3"].to_numpy(dtype=int)
    final_clf = XGBClassifier(**cfg)
    final_clf.fit(X_all, y_all, sample_weight=compute_sample_weight("balanced", y_all))
    final_clf.save_model(str(MODEL_OUT_DIR / "xgboost_3class_model.json"))

    report = classification_report(
        pooled_true, pooled_pred, target_names=CLASS_NAMES_3, output_dict=True, zero_division=0
    )
    summary = {
        "experiment": "EXP-MC-3CLASS-XGB-FREQ",
        "classes": CLASS_NAMES_3,
        "fold_mean": {
            "accuracy": float(np.mean([m["accuracy"] for m in fold_metrics])),
            "accuracy_std": float(np.std([m["accuracy"] for m in fold_metrics])),
            "macro_f1": float(np.mean([m["macro_f1"] for m in fold_metrics])),
            "macro_f1_std": float(np.std([m["macro_f1"] for m in fold_metrics])),
            "balanced_accuracy": float(np.mean([m["balanced_accuracy"] for m in fold_metrics])),
            "balanced_accuracy_std": float(np.std([m["balanced_accuracy"] for m in fold_metrics])),
        },
        "per_class_pooled": {name: report[name] for name in CLASS_NAMES_3},
        "folds": fold_metrics,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["fold_mean"], indent=2))
    print("Per-class recall:", {c: round(summary["per_class_pooled"][c]["recall"], 4) for c in CLASS_NAMES_3})


if __name__ == "__main__":
    main()
