"""
NeuroScreen - Phase 3 Multiclass 6-Class Improvement Experiments

Compares:
1. EXP-MC-WIN-XGB-FREQ: Window-level 96 frequency-domain features + XGBoost (baseline reference).
2. EXP-MC-WIN-XGB-COMB: Window-level 120 combined features + XGBoost.
3. EXP-MC-PAT-XGB: Participant-level summary features (mean/std across windows +
   active vs relaxed task summary) + XGBoost tuned on validation Macro-F1.
4. EXP-MC-PAT-LR: Participant-level summary features + StandardScaler +
   Balanced LogisticRegression tuned on validation Macro-F1.
5. EXP-MC-PAT-ET: Participant-level summary features + Balanced ExtraTrees.

All feature selection/scaling/hyperparameter tuning uses TRAIN + VALIDATION only
within each of the 5 participant-level folds. TEST is evaluated once per fold.

Reproducible command:
    python ai/training/run_phase3_multiclass_experiments.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

RANDOM_STATE = 42
CLASS_NAMES = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders",
]
CLASS_IDS = list(range(len(CLASS_NAMES)))
METADATA_COLUMNS = ["sample_index", "patient_id", "true_class", "label", "task", "wrist"]
ACTIVE_TASKS = {"HoldWeight", "LiftHold", "StretchHold", "PointFinger", "TouchIndex", "TouchNose", "DrinkGlas", "CrossArms", "Entrainment"}
REST_TASKS = {"Relaxed", "RelaxedTask"}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads" / "ml_features"
FOLD_FILE = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads" / "patient_fold_assignments.csv"
RESULT_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results" / "phase3_multiclass"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_participant_features(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate window-level features to one row per participant without using labels."""
    overall_mean = df.groupby("patient_id")[feature_cols].mean().add_suffix("__mean")
    overall_std = df.groupby("patient_id")[feature_cols].std(ddof=0).fillna(0.0).add_suffix("__std")

    active_df = df[df["task"].isin(ACTIVE_TASKS)]
    active_mean = active_df.groupby("patient_id")[feature_cols].mean().add_suffix("__active_mean")

    rest_df = df[df["task"].isin(REST_TASKS)]
    rest_mean = rest_df.groupby("patient_id")[feature_cols].mean().add_suffix("__rest_mean")

    meta = df.groupby("patient_id", as_index=True).agg(label=("label", "first"), true_class=("true_class", "first"))

    combined = pd.concat([meta, overall_mean, overall_std, active_mean, rest_mean], axis=1).fillna(0.0).reset_index()
    pat_feature_cols = [c for c in combined.columns if c not in {"patient_id", "label", "true_class"}]
    return combined, pat_feature_cols


def evaluate_participant_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, np.clip(probs, 1e-7, 1.0), labels=CLASS_IDS)),
        "y_pred": y_pred,
    }


def run_window_xgb_experiment(
    exp_id: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    folds: pd.DataFrame,
) -> dict[str, Any]:
    base_cfg = {
        "n_estimators": 250,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 2.0,
        "objective": "multi:softprob",
        "num_class": 6,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": RANDOM_STATE,
        "verbosity": 0,
    }
    fold_rows = []
    pooled_true, pooled_pred, pooled_prob = [], [], []

    for fold_num in range(1, 6):
        fsub = folds[folds["fold"] == fold_num]
        tr_pids = set(fsub[fsub["split"] == "train"]["patient_id"])
        te_pids = set(fsub[fsub["split"] == "test"]["patient_id"])

        tr_df = df[df["patient_id"].isin(tr_pids)]
        te_df = df[df["patient_id"].isin(te_pids)]

        X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
        y_tr = tr_df["label"].to_numpy(dtype=int)
        X_te = te_df[feature_cols].to_numpy(dtype=np.float32)

        weights = compute_sample_weight(class_weight="balanced", y=y_tr)
        clf = XGBClassifier(**base_cfg)
        clf.fit(X_tr, y_tr, sample_weight=weights)
        probs = clf.predict_proba(X_te)

        eval_df = te_df[["patient_id", "label"]].copy()
        for k in CLASS_IDS:
            eval_df[f"p{k}"] = probs[:, k]
        prob_cols = [f"p{k}" for k in CLASS_IDS]
        pat_prob = eval_df.groupby("patient_id").agg({"label": "first", **{c: "mean" for c in prob_cols}})
        y_true = pat_prob["label"].to_numpy(dtype=int)
        p_mat = pat_prob[prob_cols].to_numpy(dtype=np.float64)
        res = evaluate_participant_predictions(y_true, p_mat)

        fold_rows.append(
            {
                "fold": fold_num,
                "accuracy": res["accuracy"],
                "macro_f1": res["macro_f1"],
                "balanced_accuracy": res["balanced_accuracy"],
                "log_loss": res["log_loss"],
            }
        )
        pooled_true.extend(y_true.tolist())
        pooled_pred.extend(res["y_pred"].tolist())
        pooled_prob.append(p_mat)

    return summarize_multiclass_experiment(
        exp_id=exp_id,
        description=f"Window-level ({len(feature_cols)} features) XGBoost -> mean participant probability",
        config=base_cfg,
        fold_rows=fold_rows,
        pooled_true=np.array(pooled_true),
        pooled_pred=np.array(pooled_pred),
    )


def run_participant_experiment(
    exp_id: str,
    description: str,
    pat_df: pd.DataFrame,
    pat_cols: list[str],
    folds: pd.DataFrame,
    model_family: str,
) -> dict[str, Any]:
    fold_rows = []
    pooled_true, pooled_pred = [], []
    selected_configs = []

    for fold_num in range(1, 6):
        fsub = folds[folds["fold"] == fold_num]
        tr_pids = set(fsub[fsub["split"] == "train"]["patient_id"])
        va_pids = set(fsub[fsub["split"] == "validation"]["patient_id"])
        te_pids = set(fsub[fsub["split"] == "test"]["patient_id"])

        tr_df = pat_df[pat_df["patient_id"].isin(tr_pids)]
        va_df = pat_df[pat_df["patient_id"].isin(va_pids)]
        te_df = pat_df[pat_df["patient_id"].isin(te_pids)]

        X_tr = tr_df[pat_cols].to_numpy(dtype=np.float32)
        y_tr = tr_df["label"].to_numpy(dtype=int)
        X_va = va_df[pat_cols].to_numpy(dtype=np.float32)
        y_va = va_df["label"].to_numpy(dtype=int)
        X_te = te_df[pat_cols].to_numpy(dtype=np.float32)
        y_te = te_df["label"].to_numpy(dtype=int)

        if model_family == "xgb":
            candidates = [
                {"max_depth": d, "min_child_weight": mcw, "reg_lambda": reg}
                for d in (2, 3)
                for mcw in (1, 2)
                for reg in (2.0, 5.0)
            ]
            best_score = -1.0
            best_cfg = None
            best_model = None
            weights = compute_sample_weight(class_weight="balanced", y=y_tr)
            for cand in candidates:
                clf = XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.6,
                    objective="multi:softprob",
                    num_class=6,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    n_jobs=4,
                    random_state=RANDOM_STATE,
                    verbosity=0,
                    **cand,
                )
                clf.fit(X_tr, y_tr, sample_weight=weights)
                va_probs = clf.predict_proba(X_va)
                va_mf1 = f1_score(y_va, np.argmax(va_probs, axis=1), labels=CLASS_IDS, average="macro", zero_division=0)
                if va_mf1 > best_score:
                    best_score = va_mf1
                    best_cfg = cand
                    best_model = clf
            selected_configs.append({"fold": fold_num, "val_macro_f1": float(best_score), **best_cfg})
            te_probs = best_model.predict_proba(X_te)

        elif model_family == "lr":
            best_score = -1.0
            best_c = None
            best_model = None
            for c_val in (0.01, 0.05, 0.1, 0.5, 1.0):
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
                ])
                pipe.fit(X_tr, y_tr)
                va_probs = pipe.predict_proba(X_va)
                va_mf1 = f1_score(y_va, np.argmax(va_probs, axis=1), labels=CLASS_IDS, average="macro", zero_division=0)
                if va_mf1 > best_score:
                    best_score = va_mf1
                    best_c = c_val
                    best_model = pipe
            selected_configs.append({"fold": fold_num, "val_macro_f1": float(best_score), "C": best_c})
            te_probs = best_model.predict_proba(X_te)

        elif model_family == "et":
            best_score = -1.0
            best_cfg = None
            best_model = None
            for min_leaf in (1, 2, 4):
                clf = ExtraTreesClassifier(
                    n_estimators=400,
                    min_samples_leaf=min_leaf,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                    n_jobs=4,
                    random_state=RANDOM_STATE,
                )
                clf.fit(X_tr, y_tr)
                va_probs = clf.predict_proba(X_va)
                va_mf1 = f1_score(y_va, np.argmax(va_probs, axis=1), labels=CLASS_IDS, average="macro", zero_division=0)
                if va_mf1 > best_score:
                    best_score = va_mf1
                    best_cfg = {"min_samples_leaf": min_leaf}
                    best_model = clf
            selected_configs.append({"fold": fold_num, "val_macro_f1": float(best_score), **best_cfg})
            te_probs = best_model.predict_proba(X_te)

        else:
            raise ValueError(model_family)

        res = evaluate_participant_predictions(y_te, te_probs)
        fold_rows.append(
            {
                "fold": fold_num,
                "accuracy": res["accuracy"],
                "macro_f1": res["macro_f1"],
                "balanced_accuracy": res["balanced_accuracy"],
                "log_loss": res["log_loss"],
            }
        )
        pooled_true.extend(y_te.tolist())
        pooled_pred.extend(res["y_pred"].tolist())

    return summarize_multiclass_experiment(
        exp_id=exp_id,
        description=description,
        config={"model_family": model_family, "selected_per_fold": selected_configs},
        fold_rows=fold_rows,
        pooled_true=np.array(pooled_true),
        pooled_pred=np.array(pooled_pred),
    )


def summarize_multiclass_experiment(
    exp_id: str,
    description: str,
    config: dict[str, Any],
    fold_rows: list[dict[str, Any]],
    pooled_true: np.ndarray,
    pooled_pred: np.ndarray,
) -> dict[str, Any]:
    fdf = pd.DataFrame(fold_rows)
    report = classification_report(
        pooled_true,
        pooled_pred,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(pooled_true, pooled_pred, labels=CLASS_IDS).tolist()
    per_class_recall = {name: float(report[name]["recall"]) for name in CLASS_NAMES}
    return {
        "experiment_id": exp_id,
        "description": description,
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_STATE,
        "reproducible_command": "python ai/training/run_phase3_multiclass_experiments.py",
        "configuration": config,
        "fold_metrics": fold_rows,
        "five_fold_mean": {
            "accuracy_mean": float(fdf["accuracy"].mean()),
            "accuracy_std": float(fdf["accuracy"].std(ddof=1)),
            "macro_f1_mean": float(fdf["macro_f1"].mean()),
            "macro_f1_std": float(fdf["macro_f1"].std(ddof=1)),
            "balanced_accuracy_mean": float(fdf["balanced_accuracy"].mean()),
            "balanced_accuracy_std": float(fdf["balanced_accuracy"].std(ddof=1)),
            "log_loss_mean": float(fdf["log_loss"].mean()),
        },
        "pooled_per_class_recall": per_class_recall,
        "pooled_classification_report": report,
        "pooled_confusion_matrix": cm,
    }


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(FOLD_FILE)
    freq_path = FEAT_DIR / "frequency_domain_features.csv"
    comb_path = FEAT_DIR / "combined_features.csv"

    freq_df = pd.read_csv(freq_path)
    comb_df = pd.read_csv(comb_path)

    freq_cols = [c for c in freq_df.columns if c not in METADATA_COLUMNS]
    comb_cols = [c for c in comb_df.columns if c not in METADATA_COLUMNS]

    pat_freq_df, pat_freq_cols = build_participant_features(freq_df, freq_cols)
    pat_comb_df, pat_comb_cols = build_participant_features(comb_df, comb_cols)

    experiments = [
        run_window_xgb_experiment("EXP-MC-WIN-XGB-FREQ", freq_df, freq_cols, folds),
        run_window_xgb_experiment("EXP-MC-WIN-XGB-COMB", comb_df, comb_cols, folds),
        run_participant_experiment(
            "EXP-MC-PAT-XGB-COMB",
            f"Participant-aggregated combined features ({len(pat_comb_cols)} features) + Tuned XGBoost",
            pat_comb_df,
            pat_comb_cols,
            folds,
            "xgb",
        ),
        run_participant_experiment(
            "EXP-MC-PAT-LR-FREQ",
            f"Participant-aggregated frequency features ({len(pat_freq_cols)} features) + Balanced LogisticRegression",
            pat_freq_df,
            pat_freq_cols,
            folds,
            "lr",
        ),
        run_participant_experiment(
            "EXP-MC-PAT-LR-COMB",
            f"Participant-aggregated combined features ({len(pat_comb_cols)} features) + Balanced LogisticRegression",
            pat_comb_df,
            pat_comb_cols,
            folds,
            "lr",
        ),
        run_participant_experiment(
            "EXP-MC-PAT-ET-COMB",
            f"Participant-aggregated combined features ({len(pat_comb_cols)} features) + Balanced ExtraTrees",
            pat_comb_df,
            pat_comb_cols,
            folds,
            "et",
        ),
    ]

    summary_payload = {
        "dataset": {
            "frequency_domain_sha256": file_sha256(freq_path)[:16],
            "combined_sha256": file_sha256(comb_path)[:16],
            "participants": int(folds["patient_id"].nunique()),
            "folds": 5,
        },
        "experiments": experiments,
    }
    (RESULT_DIR / "multiclass_phase3_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    rows = []
    for exp in experiments:
        m = exp["five_fold_mean"]
        r = exp["pooled_per_class_recall"]
        rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "accuracy": round(m["accuracy_mean"], 4),
                "macro_f1": round(m["macro_f1_mean"], 4),
                "macro_f1_std": round(m["macro_f1_std"], 4),
                "balanced_acc": round(m["balanced_accuracy_mean"], 4),
                "log_loss": round(m["log_loss_mean"], 4),
                "rec_Healthy": round(r["Healthy"], 3),
                "rec_PD": round(r["Parkinson's"], 3),
                "rec_ET": round(r["Essential Tremor"], 3),
                "rec_AP": round(r["Atypical Parkinsonism"], 3),
                "rec_MS": round(r["Multiple Sclerosis"], 3),
                "rec_Other": round(r["Other Movement Disorders"], 3),
            }
        )
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(RESULT_DIR / "multiclass_phase3_comparison.csv", index=False)
    print("\n=== PHASE 3 MULTICLASS 5-FOLD COMPARISON ===")
    print(comp_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
