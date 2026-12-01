"""
NeuroScreen - 3-Class Model Performance Boost Experiments (Zero Leakage)

Compares on the exact 5 patient-level PADS folds:
  1. 3-Class Window 96-Freq XGBoost (baseline reference: 64.80% Acc, 59.61% Macro-F1)
  2. 3-Class Window 120-Combined XGBoost (time + frequency)
  3. 3-Class Active-Task Window Aggregation (excludes relaxed/idle tasks)
  4. 3-Class Participant-Level Summary (mean/std + active_mean + rest_mean) + Tuned XGBoost
  5. 3-Class Participant-Level + Balanced ExtraTrees
  6. 3-Class Soft-Voting Ensemble (XGB + ExtraTrees + Balanced LogisticRegression)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

RANDOM_STATE = 42
CLASS_NAMES_3 = ["Healthy", "Parkinson's", "Non-PD Movement Disorders"]
METADATA_COLUMNS = ["sample_index", "patient_id", "true_class", "label", "task", "wrist"]
ACTIVE_TASKS = {
    "HoldWeight", "LiftHold", "StretchHold", "PointFinger",
    "TouchIndex", "TouchNose", "DrinkGlas", "CrossArms", "Entrainment",
}
REST_TASKS = {"Relaxed", "RelaxedTask"}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads" / "ml_features"
FOLD_CSV = PROJECT_ROOT / "ai" / "datasets" / "multiclass" / "pads" / "patient_fold_assignments.csv"
RESULT_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results" / "phase3_3class"


def map_6_to_3(label: int) -> int:
    if label == 0:
        return 0
    if label == 1:
        return 1
    return 2


def eval_fold(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_pred = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def build_participant_table(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    ov_mean = df.groupby("patient_id")[feature_cols].mean().add_suffix("__mean")
    ov_std = df.groupby("patient_id")[feature_cols].std(ddof=0).fillna(0.0).add_suffix("__std")
    act_mean = df[df["task"].isin(ACTIVE_TASKS)].groupby("patient_id")[feature_cols].mean().add_suffix("__act")
    rst_mean = df[df["task"].isin(REST_TASKS)].groupby("patient_id")[feature_cols].mean().add_suffix("__rst")
    meta = df.groupby("patient_id").agg(label3=("label3", "first"))
    combined = pd.concat([meta, ov_mean, ov_std, act_mean, rst_mean], axis=1).fillna(0.0).reset_index()
    pcols = [c for c in combined.columns if c not in {"patient_id", "label3"}]
    return combined, pcols


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(FOLD_CSV)

    comb_df = pd.read_csv(FEAT_DIR / "combined_features.csv")
    comb_df["label3"] = comb_df["label"].astype(int).map(map_6_to_3)
    comb_cols = [c for c in comb_df.columns if c not in METADATA_COLUMNS + ["label3"]]

    pat_df, pat_cols = build_participant_table(comb_df, comb_cols)

    xgb_cfg = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.04,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "min_child_weight": 3,
        "reg_lambda": 3.0,
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": RANDOM_STATE,
        "verbosity": 0,
    }

    results: dict[str, list[dict[str, float]]] = {
        "WIN-120-XGB": [],
        "WIN-120-ACTIVE-XGB": [],
        "PAT-XGB": [],
        "PAT-ET": [],
        "PAT-LR": [],
        "PAT-ENSEMBLE": [],
    }
    ens_true, ens_pred = [], []

    for fold_num in range(1, 6):
        fsub = folds[folds["fold"] == fold_num]
        tr_pids = set(fsub[fsub["split"] == "train"]["patient_id"])
        te_pids = set(fsub[fsub["split"] == "test"]["patient_id"])

        # 1 & 2. Window-level 120-Combined XGB
        tr_w = comb_df[comb_df["patient_id"].isin(tr_pids)]
        te_w = comb_df[comb_df["patient_id"].isin(te_pids)]
        clf_w = XGBClassifier(**xgb_cfg)
        clf_w.fit(
            tr_w[comb_cols].to_numpy(dtype=np.float32),
            tr_w["label3"].to_numpy(dtype=int),
            sample_weight=compute_sample_weight("balanced", tr_w["label3"].to_numpy(dtype=int)),
        )
        probs_w = clf_w.predict_proba(te_w[comb_cols].to_numpy(dtype=np.float32))
        ew = te_w[["patient_id", "label3", "task"]].copy()
        for k in range(3):
            ew[f"p{k}"] = probs_w[:, k]

        pat_all = ew.groupby("patient_id").agg({"label3": "first", "p0": "mean", "p1": "mean", "p2": "mean"})
        results["WIN-120-XGB"].append(eval_fold(pat_all["label3"].to_numpy(), pat_all[["p0", "p1", "p2"]].to_numpy()))

        ew_act = ew[ew["task"].isin(ACTIVE_TASKS)]
        pat_act = ew_act.groupby("patient_id").agg({"label3": "first", "p0": "mean", "p1": "mean", "p2": "mean"})
        results["WIN-120-ACTIVE-XGB"].append(eval_fold(pat_act["label3"].to_numpy(), pat_act[["p0", "p1", "p2"]].to_numpy()))

        # 3-6. Participant-level models
        tr_p = pat_df[pat_df["patient_id"].isin(tr_pids)]
        te_p = pat_df[pat_df["patient_id"].isin(te_pids)]
        X_tr_p = tr_p[pat_cols].to_numpy(dtype=np.float32)
        y_tr_p = tr_p["label3"].to_numpy(dtype=int)
        X_te_p = te_p[pat_cols].to_numpy(dtype=np.float32)
        y_te_p = te_p["label3"].to_numpy(dtype=int)
        sw_p = compute_sample_weight("balanced", y_tr_p)

        m_xgb = XGBClassifier(**xgb_cfg)
        m_xgb.fit(X_tr_p, y_tr_p, sample_weight=sw_p)
        p_xgb = m_xgb.predict_proba(X_te_p)
        results["PAT-XGB"].append(eval_fold(y_te_p, p_xgb))

        m_et = ExtraTreesClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=4
        )
        m_et.fit(X_tr_p, y_tr_p)
        p_et = m_et.predict_proba(X_te_p)
        results["PAT-ET"].append(eval_fold(y_te_p, p_et))

        m_lr = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        m_lr.fit(X_tr_p, y_tr_p)
        p_lr = m_lr.predict_proba(X_te_p)
        results["PAT-LR"].append(eval_fold(y_te_p, p_lr))

        p_ens = 0.45 * p_xgb + 0.35 * p_et + 0.20 * p_lr
        results["PAT-ENSEMBLE"].append(eval_fold(y_te_p, p_ens))
        ens_true.extend(y_te_p.tolist())
        ens_pred.extend(np.argmax(p_ens, axis=1).tolist())

    summary = {}
    for name, rows in results.items():
        summary[name] = {
            "accuracy": round(float(np.mean([r["accuracy"] for r in rows])), 4),
            "macro_f1": round(float(np.mean([r["macro_f1"] for r in rows])), 4),
            "balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in rows])), 4),
        }

    rep = classification_report(ens_true, ens_pred, target_names=CLASS_NAMES_3, output_dict=True, zero_division=0)
    out = {
        "experiments": summary,
        "ensemble_per_class_recall": {c: round(rep[c]["recall"], 4) for c in CLASS_NAMES_3},
    }
    (RESULT_DIR / "boost_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
