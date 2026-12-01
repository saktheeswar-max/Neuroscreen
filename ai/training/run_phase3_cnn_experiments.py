"""
NeuroScreen - Phase 3 CNN Improvement & Calibration Experiments

Evaluates:
1. EXP-CNN-BASE-001: Existing baseline_cnn.keras (mean, median, active-task
   aggregation + validation-fitted Platt/Isotonic calibration).
2. EXP-CNN-MS-BAL-001: Balanced-weight multi-scale 1D CNN with
   GlobalAverage + GlobalMax pooling and L2 regularization, saved separately
   in ai/models/experiments/ without overwriting baseline_cnn.keras.

All model selection, calibration, and threshold selection use VALIDATION data
only. The held-out TEST set is evaluated once per candidate.

Reproducible command:
    python ai/training/run_phase3_cnn_experiments.py
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
ACTIVE_EXCLUDED_TASKS = {"Relaxed", "RelaxedTask"}
CANDIDATE_THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(11)]  # 0.30..0.80

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEQ_DIR = PROJECT_ROOT / "ai" / "datasets" / "sequences" / "pads"
BASELINE_MODEL_PATH = PROJECT_ROOT / "ai" / "models" / "baseline_cnn.keras"
CANDIDATE_MODEL_DIR = PROJECT_ROOT / "ai" / "models" / "experiments"
RESULT_DIR = PROJECT_ROOT / "ai" / "evaluation" / "results" / "phase3_cnn"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if idx == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def aggregate_patient_scores(
    meta: pd.DataFrame,
    probs: np.ndarray,
    agg: str = "mean",
) -> pd.DataFrame:
    df = meta[["patient_id", "label", "task", "wrist"]].copy()
    df["prob"] = probs.astype(np.float64)

    if agg == "active_mean":
        sub = df[~df["task"].isin(ACTIVE_EXCLUDED_TASKS)]
        if len(sub["patient_id"].unique()) == df["patient_id"].nunique():
            df = sub
        agg_fn = "mean"
    elif agg in {"mean", "median"}:
        agg_fn = agg
    else:
        raise ValueError(f"Unsupported aggregation: {agg}")

    return (
        df.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), prob=("prob", agg_fn))
    )


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "patients": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": specificity,
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "balanced_accuracy": float(0.5 * (recall_score(y_true, preds, zero_division=0) + specificity)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "ece_10bin": expected_calibration_error(y_true, probs, n_bins=10),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def select_validation_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> tuple[float, pd.DataFrame]:
    rows = [compute_binary_metrics(y_val, probs_val, thr) for thr in CANDIDATE_THRESHOLDS]
    sweep = pd.DataFrame(rows)
    # Maximize F1, tie-break by balanced accuracy (Youden J) then specificity.
    best_row = sweep.sort_values(
        by=["f1_score", "balanced_accuracy", "specificity"],
        ascending=[False, False, False],
    ).iloc[0]
    return float(best_row["threshold"]), sweep


def fit_platt_scaler(y_val: np.ndarray, probs_val: np.ndarray):
    clipped = np.clip(probs_val, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(random_state=SEED)
    lr.fit(logits, y_val)

    def transform(p: np.ndarray) -> np.ndarray:
        c = np.clip(p, 1e-6, 1.0 - 1e-6)
        lg = np.log(c / (1.0 - c)).reshape(-1, 1)
        return lr.predict_proba(lg)[:, 1]

    return transform


def build_multiscale_cnn(input_shape: tuple[int, int] = (512, 6)) -> tf.keras.Model:
    reg = tf.keras.regularizers.l2(1e-4)
    inputs = tf.keras.layers.Input(shape=input_shape)

    b1 = tf.keras.layers.Conv1D(24, kernel_size=3, padding="same", activation="relu", kernel_regularizer=reg)(inputs)
    b2 = tf.keras.layers.Conv1D(24, kernel_size=7, padding="same", activation="relu", kernel_regularizer=reg)(inputs)
    x = tf.keras.layers.Concatenate()([b1, b2])
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = tf.keras.layers.Conv1D(64, kernel_size=5, padding="same", activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    x = tf.keras.layers.Conv1D(128, kernel_size=3, padding="same", activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)

    avg_pool = tf.keras.layers.GlobalAveragePooling1D()(x)
    max_pool = tf.keras.layers.GlobalMaxPooling1D()(x)
    x = tf.keras.layers.Concatenate()([avg_pool, max_pool])
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="neuroscreen_multiscale_cnn_v1")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def evaluate_experiment(
    experiment_id: str,
    model: tf.keras.Model,
    model_path: Path,
    val_meta: pd.DataFrame,
    X_val: np.ndarray,
    test_meta: pd.DataFrame,
    X_test: np.ndarray,
    config: dict[str, Any],
    dataset_info: dict[str, Any],
) -> dict[str, Any]:
    val_w_probs = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0).reshape(-1)
    test_w_probs = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).reshape(-1)

    aggregations = {}
    for agg in ["mean", "median", "active_mean"]:
        val_p = aggregate_patient_scores(val_meta, val_w_probs, agg=agg)
        test_p = aggregate_patient_scores(test_meta, test_w_probs, agg=agg)

        y_val = val_p["label"].to_numpy(dtype=int)
        p_val = val_p["prob"].to_numpy(dtype=np.float64)
        y_test = test_p["label"].to_numpy(dtype=int)
        p_test = test_p["prob"].to_numpy(dtype=np.float64)

        best_thr, val_sweep = select_validation_threshold(y_val, p_val)
        raw_val_metrics = compute_binary_metrics(y_val, p_val, best_thr)
        raw_test_metrics = compute_binary_metrics(y_test, p_test, best_thr)

        # Validation-only Platt calibration
        platt_fn = fit_platt_scaler(y_val, p_val)
        p_val_platt = platt_fn(p_val)
        p_test_platt = platt_fn(p_test)
        platt_thr, _ = select_validation_threshold(y_val, p_val_platt)
        platt_val_metrics = compute_binary_metrics(y_val, p_val_platt, platt_thr)
        platt_test_metrics = compute_binary_metrics(y_test, p_test_platt, platt_thr)

        # Validation-only Isotonic calibration
        iso = IsotonicRegression(out_of_bounds="clip")
        p_val_iso = iso.fit_transform(p_val, y_val)
        p_test_iso = iso.transform(p_test)
        iso_thr, _ = select_validation_threshold(y_val, p_val_iso)
        iso_test_metrics = compute_binary_metrics(y_test, p_test_iso, iso_thr)

        aggregations[agg] = {
            "raw": {
                "selected_threshold_from_val": best_thr,
                "validation": raw_val_metrics,
                "test": raw_test_metrics,
            },
            "platt_calibrated": {
                "selected_threshold_from_val": platt_thr,
                "validation": platt_val_metrics,
                "test": platt_test_metrics,
            },
            "isotonic_calibrated": {
                "selected_threshold_from_val": iso_thr,
                "test": iso_test_metrics,
            },
        }
        if agg == "mean":
            val_sweep.to_csv(RESULT_DIR / f"{experiment_id}_val_threshold_sweep.csv", index=False)

    return {
        "experiment_id": experiment_id,
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "reproducible_command": "python ai/training/run_phase3_cnn_experiments.py",
        "model_artifact": str(model_path.relative_to(PROJECT_ROOT)),
        "model_sha256": file_sha256(model_path),
        "dataset": dataset_info,
        "configuration": config,
        "aggregations": aggregations,
    }


def main() -> int:
    set_seed(SEED)
    CANDIDATE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(SEQ_DIR / "sequence_metadata.csv")
    train_npz = np.load(SEQ_DIR / "train_sequences.npz")
    val_npz = np.load(SEQ_DIR / "validation_sequences.npz")
    test_npz = np.load(SEQ_DIR / "test_sequences.npz")

    X_train, y_train = train_npz["X"], train_npz["y"].astype(int)
    X_val, y_val = val_npz["X"], val_npz["y"].astype(int)
    X_test, y_test = test_npz["X"], test_npz["y"].astype(int)

    val_meta = meta[meta["split"].str.lower() == "validation"].reset_index(drop=True)
    test_meta = meta[meta["split"].str.lower() == "test"].reset_index(drop=True)
    train_meta = meta[meta["split"].str.lower() == "train"].reset_index(drop=True)

    dataset_info = {
        "source_dir": "ai/datasets/sequences/pads",
        "splits": {
            "train_windows": int(len(X_train)),
            "train_patients": int(train_meta["patient_id"].nunique()),
            "validation_windows": int(len(X_val)),
            "validation_patients": int(val_meta["patient_id"].nunique()),
            "test_windows": int(len(X_test)),
            "test_patients": int(test_meta["patient_id"].nunique()),
        },
        "train_npz_sha256": file_sha256(SEQ_DIR / "train_sequences.npz")[:16],
        "val_npz_sha256": file_sha256(SEQ_DIR / "validation_sequences.npz")[:16],
        "test_npz_sha256": file_sha256(SEQ_DIR / "test_sequences.npz")[:16],
    }

    # 1. Evaluate existing baseline CNN
    baseline_model = tf.keras.models.load_model(BASELINE_MODEL_PATH)
    exp_base = evaluate_experiment(
        experiment_id="EXP-CNN-BASE-001",
        model=baseline_model,
        model_path=BASELINE_MODEL_PATH,
        val_meta=val_meta,
        X_val=X_val,
        test_meta=test_meta,
        X_test=X_test,
        config={"architecture": "baseline_cnn.keras", "class_weight": None},
        dataset_info=dataset_info,
    )

    # 2. Train & evaluate candidate Multi-Scale Balanced CNN
    weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    candidate_path = CANDIDATE_MODEL_DIR / "cnn_multiscale_balanced_v1.keras"

    candidate_model = build_multiscale_cnn((512, 6))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=candidate_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
    ]
    history = candidate_model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    pd.DataFrame(history.history).to_csv(RESULT_DIR / "EXP-CNN-MS-BAL-001_history.csv", index=False)

    best_candidate = tf.keras.models.load_model(candidate_path)
    exp_cand = evaluate_experiment(
        experiment_id="EXP-CNN-MS-BAL-001",
        model=best_candidate,
        model_path=candidate_path,
        val_meta=val_meta,
        X_val=X_val,
        test_meta=test_meta,
        X_test=X_test,
        config={
            "architecture": "Multi-Scale Conv1D (k=3,7 -> 5 -> 3) + Avg/Max Pool + L2(1e-4) + Dropout(0.35)",
            "epochs_max": EPOCHS,
            "epochs_ran": len(history.history["loss"]),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "class_weight": class_weight,
        },
        dataset_info=dataset_info,
    )

    summary = {"experiments": [exp_base, exp_cand]}
    (RESULT_DIR / "cnn_phase3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact comparison print
    rows = []
    for exp in summary["experiments"]:
        for agg, agg_data in exp["aggregations"].items():
            for variant in ["raw", "platt_calibrated", "isotonic_calibrated"]:
                tm = agg_data[variant]["test"]
                rows.append(
                    {
                        "experiment_id": exp["experiment_id"],
                        "aggregation": agg,
                        "calibration": variant,
                        "threshold": agg_data[variant]["selected_threshold_from_val"],
                        "accuracy": tm["accuracy"],
                        "precision": tm["precision"],
                        "recall": tm["recall"],
                        "specificity": tm["specificity"],
                        "f1_score": tm["f1_score"],
                        "balanced_accuracy": tm["balanced_accuracy"],
                        "roc_auc": tm["roc_auc"],
                        "brier_score": tm["brier_score"],
                        "ece_10bin": tm["ece_10bin"],
                        "cm": tm["confusion_matrix"],
                    }
                )
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(RESULT_DIR / "cnn_phase3_comparison.csv", index=False)
    print("\n=== PHASE 3 CNN TEST COMPARISON (THRESHOLDS SELECTED ON VALIDATION ONLY) ===")
    print(comp_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
