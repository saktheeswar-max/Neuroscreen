
"""
NeuroScreen - Final PADS Multiclass XGBoost Model

Purpose:
    Train one final six-class XGBoost model using all available
    PADS participants after completing the five-fold research
    evaluation.

Dataset:
    42,210 windows
    469 participants
    96 frequency-domain features
    Six movement-disorder classes

Important:
    This model is trained on the complete PADS dataset.
    It does not have an independent test score.
    Performance claims must refer to the separate five-fold
    patient-level research evaluation.

Output:
    ai/models/multiclass/final_pads_xgboost_v1/
        model.json
        feature_schema.json
        model_metadata.json
"""

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost

from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
    / "ml_features"
)

FEATURE_FILE = DATA_DIR / "frequency_domain_features.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ai"
    / "models"
    / "multiclass"
    / "final_pads_xgboost_v1"
)

MODEL_FILE = OUTPUT_DIR / "model.json"
SCHEMA_FILE = OUTPUT_DIR / "feature_schema.json"
METADATA_FILE = OUTPUT_DIR / "model_metadata.json"

METADATA_COLUMNS = [
    "sample_index",
    "patient_id",
    "true_class",
    "label",
    "task",
    "wrist",
]

CLASS_NAMES = {
    0: "Healthy",
    1: "Parkinson's",
    2: "Essential Tremor",
    3: "Atypical Parkinsonism",
    4: "Multiple Sclerosis",
    5: "Other Movement Disorders",
}

CLASS_LABELS = list(CLASS_NAMES.keys())

RANDOM_STATE = 42
CPU_WORKERS = 4

XGB_CONFIG = {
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
    "n_jobs": CPU_WORKERS,
    "random_state": RANDOM_STATE,
    "verbosity": 0,
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def print_section(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def validate_file(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# 3. LOAD AND VALIDATE DATASET
# ============================================================

def load_dataset():

    print_section("LOADING FINAL PADS TRAINING DATASET")

    validate_file(FEATURE_FILE)

    print("Feature file:", FEATURE_FILE)

    df = pd.read_csv(FEATURE_FILE)

    print("Dataset shape:", df.shape)

    # --------------------------------------------------------
    # Validate metadata columns
    # --------------------------------------------------------

    missing_metadata = (
        set(METADATA_COLUMNS)
        - set(df.columns)
    )

    if missing_metadata:

        raise ValueError(
            f"Missing metadata columns: "
            f"{sorted(missing_metadata)}"
        )

    if df.empty:
        raise ValueError("Feature dataset is empty.")

    if df["sample_index"].duplicated().any():

        raise ValueError(
            "Duplicate sample indices detected."
        )

    # --------------------------------------------------------
    # Validate labels
    # --------------------------------------------------------

    df["label"] = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    observed_labels = set(
        df["label"].unique()
    )

    expected_labels = set(CLASS_LABELS)

    if observed_labels != expected_labels:

        raise ValueError(
            f"Expected classes {sorted(expected_labels)}, "
            f"but found {sorted(observed_labels)}."
        )

    df["patient_id"] = (
        df["patient_id"].astype(str)
    )

    if df["patient_id"].isna().any():

        raise ValueError(
            "Missing participant IDs detected."
        )

    # Every participant must have one consistent label.
    patient_label_counts = (
        df.groupby("patient_id")["label"]
        .nunique()
    )

    if not (patient_label_counts == 1).all():

        raise ValueError(
            "Participants have inconsistent class labels."
        )

    # --------------------------------------------------------
    # Identify feature columns
    # --------------------------------------------------------

    feature_columns = [
        column
        for column in df.columns
        if column not in METADATA_COLUMNS
    ]

    if len(feature_columns) != 96:

        raise ValueError(
            f"Expected 96 features, found "
            f"{len(feature_columns)}."
        )

    # --------------------------------------------------------
    # Validate numeric feature data
    # --------------------------------------------------------

    X = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    y = df["label"].to_numpy(
        dtype=np.int64
    )

    if not np.isfinite(X).all():

        raise ValueError(
            "Feature matrix contains NaN or infinite values."
        )

    # --------------------------------------------------------
    # Dataset integrity checks
    # --------------------------------------------------------

    participant_count = (
        df["patient_id"].nunique()
    )

    if len(df) != 42210:

        raise ValueError(
            f"Expected 42,210 windows, found {len(df)}."
        )

    if participant_count != 469:

        raise ValueError(
            f"Expected 469 participants, "
            f"found {participant_count}."
        )

    print("\nDataset validation successful.")

    print("Windows:", len(df))
    print("Participants:", participant_count)
    print("Features:", len(feature_columns))

    print("\nWindow distribution:")

    print(
        df["label"]
        .value_counts()
        .sort_index()
        .rename(index=CLASS_NAMES)
    )

    print("\nParticipant distribution:")

    print(
        df.groupby("label")["patient_id"]
        .nunique()
        .rename(index=CLASS_NAMES)
    )

    return df, X, y, feature_columns


# ============================================================
# 4. TRAIN FINAL XGBOOST MODEL
# ============================================================

def train_final_model(X, y):

    print_section("TRAINING FINAL SIX-CLASS XGBOOST MODEL")

    print("Training windows:", len(X))
    print("Number of features:", X.shape[1])

    print("\nTraining class distribution:")

    print(
        pd.Series(y)
        .value_counts()
        .sort_index()
        .rename(index=CLASS_NAMES)
    )

    # Match the balanced sample-weight approach used
    # in the original research experiments.

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y,
    )

    print("\nBalanced sample weights calculated.")

    model = XGBClassifier(
        **XGB_CONFIG
    )

    print("\nStarting XGBoost training...")

    model.fit(
        X,
        y,
        sample_weight=sample_weights,
        verbose=False,
    )

    print("\nFinal model training completed.")

    if list(model.classes_) != CLASS_LABELS:

        raise RuntimeError(
            "Trained model class ordering is unexpected."
        )

    return model


# ============================================================
# 5. SAVE MODEL AND FEATURE SCHEMA
# ============================================================

def save_model_package(
    model,
    df,
    feature_columns,
):

    print_section("SAVING FINAL MODEL PACKAGE")

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):

        raise FileExistsError(
            "The final model output directory already contains "
            "files. Refusing to overwrite an existing model:\n"
            f"{OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save XGBoost model in native JSON format
    # --------------------------------------------------------

    model.save_model(
        str(MODEL_FILE)
    )

    print("Saved model:", MODEL_FILE)

    # --------------------------------------------------------
    # Save exact feature order
    # --------------------------------------------------------

    feature_schema = {
        "schema_version": "1.0",
        "feature_count": len(feature_columns),
        "feature_dtype": "float32",
        "features": feature_columns,
        "metadata_columns_excluded": METADATA_COLUMNS,
    }

    save_json(
        feature_schema,
        SCHEMA_FILE,
    )

    print("Saved feature schema:", SCHEMA_FILE)

    # --------------------------------------------------------
    # Save model metadata
    # --------------------------------------------------------

    class_distribution = {
        CLASS_NAMES[int(label)]: int(count)
        for label, count in (
            df["label"].value_counts().sort_index().items()
        )
    }

    participant_distribution = {
        CLASS_NAMES[int(label)]: int(count)
        for label, count in (
            df.groupby("label")["patient_id"]
            .nunique()
            .sort_index()
            .items()
        )
    }

    metadata = {
        "project": "NeuroScreen",
        "model_name": "Final PADS Multiclass XGBoost",
        "model_version": "1.0.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "model_format": "XGBoost JSON",
        "model_file": MODEL_FILE.name,

        "dataset": {
            "name": "PADS",
            "feature_file": FEATURE_FILE.name,
            "sha256": calculate_sha256(FEATURE_FILE),
            "windows": int(len(df)),
            "participants": int(
                df["patient_id"].nunique()
            ),
            "features": len(feature_columns),
            "sampling_rate_hz": 100,
            "window_samples": 512,
            "window_duration_seconds": 5.12,
            "channels": [
                "acc_x",
                "acc_y",
                "acc_z",
                "gyro_x",
                "gyro_y",
                "gyro_z",
            ],
        },

        "classes": {
            str(label): name
            for label, name in CLASS_NAMES.items()
        },

        "class_distribution_windows": (
            class_distribution
        ),

        "class_distribution_participants": (
            participant_distribution
        ),

        "training": {
            "training_data": (
                "All 469 PADS participants"
            ),
            "validation_data_used": False,
            "independent_test_data_used": False,
            "sample_weighting": (
                "compute_sample_weight(class_weight='balanced')"
            ),
            "random_state": RANDOM_STATE,
            "configuration": XGB_CONFIG,
        },

        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "xgboost": xgboost.__version__,
        },

        "research_evaluation": {
            "method": (
                "Separate five-fold patient-level evaluation"
            ),
            "final_model_independent_test_score": None,
            "note": (
                "This model was trained on the complete PADS "
                "dataset. Its training data must not be used "
                "to claim independent test performance. "
                "Refer to the separate five-fold research "
                "evaluation for performance estimates."
            ),
        },

        "intended_use": (
            "Research prototype for movement-signal analysis. "
            "Not a clinically validated diagnostic device."
        ),
    }

    save_json(
        metadata,
        METADATA_FILE,
    )

    print("Saved metadata:", METADATA_FILE)


# ============================================================
# 6. RELOAD AND VERIFY SAVED MODEL
# ============================================================

def verify_saved_model(
    original_model,
    X,
):

    print_section("VERIFYING SAVED MODEL")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    loaded_model = XGBClassifier()

    loaded_model.load_model(
        str(MODEL_FILE)
    )

    # Deterministic sample for model reload verification.
    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(100, len(X))

    indices = rng.choice(
        len(X),
        size=sample_size,
        replace=False,
    )

    X_sample = X[indices]

    original_probabilities = (
        original_model.predict_proba(X_sample)
    )

    loaded_probabilities = (
        loaded_model.predict_proba(X_sample)
    )

    if original_probabilities.shape != (
        sample_size,
        len(CLASS_LABELS),
    ):

        raise RuntimeError(
            "Unexpected original prediction shape."
        )

    if not np.isfinite(loaded_probabilities).all():

        raise RuntimeError(
            "Reloaded model generated invalid probabilities."
        )

    if not np.allclose(
        original_probabilities,
        loaded_probabilities,
        rtol=1e-6,
        atol=1e-7,
    ):

        raise RuntimeError(
            "Reloaded model predictions differ from "
            "the original model."
        )

    probability_sums = loaded_probabilities.sum(
        axis=1
    )

    if not np.allclose(
        probability_sums,
        1.0,
        atol=1e-5,
    ):

        raise RuntimeError(
            "Predicted class probabilities do not sum to one."
        )

    print("Model reload successful.")
    print("Prediction comparison successful.")
    print("Probability validation successful.")
    print("Verification samples:", sample_size)

    print("\nExample probability output:")

    for label, probability in zip(
        CLASS_LABELS,
        loaded_probabilities[0],
    ):

        print(
            f"{CLASS_NAMES[label]:35s} "
            f"{probability:.6f}"
        )

    print("\nModel verification completed successfully.")


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print_section(
        "NEUROSCREEN FINAL PADS XGBOOST TRAINING"
    )

    print("Project root:", PROJECT_ROOT)
    print("Output directory:", OUTPUT_DIR)

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):

        raise FileExistsError(
            "Output directory already contains files. "
            "Refusing to overwrite existing artifacts:\n"
            f"{OUTPUT_DIR}"
        )

    df, X, y, feature_columns = load_dataset()

    model = train_final_model(
        X,
        y,
    )

    save_model_package(
        model,
        df,
        feature_columns,
    )

    verify_saved_model(
        model,
        X,
    )

    print_section("FINAL MODEL TRAINING FINISHED")

    print("Model:", MODEL_FILE)
    print("Feature schema:", SCHEMA_FILE)
    print("Metadata:", METADATA_FILE)

    print(
        "\nThe final model was trained on all PADS participants."
    )

    print(
        "Independent external validation is still required."
    )


if __name__ == "__main__":
    main()
