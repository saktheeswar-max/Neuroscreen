"""
NeuroScreen - Class-Balanced 1D CNN Training

Phase 5.3

Purpose:
    Train a class-weighted 1D CNN to reduce the strong bias
    toward the Parkinson's class observed in the baseline CNN.

Input:
    ai/datasets/sequences/pads/
        train_sequences.npz
        validation_sequences.npz
        test_sequences.npz

Input shape:
    (512, 6)

Classes:
    0 = Healthy
    1 = Parkinson's

Output:
    Class-balanced CNN model and evaluation results.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SEQUENCE_DIR = (
    PROJECT_ROOT
    / "ai"
    / "datasets"
    / "sequences"
    / "pads"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "ai"
    / "models"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "ai"
    / "evaluation"
    / "results"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

EPOCHS = 20

BATCH_SIZE = 64

LEARNING_RATE = 0.001

INPUT_SHAPE = (512, 6)

NUM_CLASSES = 2


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)

np.random.seed(RANDOM_STATE)

tf.random.set_seed(RANDOM_STATE)


# ============================================================
# DEVICE INFORMATION
# ============================================================

def print_device_information() -> None:

    print()
    print("=" * 70)
    print("TENSORFLOW DEVICE INFORMATION")
    print("=" * 70)

    print(
        f"TensorFlow version: {tf.__version__}"
    )

    gpus = tf.config.list_physical_devices(
        "GPU"
    )

    if gpus:

        print("GPU detected:")

        for gpu in gpus:
            print(f"  {gpu}")

    else:

        print("No GPU detected.")

        print(
            "Training will use CPU."
        )


# ============================================================
# LOAD DATASETS
# ============================================================

def load_sequence_dataset() -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:

    print()
    print("=" * 70)
    print("LOADING SEQUENCE DATASETS")
    print("=" * 70)

    sequence_arrays = {}

    label_arrays = {}

    for split in [
        "train",
        "validation",
        "test",
    ]:

        path = (
            SEQUENCE_DIR
            / f"{split}_sequences.npz"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Missing sequence file:\n{path}"
            )

        data = np.load(path)

        X = data["X"]

        y = data["y"]

        sequence_arrays[split] = X

        label_arrays[split] = y

        print(
            f"{split.capitalize():<12}: "
            f"X={X.shape}, y={y.shape}"
        )

    return (
        sequence_arrays,
        label_arrays,
    )


# ============================================================
# VALIDATE DATASET
# ============================================================

def validate_dataset(
    sequence_arrays: dict[str, np.ndarray],
    label_arrays: dict[str, np.ndarray],
) -> None:

    print()
    print("=" * 70)
    print("DATASET VALIDATION")
    print("=" * 70)

    for split in [
        "train",
        "validation",
        "test",
    ]:

        X = sequence_arrays[split]

        y = label_arrays[split]

        expected_shape = (
            X.shape[0],
            512,
            6,
        )

        if X.shape != expected_shape:

            raise ValueError(
                f"{split} has unexpected shape "
                f"{X.shape}. "
                f"Expected {expected_shape}"
            )

        if len(X) != len(y):

            raise ValueError(
                f"{split}: X/y length mismatch."
            )

        if np.isnan(X).any():

            raise ValueError(
                f"{split}: NaN values detected."
            )

        if np.isinf(X).any():

            raise ValueError(
                f"{split}: infinite values detected."
            )

        unique_labels = set(
            np.unique(y).tolist()
        )

        if not unique_labels.issubset(
            {0, 1}
        ):

            raise ValueError(
                f"{split}: unexpected labels "
                f"{unique_labels}"
            )

        print(
            f"{split.capitalize():<12}: "
            f"shape OK, NaN=0, Inf=0"
        )

    print()
    print(
        "Dataset validation PASSED."
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def print_class_distribution(
    label_arrays: dict[str, np.ndarray],
) -> None:

    print()
    print("=" * 70)
    print("CLASS DISTRIBUTION")
    print("=" * 70)

    for split in [
        "train",
        "validation",
        "test",
    ]:

        y = label_arrays[split]

        healthy = int(
            np.sum(y == 0)
        )

        parkinsons = int(
            np.sum(y == 1)
        )

        print()
        print(
            f"{split.capitalize()}:"
        )

        print(
            f"  Healthy     : {healthy}"
        )

        print(
            f"  Parkinson's : {parkinsons}"
        )


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    y_train: np.ndarray,
) -> dict[int, float]:

    print()
    print("=" * 70)
    print("CALCULATING CLASS WEIGHTS")
    print("=" * 70)

    classes = np.unique(
        y_train
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weights = {
        int(class_label): float(weight)
        for class_label, weight
        in zip(classes, weights)
    }

    print()
    print("Balanced class weights:")

    print(
        f"  Healthy     : "
        f"{class_weights[0]:.4f}"
    )

    print(
        f"  Parkinson's : "
        f"{class_weights[1]:.4f}"
    )

    print()
    print(
        "The minority Healthy class receives "
        "a higher training weight."
    )

    return class_weights


# ============================================================
# BUILD CNN
# ============================================================

def build_cnn_model() -> tf.keras.Model:

    model = tf.keras.Sequential(
        [

            tf.keras.layers.Input(
                shape=INPUT_SHAPE
            ),

            tf.keras.layers.Conv1D(
                filters=32,
                kernel_size=7,
                padding="same",
                activation="relu",
            ),

            tf.keras.layers.BatchNormalization(),

            tf.keras.layers.MaxPooling1D(
                pool_size=2
            ),

            tf.keras.layers.Conv1D(
                filters=64,
                kernel_size=5,
                padding="same",
                activation="relu",
            ),

            tf.keras.layers.BatchNormalization(),

            tf.keras.layers.MaxPooling1D(
                pool_size=2
            ),

            tf.keras.layers.Conv1D(
                filters=128,
                kernel_size=3,
                padding="same",
                activation="relu",
            ),

            tf.keras.layers.BatchNormalization(),

            tf.keras.layers.GlobalAveragePooling1D(),

            tf.keras.layers.Dropout(
                0.30
            ),

            tf.keras.layers.Dense(
                64,
                activation="relu",
            ),

            tf.keras.layers.Dropout(
                0.30
            ),

            tf.keras.layers.Dense(
                1,
                activation="sigmoid",
            ),
        ]
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
        ],
    )

    return model


# ============================================================
# PRINT MODEL
# ============================================================

def print_model_summary(
    model: tf.keras.Model,
) -> None:

    print()
    print("=" * 70)
    print("BALANCED CNN MODEL ARCHITECTURE")
    print("=" * 70)

    model.summary()


# ============================================================
# TRAIN BALANCED CNN
# ============================================================

def train_model(
    model: tf.keras.Model,
    sequence_arrays: dict[str, np.ndarray],
    label_arrays: dict[str, np.ndarray],
    class_weights: dict[int, float],
) -> tf.keras.callbacks.History:

    print()
    print("=" * 70)
    print("TRAINING CLASS-BALANCED 1D CNN")
    print("=" * 70)

    X_train = sequence_arrays[
        "train"
    ]

    y_train = label_arrays[
        "train"
    ]

    X_validation = (
        sequence_arrays["validation"]
    )

    y_validation = (
        label_arrays["validation"]
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        MODEL_DIR
        / "baseline_cnn_balanced.keras"
    )

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(

        X_train,

        y_train,

        validation_data=(
            X_validation,
            y_validation,
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        class_weight=class_weights,

        callbacks=callbacks,

        verbose=1,
    )

    print()
    print(
        "Class-balanced CNN training complete."
    )

    print(
        f"Best model saved to:\n"
        f"{checkpoint_path}"
    )

    return history


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    split_name: str,
) -> tuple[
    dict,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:

    print()
    print("=" * 70)
    print(
        f"BALANCED CNN - "
        f"{split_name.upper()} EVALUATION"
    )
    print("=" * 70)

    probabilities = (
        model.predict(
            X,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        .reshape(-1)
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y,
        probabilities,
    )

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1-score : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {roc_auc:.4f}"
    )

    print()
    print("Classification report:")

    print(
        classification_report(
            y,
            predictions,
            target_names=[
                "Healthy",
                "Parkinson's",
            ],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y,
        predictions,
    )

    print("Confusion Matrix:")

    print(matrix)

    return (
        {
            "model": "Balanced 1D CNN",
            "split": split_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
        },
        probabilities,
        predictions,
        matrix,
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    metrics: dict,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    y_test: np.ndarray,
    matrix: np.ndarray,
) -> None:

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = (
        RESULTS_DIR
        / "cnn_balanced_test_metrics.csv"
    )

    pd.DataFrame(
        [metrics]
    ).to_csv(
        metrics_path,
        index=False,
    )

    predictions_path = (
        RESULTS_DIR
        / "cnn_balanced_test_predictions.csv"
    )

    predictions_df = pd.DataFrame(
        {
            "actual_label": y_test,
            "predicted_label": predictions,
            "prediction_probability": probabilities,
        }
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    confusion_path = (
        RESULTS_DIR
        / "cnn_balanced_confusion_matrix.csv"
    )

    pd.DataFrame(
        matrix,
        index=[
            "Actual Healthy",
            "Actual Parkinson's",
        ],
        columns=[
            "Predicted Healthy",
            "Predicted Parkinson's",
        ],
    ).to_csv(
        confusion_path
    )

    print()
    print("=" * 70)
    print("SAVED BALANCED CNN RESULTS")
    print("=" * 70)

    print(
        f"Metrics:\n"
        f"{metrics_path}"
    )

    print(
        f"Predictions:\n"
        f"{predictions_path}"
    )

    print(
        f"Confusion matrix:\n"
        f"{confusion_path}"
    )


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_training_history(
    history: tf.keras.callbacks.History,
) -> None:

    history_path = (
        RESULTS_DIR
        / "cnn_balanced_training_history.csv"
    )

    history_df = pd.DataFrame(
        history.history
    )

    history_df.to_csv(
        history_path,
        index=False,
    )

    print(
        f"Training history:\n"
        f"{history_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print(
        "NeuroScreen - "
        "Class-Balanced 1D CNN Training"
    )

    print_device_information()

    (
        sequence_arrays,
        label_arrays,
    ) = load_sequence_dataset()

    validate_dataset(
        sequence_arrays,
        label_arrays,
    )

    print_class_distribution(
        label_arrays
    )

    class_weights = (
        calculate_class_weights(
            label_arrays["train"]
        )
    )

    model = build_cnn_model()

    print_model_summary(
        model
    )

    history = train_model(
        model,
        sequence_arrays,
        label_arrays,
        class_weights,
    )

    save_training_history(
        history
    )

    X_test = sequence_arrays[
        "test"
    ]

    y_test = label_arrays[
        "test"
    ]

    (
        metrics,
        probabilities,
        predictions,
        matrix,
    ) = evaluate_model(
        model,
        X_test,
        y_test,
        "test",
    )

    save_results(
        metrics,
        probabilities,
        predictions,
        y_test,
        matrix,
    )

    print()
    print("=" * 70)
    print(
        "PHASE 5.3 BALANCED CNN COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        f"Test Accuracy : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Test Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Test Recall   : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"Test F1-score : "
        f"{metrics['f1_score']:.4f}"
    )

    print(
        f"Test ROC-AUC  : "
        f"{metrics['roc_auc']:.4f}"
    )

    print()
    print(
        "Next phase:"
    )

    print(
        "Compare Random Forest, "
        "baseline CNN, and balanced CNN."
    )


if __name__ == "__main__":
    main()