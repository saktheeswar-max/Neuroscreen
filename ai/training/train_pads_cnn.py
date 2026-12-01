
from pathlib import Path
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

# PILOT TRAINING SETTINGS
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 3

# Run only Fold 1 during the pilot.
FOLDS_TO_RUN = [1]

NUM_CLASSES = 6
NUM_CHANNELS = 6
WINDOW_SIZE = 512

CLASS_NAMES = [
    "Healthy",
    "Parkinson's",
    "Essential Tremor",
    "Atypical Parkinsonism",
    "Multiple Sclerosis",
    "Other Movement Disorders",
]


# Project root:
# C:\Users\Sakth\NeuroScreen

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
)

# Pilot outputs are kept separate from full training outputs.
MODEL_DIR = (
    ROOT
    / "ai"
    / "models"
    / "multiclass"
    / "pilot"
)

RESULT_DIR = (
    ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "multiclass"
    / "pilot"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. DATASET CLASS
# ============================================================

class PADSDataset(Dataset):

    def __init__(
        self,
        X,
        labels,
        indices,
        mean,
        std,
    ):

        self.X = X
        self.labels = labels

        self.indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        self.mean = np.asarray(
            mean,
            dtype=np.float32,
        )

        self.std = np.asarray(
            std,
            dtype=np.float32,
        )

        if len(self.mean) != NUM_CHANNELS:
            raise ValueError(
                "Normalization mean must contain 6 values."
            )

        if len(self.std) != NUM_CHANNELS:
            raise ValueError(
                "Normalization std must contain 6 values."
            )

        if not np.isfinite(self.mean).all():
            raise ValueError("Normalization mean is invalid.")

        if not np.isfinite(self.std).all():
            raise ValueError("Normalization std is invalid.")

        if np.any(self.std <= 0):
            raise ValueError(
                "Normalization std contains zero or negative values."
            )

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, item):

        index = self.indices[item]

        # Load one window from the memory-mapped array.
        sample = np.array(
            self.X[index],
            dtype=np.float32,
            copy=True,
        )

        # Apply fold-specific training normalization.
        sample = (
            sample - self.mean
        ) / self.std

        # Original shape: (512, 6)
        # CNN input shape: (6, 512)

        sample = np.transpose(
            sample,
            (1, 0),
        ).copy()

        label = int(
            self.labels[index]
        )

        return (
            torch.from_numpy(sample),
            torch.tensor(
                label,
                dtype=torch.long,
            ),
        )


# ============================================================
# 4. 1D CNN MODEL
# ============================================================

class PADS_CNN(nn.Module):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
    ):

        super().__init__()

        self.features = nn.Sequential(

            # Convolution block 1
            nn.Conv1d(
                in_channels=6,
                out_channels=32,
                kernel_size=7,
                padding=3,
            ),

            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Convolution block 2
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
            ),

            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Convolution block 3
            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm1d(128),
            nn.ReLU(),

            # Global average pooling
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.35),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(0.25),

            nn.Linear(
                64,
                num_classes,
            ),
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        # Return raw logits.
        # CrossEntropyLoss handles the classification loss.

        return x


# ============================================================
# 5. CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    labels,
    train_indices,
):

    # Only training labels are used to calculate weights.
    train_labels = labels[train_indices]

    counts = np.bincount(
        train_labels,
        minlength=NUM_CLASSES,
    )

    if np.any(counts == 0):

        raise ValueError(
            "A training fold is missing a class. "
            f"Counts: {counts.tolist()}"
        )

    weights = (
        len(train_labels)
        / (NUM_CLASSES * counts)
    )

    print(
        "\nTraining class counts:",
        counts.tolist(),
    )

    print(
        "Class weights:",
        np.round(weights, 4).tolist(),
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )


# ============================================================
# 6. TRAINING / EVALUATION FUNCTION
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    all_labels = []
    all_predictions = []

    for inputs, labels in loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(inputs)

            loss = criterion(
                outputs,
                labels,
            )

            if training:

                loss.backward()

                optimizer.step()

        total_loss += (
            loss.item() * inputs.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1,
        )

        all_labels.extend(
            labels.detach().cpu().numpy()
        )

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    all_labels = np.asarray(
        all_labels
    )

    all_predictions = np.asarray(
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    balanced_acc = balanced_accuracy_score(
        all_labels,
        all_predictions,
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    return {
        "loss": average_loss,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "accuracy": accuracy,
        "labels": all_labels,
        "predictions": all_predictions,
    }


# ============================================================
# 7. VALIDATE FOLD INDICES AND PATIENT SEPARATION
# ============================================================

def validate_fold_indices(
    metadata,
    train_indices,
    val_indices,
    test_indices,
    fold,
):

    splits = [
        ("train", train_indices),
        ("validation", val_indices),
        ("test", test_indices),
    ]

    for name, indices in splits:

        if len(indices) == 0:
            raise ValueError(
                f"Fold {fold}: {name} split is empty."
            )

        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                f"Fold {fold}: duplicate indices in {name}."
            )

        if (
            np.any(indices < 0)
            or np.any(indices >= len(metadata))
        ):
            raise ValueError(
                f"Fold {fold}: invalid {name} indices."
            )

    train_set = set(train_indices.tolist())
    val_set = set(val_indices.tolist())
    test_set = set(test_indices.tolist())

    if train_set & val_set:
        raise ValueError(
            f"Fold {fold}: train/validation index overlap."
        )

    if train_set & test_set:
        raise ValueError(
            f"Fold {fold}: train/test index overlap."
        )

    if val_set & test_set:
        raise ValueError(
            f"Fold {fold}: validation/test index overlap."
        )

    train_patients = set(
        metadata.iloc[train_indices]["patient_id"]
    )

    val_patients = set(
        metadata.iloc[val_indices]["patient_id"]
    )

    test_patients = set(
        metadata.iloc[test_indices]["patient_id"]
    )

    if train_patients & val_patients:
        raise ValueError(
            f"Fold {fold}: patient leakage between train and validation."
        )

    if train_patients & test_patients:
        raise ValueError(
            f"Fold {fold}: patient leakage between train and test."
        )

    if val_patients & test_patients:
        raise ValueError(
            f"Fold {fold}: patient leakage between validation and test."
        )

    return (
        train_patients,
        val_patients,
        test_patients,
    )


# ============================================================
# 8. MAIN TRAINING FUNCTION
# ============================================================

def main():

    set_seed()

    print("=" * 65)

    print(
        "NEUROSCREEN - PADS SIX-CLASS CNN PILOT TRAINING"
    )

    print("=" * 65)

    print(
        "Project root:",
        ROOT,
    )

    print(
        "Device:",
        DEVICE,
    )

    print(
        "PyTorch version:",
        torch.__version__,
    )

    print(
        "Epochs:",
        EPOCHS,
    )

    print(
        "Batch size:",
        BATCH_SIZE,
    )

    print(
        "Folds to run:",
        FOLDS_TO_RUN,
    )

    # --------------------------------------------------------
    # Load dataset using memory mapping
    # --------------------------------------------------------

    X_path = DATA_DIR / "X_raw.npy"

    metadata_path = (
        DATA_DIR / "sequence_metadata.csv"
    )

    if not X_path.exists():
        raise FileNotFoundError(X_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    X = np.load(
        X_path,
        mmap_mode="r",
    )

    metadata = pd.read_csv(
        metadata_path
    )

    expected_shape = (
        len(metadata),
        WINDOW_SIZE,
        NUM_CHANNELS,
    )

    if X.shape != expected_shape:

        raise ValueError(
            f"Unexpected dataset shape: {X.shape}. "
            f"Expected: {expected_shape}"
        )

    if X.dtype != np.float32:

        raise ValueError(
            f"Expected float32 data, got {X.dtype}."
        )

    required_columns = [
        "patient_id",
        "label",
        "condition",
    ]

    for column in required_columns:

        if column not in metadata.columns:

            raise ValueError(
                f"Missing metadata column: {column}"
            )

    labels = metadata["label"].to_numpy(
        dtype=np.int64
    )

    if not np.isin(
        labels,
        np.arange(NUM_CLASSES),
    ).all():

        raise ValueError(
            "Labels must be integers from 0 through 5."
        )

    print(
        "\nDataset shape:",
        X.shape,
    )

    print(
        "Dataset data type:",
        X.dtype,
    )

    print(
        "Number of windows:",
        len(X),
    )

    print(
        "Number of participants:",
        metadata["patient_id"].nunique(),
    )

    print("\nClass distribution:")

    print(
        metadata["label"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # PILOT FOLD TRAINING
    # --------------------------------------------------------

    fold_results = []

    for fold in FOLDS_TO_RUN:

        print("\n" + "=" * 65)

        print(
            f"STARTING FOLD {fold}/5"
        )

        print("=" * 65)

        # Confirmed folder structure:
        #
        # folds/
        #   fold_1/
        #     train_indices.npy
        #     validation_indices.npy
        #     test_indices.npy

        fold_dir = (
            DATA_DIR
            / "folds"
            / f"fold_{fold}"
        )

        norm_file = (
            DATA_DIR
            / "normalization"
            / f"fold_{fold}_statistics.json"
        )

        if not fold_dir.exists():
            raise FileNotFoundError(fold_dir)

        if not norm_file.exists():
            raise FileNotFoundError(norm_file)

        train_indices = np.load(
            fold_dir / "train_indices.npy"
        )

        val_indices = np.load(
            fold_dir / "validation_indices.npy"
        )

        test_indices = np.load(
            fold_dir / "test_indices.npy"
        )

        # ----------------------------------------------------
        # Load fold-specific normalization
        # ----------------------------------------------------

        with open(
            norm_file,
            "r",
            encoding="utf-8",
        ) as file:

            stats = json.load(file)

        if stats.get("fold") != fold:

            raise ValueError(
                f"Incorrect normalization file for fold {fold}."
            )

        if stats.get(
            "statistics_source"
        ) != "training_sequences_only":

            raise ValueError(
                f"Fold {fold}: normalization is not confirmed "
                "to use training sequences only."
            )

        mean = stats["mean"]
        std = stats["std"]

        if len(stats.get("channels", [])) != NUM_CHANNELS:

            raise ValueError(
                f"Fold {fold}: expected six normalization channels."
            )

        if stats.get("window_size") != WINDOW_SIZE:

            raise ValueError(
                f"Fold {fold}: incorrect normalization window size."
            )

        # ----------------------------------------------------
        # Validate indices and patient separation
        # ----------------------------------------------------

        (
            train_patients,
            val_patients,
            test_patients,
        ) = validate_fold_indices(
            metadata,
            train_indices,
            val_indices,
            test_indices,
            fold,
        )

        print(
            "\nTrain windows:",
            len(train_indices),
        )

        print(
            "Validation windows:",
            len(val_indices),
        )

        print(
            "Test windows:",
            len(test_indices),
        )

        print(
            "Train patients:",
            len(train_patients),
        )

        print(
            "Validation patients:",
            len(val_patients),
        )

        print(
            "Test patients:",
            len(test_patients),
        )

        # ----------------------------------------------------
        # Create datasets
        # ----------------------------------------------------

        train_dataset = PADSDataset(
            X,
            labels,
            train_indices,
            mean,
            std,
        )

        val_dataset = PADSDataset(
            X,
            labels,
            val_indices,
            mean,
            std,
        )

        test_dataset = PADSDataset(
            X,
            labels,
            test_indices,
            mean,
            std,
        )

        # Windows-compatible data loading.

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        # ----------------------------------------------------
        # Calculate class weights from training data only
        # ----------------------------------------------------

        class_weights = calculate_class_weights(
            labels,
            train_indices,
        )

        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

        model = PADS_CNN(
            NUM_CLASSES
        ).to(DEVICE)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
        )

        # ----------------------------------------------------
        # Training setup
        # ----------------------------------------------------

        best_f1 = -1.0

        best_val_loss = float("inf")

        best_state = None

        best_epoch = 0

        epochs_without_improvement = 0

        history = []

        # ----------------------------------------------------
        # TRAINING LOOP
        # ----------------------------------------------------

        for epoch in range(
            1,
            EPOCHS + 1,
        ):

            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
            )

            val_metrics = run_epoch(
                model,
                val_loader,
                criterion,
            )

            print(
                f"\nEpoch {epoch:02d}/{EPOCHS} | "
                f"Train loss: "
                f"{train_metrics['loss']:.4f} | "
                f"Val loss: "
                f"{val_metrics['loss']:.4f} | "
                f"Val macro-F1: "
                f"{val_metrics['macro_f1']:.4f} | "
                f"Val balanced accuracy: "
                f"{val_metrics['balanced_accuracy']:.4f}"
            )

            history.append({

                "epoch": epoch,

                "train_loss": train_metrics["loss"],

                "train_macro_f1": train_metrics["macro_f1"],

                "val_loss": val_metrics["loss"],

                "val_macro_f1": val_metrics["macro_f1"],

                "val_balanced_accuracy": (
                    val_metrics["balanced_accuracy"]
                ),
            })

            # Select model using validation macro-F1.
            # Use validation loss to break ties.

            improved = (

                val_metrics["macro_f1"] > best_f1

                or (

                    val_metrics["macro_f1"] == best_f1

                    and val_metrics["loss"] < best_val_loss

                )
            )

            if improved:

                best_f1 = val_metrics["macro_f1"]

                best_val_loss = val_metrics["loss"]

                best_epoch = epoch

                best_state = copy.deepcopy(
                    model.state_dict()
                )

                epochs_without_improvement = 0

            else:

                epochs_without_improvement += 1

            if epochs_without_improvement >= PATIENCE:

                print(
                    "\nEarly stopping triggered."
                )

                break

        if best_state is None:

            raise RuntimeError(
                f"Fold {fold}: no valid model checkpoint."
            )

        # ----------------------------------------------------
        # RESTORE BEST VALIDATION MODEL
        # ----------------------------------------------------

        model.load_state_dict(
            best_state
        )

        # ----------------------------------------------------
        # SAVE PILOT MODEL
        # ----------------------------------------------------

        checkpoint_path = (
            MODEL_DIR
            / f"pads_cnn_pilot_fold_{fold}.pth"
        )

        torch.save({

            "fold": fold,

            "epoch": best_epoch,

            "model_state_dict": model.state_dict(),

            "class_names": CLASS_NAMES,

            "mean": mean,

            "std": std,

            "window_size": WINDOW_SIZE,

            "channels": stats["channels"],

            "best_validation_macro_f1": best_f1,

            "best_validation_loss": best_val_loss,

            "training_configuration": {
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "patience": PATIENCE,
                "seed": SEED,
            },

        }, checkpoint_path)

        # ----------------------------------------------------
        # SAVE TRAINING HISTORY
        # ----------------------------------------------------

        history_path = (
            RESULT_DIR
            / f"pilot_fold_{fold}_history.csv"
        )

        pd.DataFrame(
            history
        ).to_csv(
            history_path,
            index=False,
        )

        # ----------------------------------------------------
        # FINAL TEST EVALUATION
        # ----------------------------------------------------

        # Test data is used only after model selection.

        test_metrics = run_epoch(
            model,
            test_loader,
            criterion,
        )

        y_true = test_metrics["labels"]

        y_pred = test_metrics["predictions"]

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )

        print("\n" + "-" * 60)

        print(
            f"FOLD {fold} PILOT TEST RESULTS"
        )

        print("-" * 60)

        print(
            "Best epoch:",
            best_epoch,
        )

        print(
            "Best validation macro-F1:",
            round(best_f1, 4),
        )

        print(
            "Test accuracy:",
            round(test_metrics["accuracy"], 4),
        )

        print(
            "Test macro-F1:",
            round(test_metrics["macro_f1"], 4),
        )

        print(
            "Test balanced accuracy:",
            round(
                test_metrics["balanced_accuracy"],
                4,
            ),
        )

        print("\nClassification report:")

        print(
            classification_report(
                y_true,
                y_pred,
                labels=list(range(NUM_CLASSES)),
                target_names=CLASS_NAMES,
                zero_division=0,
            )
        )

        # ----------------------------------------------------
        # SAVE CONFUSION MATRIX
        # ----------------------------------------------------

        pd.DataFrame(
            matrix,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        ).to_csv(
            RESULT_DIR
            / f"pilot_fold_{fold}_confusion_matrix.csv"
        )

        # ----------------------------------------------------
        # SAVE CLASSIFICATION REPORT
        # ----------------------------------------------------

        with open(
            RESULT_DIR
            / f"pilot_fold_{fold}_classification_report.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
            )

        # ----------------------------------------------------
        # SAVE TEST PREDICTIONS
        # ----------------------------------------------------

        predictions = metadata.iloc[
            test_indices
        ].copy()

        predictions["true_label"] = y_true

        predictions["predicted_label"] = y_pred

        predictions["true_class"] = [
            CLASS_NAMES[index]
            for index in y_true
        ]

        predictions["predicted_class"] = [
            CLASS_NAMES[index]
            for index in y_pred
        ]

        predictions.to_csv(
            RESULT_DIR
            / f"pilot_fold_{fold}_test_predictions.csv",
            index=False,
        )

        # ----------------------------------------------------
        # RECORD PILOT RESULTS
        # ----------------------------------------------------

        fold_results.append({

            "fold": fold,

            "best_epoch": best_epoch,

            "accuracy": test_metrics["accuracy"],

            "macro_f1": test_metrics["macro_f1"],

            "balanced_accuracy": (
                test_metrics["balanced_accuracy"]
            ),
        })

        print(
            "\nPilot model saved:",
            checkpoint_path,
        )

        print(
            "Pilot results saved:",
            RESULT_DIR,
        )

        # Release fold-specific objects.

        del model
        del optimizer
        del train_loader
        del val_loader
        del test_loader
        del train_dataset
        del val_dataset
        del test_dataset

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # 9. SAVE PILOT SUMMARY
    # ========================================================

    results_df = pd.DataFrame(
        fold_results
    )

    results_df.to_csv(
        RESULT_DIR / "pilot_fold_results.csv",
        index=False,
    )

    summary = {}

    print("\n" + "=" * 65)

    print(
        "PILOT TRAINING RESULTS"
    )

    print("=" * 65)

    for metric in [
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
    ]:

        mean_value = float(
            results_df[metric].mean()
        )

        summary[metric] = {
            "value": mean_value,
            "fold_values": (
                results_df[metric].tolist()
            ),
        }

        print(
            f"{metric}: {mean_value:.4f}"
        )

    with open(
        RESULT_DIR / "pilot_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    print("\nPilot training completed.")

    print(
        "Pilot models saved in:",
        MODEL_DIR,
    )

    print(
        "Pilot results saved in:",
        RESULT_DIR,
    )


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
