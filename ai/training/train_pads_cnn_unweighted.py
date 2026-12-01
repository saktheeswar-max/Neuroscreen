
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

# UNWEIGHTED CONTROLLED EXPERIMENT
EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 6

# Run Fold 1 only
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


# ============================================================
# 2. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT
    / "ai"
    / "datasets"
    / "multiclass"
    / "pads"
)

# Separate experiment folders.
# Original pilot files will not be overwritten.

MODEL_DIR = (
    ROOT
    / "ai"
    / "models"
    / "multiclass"
    / "unweighted_experiment"
)

RESULT_DIR = (
    ROOT
    / "ai"
    / "evaluation"
    / "results"
    / "multiclass"
    / "unweighted_experiment"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 4. DATASET CLASS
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
            raise ValueError(
                "Normalization mean contains invalid values."
            )

        if not np.isfinite(self.std).all():
            raise ValueError(
                "Normalization std contains invalid values."
            )

        if np.any(self.std <= 0):
            raise ValueError(
                "Normalization std contains zero or negative values."
            )

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, item):

        index = self.indices[item]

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
# 5. SAME 1D CNN ARCHITECTURE AS ORIGINAL PILOT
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

        return self.classifier(x)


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
            optimizer.zero_grad(set_to_none=True)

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

    all_labels = np.asarray(
        all_labels,
        dtype=np.int64,
    )

    all_predictions = np.asarray(
        all_predictions,
        dtype=np.int64,
    )

    return {
        "loss": total_loss / len(loader.dataset),

        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        ),

        "balanced_accuracy": balanced_accuracy_score(
            all_labels,
            all_predictions,
        ),

        "accuracy": accuracy_score(
            all_labels,
            all_predictions,
        ),

        "labels": all_labels,

        "predictions": all_predictions,
    }


# ============================================================
# 7. PREDICTIONS WITH PROBABILITIES
# ============================================================

def predict_with_probabilities(
    model,
    loader,
):

    model.eval()

    all_labels = []
    all_logits = []
    all_probabilities = []

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(DEVICE)

            logits = model(inputs)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            all_labels.extend(
                labels.numpy()
            )

            all_logits.extend(
                logits.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    all_labels = np.asarray(
        all_labels,
        dtype=np.int64,
    )

    all_logits = np.asarray(
        all_logits,
        dtype=np.float32,
    )

    all_probabilities = np.asarray(
        all_probabilities,
        dtype=np.float32,
    )

    predictions = np.argmax(
        all_probabilities,
        axis=1,
    )

    return (
        all_labels,
        predictions,
        all_logits,
        all_probabilities,
    )


# ============================================================
# 8. PARTICIPANT-LEVEL MAJORITY VOTE
# ============================================================

def majority_vote(values):

    counts = pd.Series(values).value_counts()

    winners = counts[
        counts == counts.max()
    ].index

    # Deterministic tie handling.
    return int(min(winners))


def make_patient_predictions(
    prediction_frame,
):

    patient_predictions = (
        prediction_frame
        .groupby("patient_id")
        .agg(
            true_label=("true_label", "first"),

            predicted_label=(
                "predicted_label",
                majority_vote,
            ),

            condition=("condition", "first"),

            windows=("predicted_label", "size"),
        )
        .reset_index()
    )

    patient_predictions["true_class"] = (
        patient_predictions["true_label"]
        .map(dict(enumerate(CLASS_NAMES)))
    )

    patient_predictions["predicted_class"] = (
        patient_predictions["predicted_label"]
        .map(dict(enumerate(CLASS_NAMES)))
    )

    return patient_predictions


# ============================================================
# 9. VALIDATE FOLD INDICES AND PATIENT SEPARATION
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
            f"Fold {fold}: patient leakage train/validation."
        )

    if train_patients & test_patients:
        raise ValueError(
            f"Fold {fold}: patient leakage train/test."
        )

    if val_patients & test_patients:
        raise ValueError(
            f"Fold {fold}: patient leakage validation/test."
        )

    return (
        train_patients,
        val_patients,
        test_patients,
    )


# ============================================================
# 10. MAIN TRAINING FUNCTION
# ============================================================

def main():

    set_seed()

    print("=" * 72)

    print(
        "NEUROSCREEN - PADS UNWEIGHTED CNN CONTROLLED EXPERIMENT"
    )

    print("=" * 72)

    print("Project root:", ROOT)
    print("Device:", DEVICE)
    print("PyTorch version:", torch.__version__)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Loss: UNWEIGHTED CrossEntropyLoss")
    print("Folds:", FOLDS_TO_RUN)

    print("Model output:", MODEL_DIR)
    print("Result output:", RESULT_DIR)

    # --------------------------------------------------------
    # LOAD DATASET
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
            f"Unexpected X shape {X.shape}; "
            f"expected {expected_shape}."
        )

    if X.dtype != np.float32:

        raise ValueError(
            f"Expected float32 X, received {X.dtype}."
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
            "Labels must be integer IDs from 0 through 5."
        )

    print("\nDataset shape:", X.shape)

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
    # FOLD TRAINING
    # --------------------------------------------------------

    fold_results = []

    for fold in FOLDS_TO_RUN:

        print("\n" + "=" * 72)

        print(f"STARTING FOLD {fold}")

        print("=" * 72)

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
        # LOAD NORMALIZATION STATISTICS
        # ----------------------------------------------------

        with open(
            norm_file,
            "r",
            encoding="utf-8",
        ) as file:

            stats = json.load(file)

        if stats.get("fold") != fold:
            raise ValueError(
                "Normalization file fold number mismatch."
            )

        if stats.get(
            "statistics_source"
        ) != "training_sequences_only":

            raise ValueError(
                "Normalization must use training sequences only."
            )

        mean = stats["mean"]
        std = stats["std"]

        if len(stats.get("channels", [])) != NUM_CHANNELS:
            raise ValueError(
                "Normalization file must contain six channels."
            )

        if stats.get("window_size") != WINDOW_SIZE:
            raise ValueError(
                "Normalization window size mismatch."
            )

        # ----------------------------------------------------
        # VALIDATE SPLITS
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

        print("\nTrain windows:", len(train_indices))
        print("Validation windows:", len(val_indices))
        print("Test windows:", len(test_indices))

        print("Train participants:", len(train_patients))
        print("Validation participants:", len(val_patients))
        print("Test participants:", len(test_patients))

        # ----------------------------------------------------
        # CREATE DATASETS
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

        generator = torch.Generator()
        generator.manual_seed(SEED)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            generator=generator,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

        # ----------------------------------------------------
        # UNWEIGHTED LOSS
        # ----------------------------------------------------

        # IMPORTANT:
        # No class_weights are supplied here.
        # Every training sample contributes equally.

        criterion = nn.CrossEntropyLoss()

        model = PADS_CNN(
            NUM_CLASSES
        ).to(DEVICE)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
        )

        # ----------------------------------------------------
        # TRAINING SETUP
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
                f"Train macro-F1: "
                f"{train_metrics['macro_f1']:.4f} | "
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

                "train_balanced_accuracy": (
                    train_metrics["balanced_accuracy"]
                ),

                "val_loss": val_metrics["loss"],

                "val_macro_f1": val_metrics["macro_f1"],

                "val_balanced_accuracy": (
                    val_metrics["balanced_accuracy"]
                ),
            })

            # Select the checkpoint using validation macro-F1.
            # Validation loss breaks exact ties.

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

                print("\nEarly stopping triggered.")

                break

        if best_state is None:

            raise RuntimeError(
                "No best model checkpoint was produced."
            )

        # ----------------------------------------------------
        # RESTORE BEST MODEL
        # ----------------------------------------------------

        model.load_state_dict(
            best_state
        )

        # ----------------------------------------------------
        # SAVE MODEL
        # ----------------------------------------------------

        checkpoint_path = (
            MODEL_DIR
            / f"pads_cnn_unweighted_fold_{fold}.pth"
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

                "experiment": "unweighted_cross_entropy",

                "epochs": EPOCHS,

                "batch_size": BATCH_SIZE,

                "learning_rate": LEARNING_RATE,

                "patience": PATIENCE,

                "seed": SEED,

                "class_weighting": False,
            },

        }, checkpoint_path)

        # ----------------------------------------------------
        # SAVE TRAINING HISTORY
        # ----------------------------------------------------

        history_path = (
            RESULT_DIR
            / f"unweighted_fold_{fold}_history.csv"
        )

        pd.DataFrame(
            history
        ).to_csv(
            history_path,
            index=False,
        )

        # ----------------------------------------------------
        # TEST EVALUATION
        # ----------------------------------------------------

        # The test set is used only after model selection.

        (
            y_true,
            y_pred,
            logits,
            probabilities,
        ) = predict_with_probabilities(
            model,
            test_loader,
        )

        test_accuracy = accuracy_score(
            y_true,
            y_pred,
        )

        test_macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        test_balanced_accuracy = balanced_accuracy_score(
            y_true,
            y_pred,
        )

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

        print("\n" + "-" * 65)

        print(
            f"FOLD {fold} UNWEIGHTED TEST RESULTS"
        )

        print("-" * 65)

        print("Best epoch:", best_epoch)

        print(
            "Best validation macro-F1:",
            round(best_f1, 4),
        )

        print(
            "Test accuracy:",
            round(test_accuracy, 4),
        )

        print(
            "Test macro-F1:",
            round(test_macro_f1, 4),
        )

        print(
            "Test balanced accuracy:",
            round(test_balanced_accuracy, 4),
        )

        print("\nWindow-level classification report:")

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
            / f"unweighted_fold_{fold}_confusion_matrix.csv"
        )

        # ----------------------------------------------------
        # SAVE CLASSIFICATION REPORT
        # ----------------------------------------------------

        with open(
            RESULT_DIR
            / f"unweighted_fold_{fold}_classification_report.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
            )

        # ----------------------------------------------------
        # SAVE TEST PREDICTIONS AND PROBABILITIES
        # ----------------------------------------------------

        prediction_frame = metadata.iloc[
            test_indices
        ].copy().reset_index(drop=True)

        if len(prediction_frame) != len(y_true):
            raise RuntimeError(
                "Prediction and metadata lengths do not match."
            )

        prediction_frame["true_label"] = y_true

        prediction_frame["predicted_label"] = y_pred

        prediction_frame["true_class"] = [
            CLASS_NAMES[int(value)]
            for value in y_true
        ]

        prediction_frame["predicted_class"] = [
            CLASS_NAMES[int(value)]
            for value in y_pred
        ]

        for class_index, class_name in enumerate(CLASS_NAMES):

            safe_name = (
                class_name.lower()
                .replace(" ", "_")
                .replace("'", "")
            )

            prediction_frame[
                f"prob_{safe_name}"
            ] = probabilities[:, class_index]

        prediction_frame["max_probability"] = (
            probabilities.max(axis=1)
        )

        prediction_frame["prediction_entropy"] = -np.sum(
            probabilities
            * np.log(
                np.clip(
                    probabilities,
                    1e-12,
                    1.0,
                )
            ),
            axis=1,
        )

        prediction_frame.to_csv(
            RESULT_DIR
            / f"unweighted_fold_{fold}_test_predictions.csv",
            index=False,
        )

        # ----------------------------------------------------
        # PARTICIPANT-LEVEL EVALUATION
        # ----------------------------------------------------

        patient_predictions = make_patient_predictions(
            prediction_frame
        )

        patient_predictions.to_csv(
            RESULT_DIR
            / f"unweighted_fold_{fold}_patient_predictions.csv",
            index=False,
        )

        patient_y_true = patient_predictions["true_label"]

        patient_y_pred = patient_predictions["predicted_label"]

        patient_matrix = confusion_matrix(
            patient_y_true,
            patient_y_pred,
            labels=list(range(NUM_CLASSES)),
        )

        pd.DataFrame(
            patient_matrix,
            index=CLASS_NAMES,
            columns=CLASS_NAMES,
        ).to_csv(
            RESULT_DIR
            / f"unweighted_fold_{fold}_patient_confusion_matrix.csv"
        )

        patient_metrics = {

            "participants": int(
                len(patient_predictions)
            ),

            "accuracy": float(
                accuracy_score(
                    patient_y_true,
                    patient_y_pred,
                )
            ),

            "macro_f1": float(
                f1_score(
                    patient_y_true,
                    patient_y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

            "balanced_accuracy": float(
                balanced_accuracy_score(
                    patient_y_true,
                    patient_y_pred,
                )
            ),
        }

        with open(
            RESULT_DIR
            / f"unweighted_fold_{fold}_patient_metrics.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                patient_metrics,
                file,
                indent=2,
            )

        print("\nParticipant-level majority-vote results:")

        print(
            "Participants:",
            patient_metrics["participants"],
        )

        print(
            "Accuracy:",
            round(patient_metrics["accuracy"], 4),
        )

        print(
            "Macro-F1:",
            round(patient_metrics["macro_f1"], 4),
        )

        print(
            "Balanced accuracy:",
            round(
                patient_metrics["balanced_accuracy"],
                4,
            ),
        )

        # ----------------------------------------------------
        # RECORD RESULTS
        # ----------------------------------------------------

        fold_results.append({

            "fold": fold,

            "best_epoch": best_epoch,

            "window_accuracy": test_accuracy,

            "window_macro_f1": test_macro_f1,

            "window_balanced_accuracy": (
                test_balanced_accuracy
            ),

            "patient_accuracy": (
                patient_metrics["accuracy"]
            ),

            "patient_macro_f1": (
                patient_metrics["macro_f1"]
            ),

            "patient_balanced_accuracy": (
                patient_metrics["balanced_accuracy"]
            ),
        })

        print("\nSaved model:", checkpoint_path)

        print("Saved results:", RESULT_DIR)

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
    # 11. SAVE EXPERIMENT SUMMARY
    # ========================================================

    results_df = pd.DataFrame(
        fold_results
    )

    results_df.to_csv(
        RESULT_DIR / "unweighted_fold_results.csv",
        index=False,
    )

    summary = {

        "experiment": "unweighted_cross_entropy",

        "folds": FOLDS_TO_RUN,

        "results": fold_results,

        "note": (
            "Single-fold exploratory experiment. "
            "Not clinical diagnostic performance."
        ),
    }

    with open(
        RESULT_DIR / "unweighted_experiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    print("\n" + "=" * 72)

    print(
        "UNWEIGHTED CONTROLLED EXPERIMENT COMPLETED"
    )

    print("=" * 72)

    print("Models saved in:", MODEL_DIR)

    print("Results saved in:", RESULT_DIR)


# ============================================================
# 12. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
