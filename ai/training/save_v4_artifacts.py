"""Train full-dataset v4 3-way ensemble artifacts to ai/models/experiments/pads_3class_v4/."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from run_phase3_3class_minirocket import extract_minirocket_features
from run_phase3_3class_upgrade import (
    CLASS_NAMES_3,
    FEAT_CSV,
    FS,
    METADATA_COLUMNS,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_NPY,
    extract_rich_window_features_batch,
    map_6_to_3,
    prepare_dl_tensor,
)
from run_phase3_3class_v4_test import ResidualTabularMLP

MODEL_V4_DIR = PROJECT_ROOT / "ai" / "models" / "experiments" / "pads_3class_v4"


def main() -> None:
    MODEL_V4_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, torch.get_num_threads() or 4))
    torch.manual_seed(RANDOM_STATE)

    df = pd.read_csv(FEAT_CSV)
    freq_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    y_all = df["label"].astype(int).map(map_6_to_3).to_numpy()

    X_raw = np.load(RAW_NPY, mmap_mode="r")
    X_rich, _ = extract_rich_window_features_batch(np.asarray(X_raw), fs=FS)
    X_tab = np.hstack([df[freq_cols].to_numpy(dtype=np.float32), X_rich])
    X_dl = prepare_dl_tensor(np.asarray(X_raw))
    X_mr, mr_cfg = extract_minirocket_features(X_dl)
    X_fused = np.hstack([X_tab, X_mr]).astype(np.float32)

    sc = StandardScaler()
    X_fused_s = sc.fit_transform(X_fused).astype(np.float32)

    counts = np.bincount(y_all, minlength=3).astype(np.float32)
    weights = torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    epochs = 14
    mlp = ResidualTabularMLP(in_dim=X_fused_s.shape[1], hidden_dim=256, num_classes=3)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_fused_s), torch.from_numpy(y_all.astype(np.int64))),
        batch_size=512,
        shuffle=True,
    )
    mlp.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(mlp(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    mlp.eval()

    sw_all = compute_sample_weight("balanced", y_all)
    hgb = HistGradientBoostingClassifier(
        max_iter=260, max_depth=5, learning_rate=0.04,
        l2_regularization=2.0, min_samples_leaf=30, random_state=RANDOM_STATE,
    )
    hgb.fit(X_tab, y_all, sample_weight=sw_all)

    xgb = XGBClassifier(
        n_estimators=260, max_depth=4, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
        reg_lambda=3.0, reg_alpha=0.5, objective="multi:softprob",
        num_class=3, eval_metric="mlogloss",
        tree_method="hist", n_jobs=4, random_state=RANDOM_STATE, verbosity=0,
    )
    xgb.fit(X_tab, y_all, sample_weight=sw_all)

    torch.save(mlp.state_dict(), MODEL_V4_DIR / "resmlp_fused_v4.pt")
    joblib.dump(sc, MODEL_V4_DIR / "scaler_fused_v4.joblib")
    joblib.dump(hgb, MODEL_V4_DIR / "hgb_rich_v4.joblib")
    xgb.save_model(str(MODEL_V4_DIR / "xgb_rich_v4.json"))
    (MODEL_V4_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "version": "4.0.0",
                "classes": CLASS_NAMES_3,
                "blend_weights": {"resmlp": 0.35, "hgb": 0.40, "xgb": 0.25},
                "minirocket_config": mr_cfg,
                "cv_accuracy": 0.6908,
                "cv_macro_f1": 0.6276,
                "cv_balanced_accuracy": 0.6393,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved v4 artifacts to {MODEL_V4_DIR}", flush=True)


if __name__ == "__main__":
    main()
