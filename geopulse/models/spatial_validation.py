"""Spatial block stress test with an independent, fixed model specification."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geopulse.features.panel import FEATURES
from geopulse.models.metrics import probability_metrics


def _blocks(frame, block_cells):
    return (frame.cx // block_cells).astype(str) + ":" + (frame.cy // block_cells).astype(str)


def spatial_block_validation(train, test, *, block_cells: int = 5, n_splits: int = 3):
    """Fit on development dates and other blocks; evaluate on future held-out blocks.

    A one-cell buffer prevents direct adjacency of fit and evaluation locations.
    Historical neighbour observations remain legitimate prediction-time inputs.
    The fixed logistic model is not selected or tuned using spatial test results.
    """
    if block_cells < 2 or n_splits < 2:
        raise ValueError("Invalid spatial block settings")
    if not {"cx", "cy"}.issubset(train) or not {"cx", "cy"}.issubset(test):
        return {"status": "unavailable", "reason": "Missing cell identifiers", "folds": []}
    groups = _blocks(train, block_cells)
    test_groups = _blocks(test, block_cells)
    n_groups = groups.nunique()
    if n_groups < 2:
        return {"status": "unavailable", "reason": "Fewer than two development blocks", "folds": []}

    splitter = GroupKFold(n_splits=min(n_splits, n_groups))
    results = []
    skipped = []
    for fold, (fit_idx, block_idx) in enumerate(splitter.split(train, groups=groups), 1):
        held_blocks = set(groups.iloc[block_idx])
        fit = train.iloc[fit_idx]
        evaluation = test.loc[test_groups.isin(held_blocks)]
        # Exclude training cells in or adjacent to any held-out block, even if a
        # particular boundary cell has no evaluation row.
        bx = fit.cx.to_numpy()
        by = fit.cy.to_numpy()
        keep = np.ones(len(fit), dtype=bool)
        for block in held_blocks:
            gx, gy = map(int, block.split(":"))
            left, bottom = gx * block_cells, gy * block_cells
            keep &= ~(
                (bx >= left - 1) & (bx <= left + block_cells)
                & (by >= bottom - 1) & (by <= bottom + block_cells)
            )
        fit = fit.iloc[np.flatnonzero(keep)]
        if fit.empty or evaluation.empty or fit.target.nunique() != 2:
            skipped.append({"fold": fold, "reason": "Insufficient rows or training classes after buffer"})
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=1000, random_state=42))
        model.fit(fit[FEATURES], fit.target.astype(int))
        p = model.predict_proba(evaluation[FEATURES])[:, 1]
        results.append({
            "fold": fold, "held_blocks": sorted(held_blocks),
            "train_rows": len(fit), "test_rows": len(evaluation),
            "train_cells": len(fit[["cx", "cy"]].drop_duplicates()),
            "test_cells": len(evaluation[["cx", "cy"]].drop_duplicates()),
            **probability_metrics(evaluation.target, p),
        })
    ap = [row["pr_auc"] for row in results if row["pr_auc"] is not None]
    return {
        "status": "ok" if results else "unavailable",
        "model": "fixed_logistic_regression",
        "block_cells": block_cells, "buffer_cells": 1,
        "folds": results, "skipped_folds": skipped,
        "mean_pr_auc": float(np.mean(ap)) if ap else None,
        "unseen_test_block_rows": int((~test_groups.isin(set(groups))).sum()),
    }
