"""
Train the expense classifier and save the model artifact.

Usage:
    uv run python -m expense_classifier.train --data data/accounts-bills.json
"""

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .features import build_feature_pipeline

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

SEED = 42
N_FOLDS = 5
BEST_C = 4.0


def load_data(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    rows = []
    for r in raw:
        rid = r.get("_id")
        rows.append(
            {
                "_id": rid.get("$oid") if isinstance(rid, dict) else rid,
                "vendorId": r.get("vendorId"),
                "itemName": r.get("itemName"),
                "itemDescription": r.get("itemDescription"),
                "accountName": r.get("accountName"),
                "itemTotalAmount": r.get("itemTotalAmount"),
            }
        )
    return pd.DataFrame(rows)


def build_X(df: pd.DataFrame) -> pd.DataFrame:
    text = (
        df["itemName"].fillna("").astype(str)
        + " "
        + df["itemDescription"].fillna("").astype(str)
    )
    return pd.DataFrame(
        {
            "text": text.to_numpy(),
            "vendor": df["vendorId"].fillna("").to_numpy(),
            "amount": df["itemTotalAmount"].to_numpy(),
        }
    )


def build_model(C: float = BEST_C) -> Pipeline:
    return Pipeline(
        [
            ("features", build_feature_pipeline()),
            (
                "clf",
                LinearSVC(
                    C=C,
                    class_weight="balanced",
                    random_state=SEED,
                    max_iter=5000,
                    dual="auto",
                ),
            ),
        ]
    )


def evaluate_oof(model: Pipeline, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray):
    gkf = GroupKFold(n_splits=N_FOLDS)
    y_pred = cross_val_predict(model, X, y, groups=groups, cv=gkf, n_jobs=-1)
    acc = accuracy_score(y, y_pred)
    mf1 = f1_score(y, y_pred, average="macro", zero_division=0)
    wf1 = f1_score(y, y_pred, average="weighted", zero_division=0)
    log.info(f"OOF accuracy={acc:.4f}  macro_f1={mf1:.4f}  weighted_f1={wf1:.4f}")
    return {"accuracy": acc, "macro_f1": mf1, "weighted_f1": wf1}


def train(data_path: Path, output_path: Path, eval_oof: bool = True):
    log.info(f"Loading data from {data_path}")
    df = load_data(data_path)
    log.info(f"  {len(df)} rows, {df['accountName'].nunique()} classes")

    X = build_X(df)
    y = df["accountName"].to_numpy()
    groups = df["_id"].to_numpy()

    model = build_model()

    if eval_oof:
        log.info("Running 5-fold GroupKFold OOF evaluation …")
        metrics = evaluate_oof(model, X, y, groups)
    else:
        metrics = {}

    log.info("Fitting final model on full dataset …")
    model.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": model.classes_, "metrics": metrics}, output_path)
    log.info(f"Saved model to {output_path}")
    return model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/accounts-bills.json")
    parser.add_argument("--output", default="models/classifier.joblib")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    train(Path(args.data), Path(args.output), eval_oof=not args.no_eval)


if __name__ == "__main__":
    main()
