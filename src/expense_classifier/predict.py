from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from .features import make_feature_df

DEFAULT_MODEL_PATH = Path("models/classifier.joblib")
DEFAULT_CONFIDENCE_THRESHOLD = 0.60


@dataclass
class Prediction:
    account: str
    confidence: float
    routed_to_human: bool
    top_k: list[dict]


class ExpenseClassifier:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        artifact = joblib.load(model_path)
        self._model = artifact["model"]
        self._classes: np.ndarray = artifact["classes"]
        self._threshold = confidence_threshold

        # LinearSVC doesn't expose predict_proba; use decision_function scores
        # and convert to a rough probability via softmax for ranking.
        self._has_decision_fn = hasattr(self._model, "decision_function")

    def _scores(self, X) -> np.ndarray:
        if self._has_decision_fn:
            raw = self._model.decision_function(X)
        else:
            raw = self._model.predict_proba(X)
        # softmax
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(
        self,
        item_name: str,
        item_description: str,
        vendor_id: str,
        amount: float,
        top_k: int = 3,
    ) -> Prediction:
        X = make_feature_df(item_name, item_description, vendor_id, amount)
        scores = self._scores(X)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]

        best_idx = top_indices[0]
        confidence = float(scores[best_idx])
        account = self._classes[best_idx]

        return Prediction(
            account=account,
            confidence=confidence,
            routed_to_human=confidence < self._threshold,
            top_k=[
                {"account": self._classes[i], "confidence": float(scores[i])}
                for i in top_indices
            ],
        )

    @classmethod
    def load(
        cls,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> "ExpenseClassifier":
        return cls(Path(model_path), confidence_threshold)
