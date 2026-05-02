"""Smoke tests — require a trained model at models/classifier.joblib."""
import pytest
from pathlib import Path

MODEL_PATH = Path("models/classifier.joblib")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_predict_returns_prediction():
    from expense_classifier import ExpenseClassifier

    clf = ExpenseClassifier.load(MODEL_PATH)
    pred = clf.predict(
        item_name="AWS EC2",
        item_description="Cloud compute instances",
        vendor_id="vendor_aws",
        amount=500.0,
    )
    assert isinstance(pred.account, str)
    assert 0.0 <= pred.confidence <= 1.0
    assert isinstance(pred.routed_to_human, bool)
    assert len(pred.top_k) == 3


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_low_confidence_routes_to_human():
    from expense_classifier import ExpenseClassifier

    clf = ExpenseClassifier.load(MODEL_PATH, confidence_threshold=1.0)
    pred = clf.predict("x", "y", "z", 0.0)
    assert pred.routed_to_human is True
