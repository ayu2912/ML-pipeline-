"""
FastAPI serving layer for the expense classifier.

Usage:
    uv run uvicorn expense_classifier.api:app --reload
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .predict import DEFAULT_CONFIDENCE_THRESHOLD, ExpenseClassifier

_classifier: Optional[ExpenseClassifier] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _classifier
    model_path = Path(os.getenv("MODEL_PATH", "models/classifier.joblib"))
    threshold = float(os.getenv("CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD))
    if not model_path.exists():
        raise RuntimeError(
            f"Model not found at {model_path}. "
            "Run: uv run python -m expense_classifier.train"
        )
    _classifier = ExpenseClassifier.load(model_path, threshold)
    yield
    _classifier = None


app = FastAPI(
    title="Expense Classifier",
    description="Classifies expense line items into accounting categories.",
    version="0.1.0",
    lifespan=lifespan,
)


class ClassifyRequest(BaseModel):
    itemName: str = Field(..., examples=["AWS EC2"])
    itemDescription: str = Field(default="", examples=["Cloud compute instances"])
    vendorId: str = Field(default="", examples=["vendor_abc"])
    amount: float = Field(default=0.0, examples=[1234.56])
    top_k: int = Field(default=3, ge=1, le=10)


class TopKEntry(BaseModel):
    account: str
    confidence: float


class ClassifyResponse(BaseModel):
    account: str
    confidence: float
    routed_to_human: bool
    top_k: list[TopKEntry]


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    if _classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    pred = _classifier.predict(
        item_name=req.itemName,
        item_description=req.itemDescription,
        vendor_id=req.vendorId,
        amount=req.amount,
        top_k=req.top_k,
    )
    return ClassifyResponse(
        account=pred.account,
        confidence=pred.confidence,
        routed_to_human=pred.routed_to_human,
        top_k=[TopKEntry(**e) for e in pred.top_k],
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _classifier is not None}
