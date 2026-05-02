# Expense Account Classifier

Classifies expense bill line items into one of **103** accounting categories.
Production-grade pipeline — training script, FastAPI serving, confidence-threshold routing.

**Current model:** LinearSVC + TF-IDF — **87.5% accuracy**, 5-fold GroupKFold OOF

<img width="930" height="857" alt="confusion matrix" src="https://github.com/user-attachments/assets/c595b149-10aa-4021-8051-37929e9c8f05" />

---

## Quick start

```bash
uv sync

# 1. Train (needs data/accounts-bills.json)
uv run python -m expense_classifier.train --data data/accounts-bills.json

# 2. Serve
uv run uvicorn expense_classifier.api:app --reload

# 3. Classify
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"itemName":"AWS EC2","itemDescription":"Cloud compute","vendorId":"vendor_aws","amount":500}'
```

---

## API

`POST /classify`

```json
{
  "itemName": "AWS EC2",
  "itemDescription": "Cloud compute instances",
  "vendorId": "vendor_aws",
  "amount": 500.00
}
```

```json
{
  "account": "Software Subscriptions",
  "confidence": 0.87,
  "routed_to_human": false,
  "top_k": [
    {"account": "Software Subscriptions", "confidence": 0.87},
    {"account": "IT & Technology", "confidence": 0.08},
    {"account": "Online Subscription", "confidence": 0.03}
  ]
}
```

Predictions below `CONFIDENCE_THRESHOLD` (default 0.60) set `routed_to_human: true` — these go to a human review queue instead of auto-posting to the ledger.

`GET /health` — liveness check.

---

## Project structure

```
src/expense_classifier/
├── features.py     TF-IDF + char n-gram + vendor + numeric pipeline
├── train.py        training script — loads data, runs OOF eval, saves model
├── predict.py      ExpenseClassifier class with confidence scoring
└── api.py          FastAPI app

data/               put accounts-bills.json here (gitignored)
models/             trained artifacts land here (gitignored)
tests/              pytest smoke tests
expense_classification.ipynb   original EDA + ablation notebook
report.md           methodology, results, and discussion
```

---

## Results

5-fold `GroupKFold` OOF (bill-level groups — no leakage):

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| B0 majority class | 0.241 | 0.004 | 0.094 |
| B1 vendor-mode lookup | 0.689 | 0.423 | 0.651 |
| B2 TF-IDF + LogReg | 0.720 | 0.577 | 0.731 |
| M1 LogReg full features | 0.852 | 0.628 | 0.852 |
| M2 LinearSVC C=1 | 0.872 | 0.634 | 0.871 |
| **M_final LinearSVC C=4** | **0.875** | **0.631** | **0.872** |

Per-fold accuracy: 0.888, 0.876, 0.884, 0.855, 0.872 — mean ± std = **0.875 ± 0.013**

Macro F1 (0.63) is dragged down by 34 categories with fewer than 5 samples — addressed in the roadmap below.

---

## Roadmap

- [ ] **Sentence encoder fine-tuning** — replace TF-IDF with fine-tuned `BAAI/bge-small-en` on (itemName + itemDescription) → accountName pairs
- [ ] **LLM fallback** — route `confidence < threshold` to Claude few-shot call; fixes rare-class macro F1
- [ ] **MLflow experiment tracking** — every run logs accuracy, macro F1, confusion matrix, data hash
- [ ] **Active learning loop** — surface low-confidence predictions for human labeling; feeds retraining
- [ ] **Synthetic data for rare classes** — LLM-generated training examples for the 34 sub-5-sample categories
- [ ] **DVC data versioning** — `dvc add data/accounts-bills.json`
- [ ] **GitHub Actions** — automated retraining on new data, metric-gated promotion

---

## Reproduce the notebook

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace \
  expense_classification.ipynb --ExecutePreprocessor.timeout=1800
```

Runs every cell from EDA through error analysis (~10–15 min). Methodology and decision rationale in `report.md`.
