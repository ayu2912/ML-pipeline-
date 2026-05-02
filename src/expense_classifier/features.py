import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def _numeric_features(df_in: pd.DataFrame) -> np.ndarray:
    a = pd.to_numeric(df_in["amount"], errors="coerce").fillna(0.0).to_numpy()
    log_a = np.log1p(np.abs(a))
    sign_a = np.sign(a)
    text_len = df_in["text"].astype(str).str.len().to_numpy()
    return np.column_stack([log_a, sign_a, text_len]).astype(np.float64)


def build_feature_pipeline() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "text_word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True
                ),
                "text",
            ),
            (
                "text_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                    lowercase=True,
                ),
                "text",
            ),
            (
                "vendor",
                TfidfVectorizer(ngram_range=(1, 1), min_df=1),
                "vendor",
            ),
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "extract",
                            FunctionTransformer(_numeric_features, validate=False),
                        ),
                        ("scale", StandardScaler(with_mean=True)),
                    ]
                ),
                ["amount", "text"],
            ),
        ]
    )


def make_feature_df(
    item_name: str,
    item_description: str,
    vendor_id: str,
    amount: float,
) -> pd.DataFrame:
    text = f"{item_name or ''} {item_description or ''}".strip()
    return pd.DataFrame(
        {
            "text": [text],
            "vendor": [vendor_id or ""],
            "amount": [amount or 0.0],
        }
    )
