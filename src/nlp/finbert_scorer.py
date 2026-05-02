"""
src/nlp/finbert_scorer.py

Runs FinBERT (ProsusAI/finbert) on a list of headlines and returns
a sentiment score in [-1, +1].

Used for live Reuters RSS headlines only.
Historical data uses GDELT's pre-computed tone scores.
"""

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "ProsusAI/finbert"

_tokenizer = None
_model = None


def _load_model():
    global _tokenizer, _model
    if _tokenizer is None:
        print(f"Loading {MODEL_NAME}...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()
        print("FinBERT loaded.")


def score_headlines(headlines: list[str], batch_size: int = 16) -> list[float]:
    """
    Returns a list of scores in [-1, +1] for each headline.
      +1 = strongly positive (bullish)
      -1 = strongly negative (bearish)

    FinBERT outputs: positive / negative / neutral logits.
    We convert to a single scalar: positive_prob - negative_prob.
    """
    _load_model()

    scores = []
    for i in range(0, len(headlines), batch_size):
        batch = headlines[i : i + batch_size]
        inputs = _tokenizer(
            batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        with torch.no_grad():
            logits = _model(**inputs).logits
        probs = torch.softmax(logits, dim=1)  # [batch, 3]: pos, neg, neutral
        # FinBERT label order: positive=0, negative=1, neutral=2
        batch_scores = (probs[:, 0] - probs[:, 1]).tolist()
        scores.extend(batch_scores)

    return scores


def score_dataframe(df: pd.DataFrame, headline_col: str = "headline") -> pd.DataFrame:
    """
    Convenience wrapper: adds a 'finbert_score' column to a headlines dataframe.
    Skips rows where headline is null.
    """
    mask = df[headline_col].notna()
    headlines = df.loc[mask, headline_col].tolist()

    if not headlines:
        df["finbert_score"] = float("nan")
        return df

    scores = score_headlines(headlines)
    df = df.copy()
    df.loc[mask, "finbert_score"] = scores
    return df


if __name__ == "__main__":
    # Quick test
    test_headlines = [
        "Trump orders sanctions on Iranian oil exports, crude surges",
        "OPEC+ agrees to increase production by 500,000 barrels per day",
        "Oil prices steady amid mixed economic signals",
        "Houthi attacks disrupt Red Sea shipping, Brent jumps 3%",
        "US crude inventories rise unexpectedly, WTI falls",
    ]
    scores = score_headlines(test_headlines)
    for h, s in zip(test_headlines, scores):
        print(f"{s:+.3f}  {h}")
