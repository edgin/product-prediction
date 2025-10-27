#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train a LinearSVC-based product category model with robust cleaning:
- robust column detection (title/category)
- drops NaN/empty titles or categories
- removes classes with <2 samples (required for stratify)
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# Utilities
# -----------------------------
def norm_cols(cols):
    """Normalize column names for robust matching."""
    return {c: re.sub(r"\s+", " ", c.strip().lower()) for c in cols}


def find_title_and_category(df: pd.DataFrame):
    """Find likely Title and Category columns by name heuristics."""
    name_map = norm_cols(df.columns)
    title_key = None
    label_key = None

    for k, v in name_map.items():
        if v in ("product title", "title", "name"):
            title_key = k
        if v in ("category label", "category", "label", "category_name"):
            label_key = k

    if title_key is None:
        for k, v in name_map.items():
            if "title" in v:
                title_key = k
                break

    if label_key is None:
        for k, v in name_map.items():
            if "category" in v and "id" not in v:
                label_key = k
                break

    if title_key is None or label_key is None:
        raise ValueError(
            f"Could not find Product Title / Category columns in: {list(df.columns)}"
        )
    return title_key, label_key


def basic_clean_text(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def title_num_features(series: pd.Series) -> np.ndarray:
    vals = []
    for txt in series.fillna("").astype(str).tolist():
        length = len(txt)
        words = txt.split()
        word_count = len(words)
        digits = sum(ch.isdigit() for ch in txt)
        specials = sum(ch in "-_+/&().," for ch in txt)
        longest = max((len(w) for w in words), default=0)
        upper_tokens = sum(w.isupper() and len(w) > 1 for w in words)
        has_gb = 1 if re.search(r"\b\d+\s?(gb|tb|mb)\b", txt) else 0
        has_inch = 1 if re.search(r"\b\d{1,2}(\.\d+)?\"?\s?(inch|in|“|”)\b", txt) else 0
        has_model = 1 if re.search(r"\b[a-z]*\d+[a-z]*\b", txt) else 0
        vals.append(
            [length, word_count, digits, specials, longest, upper_tokens, has_gb, has_inch, has_model]
        )
    return np.array(vals, dtype=float)


def extract_stats(X):
    return title_num_features(pd.Series(X))


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to products.csv")
    ap.add_argument("--out", required=True, help="Path to save model .pkl")
    args = ap.parse_args()

    # Load
    df = pd.read_csv(args.data)

    # Robust column detection
    title_key, label_key = find_title_and_category(df)

    # Keep only needed columns
    df = df[[title_key, label_key]].rename(columns={title_key: "title", label_key: "category"})

    # Drop NaNs and empty strings
    df = df.dropna(subset=["title", "category"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[(df["title"] != "") & (df["category"] != "")].copy()

    # Clean text
    df["title_clean"] = basic_clean_text(df["title"])

    # Remove classes with < 2 samples (needed for stratify)
    counts = df["category"].value_counts()
    valid_labels = counts[counts >= 2].index
    removed_labels = sorted(set(df["category"]) - set(valid_labels))
    if removed_labels:
        print(f"[warn] Removing {len(removed_labels)} label(s) with <2 samples (required for stratify): {removed_labels[:10]}{' ...' if len(removed_labels)>10 else ''}")
    df = df[df["category"].isin(valid_labels)].copy()

    # Final safety check for NaNs
    if df["category"].isna().any():
        raise ValueError("Still found NaN in 'category' after cleaning—please inspect your CSV.")

    X = df["title_clean"].values
    y = df["category"].values

    # Features: TF-IDF (word 1-2) + light numeric stats
    word_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        max_features=100_000,
        strip_accents="unicode",
        sublinear_tf=True,
    )

    numeric_stats = Pipeline(
        steps=[
            ("extract", FunctionTransformer(extract_stats, validate=False)),
            ("scale", MaxAbsScaler()),
        ]
    )

    feats = FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_tfidf),
            ("num_stats", numeric_stats),
        ]
    )

    pipe = Pipeline(
        steps=[
            ("feats", feats),
            ("clf", LinearSVC()),
        ]
    )

    # Split (now safe for stratify)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train
    pipe.fit(X_train, y_train)

    # Evaluate
    y_pred = pipe.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=0, digits=3))

    # Save
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, outp)
    print("Saved model to:", outp)


if __name__ == "__main__":
    main()
