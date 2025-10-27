#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import joblib

# ---- Add the same helpers the model expects ----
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
        vals.append([length, word_count, digits, specials, longest, upper_tokens, has_gb, has_inch, has_model])
    return np.array(vals, dtype=float)

def extract_stats(X):
    # must exist with this exact name so the pickle can resolve it
    return title_num_features(pd.Series(X))
# ------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to saved .pkl model")
    args = ap.parse_args()

    pipe = joblib.load(Path(args.model))  # now it can find extract_stats
    print("Model loaded. Type a product title (or 'quit'):")
    while True:
        try:
            s = input("> ").strip()
        except EOFError:
            break
        if not s:
            continue
        if s.lower() in {"quit", "exit"}:
            break
        print("Prediction:", pipe.predict([s])[0])

if __name__ == "__main__":
    main()
