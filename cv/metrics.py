"""Classifier scores on human labels, no sklearn."""
from pathlib import Path

import numpy as np
import pandas as pd

from cv.model import N_CLASSES

RESULTS = Path(__file__).resolve().parent / "results"


def confusion(y, p):
    return np.bincount(np.asarray(y) * N_CLASSES + np.asarray(p), minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def f1_per_class(m):
    tp = np.diag(m)
    return 2 * tp / np.maximum(m.sum(0) + m.sum(1), 1)


def score(L, proba):
    """proba is N x 4. f1 and accuracy only on photos where people agree"""
    pred = proba.argmax(1)
    c = L.clear.values
    m = confusion(L.label.values[c], pred[c])
    rnd = c & L.stratum.fillna("").str.contains("random").values
    # agree_with_people: share of votes that match the prediction (people agree with each other on 84%)
    votes = L[[f"p{k}" for k in range(N_CLASSES)]].values
    f1 = f1_per_class(m)
    return {"macro_f1": round(float(f1.mean()), 3), "accuracy": round(float((pred == L.label.values)[c].mean()), 3),
            "accuracy_random": round(float((pred == L.label.values)[rnd].mean()), 3),
            "agree_with_people": round(float(votes[np.arange(len(pred)), pred].mean()), 3),
            **{f"f1_{k}": round(float(v), 3) for k, v in enumerate(f1)}, "n": int(c.sum())}


def save_rows(rows, file):
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / file, index=False)
