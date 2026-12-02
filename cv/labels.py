"""Human labels -> training targets. If two people disagree, the target is 50% / 50%."""
import numpy as np
import pandas as pd

from config import LABELS_CSV, ROOT
from cv.model import N_CLASSES
from data.split import listing_split


def load_labels():
    """One row per photo: p0..p3 (share of votes), label (majority), n votes, clear, split, random (natural mix)."""
    d = pd.read_csv(LABELS_CSV)
    d = d[d.label >= 0]
    votes = pd.crosstab(d.photo, d.label).reindex(columns=range(N_CLASSES), fill_value=0)
    out = votes.div(votes.sum(1), axis=0).set_axis([f"p{c}" for c in range(N_CLASSES)], axis=1)
    out["n"] = votes.sum(1)
    out["label"] = votes.values.argmax(1)
    out["clear"] = votes.max(axis=1) == votes.sum(axis=1)
    out = out.reset_index()
    out["batch"] = out.photo.map(d.drop_duplicates("photo").set_index("photo").batch)
    out["id"] = out.photo.str.split("_").str[0].astype(np.int64)
    out["split"] = listing_split(out.id)
    main = pd.read_csv(ROOT / "labeling" / "batches" / "main.csv").set_index("photo")
    out["stratum"] = out.photo.map(main.stratum)
    # pilot photos were picked by hand, they are never used for testing
    out = out[(out.batch == "main") | (out.split == "train")].reset_index(drop=True)
    return out
