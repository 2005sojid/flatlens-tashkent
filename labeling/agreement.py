"""How much do annotators agree: Cohen's and Fleiss' kappa, which classes are confused.

    python -m labeling.agreement                 # pilot: everyone labeled the same photos
    python -m labeling.agreement --batch main    # main round: photos labeled by two people
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from labeling.classes import CLASSES, UNSURE
from labeling.export import load_labels

K = len(CLASSES)


def fleiss_kappa(table):
    """table[i, j] = how many annotators put photo i into class j (same count per photo)."""
    n = table.sum(axis=1)[0]
    p_j = table.sum(axis=0) / table.sum()
    p_i = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_e = (p_j ** 2).sum()
    return (p_i.mean() - p_e) / (1 - p_e)


def cohen_kappa(a, b):
    m = np.zeros((K, K))
    for x, y in zip(a, b):
        m[x, y] += 1
    p_o = np.trace(m) / m.sum()
    p_e = (m.sum(0) * m.sum(1)).sum() / m.sum() ** 2
    return (p_o - p_e) / (1 - p_e)


def double_labeled(d):
    """Main round: every test photo has two labels from two different people (who exactly varies)."""
    d = d[d.label != UNSURE]
    two = d.groupby("photo").filter(lambda g: len(g) == 2).sort_values(["photo", "annotator"])
    pairs = two.groupby("photo").label.agg(list)
    print(f"{d.photo.nunique()} photos labeled, {len(pairs)} of them by two people (without '?')")
    if not len(pairs):
        return
    a, b = np.array(pairs.tolist()).T
    both = np.r_[a, b], np.r_[b, a]                  # symmetric: the order of the two people doesn't matter
    print(f"Agreement: {(a == b).mean():.0%}, kappa: {cohen_kappa(*both):.3f}\n")
    conf = pd.crosstab(pd.Series(both[0], name="one"), pd.Series(both[1], name="other"))
    print("Confusion (diagonal = agreement, counted both ways):")
    print(conf.to_string())
    # every person compared with whoever labeled the same photo
    other = two.merge(two, on="photo")
    other = other[other.annotator_x != other.annotator_y]
    print("\nAgreement with the second person, per annotator:")
    print(other.groupby("annotator_x").apply(lambda g: f"{(g.label_x == g.label_y).mean():.0%} of {len(g)}",
                                              include_groups=False).to_string())


def main(batch="pilot"):
    d = load_labels()
    d = d[d.batch == batch]
    print("Labels per annotator:", d.annotator.value_counts().to_dict())
    print("Classes:", d.label.map({**CLASSES, UNSURE: "?"}).value_counts().to_dict(), "\n")
    if batch != "pilot":
        double_labeled(d)
        return
    wide = d.pivot(index="photo", columns="annotator", values="label")
    finished = wide.columns[wide.notna().mean() >= 0.9]   # skip annotators who have just started
    print(f"{len(wide)} photos, finished: {list(finished)}, not yet: {list(wide.columns.drop(finished))}")
    wide = wide[finished]
    print("'can not tell' per annotator:", (wide == UNSURE).sum().to_dict())

    full = wide.dropna()
    full = full[(full != UNSURE).all(axis=1)].astype(int)
    print(f"Photos labeled by everyone without '?': {len(full)}\n")

    table = np.stack([np.bincount(row, minlength=K) for row in full.values])
    print(f"Fleiss' kappa: {fleiss_kappa(table):.3f}")
    print(f"All annotators agree on {(table.max(axis=1) == full.shape[1]).mean():.0%} of photos\n")

    print("Cohen's kappa for pairs:")
    for a, b in combinations(full.columns, 2):
        print(f"  {a}-{b}: {cohen_kappa(full[a], full[b]):.2f}")

    # confusion over all pairs: how often class i of one annotator meets class j of another
    conf = np.zeros((K, K), int)
    for a, b in combinations(full.columns, 2):
        for x, y in zip(full[a], full[b]):
            conf[x, y] += 1
            conf[y, x] += 1
    names = [f"{c} {n}" for c, n in CLASSES.items()]
    print("\nPair confusion (diagonal = agreement):")
    print(pd.DataFrame(conf, index=names, columns=[str(c) for c in CLASSES]).to_string())

    majority = pd.Series([np.bincount(r, minlength=K).argmax() for r in full.values], index=full.index)
    print("\nMajority class counts:", majority.map(CLASSES).value_counts().to_dict())
    disputed = full[table.max(axis=1) <= full.shape[1] // 2 + 1]
    print(f"\nMost disputed photos ({len(disputed)}), discuss them together:")
    print(disputed.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="pilot")
    main(ap.parse_args().batch)
