"""Pick 3000 photos for the main labeling round.

    python -m labeling.make_main            # -> labeling/batches/main.csv + the bot database

test 600 (two labels each), val 300: random photos, plus 150 test photos of rare classes.
train 2100: random photos inside groups (stated renovation x market), rare groups more often.
At most 2 photos per apartment, no near-identical photos.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

import labeling.db as db
from config import CLEAN_CSV, PHOTOS_DIR
from data.photo_dups import MAX_DIST, dhash
from data.split import listing_groups, split_by_group

SEED = 7
OUT = Path(__file__).resolve().parent / "batches" / "main.csv"
PER_LISTING = 2
BARE = ["Черновая отделка", "Предчистовая отделка"]
NEEDS = ["Требует ремонта"]
# (stratum, split, how many, which listings); every stratum is a random sample of its listings' photos
STRATA = [
    ("test_random", "test", 450, lambda d: d.id > 0),
    ("test_rare", "test", 150, lambda d: d.ren.isin(BARE + NEEDS)),
    ("val_random", "val", 300, lambda d: d.id > 0),
    ("train:bare_claim:new", "train", 520, lambda d: d.ren.isin(BARE) & (d.market == "new")),
    ("train:bare_claim:secondary", "train", 100, lambda d: d.ren.isin(BARE) & (d.market == "secondary")),
    ("train:needs_repair:new", "train", 190, lambda d: d.ren.isin(NEEDS) & (d.market == "new")),
    ("train:needs_repair:secondary", "train", 290, lambda d: d.ren.isin(NEEDS) & (d.market == "secondary")),
    ("train:medium:secondary", "train", 240, lambda d: (d.ren == "Средний") & (d.market == "secondary")),
    ("train:medium:new", "train", 100, lambda d: (d.ren == "Средний") & (d.market == "new")),
    ("train:euro:new", "train", 110, lambda d: (d.ren == "Евроремонт") & (d.market == "new")),
    ("train:euro:secondary", "train", 110, lambda d: (d.ren == "Евроремонт") & (d.market == "secondary")),
    ("train:designer:new", "train", 110, lambda d: (d.ren == "Авторский проект") & (d.market == "new")),
    ("train:designer:secondary", "train", 110, lambda d: (d.ren == "Авторский проект") & (d.market == "secondary")),
    ("train:not_stated:new", "train", 110, lambda d: (d.ren == "не указано") & (d.market == "new")),
    ("train:not_stated:secondary", "train", 110, lambda d: (d.ren == "не указано") & (d.market == "secondary")),
]


def load_photos():
    d = pd.read_csv(CLEAN_CSV, low_memory=False, usecols=["id", "renovation_text", "market"])
    d["ren"] = d.renovation_text.fillna("не указано")
    ph = pd.DataFrame({"photo": sorted(p.name for p in PHOTOS_DIR.glob("*.jpg"))})
    ph["id"] = ph.photo.str.split("_").str[0].astype(np.int64)
    ph = ph.merge(d, on="id")
    ph["group"] = listing_groups(ph.id)
    ph["split"] = split_by_group(ph.group.values)
    return ph


def near_copy(h, taken):
    """Is the hash within MAX_DIST bits of an already taken photo?"""
    if not taken:
        return False
    x = np.array(taken, dtype=np.uint64) ^ np.uint64(h)
    return np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1).min() <= MAX_DIST


def pick(ph, seen):
    rng = random.Random(SEED)
    per_listing, per_group, taken, chosen = {}, {}, [], []
    for p in seen:                                  # pilot + examples count as already taken
        h = dhash(PHOTOS_DIR / p)
        if h is not None:
            taken.append(h)
    used = set(seen)
    for name, split, n, rule in STRATA:
        cand = ph[(ph.split == split) & rule(ph) & ~ph.photo.isin(used)]
        order = list(cand.index)
        rng.shuffle(order)
        got = 0
        for i in order:
            if got == n:
                break
            lid, grp = ph.id[i], ph.group[i]
            if per_listing.get(lid, 0) >= PER_LISTING or per_group.get(grp, 0) >= PER_LISTING:
                continue
            h = dhash(PHOTOS_DIR / ph.photo[i])
            if h is None or near_copy(h, taken):
                continue
            taken.append(h)
            per_listing[lid] = per_listing.get(lid, 0) + 1
            per_group[grp] = per_group.get(grp, 0) + 1
            used.add(ph.photo[i])
            chosen.append((i, name))
            got += 1
        print(f"{name:30s} {got:4d} of {n} (from {cand.id.nunique()} listings, {len(cand)} photos)")
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="main")
    ap.add_argument("--db", default=None, help="another database file (for testing)")
    args = ap.parse_args()

    con = db.connect(Path(args.db)) if args.db else db.connect()
    if con.execute("""SELECT COUNT(*) FROM labels JOIN photos USING (photo) WHERE batch = ?""",
                   (args.batch,)).fetchone()[0]:
        raise SystemExit(f"Batch {args.batch} already has labels, not changing it")

    ph = load_photos()
    seen = {p for (p,) in con.execute("SELECT photo FROM photos WHERE batch != ?", (args.batch,))}
    chosen = pick(ph, seen)

    out = ph.loc[[i for i, _ in chosen], ["photo", "id", "group", "split"]].copy()
    out["stratum"] = [s for _, s in chosen]
    out["need"] = np.where(out.split == "test", 2, 1)
    out = out.sample(frac=1, random_state=SEED)    # the bot picks at random anyway
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False)

    con.execute("DELETE FROM photos WHERE batch = ?", (args.batch,))
    db.add_round(con, out[["photo", "need", "split", "stratum"]].itertuples(index=False, name=None), args.batch)
    print(f"\n{len(out)} photos, {out.need.sum()} labels needed -> {OUT}")
    print(out.split.value_counts().to_string())


if __name__ == "__main__":
    main()
