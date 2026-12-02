"""Collect everything the bot needs into models/demo.

    python -m bot.build
"""
import json
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import DEMO_DIR, ESTIMATES_CSV, PHOTO_MODEL, PHOTOS_DIR, PRICE_MODEL, RAW_CSV
from data.photo_dups import dhash
from price.similar import LOOK
from price.train import fair_prices, load_apartments, look_scale

KEEP = ["url", "price_usd", "price_m2", "area_m2", "rooms", "floor", "floors_total", "year_built", "district", "market",
        "group", "n_interior", "cond", "score", "place", "estimate"]
LOW, HIGH = 0.2, 0.8        # the fair range covers the middle 60% of apartments


def price_range(d):
    """How far the asking price is from the fair price on validation apartments."""
    v = d[d.split == "val"]
    low, high = np.quantile(v.price_m2 / fair_prices(v, d), [LOW, HIGH])
    print(f"fair range {low:.3f} .. {high:.3f} of the fair price")
    return {"low": float(low), "high": float(high)}


def photo_hashes(ids):
    files = [f for f in sorted(PHOTOS_DIR.glob("*.jpg")) if int(f.stem.split("_")[0]) in ids]
    with ProcessPoolExecutor(8) as pool:
        h = list(pool.map(dhash, files, chunksize=256))
    ok = [i for i, x in enumerate(h) if x is not None]
    return np.array([int(files[i].stem.split("_")[0]) for i in ok]), np.array([h[i] for i in ok], np.uint64)


def save_examples(d):
    """Test apartments of different kinds; the photos are copied so they open without internet."""
    out = DEMO_DIR / "examples"
    shutil.rmtree(out, ignore_errors=True)
    raw = pd.read_csv(RAW_CSV, low_memory=False).drop_duplicates("id").set_index("id", drop=False)
    t = d[(d.split == "test") & d.n_photos.between(5, 12)]
    sure = (t.confidence > 0.8) & (t.n_interior >= 4)
    says_fresh = t.renovation_text.isin(["Евроремонт", "Авторский проект"])
    says_bare = t.renovation_text.isin(["Черновая отделка", "Предчистовая отделка"])
    kinds = [sure & (t.cond == 2) & says_fresh, sure & (t.cond == 2) & ~says_fresh, sure & (t.cond == 1),
             sure & (t.cond == 3) & says_fresh, (t.n_interior > 0) & (t.cond == 3) & says_bare,
             t.n_interior == 0, sure & (t.cond == 3) & (t.market == "secondary"), sure & (t.cond == 2)]
    seen = []
    for kind in kinds:
        pool = t[kind & ~t.index.isin(seen)]
        if not len(pool):
            continue
        lid = pool.sample(1, random_state=3).index[0]
        seen.append(lid)
        (out / str(lid)).mkdir(parents=True)
        row = {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in raw.loc[lid].items()}
        (out / str(lid) / "offer.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        for n in range(15):
            src = PHOTOS_DIR / f"{lid}_{n}.jpg"
            if src.exists():
                shutil.copy(src, out / str(lid) / f"{n:02d}.jpg")
    print("examples:", seen)


def main():
    d = load_apartments().join(pd.read_csv(ESTIMATES_CSV).set_index("id"))
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    (DEMO_DIR / "settings.json").write_text(json.dumps(price_range(d), indent=1))
    d[KEEP].to_csv(DEMO_DIR / "catalog.csv.gz")
    mean, std = look_scale()
    np.savez_compressed(DEMO_DIR / "look.npz", ids=d.index.values, look=d[LOOK].values.astype(np.float16), mean=mean, std=std)
    ids, h = photo_hashes(set(d.index))
    np.savez_compressed(DEMO_DIR / "hashes.npz", ids=ids, hashes=h)
    shutil.copy(PHOTO_MODEL, DEMO_DIR / "flatnet.pt")
    shutil.copy(PRICE_MODEL, DEMO_DIR / "price.pkl")
    save_examples(d)
    print("size, MB:", round(sum(f.stat().st_size for f in DEMO_DIR.rglob("*") if f.is_file()) / 2**20))


if __name__ == "__main__":
    main()
