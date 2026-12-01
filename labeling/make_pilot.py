"""Pick 100 photos for the pilot round (all annotators label the same photos).

    python -m labeling.make_pilot

About 20 photos for every renovation type stated by the seller, one photo per apartment, 15 unfinished rooms picked by hand.
"""
import random

import pandas as pd

import labeling.db as db
from config import CLEAN_CSV, PHOTOS_DIR
from labeling.classes import EXAMPLES

SEED = 42
GROUPS = [   # (seller's renovation, market, how many)
    (["Черновая отделка", "Предчистовая отделка"], None, 10),   # -> mostly "not an apartment"
    (["Требует ремонта"], "secondary", 20),                      # -> old
    (["Средний"], "secondary", 15),                              # -> old / classic
    (["Евроремонт"], "secondary", 20),                           # -> mostly classic
    (["Евроремонт", "Авторский проект"], "new", 20),             # -> modern
]

HAND_PICKED = [   # bare walls / plaster and screed, one photo per apartment
    "59079427_3.jpg", "65140481_8.jpg", "66455590_2.jpg", "66538812_6.jpg", "66562104_2.jpg",
    "66615047_1.jpg", "66665504_5.jpg", "66714341_2.jpg", "66751326_1.jpg", "66848798_2.jpg",
    "66291038_1.jpg", "66577484_1.jpg", "66706687_6.jpg", "66784240_6.jpg", "66795503_4.jpg",
]


def main():
    rng = random.Random(SEED)
    d = pd.read_csv(CLEAN_CSV)
    photos = {}
    for p in PHOTOS_DIR.glob("*.jpg"):
        photos.setdefault(int(p.stem.split("_")[0]), []).append(p.name)
    skip = {int(f.split("_")[0]) for f in sum(EXAMPLES.values(), []) + HAND_PICKED}

    pilot = list(HAND_PICKED)
    for renovation, market, n in GROUPS:
        ok = d.renovation_text.isin(renovation) & d.id.isin(photos.keys()) & ~d.id.isin(skip)
        if market:
            ok &= d.market == market
        ids = sorted(d.id[ok])
        for i in rng.sample(ids, n):
            listing = sorted(photos[i], key=lambda f: int(f[:-4].split("_")[1]))
            pilot.append(rng.choice(listing[len(listing) // 2:]))
        print(f"{'/'.join(renovation)} ({market or 'all'}): {n} of {len(ids)} apartments")

    rng.shuffle(pilot)
    con = db.connect()
    if con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]:
        raise SystemExit("Labels already exist, not changing the pilot batch")
    con.execute("DELETE FROM photos WHERE batch = 'pilot'")
    db.add_photos(con, pilot, "pilot")
    print(f"Pilot batch: {len(pilot)} photos")


if __name__ == "__main__":
    main()
