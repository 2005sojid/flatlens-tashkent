"""The whole check of one listing, without Telegram: parameters + photos -> Report.

    1. photo model   class of every photo -> condition and look of the apartment
    2. price model   parameters + place + condition -> estimate
    3. search        similar apartments -> fair price; copies of the same apartment
"""
import io
import json
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import DEMO_DIR
from data.photo_dups import MAX_DIST, MAX_LISTINGS, dhash
from cv.photos import shrink
from cv.predict import P_COLS, PhotoModel, apartment_condition, apartment_look
from price.model import folds
from price.similar import LOOK, MIN_SIMILAR, fair_price, find_similar, unit_look

# what the seller's word means in our classes
CLAIM_EN = {"Черновая отделка": "Unfinished", "Предчистовая отделка": "Pre-finished", "Требует ремонта": "Needs renovation",
            "Средний": "Average", "Евроремонт": "Euro renovation", "Авторский проект": "Designer renovation"}
CLAIM_OK = {"Черновая отделка": {1}, "Предчистовая отделка": {1}, "Требует ремонта": {1, 2}, "Средний": {2, 3},
            "Евроремонт": {3}, "Авторский проект": {3}}
SURE = 0.6               # below this share of photos the condition is called mixed


@dataclass
class Report:
    row: pd.Series
    photos: list                      # 224x224 images
    table: pd.DataFrame               # p0..p3 of every photo
    condition: dict                   # cv.predict.apartment_condition
    fair: float                       # $ per m2
    low: float
    high: float
    similar: pd.DataFrame
    copies: pd.DataFrame              # the same flat in other listings
    reused: int                       # other flats that use the same photos
    renovated: float = None           # $ per m2 of the same apartment with a fresh renovation
    stock: list = field(default_factory=list)      # (photo number, number of listings with this photo)

    @property
    def price(self):
        return float(self.row.price_usd)

    @property
    def gap(self):
        """Asking price against the fair price: 0.15 = 15% more expensive."""
        return float(self.row.price_m2 / self.fair - 1)

    @property
    def claim(self):
        return CLAIM_EN.get(self.row.renovation_text)

    @property
    def claim_matches(self):
        """True / False, None when there is nothing to compare."""
        ok = CLAIM_OK.get(self.row.renovation_text)
        if ok is None or self.condition["cond"] == 0 or self.condition["confidence"] < SURE:
            return None
        return self.condition["cond"] in ok


class Analyzer:
    def __init__(self, folder=DEMO_DIR):
        self.photo_model = PhotoModel(folder / "flatnet.pt")
        with open(folder / "price.pkl", "rb") as f:
            self.price_models = pickle.load(f)
        self.settings = json.loads((folder / "settings.json").read_text())
        with np.load(folder / "look.npz") as z:
            self.look_mean, self.look_std = z["mean"], z["std"]
            looks = pd.DataFrame(z["look"].astype(np.float32), index=z["ids"], columns=LOOK)
        catalog = pd.read_csv(folder / "catalog.csv.gz", index_col="id")
        self.catalog = pd.concat([catalog, looks.reindex(catalog.index).fillna(0)], axis=1)
        with np.load(folder / "hashes.npz") as z:
            self.hash_ids, self.hashes = z["ids"], z["hashes"]

    def look(self, photos):
        """JPEG bytes -> 224x224 images, class probabilities, look of the apartment, hashes. Broken files are skipped."""
        images, hashes = [], []
        for b in photos:
            try:
                images.append(shrink(io.BytesIO(b)))
                hashes.append(dhash(io.BytesIO(b)))
            except Exception:
                continue
        if not images:
            return images, pd.DataFrame(columns=P_COLS, dtype=float), np.zeros((1, len(LOOK))), hashes
        table, look = self.photo_model.look(images)
        return images, table, unit_look(apartment_look(table, look)[None], self.look_mean, self.look_std), hashes

    def find_copies(self, lid, hashes):
        """Listings that share a photo. A photo in many listings is a developer's picture, not a copy."""
        copies, stock = set(), []
        for n, h in enumerate(hashes):
            if h is None:
                continue
            x = (self.hashes ^ np.uint64(h)).astype(">u8").view(np.uint8).reshape(-1, 8)
            ids = set(self.hash_ids[np.unpackbits(x, axis=1).sum(1) <= MAX_DIST].tolist()) - {lid}
            if len(ids) >= MAX_LISTINGS:
                stock.append((n, len(ids)))
            else:
                copies |= ids
        return copies, stock

    def models(self, groups):
        """A listing from our data is priced only by the models that have not seen it."""
        used = sorted(set(folds(list(groups)).tolist())) if groups else range(len(self.price_models))
        return [self.price_models[k] for k in used]

    @staticmethod
    def estimate(row, models):
        """Log price per m2 by the price model."""
        return float(np.mean([m.predict(row)[0] for m in models]))

    def run(self, row, photos):
        images, table, look, hashes = self.look(photos)
        condition = apartment_condition(table)
        lid = int(row.index[0])
        copies, stock = self.find_copies(lid, hashes)
        # the flat itself and its copies in our data: must not be used to judge it
        if lid in self.catalog.index:
            groups = {self.catalog.group[lid]}
        else:
            groups = set(self.catalog.group[self.catalog.index.isin(copies)])
        models = self.models(groups)
        row = row.assign(cond=condition["cond"], score=condition["score"], n_interior=condition["n_interior"],
                         place=np.mean([m.place_score(row)[0] for m in models]))
        row = pd.concat([row, pd.DataFrame(look, index=row.index, columns=LOOK)], axis=1)
        estimate = self.estimate(row, models)
        skip = groups | set(self.catalog.group[self.catalog.index.isin(copies)])
        near = find_similar(row, self.catalog, skip)
        fair = fair_price(estimate, near)

        # shared photos mean the same flat only if the parameters agree (developers reuse their photos)
        others, x = self.catalog[self.catalog.index.isin(copies)], row.iloc[0]
        same = ((others.district == x.district) & ((others.area_m2 - x.area_m2).abs() <= 5)
                & ((others.rooms - x.rooms).abs() <= 1) & ((others.floor - x.floor).abs() <= 1))
        r = Report(x, images, table, condition, fair=fair, low=fair * self.settings["low"], high=fair * self.settings["high"],
                   similar=near if len(near) >= MIN_SIMILAR else near[:0], copies=others[same], reused=int((~same).sum()),
                   stock=stock)
        if condition["cond"] in (1, 2):
            fresh = find_similar(row, self.catalog, skip, cond=3)
            if len(fresh) >= MIN_SIMILAR:
                row_fresh = row.assign(score=self.catalog.score[self.catalog.cond == 3].median())
                r.renovated = fair_price(self.estimate(row_fresh, models), fresh)
        return r
