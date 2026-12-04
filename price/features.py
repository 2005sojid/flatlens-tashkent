"""Inputs for the price model.
10 inputs: area_m2, rooms, floor, floors_total, year_built, district, market, house_type + place (text) + condition (photos)
"""
import numpy as np
import pandas as pd

NUMERIC = ["area_m2", "rooms", "floor", "floors_total", "year_built"]
CATEGORICAL = ["district", "market", "house_type"]


class Encoder:
    def fit(self, d, y):
        y = pd.Series(np.asarray(y), index=d.index)
        self.maps = {}
        for c in CATEGORICAL:
            # category -> mean log price per m2, rare ones pulled to overall mean
            g = y.groupby(d[c].fillna("?")).agg(["sum", "size"])
            self.maps[c] = ((g["sum"] + 20 * y.mean()) / (g["size"] + 20)).to_dict()
        return self

    def transform(self, d):
        X = d[NUMERIC].astype(float).copy()
        for c in CATEGORICAL:
            X[c] = d[c].fillna("?").map(self.maps[c])
        return X
