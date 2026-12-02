"""Inputs of the price model, 10 numbers per apartment.

    from the listing parameters   area_m2, rooms, floor, floors_total, year_built, district, market, house_type
    from the listing text         place (price/place.py)
    from the photos               condition (cv/predict.py), 1 unfinished ... 3 fresh

A category becomes a number: the mean log price per m2 of its train listings (rare ones are pulled to the overall mean).
"""
import numpy as np
import pandas as pd

NUMERIC = ["area_m2", "rooms", "floor", "floors_total", "year_built"]
CATEGORICAL = ["district", "market", "house_type"]


class Encoder:
    """Table -> numbers."""

    def fit(self, d, y):
        y = pd.Series(np.asarray(y), index=d.index)
        self.maps = {}
        for c in CATEGORICAL:
            g = y.groupby(d[c].fillna("?")).agg(["sum", "size"])
            self.maps[c] = ((g["sum"] + 20 * y.mean()) / (g["size"] + 20)).to_dict()
        return self

    def transform(self, d):
        X = d[NUMERIC].astype(float).copy()
        for c in CATEGORICAL:
            X[c] = d[c].fillna("?").map(self.maps[c])
        return X
