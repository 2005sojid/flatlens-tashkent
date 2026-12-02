"""Price model: 10 inputs (price/features.py) -> log of the asking price per m2. Boosted trees of gbm.py."""
import numpy as np

from price.features import Encoder
from price.gbm import GBM
from price.place import PlaceModel, words

SETTINGS = dict(rounds=1200, depth=7, lr=0.04)      # chosen on the validation apartments


def folds(groups, k=5):
    """Fold number of every apartment. Copies of one flat (the same group) are always in the same fold."""
    g = np.asarray(groups, np.uint64) * np.uint64(0x9E3779B97F4A7C15)      # a hash; the overflow is intended
    return ((g >> np.uint64(40)) % np.uint64(k)).astype(np.int64)


class PriceModel:
    """use_place, use_condition: switched off only in the comparison table."""

    def __init__(self, use_place=True, use_condition=True, **gbm):
        self.use_place, self.use_condition, self.gbm = use_place, use_condition, GBM(**(gbm or SETTINGS))

    def _inputs(self, d, place):
        X = self.encoder.transform(d)
        if self.use_place:
            X["place"] = place
        if self.use_condition:
            X["condition"] = d.score                # 1 unfinished ... 3 fresh; empty without photos of the apartment
        return X.values.astype(float)

    def fit(self, d, groups):
        y, docs, place = np.log(d.price_m2.values), self._docs(d), None
        if self.use_place:
            # the place score of a training row comes from a model without this row, otherwise the trees trust it too much
            place, fold = np.zeros(len(d)), folds(groups)
            for k in range(5):
                tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
                place[te] = PlaceModel().fit([docs[i] for i in tr], y[tr]).predict([docs[i] for i in te])
            self.place = PlaceModel().fit(docs, y)
        self.encoder = Encoder().fit(d, y)
        self.gbm.fit(self._inputs(d, place), y)
        return self

    @staticmethod
    def _docs(d):
        return [words(t, s) for t, s in zip(d.title, d.description)]

    def place_score(self, d):
        return self.place.predict(self._docs(d))

    def predict(self, d):
        """log of the price per m2"""
        return self.gbm.predict(self._inputs(d, self.place_score(d) if self.use_place else None))
