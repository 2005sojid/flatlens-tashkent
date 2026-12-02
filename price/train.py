"""Train the price model for the bot.

    python -m price.train      # -> models/price.pkl, data/processed/price_estimates.csv

5 models, each is trained on 4/5 of the apartments. An apartment from our data is priced by the model that
has not seen it, a new listing gets the mean of the five.
"""
import pickle

import numpy as np
import pandas as pd

from config import CLEAN_CSV, CONDITION_CSV, ESTIMATES_CSV, LOOK_FILE, PRICE_MODEL, RAW_CSV
from data.split import listing_groups, split_by_group
from price.model import PriceModel, folds
from price.similar import LOOK, fair_price, find_similar, unit_look


def look_scale():
    """Mean and spread of the 384 look numbers over all apartments (photos only, no prices)."""
    with np.load(LOOK_FILE) as z:
        look = z["look"].astype(float)
    return np.nanmean(look, 0), np.nanstd(look, 0) + 1e-6


def load_apartments():
    """One row per apartment: parameters, text, group of copies, split, condition and look by photos."""
    d = pd.read_csv(CLEAN_CSV, low_memory=False).set_index("id")
    text = pd.read_csv(RAW_CSV, usecols=["id", "title", "description"], low_memory=False).drop_duplicates("id")
    condition = pd.read_csv(CONDITION_CSV).set_index("id").drop(columns="n_photos")
    d = d.join(text.set_index("id")).join(condition)
    d["cond"] = d.cond.fillna(0).astype(int)
    d["n_interior"] = d.n_interior.fillna(0).astype(int)
    d["group"] = listing_groups(d.index)
    d["split"] = split_by_group(d.group)
    with np.load(LOOK_FILE) as z:
        look = pd.DataFrame(z["look"], index=z["ids"]).reindex(d.index).values.astype(float)
    return d.join(pd.DataFrame(unit_look(look, *look_scale()), index=d.index, columns=LOOK).astype(np.float32))


def errors(estimate, price):
    e = np.abs(np.asarray(estimate) / np.asarray(price) - 1)
    return {"median_error_%": round(float(np.median(e)) * 100, 2), "mean_error_%": round(float(e.mean()) * 100, 2),
            "within_10%": round(float((e < .1).mean()) * 100, 1)}


def out_of_fold(d):
    """Every apartment gets its place score and estimate from a model that has not seen it."""
    fold, models = folds(d.group), []
    estimate, place = np.zeros(len(d)), np.zeros(len(d))
    for k in range(5):
        seen, new = fold != k, fold == k
        m = PriceModel().fit(d[seen], d.group[seen])
        estimate[new], place[new] = m.predict(d[new]), m.place_score(d[new])
        models.append(m)
    return d.assign(place=place, estimate=estimate), models


def fair_prices(rows, catalog):
    """Fair price per m2 of every row, as in the bot."""
    return np.array([fair_price(x.estimate.iloc[0], find_similar(x, catalog, {x.group.iloc[0]}))
                     for x in (rows.loc[[i]] for i in rows.index)])


def main():
    d, models = out_of_fold(load_apartments())
    d[["place", "estimate"]].to_csv(ESTIMATES_CSV)
    PRICE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    with open(PRICE_MODEL, "wb") as f:
        pickle.dump(models, f)
    test = d[d.split == "test"]
    print("test, price model:", errors(np.exp(test.estimate), test.price_m2))
    print("test, fair price:", errors(fair_prices(test, d), test.price_m2))


if __name__ == "__main__":
    main()
