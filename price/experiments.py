"""Comparison tables for the price and for the similar apartments.

    python -m price.experiments      # -> price/results/

Every row is trained on the train apartments (70%) and measured on the test apartments (15%).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from price.features import CATEGORICAL, NUMERIC
from price.model import PriceModel
from price.similar import SHOWN, UNITS, find_similar
from price.train import errors, fair_prices, load_apartments, out_of_fold

RESULTS = Path(__file__).resolve().parent / "results"
# what the seller writes -> the same scale as the condition by photos
SELLER_SCORE = {"Черновая отделка": 1.0, "Предчистовая отделка": 1.0, "Требует ремонта": 2.0, "Средний": 2.5,
                "Евроремонт": 3.0, "Авторский проект": 3.0}


def design(d, train):
    """Standardized numbers + one-hot categories for the linear regression and the neural network."""
    num = d[NUMERIC].astype(float)
    num = num.fillna(num[train].median())
    num["log_area"] = np.log(d.area_m2)
    num = (num - num[train].mean()) / (num[train].std() + 1e-9)
    return np.c_[num.values, pd.get_dummies(d[CATEGORICAL].fillna("?")).astype(float).values]


def linear_regression(X, y, Z, l2=1.0):
    """Closed form."""
    A = np.c_[np.ones(len(X)), X]
    w = np.linalg.solve(A.T @ A + l2 * np.eye(A.shape[1]), A.T @ y)
    return np.c_[np.ones(len(Z)), Z] @ w


def neural_network(X, y, Z, epochs=60):
    """Two hidden layers, Huber loss."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    X, Z = torch.tensor(X, dtype=torch.float32), torch.tensor(Z, dtype=torch.float32)
    t = torch.tensor(y - y.mean(), dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(X) // 256 + 1))
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(256):
            loss = nn.functional.huber_loss(net(X[i]).squeeze(1), t[i], delta=0.25)
            opt.zero_grad(), loss.backward(), opt.step(), sched.step()
    net.eval()
    with torch.no_grad():
        return net(Z).squeeze(1).numpy() + y.mean()


def with_estimates(d):
    """Estimates made only from the train apartments: out of fold for train, one model for the others."""
    train, rest = d[d.split == "train"], d[d.split != "train"]
    train, _ = out_of_fold(train)
    m = PriceModel().fit(train, train.group)
    rest = rest.assign(place=m.place_score(rest), estimate=m.predict(rest))
    return pd.concat([train, rest]).loc[d.index]


def price_table(d):
    tr, te = (d.split == "train").values, (d.split == "test").values
    y, price, rows = np.log(d.price_m2.values), d.price_m2.values, []

    def row(name, log_estimate):
        rows.append({"approach": name, **errors(np.exp(log_estimate), price[te])})
        print(rows[-1], flush=True)

    def trees(table, **kw):
        return PriceModel(**kw).fit(table[tr], table.group[tr]).predict(table[te])

    row("district median (baseline)", np.log(d.district[te].map(d[tr].groupby("district").price_m2.median()).values))
    X = design(d, tr)
    row("linear regression", linear_regression(X[tr], y[tr], X[te]))
    row("neural network, 2 hidden layers", neural_network(X[tr], y[tr], X[te]))
    row("boosted trees: parameters", trees(d, use_place=False, use_condition=False))
    no_photos = trees(d, use_condition=False)
    row("+ place from the text", no_photos)
    words = trees(d.assign(score=d.renovation_text.map(SELLER_SCORE)))
    row("+ place + seller's words (comparison only)", words)
    photos = d.estimate.values[te]
    row("+ place + condition by photos (price model)", photos)
    fair = np.log(fair_prices(d[te], d[tr]))
    row("fair price: 40 similar apartments, corrected (final)", fair)
    pd.DataFrame(rows).to_csv(RESULTS / "price.csv", index=False)
    lines = [significance(d[te], no_photos, photos, "condition by photos against no photos"),
             significance(d[te], words, photos, "condition by photos against the seller's words"),
             significance(d[te], photos, fair, "similar apartments against the price model alone"),
             significance(d[te], no_photos, fair, "the whole system against no photos")]
    (RESULTS / "significance.txt").write_text("\n".join(lines) + "\n")


def condition_effect(d):
    """The same test apartments, only the condition is changed: how much does the estimate move against "old"."""
    tr, te = d[d.split == "train"], d[d.split == "test"]
    m = PriceModel().fit(tr, tr.group)
    unfinished, old, fresh = [m.predict(te.assign(score=tr.score[tr.cond == c].median())) for c in (1, 2, 3)]
    change = pd.DataFrame({"unfinished": np.exp(unfinished - old) - 1, "fresh": np.exp(fresh - old) - 1}) * 100
    out = change.groupby(te.market.values).median().round(1)
    out.to_csv(RESULTS / "condition_vs_old_percent.csv", index_label="market")
    print("against old, %:", out.to_dict())


def significance(t, a, b, name, n=2000):
    """Is b better than a by more than luck? The test apartments are redrawn (by group of copies) n times."""
    ea, eb = [np.abs(np.exp(e) / t.price_m2.values - 1) for e in (a, b)]
    members = list(t.groupby("group").indices.values())
    rng, diff = np.random.default_rng(0), []
    for _ in range(n):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        diff.append(np.median(ea[i]) - np.median(eb[i]))
    low, high = np.quantile(diff, [0.025, 0.975]) * 100
    text = f"{name}: error smaller by {(np.median(ea) - np.median(eb)) * 100:.2f} points, 95% interval {low:.2f} .. {high:.2f}"
    print(text)
    return text


def similar_table(d):
    """Median price of the 10 closest apartments against the price of the apartment itself."""
    test = d[(d.split == "test") & (d.n_interior > 0)].sample(1500, random_state=0)
    no_place = {c: u for c, u in UNITS.items() if c != "place"}
    options = {"parameters": (d.assign(cond=0), no_place, False), "+ place": (d.assign(cond=0), UNITS, False),
               "+ place + condition by photos": (d, UNITS, False),
               "+ place + condition + look by photos (bot)": (d, UNITS, True)}
    rows = []
    for name, (table, units, use_look) in options.items():
        pool = table[table.split == "train"]
        e = np.array([find_similar(table.loc[[i]], pool, k=SHOWN, units=units, use_look=use_look).price_m2.median()
                      for i in test.index])
        ok = ~np.isnan(e)          # no similar apartment at all
        rows.append({"approach": name, **errors(e[ok], test.price_m2.values[ok])})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "similar.csv", index=False)


def main():
    RESULTS.mkdir(exist_ok=True)
    d = with_estimates(load_apartments())
    price_table(d)
    condition_effect(d)
    similar_table(d)


if __name__ == "__main__":
    main()
