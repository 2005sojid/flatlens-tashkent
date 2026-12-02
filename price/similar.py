"""Similar apartments and the fair price.

Similar = same district, market (new / secondary), rooms +-1 and the same condition by photos
(unfinished / old / fresh). Among them the closest ones by area, rooms, floor, floors, year, place
and by the look of the photos. Copies of the same flat are skipped.
"""
import numpy as np

K = 40               # similar apartments for the fair price
SHOWN = 10           # the closest ones: their median price is shown to the user
MIN_SIMILAR = 5      # with fewer similar apartments the price model answers alone

# a difference of this size counts as 1 (chosen on the validation apartments)
UNITS = {"log_area": 0.15, "rooms": 1, "floor": 4, "floors_total": 4, "year_built": 8, "place": 0.05, "score": 0.2}
LOOK_UNIT = 0.125    # look difference = 1 - cosine of the two looks

LOOK = [f"look{i}" for i in range(384)]


def unit_look(look, mean, std):
    """384 numbers of FlatNet -> standardized and of length 1, so the cosine is a dot product.
    Zeros for an apartment without photos of the apartment itself."""
    z = np.nan_to_num((look - mean) / std)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def coordinates(d, units):
    d = d.assign(log_area=np.log(d.area_m2), year_built=d.year_built.fillna(2000), score=d.score.fillna(2))
    return np.column_stack([d[name].values.astype(float) / unit for name, unit in units.items()])


def find_similar(x, catalog, skip_groups=(), cond=None, k=K, units=UNITS, use_look=True):
    """x: table with one row, catalog: apartments with prices; both have the LOOK columns.
    cond: look for another condition than that of x (then the look is not compared)."""
    q = x.iloc[0]
    want = q.cond if cond is None else cond
    pool = catalog[(catalog.district == q.district) & (catalog.market == q.market) & (catalog.n_interior > 0)
                   & ((catalog.rooms - q.rooms).abs() <= 1) & ~catalog.group.isin(skip_groups)]
    if want:
        pool = pool[pool.cond == want]
    same = want and cond is None          # same condition: the score and the look are compared too
    if not same:
        units = {name: u for name, u in units.items() if name != "score"}
    distance = np.abs(coordinates(pool, units) - coordinates(x, units)).sum(1)
    if same and use_look:
        distance += (1 - pool[LOOK].values @ x[LOOK].values[0]) / LOOK_UNIT
    return pool.iloc[np.argsort(distance, kind="stable")[:k]]


def fair_price(estimate, near):
    """Fair price per m2. estimate: log price per m2 of this apartment by the price model.

    Every similar apartment is corrected for what is different in it: if the model says it should cost 5% more
    than ours, we take 5% off its price. The fair price is the median of the corrected prices.
    """
    if len(near) < MIN_SIMILAR:
        return float(np.exp(estimate))
    corrected = near.price_m2 * np.exp(estimate - near.estimate)
    return float(corrected.median())
