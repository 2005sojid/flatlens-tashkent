"""Similar apartments (same district, market, rooms +-1, condition) and the fair price."""
import numpy as np

K = 40               # for the fair price
SHOWN = 10           # median of these is shown to the user
MIN_SIMILAR = 5      # less than this -> only price model

# difference of this size counts as 1, chosen on val
UNITS = {"log_area": 0.15, "rooms": 1, "floor": 4, "floors_total": 4, "year_built": 8, "place": 0.05, "score": 0.2}
LOOK_UNIT = 0.125    # for 1 - cosine

LOOK = [f"look{i}" for i in range(384)]


def unit_look(look, mean, std):
    """standardize + normalize, then cosine is just a dot product (zeros if no photos)"""
    z = np.nan_to_num((look - mean) / std)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def coordinates(d, units):
    d = d.assign(log_area=np.log(d.area_m2), year_built=d.year_built.fillna(2000), score=d.score.fillna(2))
    return np.column_stack([d[name].values.astype(float) / unit for name, unit in units.items()])


def find_similar(x, catalog, skip_groups=(), cond=None, k=K, units=UNITS, use_look=True):
    """x is one row. cond = search in another condition, then look is not compared"""
    q = x.iloc[0]
    want = q.cond if cond is None else cond
    pool = catalog[(catalog.district == q.district) & (catalog.market == q.market) & (catalog.n_interior > 0)
                   & ((catalog.rooms - q.rooms).abs() <= 1) & ~catalog.group.isin(skip_groups)]
    if want:
        pool = pool[pool.cond == want]
    same = want and cond is None          # then compare score and look too
    if not same:
        units = {name: u for name, u in units.items() if name != "score"}
    distance = np.abs(coordinates(pool, units) - coordinates(x, units)).sum(1)
    if same and use_look:
        distance += (1 - pool[LOOK].values @ x[LOOK].values[0]) / LOOK_UNIT
    return pool.iloc[np.argsort(distance, kind="stable")[:k]]


def fair_price(estimate, near):
    # median of corrected neighbour prices: if model says one is 5% pricier than ours, take 5% off it
    if len(near) < MIN_SIMILAR:
        return float(np.exp(estimate))
    corrected = near.price_m2 * np.exp(estimate - near.estimate)
    return float(corrected.median())
