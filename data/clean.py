"""Clean raw listings and merge copies of the same apartment.

    python -m data.clean      # -> data/processed/listings_clean.csv
"""
import re

import numpy as np
import pandas as pd

from config import CLEAN_CSV, RAW_CSV

MIN_PRICE, MAX_PRICE = 10_000, 3_000_000     # below 10k it is rent or price per m2
MIN_PPM, MAX_PPM = 300, 10_000               # $ per m2
MAX_PRICE_GAP = 1.10                         # copies of one flat differ by < 10% in price


def log(step, before, after):
    print(f"{step:<45} {before:>6} -> {after:>6}  (-{before - after})")


def fix_ceiling(h):
    """Sellers write 3, 280 (cm) or 28 (dm). Keep 2.2-6 m."""
    if pd.isna(h):
        return np.nan
    while h > 10:
        h /= 10
    return round(h, 2) if 2.2 <= h <= 6 else np.nan


def build_year(label):
    """'1980 - 1989' -> 1985, '2024' -> 2024, 'старше 1960' -> 1955."""
    if pd.isna(label):
        return np.nan
    label = str(label)          # pandas reads some years as numbers
    if "старше" in label:
        return 1955
    years = [int(y) for y in re.findall(r"\d{4}", label)]
    return round(sum(years) / len(years)) if years else np.nan


def clean(d):
    n = len(d)
    d = d.drop_duplicates("id")
    log("duplicate ids", n, len(d))

    n = len(d)
    d = d.dropna(subset=["price_usd", "total_area", "number_of_rooms", "floor", "total_floors"])
    log("missing price / area / rooms / floor", n, len(d))

    n = len(d)
    d = d[d.price_usd.between(MIN_PRICE, MAX_PRICE)]
    log(f"price outside ${MIN_PRICE:,}-{MAX_PRICE:,}", n, len(d))

    n = len(d)
    d = d[d.total_area.between(15, 500) & d.number_of_rooms.between(1, 10)]
    log("area outside 15-500 m2 or rooms outside 1-10", n, len(d))

    n = len(d)
    ppm = d.price_usd / d.total_area
    d = d[ppm.between(MIN_PPM, MAX_PPM)]
    log(f"price per m2 outside ${MIN_PPM}-{MAX_PPM:,}", n, len(d))

    n = len(d)
    d = d[(d.floor <= d.total_floors) & (d.total_floors <= 60)]
    log("floor above number of floors", n, len(d))

    return fix_fields(d)


def fix_fields(d):
    """Optional fields: wrong values become NaN, the row stays."""
    d = d.copy()
    d["ceiling_height"] = d.ceiling_height.apply(fix_ceiling)
    d.loc[d.kitchen_area >= d.total_area, "kitchen_area"] = np.nan
    d.loc[d.total_living_area > d.total_area, "total_living_area"] = np.nan
    d["year_built"] = d.year_of_construction_sale.apply(build_year)
    return d


def merge_copies(d):
    """Several agents post the same flat under different ids.

    Copies = same district, rooms, area, floor, floors, renovation, market type,
    and prices within 10% of the cheapest copy. Keep the copy with most photos and
    use the median price of the group.
    """
    d = d.assign(area_key=d.total_area.round(), rep_key=d.repairs.fillna("-"))
    key = ["district_id", "number_of_rooms", "area_key", "floor", "total_floors",
           "rep_key", "type_of_market"]
    d = d.sort_values(key + ["price_usd"])

    groups, gid, prev_key, start_price = [], 0, None, 0
    for k, price in zip(d[key].itertuples(index=False), d.price_usd):
        if k != prev_key or price > start_price * MAX_PRICE_GAP:
            gid, prev_key, start_price = gid + 1, k, price   # new apartment
        groups.append(gid)
    d["group"] = groups

    g = d.groupby("group")
    d["n_copies"] = g.id.transform("size")
    d["price_usd"] = g.price_usd.transform("median")
    best = d.sort_values(["n_photos", "last_refresh_time"], ascending=False).drop_duplicates("group")
    log("copies of the same apartment", len(d), len(best))
    return best.drop(columns=["area_key", "rep_key", "group"])


def table(d):
    """Columns of listings_clean.csv."""
    return pd.DataFrame({
        "id": d.id,
        "url": d.url,
        "price_usd": d.price_usd.round(),
        "price_m2": (d.price_usd / d.total_area).round(),
        "area_m2": d.total_area,
        "living_m2": d.total_living_area,
        "kitchen_m2": d.kitchen_area,
        "rooms": d.number_of_rooms.astype(int),
        "floor": d.floor.astype(int),
        "floors_total": d.total_floors.astype(int),
        "ceiling_m": d.ceiling_height,
        "district_id": d.district_id,
        "district": d.district,
        "market": d.type_of_market.map({"Новостройки": "new", "Вторичный рынок": "secondary",
                                        "От застройщика": "new"}),
        "house_type": d.house_type,
        "year_built": d.year_built,
        "layout": d.layout,
        "bathroom": d.wc,
        "furnished": d.furnished.map({"Да": 1, "Нет": 0}),
        "business": d.business.astype(int),
        "renovation_text": d.repairs,          # what the seller claims
        "created": d.created_time.str[:10],
        "n_copies": d.n_copies,
        "n_photos": d.n_photos,
        "photo_urls": d.photo_urls,
    })


def main():
    raw = pd.read_csv(RAW_CSV, low_memory=False)
    print(f"Raw listings: {len(raw)}")
    out = table(merge_copies(clean(raw))).sort_values("id")

    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CLEAN_CSV, index=False)
    print(f"\nSaved {len(out)} apartments -> {CLEAN_CSV}")


if __name__ == "__main__":
    main()
