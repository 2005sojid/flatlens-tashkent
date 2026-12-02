"""One live OLX listing: link -> parameters and photos (the same API and fields as data/scrape.py)."""
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from data.clean import fix_fields, table
from data.scrape import API, BASE_QUERY, NUMERIC, parse, session

# OLX writes the listing id in base 62 at the end of the link; note "w" before "v"
ALPHABET = "0123456789abcdefghijklmnopqrstuwvxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
LINK = re.compile(r"olx\.uz/\S*?-ID([0-9A-Za-z]+)\.html")
PHOTO_SIZE = dict(width=640, height=640)       # the size FlatNet was trained on
MAX_PHOTOS = 15
RATE_URL = "https://cbu.uz/ru/arkhiv-kursov-valyut/json/USD/"      # Central Bank of Uzbekistan
rate = {"sum": 11967.4, "time": 0.0}       # OLX rate on the day our data was collected, if the bank does not answer


class ListingError(Exception):
    """The message is shown to the user."""


def listing_id(text):
    m = LINK.search(text)
    if not m:
        return None
    n = 0
    for ch in m.group(1):
        n = n * 62 + ALPHABET.index(ch)
    return n


def fetch_offer(lid):
    try:
        r = session.get(f"{API}{lid}/", timeout=15)
    except requests.RequestException:
        raise ListingError("OLX does not answer right now. Try again in a minute, or use /examples or /manual.")
    if r.status_code in (404, 410):
        raise ListingError("This listing does not exist any more (removed from OLX).")
    if r.status_code != 200:
        raise ListingError(f"OLX answered with an error ({r.status_code}). Try again, or use /examples or /manual.")
    offer = r.json().get("data") or {}
    if (offer.get("category") or {}).get("id") != BASE_QUERY["category_id"]:
        raise ListingError("This is not an apartment for sale. FlatLens only checks apartments for sale.")
    if ((offer.get("location") or {}).get("city") or {}).get("id") != BASE_QUERY["city_id"]:
        raise ListingError("This apartment is not in Tashkent. FlatLens only knows Tashkent prices.")
    return offer


def to_row(raw):
    """Parsed offer (data.scrape.parse) -> one-row table with the columns of listings_clean.csv."""
    d = pd.DataFrame([raw]).set_index(pd.Index([raw["id"]], name="id"), drop=False)
    for c in NUMERIC + ["price_usd"]:
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", ".").str.strip(), errors="coerce").astype(float)
    missing = [name for c, name in [("price_usd", "price"), ("total_area", "area"), ("number_of_rooms", "rooms"),
                                    ("floor", "floor"), ("total_floors", "number of floors")] if d[c].isna().any()]
    if missing:
        raise ListingError("The seller did not fill in: " + ", ".join(missing) + ". Without it there is nothing to compare.")
    x = d.iloc[0]
    if x.total_area < 15 or x.total_area > 500 or not 1 <= x.number_of_rooms <= 10:
        raise ListingError(f"The area or the number of rooms looks wrong ({x.total_area:g} m², {x.number_of_rooms:g} rooms).")
    if x.floor > x.total_floors:
        raise ListingError(f"The floor looks wrong ({x.floor:g} of {x.total_floors:g}).")
    if not 300 <= x.price_usd / x.total_area <= 10000:
        raise ListingError(f"The price looks wrong: ${x.price_usd:,.0f} for {x.total_area:g} m². Is it rent, or a price per m²?")
    d["n_copies"] = 1
    out = table(fix_fields(d)).set_index("id")
    out["market"] = out.market.fillna("secondary")
    out["furnished"] = out.furnished.fillna(0)
    out["title"], out["description"] = raw["title"], raw["description"]
    return out


def download_photos(urls):
    """List of JPEG bytes. A photo that does not load is skipped."""
    def get(link):
        try:
            r = session.get(link.format(**PHOTO_SIZE), timeout=15)
            return r.content if r.status_code == 200 else None
        except requests.RequestException:
            return None
    with ThreadPoolExecutor(5) as pool:
        return [x for x in pool.map(get, urls[:MAX_PHOTOS]) if x]


def sum_per_dollar():
    """Today's rate, asked at most every 6 hours."""
    if time.time() - rate["time"] > 6 * 3600:
        rate["time"] = time.time()
        try:
            rate["sum"] = float(requests.get(RATE_URL, timeout=5).json()[0]["Rate"])
        except (requests.RequestException, ValueError, KeyError, IndexError):
            pass
    return rate["sum"]


def load(lid):
    """(row, photos) of a live listing."""
    raw = parse(fetch_offer(lid))
    in_sum = raw["currency"] == "UZS" and raw["price"]
    if in_sum and not raw["price_usd"]:           # OLX converts prices in search results, but not here
        raw["price_usd"] = raw["price"] / sum_per_dollar()
    row = to_row(raw)
    if in_sum:
        row["price_sum"] = raw["price"]
    return row, download_photos(raw["photo_urls"].split())
