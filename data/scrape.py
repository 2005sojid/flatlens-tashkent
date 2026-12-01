"""Collect apartment-for-sale listings in Tashkent from OLX.uz (public JSON API, no names or phones).

    python -m data.scrape                 # full run, can be restarted
    python -m data.scrape --max 100       # quick test

One query returns at most 1000 listings, so the price range is split in halves until every part is smaller.
"""
import argparse
import csv
import re
import time
from datetime import datetime

import requests

from config import RAW_CSV

API = "https://www.olx.uz/api/v1/offers/"
BASE_QUERY = {"category_id": 13, "region_id": 5, "city_id": 4, "currency": "UYE"}  # apartments / sale / Tashkent, prices in $
API_CAP = 1000          # API never returns more than this per query
PAGE = 50
DELAY = 1.5             # seconds between API requests

NUMERIC = ["number_of_rooms", "total_area", "total_living_area", "kitchen_area",
           "floor", "total_floors", "ceiling_height"]
CATEGORICAL = ["repairs", "type_of_market", "house_type", "year_of_construction_sale",
               "layout", "wc", "furnished", "comission", "more", "near_is"]
COLUMNS = (["id", "url", "title", "description", "created_time", "last_refresh_time",
            "business", "district_id", "district", "lat", "lon",
            "price", "currency", "price_usd", "negotiable"]
           + NUMERIC + CATEGORICAL + ["n_photos", "photo_urls", "scraped_at"])

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; flatlens-study/1.0)",
                        "Accept-Language": "ru"})


def get(url, params=None):
    """GET with a polite pause and a few retries on errors / rate limits."""
    for attempt in range(5):
        time.sleep(DELAY)
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
            print(f"  HTTP {r.status_code}, retry {attempt + 1}")
        except requests.RequestException as e:
            print(f"  {type(e).__name__}, retry {attempt + 1}")
        time.sleep(10 * 2 ** attempt)   # 10s, 20s, 40s, ...
    return None


def search(lo, hi, offset=0, limit=PAGE):
    params = {**BASE_QUERY, "offset": offset, "limit": limit,
              "filter_float_price:from": lo, "filter_float_price:to": hi}
    r = get(API, params)
    return r.json() if r else {"data": [], "metadata": {"total_elements": 0}}


def price_ranges(lo, hi):
    """Split [lo, hi] until each range has < API_CAP listings."""
    total = search(lo, hi, limit=1)["metadata"]["total_elements"]
    if total == 0:
        return []
    if total < API_CAP or hi - lo < 1:
        if total >= API_CAP:
            print(f"  warning: {lo}-{hi} still has {total}+ listings, some will be missed")
        print(f"  ${lo:,}-{hi:,}: {total}")
        return [(lo, hi, total)]
    mid = (lo + hi) // 2
    return price_ranges(lo, mid) + price_ranges(mid + 1, hi)


def parse(offer):
    params = {p["key"]: p["value"] for p in offer["params"]}
    price = params.get("price", {})
    loc = offer.get("location", {})
    district = loc.get("district") or {}
    geo = offer.get("map") or {}

    row = {
        "id": offer["id"],
        "url": offer["url"],
        "title": offer["title"],
        "description": re.sub(r"<br\s*/?>", "\n", offer.get("description") or "").strip(),
        "created_time": offer.get("created_time"),
        "last_refresh_time": offer.get("last_refresh_time"),
        "business": offer.get("business"),       # True = agency / developer
        "district_id": district.get("id"),
        "district": district.get("name"),
        "lat": geo.get("lat"),                   # OLX blurs it (radius ~ km), still fine for distance
        "lon": geo.get("lon"),
        "price": price.get("value"),
        "currency": price.get("currency"),
        # listings priced in sum come with a converted $ value
        "price_usd": price.get("value") if price.get("currency") == "UYE" else price.get("converted_value"),
        "negotiable": price.get("negotiable"),
        "n_photos": len(offer.get("photos", [])),
        # links contain {width}x{height}, filled in by download_photos.py
        "photo_urls": " ".join(p["link"] for p in offer.get("photos", [])),
        "scraped_at": datetime.now().isoformat(timespec="seconds"),
    }
    for key in NUMERIC:
        row[key] = params[key]["key"] if key in params else None
    for key in CATEGORICAL:
        row[key] = params[key]["label"].strip() if key in params else None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=None, help="stop after N new listings")
    ap.add_argument("--min-price", type=int, default=1000)
    ap.add_argument("--max-price", type=int, default=5_000_000)
    args = ap.parse_args()

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    if RAW_CSV.exists():
        with open(RAW_CSV, encoding="utf-8", newline="") as f:
            seen = {int(r["id"]) for r in csv.DictReader(f)}
        print(f"Resuming: {len(seen)} listings already saved")

    new_file = not RAW_CSV.exists()
    out = open(RAW_CSV, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(out, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()

    print("Splitting by price...")
    ranges = price_ranges(args.min_price, args.max_price)
    print(f"{len(ranges)} ranges, ~{sum(t for *_, t in ranges)} listings")

    added = 0
    try:
        for lo, hi, total in ranges:
            for offset in range(0, min(total, API_CAP), PAGE):
                for offer in search(lo, hi, offset)["data"]:
                    if offer["id"] in seen:
                        continue
                    writer.writerow(parse(offer))
                    out.flush()
                    seen.add(offer["id"])
                    added += 1
                    if added % 500 == 0:
                        print(f"  {added} new listings")
                    if args.max and added >= args.max:
                        return
    except KeyboardInterrupt:
        print("Stopped, progress is saved")
    finally:
        out.close()
        print(f"Added {added}, total {len(seen)} -> {RAW_CSV}")


if __name__ == "__main__":
    main()
