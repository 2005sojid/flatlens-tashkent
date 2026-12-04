"""Download listing photos as {id}_{n}.jpg, can be restarted.

    python -m data.download_photos [--sample 8000]
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import CLEAN_CSV, PHOTOS_DIR

DELAY = 0.3
WORKERS = 4
MAX_PHOTOS = 15         # per listing
WIDTH = HEIGHT = 640    # OLX resizes to fit this
SEED = 42
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; flatlens-study/1.0)"}


def download(url, path):
    for attempt in range(4):
        time.sleep(DELAY)
        pause = 5 * 2 ** attempt
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException:
            time.sleep(pause)
            continue
        if r.status_code == 200 and r.content:
            part = path.with_suffix(".part")        # no broken jpg if stopped midway
            part.write_bytes(r.content)
            part.replace(path)
            return True
        if r.status_code in (404, 410):             # listing removed
            return False
        if r.status_code == 429:
            pause = 120
        time.sleep(pause)
    return False


def download_listing(row):
    done = failed = 0
    for n, link in enumerate(row.photo_urls.split()[:MAX_PHOTOS]):
        path = PHOTOS_DIR / f"{row.id}_{n}.jpg"
        if path.exists():
            continue
        if download(link.format(width=WIDTH, height=HEIGHT), path):
            done += 1
        else:
            failed += 1
    return done, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, help="random N apartments only")
    args = ap.parse_args()

    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(CLEAN_CSV, usecols=["id", "photo_urls"]).dropna()
    d = d.sample(frac=1, random_state=SEED)[:args.sample]
    print(f"{len(d)} apartments -> {PHOTOS_DIR}")

    done = failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, (a, b) in enumerate(pool.map(download_listing, d.itertuples()), 1):
            done += a
            failed += b
            if i % 500 == 0:
                print(f"{i}/{len(d)}: {done} photos, {failed} failed", flush=True)
    print(f"Finished: {done} photos, {failed} failed")


if __name__ == "__main__":
    main()
