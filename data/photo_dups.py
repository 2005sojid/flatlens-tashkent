"""Find copies of the same apartment by their photos.

    python -m data.photo_dups      # -> data/processed/photo_groups.csv

dHash: the photo is shrunk to 9x8 grey pixels, one bit = "the left pixel is brighter than the right one".
Listings that share a photo (at most MAX_DIST different bits) are one group. A photo in MAX_LISTINGS or more
listings is a render or a facade, not a copy.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from config import CLEAN_CSV, GROUPS_CSV, PHOTOS_DIR

MAX_DIST = 4          # bits out of 64
MAX_LISTINGS = 8      # a "photo" shared by more listings is a render/facade, not a copy


def dhash(path):
    try:
        im = Image.open(path)
        im.draft("L", (64, 64))   # fast: let the JPEG decoder shrink the image
        a = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    except Exception:
        return None
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def find_groups(photo_ids, hashes):
    """Union-find over listings. If two hashes differ in <= 4 bits, at least one of their 5 parts is the same,
    so only photos with an equal part are compared.
    """
    parent = {}

    def find(i):
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = np.array(hashes, dtype=np.uint64)
    ids = np.array(photo_ids)
    pairs = set()
    for k in range(5):
        part = (h >> np.uint64(13 * k)) & np.uint64(0x1FFF)
        buckets = defaultdict(list)
        for i, p in enumerate(part.tolist()):
            buckets[p].append(i)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 1000:
                continue
            m = np.array(members)
            x = h[m][:, None] ^ h[m][None, :]
            dist = np.unpackbits(x.view(np.uint8), axis=-1).reshape(len(m), len(m), 64).sum(-1)
            a, b = np.nonzero(np.triu(dist <= MAX_DIST, 1))
            pairs.update((int(m[i]), int(m[j])) for i, j in zip(a, b))

    # ignore "photos" shared by too many listings (renders, facades of a big complex)
    linked = defaultdict(set)
    for i, j in pairs:
        linked[i].add(ids[j])
        linked[j].add(ids[i])
    for i, j in pairs:
        if ids[i] != ids[j] and len(linked[i]) < MAX_LISTINGS and len(linked[j]) < MAX_LISTINGS:
            parent[find(ids[i])] = find(ids[j])
    return find


def main():
    listings = set(pd.read_csv(CLEAN_CSV, usecols=["id"]).id)
    files = [f for f in sorted(PHOTOS_DIR.glob("*.jpg")) if int(f.name.split("_")[0]) in listings]
    print(f"Hashing {len(files)} photos...")
    with ProcessPoolExecutor() as pool:
        hashes = list(pool.map(dhash, files, chunksize=256))
    ok = [i for i, x in enumerate(hashes) if x is not None]
    print(f"{len(files) - len(ok)} unreadable photos skipped")
    photo_ids = [int(files[i].name.split("_")[0]) for i in ok]
    find = find_groups(photo_ids, [hashes[i] for i in ok])

    with_photos = sorted(set(photo_ids))
    g = pd.DataFrame({"id": with_photos, "group": [find(i) for i in with_photos]})
    g["group_size"] = g.groupby("group").id.transform("size")
    g.to_csv(GROUPS_CSV, index=False)
    print(f"{len(g)} listings with photos -> {g.group.nunique()} groups; "
          f"{(g.group_size > 1).sum()} listings have a copy; biggest groups: "
          f"{g.drop_duplicates('group').group_size.nlargest(5).tolist()}")
    print(f"Saved -> {GROUPS_CSV}")


if __name__ == "__main__":
    main()
