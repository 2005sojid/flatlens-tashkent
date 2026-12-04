"""Fixed train/val/test split (70/15/15) by duplicate group."""
import numpy as np
import pandas as pd

from config import GROUPS_CSV

TRAIN, VAL = 0.70, 0.15     # rest is test


def split_by_group(groups):
    # hash of the group id, so it never changes
    r = pd.Series(np.asarray(groups, dtype=np.int64)).map(lambda g: (g * 2654435761) % 1000 / 1000)
    return np.where(r < TRAIN, "train", np.where(r < TRAIN + VAL, "val", "test"))


def listing_groups(ids):
    # no group -> own id
    ids = np.asarray(ids, dtype=np.int64)
    g = pd.read_csv(GROUPS_CSV).set_index("id").group.reindex(ids).values
    return np.where(np.isnan(g), ids, g).astype(np.int64)


def listing_split(ids):
    return split_by_group(listing_groups(ids))
