"""Run FlatNet on the photos of all apartments.

    python -m cv.apartments      # -> listing_condition.csv (condition), listing_look.npz (384 numbers)
"""
import numpy as np
import pandas as pd
import torch

from config import CONDITION_CSV, LOOK_FILE, PHOTO_MODEL
from cv.model import normalize
from cv.photos import Pack, in_order
from cv.predict import P_COLS, apartment_condition, apartment_look, look_at
from cv.train import DEV, new_network


def main():
    pack, net = Pack(), new_network()
    net.load_state_dict(torch.load(PHOTO_MODEL, map_location="cpu"))
    net.eval()
    names, p, look = list(pack.index), [], []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for _, x in pack.stream(names, in_order(len(names), 256)):
            a, b = look_at(net, normalize(x.to(DEV)).to(memory_format=torch.channels_last))
            p.append(a.cpu())
            look.append(b.cpu())
    p = pd.DataFrame(torch.cat(p).numpy(), columns=P_COLS)
    look = torch.cat(look).numpy()
    groups = p.groupby([int(n.split("_")[0]) for n in names]).indices
    condition = [{"id": lid, **apartment_condition(p.iloc[rows])} for lid, rows in groups.items()]
    looks = [apartment_look(p.iloc[rows], look[rows]) for rows in groups.values()]
    condition = pd.DataFrame(condition)
    condition.to_csv(CONDITION_CSV, index=False)
    np.savez(LOOK_FILE, ids=condition.id.values, look=np.array(looks, np.float32))
    print(condition.cond.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
