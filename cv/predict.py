"""FlatNet inference: class per photo, condition per apartment. CPU or GPU."""
import numpy as np
import pandas as pd
import torch

from cv.model import NAMES, FlatNet, normalize

P_COLS = [f"p{c}" for c in NAMES]


def look_at(net, x):
    # mean of photo and its mirror
    a, b = net.features(x), net.features(x.flip(3))
    p = (net.head(a).float().softmax(1) + net.head(b).float().softmax(1)) / 2
    return p, (a.mean((2, 3)).float() + b.mean((2, 3)).float()) / 2


def apartment_look(p, look):
    """mean features of interior photos, nan if there are none"""
    inside = p.p0.values < 0.5
    return look[inside].mean(0) if inside.any() else np.full(look.shape[1], np.nan)


class PhotoModel:
    def __init__(self, weights):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = FlatNet()
        self.net.load_state_dict(torch.load(weights, map_location="cpu"))
        self.net.to(self.dev).eval()

    def _tensor(self, images):
        x = np.stack([np.asarray(im) for im in images])
        return normalize(torch.from_numpy(x).permute(0, 3, 1, 2)).to(self.dev)

    @torch.no_grad()
    def look(self, images):
        """p0..p3 table + 384 features per photo"""
        p, look = look_at(self.net, self._tensor(images))
        return pd.DataFrame(p.cpu().numpy(), columns=P_COLS), look.cpu().numpy()

    def heatmap(self, image, cls):
        """Grad-CAM for class cls, 224x224 array in 0..1"""
        x = self._tensor([image])
        fmap = self.net.features(x).detach().requires_grad_(True)
        self.net.head(fmap)[0, cls].backward()
        weight = fmap.grad.mean((2, 3), keepdim=True)
        cam = torch.relu((weight * fmap).sum(1, keepdim=True)).detach()
        cam = torch.nn.functional.interpolate(cam, x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        return (cam / (cam.max() + 1e-8)).cpu().numpy()


def apartment_condition(p):
    """Photos of one apartment -> condition, photos with p0 >= 0.5 are skipped.

    cond: 1 unfinished, 2 old, 3 fresh, 0 no interior photos. score 1..3 goes to the price model
    """
    inside = p[p.p0 < 0.5][["p1", "p2", "p3"]].values
    out = {"n_photos": len(p), "n_interior": len(inside), "cond": 0, "confidence": 0.0, "score": np.nan,
           "share1": 0.0, "share2": 0.0, "share3": 0.0}
    if len(inside):
        share = (inside / inside.sum(1, keepdims=True)).mean(0)
        out.update(cond=int(share.argmax()) + 1, confidence=float(share.max()), score=float(share @ [1, 2, 3]),
                   share1=float(share[0]), share2=float(share[1]), share3=float(share[2]))
    return out
