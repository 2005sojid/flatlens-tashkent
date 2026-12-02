"""Simple approaches for the comparison table.

    python -m cv.baselines       # -> cv/results/baselines.csv

Most frequent class; HOG + linear SVM; colour histogram + softmax regression; CLIP + softmax regression (reference only).
"""
import numpy as np
import torch
import torch.nn.functional as F

from config import CLIP_FILE
from cv.labels import load_labels
from cv.metrics import save_rows, score
from cv.model import N_CLASSES
from cv.photos import Pack


def colour_histogram(x, bins=8):
    """Share of pixels in every cell of an 8x8x8 colour cube."""
    q = (x.reshape(-1, 3) // (256 // bins)).astype(int)
    h = np.bincount(q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2], minlength=bins ** 3)
    return np.sqrt(h / h.sum())


def hog(x, cell=16, bins=9):
    """Histogram of edge directions in every 16x16 cell, normalized by blocks of 2x2 cells."""
    g = x.astype(np.float32).mean(2)
    gx, gy = np.zeros_like(g), np.zeros_like(g)
    gx[:, 1:-1], gy[1:-1] = g[:, 2:] - g[:, :-2], g[2:] - g[:-2]
    mag = np.hypot(gx, gy)
    b = ((np.arctan2(gy, gx) % np.pi) / np.pi * bins).astype(int) % bins
    n = len(g) // cell
    cy, cx = np.indices(g.shape) // cell
    h = np.bincount((cy * n + cx).ravel() * bins + b.ravel(), mag.ravel(), n * n * bins).reshape(n, n, bins)
    blocks = np.concatenate([h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]], 2)
    return (blocks / (np.linalg.norm(blocks, axis=2, keepdims=True) + 1)).ravel()


def linear_model(X, Y, loss, l2, steps=1500):
    """Linear classifier trained by gradient descent. loss: "softmax" or "hinge" (SVM, one class against the rest)."""
    X, Y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    w = 1 / Y.sum(0).sqrt()
    w = w / w.mean()
    W = torch.zeros(X.shape[1], N_CLASSES, requires_grad=True)
    b = torch.zeros(N_CLASSES, requires_grad=True)
    opt = torch.optim.Adam([W, b], 0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        s = X @ W + b
        if loss == "softmax":
            row = -(Y * F.log_softmax(s, 1)).sum(1)
        else:
            row = F.relu(1 - (2 * Y - 1) * s).pow(2).sum(1)
        total = (row * (Y @ w)).mean() + l2 * W.pow(2).sum()
        opt.zero_grad(), total.backward(), opt.step(), sched.step()
    return lambda Z: (torch.tensor(Z, dtype=torch.float32) @ W + b).softmax(1).detach().numpy()


def run(name, features, L, loss, rows):
    """Regularization strength is chosen on validation."""
    tr, va, te = [(L.split == s).values for s in ("train", "val", "test")]
    mu, sd = features[tr].mean(0), features[tr].std(0) + 1e-3
    Z = (features - mu) / sd
    Y = L[[f"p{c}" for c in range(N_CLASSES)]].values
    fits = [linear_model(Z[tr], Y[tr], loss, l2) for l2 in (1e-4, 1e-3, 1e-2, 1e-1)]
    best = int(np.argmax([score(L[va], f(Z[va]))["accuracy"] for f in fits]))
    rows.append({"approach": name, **score(L[te], fits[best](Z[te]))})
    print(rows[-1], flush=True)


def main():
    pack = Pack()
    L = load_labels()
    L = L[L.photo.map(lambda p: p in pack)].reset_index(drop=True)
    photos = [pack.read(p) for p in L.photo]
    rows, te = [], L[L.split == "test"]
    major = np.zeros((len(te), N_CLASSES))
    major[:, L[L.split == "train"].label.mode()[0]] = 1
    rows.append({"approach": "most frequent class", **score(te, major)})
    run("HOG + linear SVM", np.array([hog(x) for x in photos]), L, "hinge", rows)
    run("colour histogram + softmax regression", np.array([colour_histogram(x) for x in photos]), L, "softmax", rows)
    if CLIP_FILE.exists():
        with np.load(CLIP_FILE) as z:
            row = {n: i for i, n in enumerate(z["names"].tolist())}
            emb = z["emb"]
        have = L[L.photo.map(lambda p: p in row)].reset_index(drop=True)
        run("CLIP + softmax regression (pretrained, reference only)",
            emb[[row[p] for p in have.photo]].astype(np.float32), have, "softmax", rows)
    save_rows(rows, "baselines.csv")


if __name__ == "__main__":
    main()
