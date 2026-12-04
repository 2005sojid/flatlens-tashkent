"""Trains FlatNet from scratch in 3 steps.

    python -m cv.train   # -> models/flatnet.pt, cv/results/flatnet.csv (~1 hour on RTX 5070 Ti)

step 1: 200k unlabeled photos, find two crops of the same photo in the batch
step 2: 2173 human-labeled photos, 4 classes
step 3: net labels the 200k photos itself, trains again on the sure ones
val/test apartments and their copies are never used in training
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import PHOTO_MODEL
from cv.labels import load_labels
from cv.metrics import save_rows, score
from cv.model import N_CLASSES, FlatNet, normalize
from cv.photos import Pack, augment, in_order, shuffled
from data.split import listing_groups

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SURE = 0.8               # min confidence for step 3
VOTES = [f"p{c}" for c in range(N_CLASSES)]


def new_network(start=None):
    """copy weights from start, except the last layer"""
    net = FlatNet()
    if start is not None:
        weights = {k: v for k, v in start.state_dict().items() if not k.startswith("classify")}
        net.load_state_dict(weights, strict=False)
    return net.to(DEV).to(memory_format=torch.channels_last)


def forward(net, x):
    with torch.autocast(DEV, dtype=torch.bfloat16):          # bf16 is faster
        return net(x.to(memory_format=torch.channels_last)).float()


@torch.no_grad()
def predict(net, pack, names):
    # mean of photo and its mirror
    net.eval()
    out = []
    for _, x in pack.stream(names, in_order(len(names), 256)):
        x = normalize(x.to(DEV, non_blocking=True))
        out.append(((forward(net, x).softmax(1) + forward(net, x.flip(3)).softmax(1)) / 2).cpu())
    return torch.cat(out).numpy()


class Average:
    """EMA of the weights, usually a bit better than the last step"""

    def __init__(self, net, decay):
        self.decay, self.step = decay, 0
        self.state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    def update(self, net):
        self.step += 1
        d = min(self.decay, self.step / (self.step + 10))
        for k, v in net.state_dict().items():
            if v.dtype.is_floating_point:
                self.state[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.state[k].copy_(v)


class Trainer:
    """AdamW + one cycle lr + grad clipping + EMA"""

    def __init__(self, net, lr, steps, decay):
        self.net = net
        matrices = [p for p in self.net.parameters() if p.ndim > 1]
        others = [p for p in self.net.parameters() if p.ndim <= 1]
        self.opt = torch.optim.AdamW([{"params": matrices, "weight_decay": 0.05}, {"params": others, "weight_decay": 0}], lr=lr)
        self.schedule = torch.optim.lr_scheduler.OneCycleLR(self.opt, lr, total_steps=steps, pct_start=0.1)
        self.average = Average(self.net, decay)

    def step(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
        self.opt.step()
        self.schedule.step()
        self.average.update(self.net)

    def finish(self):
        self.net.load_state_dict(self.average.state)
        return self.net


def class_weights(targets):
    """rare classes count more"""
    w = 1 / targets.sum(0).sqrt()
    return w / w.mean()


def class_loss(logits, target, weight):
    """cross-entropy with soft targets and a bit of label smoothing"""
    target = target * 0.95 + 0.05 / N_CLASSES
    loss = -(target * F.log_softmax(logits, 1)).sum(1)
    w = target @ weight
    return (loss * w).sum() / w.sum()


def human_photos(pack):
    """train split only, everything goes to GPU"""
    L = load_labels()
    L = L[L.split == "train"]
    return pack.batch(L.photo.tolist()).to(DEV), torch.tensor(L[VOTES].values, dtype=torch.float32, device=DEV)


def photos_to_practise(pack):
    """all photos except val/test apartments and their copies"""
    L = load_labels()
    closed = listing_groups(L.id[L.split != "train"])
    names = np.array(list(pack.index))
    groups = listing_groups([int(n.split("_")[0]) for n in names])
    return names[~np.isin(groups, closed)].tolist()


class Pieces(nn.Module):
    """step 1 only: FlatNet -> unit vector of 128"""

    def __init__(self):
        super().__init__()
        self.net = FlatNet()
        self.out = nn.Sequential(nn.Linear(384, 384), nn.ReLU(), nn.Linear(384, 128))

    def forward(self, x):
        return F.normalize(self.out(self.net.features(x).mean((2, 3))), dim=1)


def same_photo_loss(a, b, temperature=0.2):
    """a[i], b[i] are two crops of photo i, each has to find its pair in the batch"""
    z = torch.cat([a, b])
    similarity = z @ z.T / temperature
    similarity.fill_diagonal_(-1e9)            # skip itself
    n = len(a)
    pair = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(similarity, pair)


def step1_look(pack, names, epochs=14, batch=224):
    torch.manual_seed(1), np.random.seed(1)
    rng = np.random.default_rng(1)
    net = Pieces().to(DEV).to(memory_format=torch.channels_last)
    t = Trainer(net, 2e-3, epochs * (len(names) // batch), decay=0.9995)
    for epoch in range(epochs):
        net.train()
        begin = time.time()
        for _, x in pack.stream(names, shuffled(len(names), batch, rng)):
            x = x.to(DEV, non_blocking=True)
            pieces = torch.cat([augment(x, smallest=0.3), augment(x, smallest=0.3)])
            loss = same_photo_loss(*forward(net, pieces).chunk(2))
            t.step(loss)
        print(f"step 1: epoch {epoch + 1}/{epochs} loss {loss.item():.3f} {time.time() - begin:.0f} s", flush=True)
    return t.finish().net


def step2_learn(X, Y, start=None, epochs=40, lr=4e-4, batch=64, seed=0):
    torch.manual_seed(seed), np.random.seed(seed)
    rng, weight = np.random.default_rng(seed), class_weights(Y)
    t = Trainer(new_network(start), lr, epochs * (len(X) // batch), decay=0.998)
    for _ in range(epochs):
        t.net.train()
        for i in shuffled(len(X), batch, rng):
            t.step(class_loss(forward(t.net, augment(X[i])), Y[i], weight))
    return t.finish()


def step3_practise(pack, names, net, start, X, Y, epochs=8, batch=224, human=32, seed=1):
    """batch = 224 net-labeled photos + 32 human-labeled"""
    p = predict(net, pack, names)
    sure = p.max(1) >= SURE
    classes = p[sure].argmax(1)
    print(f"step 3: sure about {sure.sum()} of {len(names)} photos, classes {np.bincount(classes, minlength=N_CLASSES)}", flush=True)
    names = np.array(names)[sure].tolist()
    targets = torch.tensor(np.eye(N_CLASSES)[classes], dtype=torch.float32, device=DEV)

    torch.manual_seed(seed), np.random.seed(seed)
    rng, weight, human_weight = np.random.default_rng(seed), class_weights(targets), class_weights(Y)
    t = Trainer(new_network(start), 1e-3, epochs * (len(names) // batch), decay=0.9995)
    for epoch in range(epochs):
        t.net.train()
        begin, total = time.time(), 0
        for i, x in pack.stream(names, shuffled(len(names), batch, rng)):
            h = rng.integers(0, len(X), human)
            out = forward(t.net, augment(torch.cat([x.to(DEV, non_blocking=True), X[h]])))
            loss = class_loss(out[:batch], targets[torch.as_tensor(i, device=DEV)], weight)
            loss = loss + 0.5 * class_loss(out[batch:], Y[h], human_weight)
            t.step(loss)
            total += loss.detach()
        print(f"step 3: epoch {epoch + 1}/{epochs} loss {total.item() / (len(names) // batch):.3f} {time.time() - begin:.0f} s", flush=True)
    return t.finish()


def test_row(net, pack, name):
    L = load_labels()
    L = L[L.split == "test"]
    row = {"approach": name, **score(L, predict(net, pack, L.photo.tolist()))}
    print(json.dumps(row), flush=True)
    return row


def main():
    pack = Pack()
    X, Y = human_photos(pack)
    names = photos_to_practise(pack)
    rows = [test_row(step2_learn(X, Y, epochs=160, lr=1e-3), pack, "FlatNet, labels of people only")]
    looked = step1_look(pack, names)
    learned = step2_learn(X, Y, start=looked)
    rows.append(test_row(learned, pack, "FlatNet, steps 1-2"))
    final = step3_practise(pack, names, learned, looked, X, Y)
    rows.append(test_row(final, pack, "FlatNet, steps 1-3 (final)"))
    PHOTO_MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final.state_dict(), PHOTO_MODEL)
    save_rows(rows, "flatnet.csv")


if __name__ == "__main__":
    main()
