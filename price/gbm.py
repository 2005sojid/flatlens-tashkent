"""Gradient boosted trees written from scratch with numpy.

Every feature is cut into 64 bins. A tree grows level by level, the best split has the largest gain

    gain = GL^2 / (nL + l2) + GR^2 / (nR + l2) - G^2 / (n + l2)

Huber loss: residuals are clipped at `delta`, so absurd asking prices cannot pull the model.
"""
import numpy as np

BINS = 64          # bin 0 = missing value


class GBM:
    def __init__(self, rounds=600, lr=0.05, depth=6, l2=5.0, min_leaf=15, rows=0.8, cols=0.7, delta=0.25, seed=0):
        self.rounds, self.lr, self.depth, self.l2, self.min_leaf = rounds, lr, depth, l2, min_leaf
        self.rows, self.cols, self.delta, self.seed = rows, cols, delta, seed

    def _bin(self, X):
        out = np.zeros(X.shape, np.int64)
        for j, e in enumerate(self.edges):
            ok = ~np.isnan(X[:, j])
            out[ok, j] = np.searchsorted(e, X[ok, j], side="right") + 1
        return out

    def _tree(self, B, g, cols):
        """Split feature and bin of every node (heap order) and the leaf values."""
        F = len(cols)
        feat = np.full(2 ** self.depth - 1, -1)
        cut = np.zeros(2 ** self.depth - 1, np.int64)
        node = np.zeros(len(B), np.int64)                 # position inside the level
        for level in range(self.depth):
            K = 2 ** level
            G, N = np.zeros((K, F, BINS)), np.zeros((K, F, BINS))
            for k, j in enumerate(cols):
                idx = node * BINS + B[:, j]
                G[:, k] = np.bincount(idx, g, K * BINS).reshape(K, BINS)
                N[:, k] = np.bincount(idx, minlength=K * BINS).reshape(K, BINS)
            GL, NL = G.cumsum(2), N.cumsum(2)
            GT, NT = GL[:, :, -1:], NL[:, :, -1:]
            GR, NR = GT - GL, NT - NL
            gain = GL ** 2 / (NL + self.l2) + GR ** 2 / (NR + self.l2) - GT ** 2 / (NT + self.l2)
            gain[(NL < self.min_leaf) | (NR < self.min_leaf)] = -1
            flat = gain.reshape(K, -1)
            best = flat.argmax(1)
            found = flat[np.arange(K), best] > 1e-6
            start = K - 1
            feat[start:start + K] = np.where(found, cols[best // BINS], -1)
            cut[start:start + K] = best % BINS
            node = self._step(B, node, feat, cut, start)
        K = 2 ** self.depth
        leaf = np.bincount(node, g, K) / (np.bincount(node, minlength=K) + self.l2)
        return feat, cut, leaf

    @staticmethod
    def _step(B, node, feat, cut, start):
        """Move every row one level down."""
        f = feat[start + node]
        right = (f >= 0) & (B[np.arange(len(B)), np.maximum(f, 0)] > cut[start + node])
        return node * 2 + right

    def _apply(self, B, tree):
        feat, cut, leaf = tree
        node = np.zeros(len(B), np.int64)
        for level in range(self.depth):
            node = self._step(B, node, feat, cut, 2 ** level - 1)
        return leaf[node]

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, float)
        quantiles = np.linspace(0, 1, BINS - 1)[1:-1]
        self.edges = [np.unique(np.nanquantile(X[:, j], quantiles)) for j in range(X.shape[1])]
        B = self._bin(X)
        self.base, self.trees = float(np.median(y)), []
        pred = np.full(len(y), self.base)
        for _ in range(self.rounds):
            g = np.clip(y - pred, -self.delta, self.delta)
            r = rng.random(len(y)) < self.rows
            cols = rng.permutation(X.shape[1])[:max(1, int(X.shape[1] * self.cols))]
            feat, cut, leaf = self._tree(B[r], g[r], cols)
            self.trees.append((feat, cut, leaf * self.lr))
            pred += self._apply(B, self.trees[-1])
        return self

    def predict(self, X):
        B = self._bin(np.asarray(X, float))
        return self.base + sum(self._apply(B, t) for t in self.trees)
