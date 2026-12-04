"""Place score from the listing text ("Юнусабад 14", "Ц-5", "ЖК Boulevard"), ridge on words.
OLX map point is often just the city centre so we use the text instead.
"""
import re

import numpy as np
from scipy import sparse

# renovation/price words, seller claims not location (ru + uz)
CLAIM_WORDS = re.compile(r"ремонт|remont|евро|evro|euro|люкс|lyuks|lux|дизайн|dizayn|design|хай ?тек|hi.?tech|авторск|"
                         r"мебел|mebel|техник|texnik|черн|коробк|karobka|korobka|предчист|отделк|"
                         r"цен|narx|нарх|сум|sum|доллар|dollar|торг|срочн|дешев|arzon|скидк|premium|премиум|"
                         r"элит|vip|вип|шикар|роскош|красив|стил|style")
WORD = re.compile(r"[a-zа-яёўқғҳ]+|\d+")


def words(title, description):
    """title words, title pairs like "yunusabad 14", description words as d:..."""
    out = set()
    title_words = WORD.findall(str(title).lower())
    for a, b in zip(title_words, title_words[1:] + [""]):
        if a.isdigit() or CLAIM_WORDS.search(a):
            continue
        out.add(a)
        short_number = b.isdigit() and len(b) < 3
        good_word = b and not b.isdigit() and not CLAIM_WORDS.search(b)
        if short_number or good_word:
            out.add(a + " " + b)
    description_words = WORD.findall(str(description).lower()[:600])
    return out | {"d:" + w for w in description_words if len(w) > 3 and not w.isdigit() and not CLAIM_WORDS.search(w)}


class PlaceModel:
    """ridge on words, w = (X'X + l2 I)^-1 X'y"""

    def __init__(self, l2=30.0, min_count=15):     # words in < 15 listings are dropped
        self.l2, self.min_count = l2, min_count

    def _matrix(self, docs):
        rows, cols = [], []
        for i, doc in enumerate(docs):
            for w in doc:
                j = self.vocab.get(w)
                if j is not None:
                    rows.append(i), cols.append(j)
        return sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), (len(docs), len(self.vocab)))

    def fit(self, docs, y):
        count = {}
        for doc in docs:
            for w in doc:
                count[w] = count.get(w, 0) + 1
        self.vocab = {w: j for j, w in enumerate(sorted(w for w, c in count.items() if c >= self.min_count))}
        X = self._matrix(docs)
        self.mean = float(np.mean(y))
        A = (X.T @ X).toarray().astype(np.float64)
        A[np.diag_indices_from(A)] += self.l2
        self.w = np.linalg.solve(A, X.T @ (y - self.mean)).astype(np.float32)
        return self

    def predict(self, docs):
        return self.mean + self._matrix(docs) @ self.w
