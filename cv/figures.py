"""Pictures of the final FlatNet on the test photos.

    python -m cv.figures      # -> cv/results/confusion.csv, cv/results/gradcam.jpg

confusion.csv  rows: label of people, columns: answer of the network (506 test photos with one clear answer)
gradcam.jpg    one sure and right test photo of every class, with the places that decided the class
"""
import numpy as np
import pandas as pd
from PIL import Image

from bot.render import heat_card
from config import PHOTO_MODEL, PHOTOS_DIR
from cv.labels import load_labels
from cv.metrics import RESULTS, confusion
from cv.model import NAMES
from cv.photos import shrink
from cv.predict import P_COLS, PhotoModel


def main():
    model = PhotoModel(PHOTO_MODEL)
    L = load_labels()
    L = L[(L.split == "test") & L.clear].reset_index(drop=True)
    images = [shrink(PHOTOS_DIR / name) for name in L.photo]
    p = np.concatenate([model.look(images[i:i + 64])[0][P_COLS].values for i in range(0, len(images), 64)])
    m = confusion(L.label.values, p.argmax(1))
    names = list(NAMES.values())
    pd.DataFrame(m, index=names, columns=names).to_csv(RESULTS / "confusion.csv", index_label="people \\ network")
    print(pd.DataFrame(m, index=names, columns=names))

    cards = []
    for c in NAMES:
        right = np.where((L.label.values == c) & (p.argmax(1) == c))[0]
        i = right[np.argsort(-p[right, c])][len(right) // 4]          # sure, but not the most obvious one
        cards.append(heat_card(images[i], model.heatmap(images[i], c), c, p[i, c]))
    cards = [Image.open(card) for card in cards]
    w, h = cards[0].size
    sheet = Image.new("RGB", (w * 2 + 8, h * 2 + 8), "white")
    for k, card in enumerate(cards):
        sheet.paste(card, (k % 2 * (w + 8), k // 2 * (h + 8)))
    sheet.save(RESULTS / "gradcam.jpg", quality=85)


if __name__ == "__main__":
    main()
