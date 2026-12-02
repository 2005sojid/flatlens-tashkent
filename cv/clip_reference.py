"""CLIP embeddings of the labeled photos for one reference row of the comparison table. No FlatLens model uses them.

    pip install open_clip_torch
    python -m cv.clip_reference      # -> CLIP_FILE
"""
import numpy as np
import open_clip
import torch
from PIL import Image

from config import CLIP_FILE, PHOTOS_DIR
from cv.labels import load_labels


@torch.no_grad()
def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, prepare = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai", device=dev)
    model.eval()
    names, emb = load_labels().photo.tolist(), []
    for i in range(0, len(names), 64):
        x = torch.stack([prepare(Image.open(PHOTOS_DIR / n).convert("RGB")) for n in names[i:i + 64]])
        e = model.encode_image(x.to(dev)).float()
        emb.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    CLIP_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CLIP_FILE, names=np.array(names), emb=np.concatenate(emb).astype(np.float16))
    print(f"{len(names)} photos -> {CLIP_FILE}")


if __name__ == "__main__":
    main()
