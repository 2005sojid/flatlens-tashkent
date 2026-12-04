"""Photo packing, batch loading and augmentation for training.

    python -m cv.photos   # run once, -> PACK_DIR/photos.bin + index.npz
"""
import io
import queue
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import PACK_DIR, PHOTOS_DIR

SIZE = 224


def shrink(source):
    """squeeze whole photo to 224x224, no crop (edges matter: walls, floor)"""
    im = Image.open(source)
    im.draft("RGB", (SIZE * 2, SIZE * 2))
    return im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR, reducing_gap=2)


def shrink_to_jpeg(path):
    try:
        out = io.BytesIO()
        shrink(path).save(out, "JPEG", quality=90)
        return out.getvalue()
    except Exception:        # broken file, skip
        return b""


class Pack:
    """Reads photos from the packed file by name. Threads are ok, JPEG decoding releases the GIL"""

    def __init__(self, workers=8):
        with np.load(PACK_DIR / "index.npz") as z:
            self.index = {n: (o, s) for n, o, s in zip(z["names"].tolist(), z["offsets"].tolist(), z["sizes"].tolist())}
        self.data = np.memmap(PACK_DIR / "photos.bin", np.uint8, "r")
        self.pool = ThreadPoolExecutor(workers)

    def __contains__(self, name):
        return name in self.index

    def read(self, name):
        start, size = self.index[name]
        return np.asarray(Image.open(io.BytesIO(self.data[start:start + size].tobytes())).convert("RGB"))

    def batch(self, names):
        """uint8, N x 3 x 224 x 224"""
        out = np.empty((len(names), SIZE, SIZE, 3), np.uint8)

        def put(i):
            out[i] = self.read(names[i])
        list(self.pool.map(put, range(len(names)), chunksize=8))
        return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()

    def stream(self, names, batches):
        """yields (indices, photos), next batches load in a background thread"""
        ready = queue.Queue(6)

        def work():
            for idx in batches:
                ready.put((idx, self.batch([names[i] for i in idx]).pin_memory()))
            ready.put(None)
        threading.Thread(target=work, daemon=True).start()
        while (item := ready.get()) is not None:
            yield item


def shuffled(n, size, rng):
    order = rng.permutation(n)
    return [order[i:i + size] for i in range(0, n - size + 1, size)]


def in_order(n, size):
    return [np.arange(i, min(i + size, n)) for i in range(0, n, size)]


def augment(x, smallest=0.55):
    """random crop/mirror/rotation/colours per photo, x is uint8 on GPU, returns normalized"""
    n, dev = len(x), x.device

    def between(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    x = x.float() / 255
    # crop + stretch + rotate + mirror as one affine transform
    scale, ratio, angle = between(smallest, 1.05), torch.exp(between(-0.2, 0.2)), between(-0.12, 0.12)
    sx, sy = scale * ratio, scale / ratio
    mirror = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
    tx, ty = between(-1, 1) * (1 - sx).clamp(min=0), between(-1, 1) * (1 - sy).clamp(min=0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([torch.stack([sx * cos * mirror, -sy * sin, tx], 1),
                         torch.stack([sx * sin * mirror, sy * cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # brightness, contrast, saturation, lamp colour
    x = x * between(0.7, 1.3)[:, None, None, None]
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * between(0.7, 1.3)[:, None, None, None] + mean
    grey = x.mean(1, keepdim=True)
    x = (x - grey) * between(0.7, 1.3)[:, None, None, None] + grey
    x = (x * (1 + (torch.rand(n, 3, 1, 1, device=dev) - 0.5) * 0.12)).clamp(0, 1)
    # grey box on ~1/4 of photos
    for i in torch.nonzero(torch.rand(n, device=dev) < 0.25).flatten().tolist():
        h, w = np.random.randint(30, 90, 2)
        a, b = np.random.randint(0, SIZE - h), np.random.randint(0, SIZE - w)
        x[i, :, a:a + h, b:b + w] = 0.5
    return (x - 0.5) / 0.25


def main():
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(PHOTOS_DIR.glob("*.jpg"))
    names, offsets, sizes, pos = [], [], [], 0
    with open(PACK_DIR / "photos.bin", "wb") as f, ProcessPoolExecutor(12) as pool:
        for i, (path, data) in enumerate(zip(files, pool.map(shrink_to_jpeg, files, chunksize=64))):
            if data:
                f.write(data)
                names.append(path.name), offsets.append(pos), sizes.append(len(data))
                pos += len(data)
            if i % 20000 == 0:
                print(f"{i}/{len(files)}", flush=True)
    np.savez(PACK_DIR / "index.npz", names=np.array(names), offsets=np.array(offsets), sizes=np.array(sizes))
    print(f"{len(names)} photos, {pos / 2**30:.1f} GB -> {PACK_DIR}")


if __name__ == "__main__":
    main()
