"""Images given to the models: random views of the photos and maps, with their answers."""
import csv
import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import DATA, F1_2026
from model import LAP, to_tensor
from views import close_up, random_view, read

REAL_MAPS = 0.25                 # share of real maps among the 2D training views
SHARP = 0.4                      # share of sharp photos among the satellite training views
OTHER_KIND = 0.1                 # share of images of the other kind, to learn to turn them down
SPACING = 1 / 500                # part of the lap between two track points
MIN_DRAWING = 0.35               # a portion of a real map shows at least this share of the drawing
UNKNOWN = -1
RARE = "sharp", "real"           # shown more often than their number

cv2.setNumThreads(0)             # the loader already runs one process per core


def entries(kind, split):
    """Photos or maps of a split: file, circuit, pixels of the track, whether only a stretch is shown.

    source: sentinel, sharp, close (sharp photos of a piece of the circuit), drawn or real.
    """
    files = {"sentinel": "satellite/index.json", "sharp": "satellite/sharp.json"} if kind == "satellite" else \
        {"drawn": "maps/drawn.json"}
    found = []
    for source, file in files.items():
        for e in json.loads((DATA / file).read_text()):
            if e["split"] == split:
                close = e.get("close", False)
                found.append({**e, "path": (DATA / file).parent / e["photo"], "source": "close" if close else source,
                              "stretch": close or e.get("stretch", False)})
    if kind == "2d" and split == "train":
        with open(DATA / "maps" / "sources.csv", encoding="utf8") as f:
            found += [{"path": DATA / "maps" / r["photo"], "circuit": r["circuit"], "stretch": False,
                       "source": "real"} for r in csv.DictReader(f)]
    return found


def drawing(img, rng):
    """500 pixels of a real map that stand out from its background: the track, and its captions."""
    small = img[::4, ::4].astype(int)
    edge = np.median(np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]]), 0)
    y, x = np.nonzero(np.abs(small - edge).max(2) > 60)
    some = rng.integers(len(x), size=500)
    return np.column_stack([x[some], y[some]]) * 4


def lap_seen(entry, seen):
    """LAP values, 0 or 1: the parts of the lap in view, from the start line. UNKNOWN for real maps."""
    if entry["source"] == "real":
        return np.full(LAP, UNKNOWN, np.float32)
    lap = (entry.get("start", 0) + np.arange(len(seen)) * SPACING) % 1
    return (np.bincount((lap * LAP).astype(int), seen, LAP) * LAP * SPACING > 0.5).astype(np.float32)


def view(entry, whole, rng, is_map):
    """(view, parts of the lap in view)."""
    img = read(entry["path"])
    if entry["source"] == "real":
        img, seen = random_view(img, drawing(img, rng), whole, rng, is_map, MIN_DRAWING)
    elif entry["source"] == "close":
        img, seen = close_up(img, np.array(entry["track"]), rng)
    else:
        img, seen = random_view(img, entry["track"], whole, rng, is_map)
    return img, lap_seen(entry, seen)


class Views(Dataset):
    """Items: image, circuit, portion (0 or 1), right kind (0 or 1), parts of the lap in view.

    Training draws n new views at every pass, as many for each circuit. Validation and test always
    give the same n views, spread over all the photos, half of them portions. source: only the photos
    from there.
    """

    def __init__(self, kind, split, n, source=None):
        self.kind, self.split, self.n = kind, split, n
        self.own = [e for e in entries(kind, split) if source in (None, e["source"])]
        self.other = entries("2d" if kind == "satellite" else "satellite", split)
        self.groups = {}
        for e in self.own:
            self.groups.setdefault((e["circuit"], e["source"] in RARE), []).append(e)

    def __len__(self):
        return self.n

    def pick(self, i, rng):
        if self.split != "train":
            return self.own[i // 2 * 2 * len(self.own) // self.n]      # two views in a row of each photo
        circuit = F1_2026[i % len(F1_2026)]
        rare = self.groups.get((circuit, True), [])
        share = SHARP if self.kind == "satellite" else REAL_MAPS
        group = rare if rare and rng.random() < share else self.groups[circuit, False]
        return group[rng.integers(len(group))]

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.split == "train" else i)
        own = rng.random() >= OTHER_KIND
        entry = self.pick(i, rng) if own else self.other[rng.integers(len(self.other))]
        half = rng.random() < 0.5 if self.split == "train" else i % 2 == 0
        whole = half or entry["stretch"]
        img, lap = view(entry, whole, rng, (self.kind == "2d") == own)
        return (to_tensor(img), F1_2026.index(entry["circuit"]), torch.tensor(float(entry["stretch"] or not whole)),
                torch.tensor(float(own)), torch.from_numpy(lap))
