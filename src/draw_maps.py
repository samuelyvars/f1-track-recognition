"""Draw circuit maps from the real GPS outlines, in many graphic styles.

Free real maps are too few to train on, so these drawings complete them (fetch_maps.py). Every
map draws its own background, line, colours, decorations and print quality at random. Most show the
whole circuit, some only a stretch of it. Direction, mirror and framing are varied during training.

Output: data/maps/<split>/<circuit>/drawn_<n>.jpg and data/maps/drawn.json, which gives the pixels of
the track in every map.

Usage: python3 src/draw_maps.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from circuits import outline
from config import DATA, F1_2026

OUT = DATA / "maps"
COUNTS = {"train": (300, 150), "val": (20, 10), "test": (20, 10)}     # whole circuits, stretches
SIZE = 512
S = 2 * SIZE                       # drawn twice as large, then reduced: smooth lines
STRETCH = (0.12, 0.5)              # length of a stretch, as a share of the lap
PHOTOS = sorted((DATA / "satellite" / "train").rglob("*.jpg"))          # backgrounds
FONTS = [str(p) for p in Path("/System/Library/Fonts").rglob("*")
         if p.stem in ("Helvetica", "Avenir Next", "Courier", "Menlo", "MarkerFelt", "Arial", "Arial Bold",
                       "Verdana", "Georgia", "Impact", "Futura", "DIN Condensed Bold", "Chalkboard")]
WORDS = "Grand Prix Circuit Track Lap Sector DRS Pit Turn Start Finish Race Layout Street km Corner Map".split()


def colour(rng, away_from=None, gap=90):
    """Random colour; with away_from, one that stands out against it."""
    while True:
        c = rng.integers(0, 256, 3)
        if away_from is None or abs(float(np.dot(c - np.asarray(away_from, float), (0.3, 0.59, 0.11)))) > gap:
            return tuple(int(v) for v in c)


def polyline(img, p, col, width, closed=False):
    cv2.polylines(img, [np.round(p * 16).astype(np.int32)], closed, col, max(1, round(width)), cv2.LINE_AA, 4)


def aerial(circuit, rng):
    """(piece of a photo of another circuit, its typical colour): only the line tells the circuit."""
    while (path := PHOTOS[rng.integers(len(PHOTOS))]).parent.name == circuit:
        pass
    img = Image.open(path)
    side = int(min(img.size) * rng.uniform(0.3, 0.9))
    x, y = rng.integers(0, img.width - side), rng.integers(0, img.height - side)
    img = np.asarray(img.resize((S, S), Image.BICUBIC, box=(x, y, x + side, y + side)))
    img = (img * rng.uniform(0.4, 1)).astype(np.uint8)
    return img, tuple(int(v) for v in np.median(img[::16, ::16], (0, 1)))


def background(circuit, rng):
    """(image, typical colour): plain, gradient, paper, street map or aerial photo."""
    kind = rng.choice(["white", "plain", "gradient", "paper", "streets", "photo"],
                      p=[0.22, 0.23, 0.1, 0.1, 0.25, 0.1])
    if kind == "photo":
        return aerial(circuit, rng)
    base = (255, 255, 255) if kind == "white" else colour(rng)
    if kind in ("paper", "streets"):
        base = tuple(int(v) for v in rng.integers(205, 250, 3)) if rng.random() < 0.75 else \
            tuple(int(v) for v in rng.integers(15, 60, 3))
    img = np.full((S, S, 3), base, np.uint8)
    if kind == "gradient":
        end = np.clip(np.array(base) + rng.integers(-60, 60, 3), 0, 255)
        t = np.linspace(0, 1, S)[:, None, None]
        img = np.broadcast_to((1 - t) * np.array(base) + t * end, img.shape).astype(np.uint8).copy()
    if kind == "paper":
        grain = cv2.resize(rng.normal(0, 14, (64, 64)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)
        img = np.clip(img + grain[..., None], 0, 255).astype(np.uint8)
        if rng.random() < 0.4:
            step = int(rng.integers(30, 80))
            img[::step] = img[:, ::step] = np.clip(np.array(base) - 35, 0, 255)
    if kind == "streets":
        for _ in range(rng.integers(3, 12)):              # parks, lakes, blocks
            c, r = rng.uniform(0, S, 2), rng.uniform(40, 260)
            a = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(4, 10)))
            shape = c + r * rng.uniform(0.6, 1.2, (len(a), 1)) * np.column_stack([np.cos(a), np.sin(a)])
            cv2.fillPoly(img, [shape.astype(np.int32)], tuple(int(v) for v in np.clip(
                np.array(base) + rng.integers(-45, 30, 3), 0, 255)), cv2.LINE_AA)
        tilt = rng.uniform(0, np.pi)
        for k in range(rng.integers(15, 60)):
            a = tilt + (k % 2) * np.pi / 2 + rng.normal(0, 0.12)
            t = np.linspace(-S, S, 40)[:, None]
            bend = rng.normal(0, 60) * np.sin(t / S * 3 + rng.uniform(0, 6))
            road = rng.uniform(0, S, 2) + t * [np.cos(a), np.sin(a)] + bend * [-np.sin(a), np.cos(a)]
            polyline(img, road, colour(rng, base, 12) if rng.random() < 0.06 else tuple(int(v) for v in np.clip(
                np.array(base) + rng.choice([-30, 25]), 0, 255)), rng.uniform(2, 14))
    return img, base


def text(draw, rng, xy, words, col, size):
    draw.text(tuple(xy), words, fill=col, font=ImageFont.truetype(str(rng.choice(FONTS)), int(size)))


def draw_map(circuit, rng, stretch):
    """(SIZE×SIZE map, track pixels, where they start on the lap, from 0 to 1)."""
    whole = outline(circuit) * [1, -1]                    # y down, as in images
    p, closed, first = whole, True, 0
    if stretch:
        n = int(rng.uniform(*STRETCH) * len(p))
        first = int(rng.integers(len(p)))
        p, closed = np.roll(p, -first, 0)[:n], False
    # hand-drawn: the line wanders a little around the true outline
    if rng.random() < 0.3:
        t = np.linspace(0, 2 * np.pi, len(p), endpoint=False)
        wobble = sum(rng.normal(0, 1 / k, 2) * np.sin(k * t + rng.uniform(0, 6))[:, None] for k in range(3, 14))
        p = p + wobble * np.ptp(p, axis=0).max() * rng.uniform(0.002, 0.008)
    lo, hi = p.min(0), p.max(0)
    scale = S * rng.uniform(0.55, 0.88) / (hi - lo).max()
    room = (S - (hi - lo) * scale) / 2
    p = (p - lo) * scale + room + rng.uniform(-0.7, 0.7, 2) * np.maximum(room - 30, 0)

    img, base = background(circuit, rng)
    width = np.exp(rng.uniform(np.log(6), np.log(28)))
    line = colour(rng, base)
    if closed and rng.random() < 0.12:                    # infield filled
        cv2.fillPoly(img, [np.round(p).astype(np.int32)], colour(rng, line, 60), cv2.LINE_AA)
    if rng.random() < 0.35:                               # edge around the line
        polyline(img, p, colour(rng, line, 60), width + rng.uniform(5, 16), closed)
    polyline(img, p, line, width, closed)
    if rng.random() < 0.25:                               # coloured sectors
        cuts = [0, *np.sort(rng.integers(1, len(p), 2)), len(p)]
        for a, b in zip(cuts, cuts[1:]):
            if b - a > 1:
                polyline(img, p[a:b], colour(rng, base), width)
    elif width > 14 and rng.random() < 0.35:              # hollow line
        polyline(img, p, base, width * 0.5, closed)

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    ink = colour(rng, base)
    if rng.random() < 0.4:                                # finish line
        i = int(rng.integers(1, len(p) - 1))
        d = p[i + 1] - p[i - 1]
        d = np.array([-d[1], d[0]]) / np.hypot(*d) * (width / 2 + rng.uniform(8, 22))
        draw.line([*(p[i] - d), *(p[i] + d)], fill=ink, width=int(rng.integers(4, 12)))
    if rng.random() < 0.3:                                # direction arrows
        for i in rng.integers(1, len(p) - 6, rng.integers(1, 5)):
            d = p[i + 5] - p[i]
            d = d / (np.hypot(*d) + 1e-9) * rng.uniform(14, 30)
            side = np.array([-d[1], d[0]])
            draw.polygon([tuple(p[i] + d), tuple(p[i] - d / 2 + side / 1.5), tuple(p[i] - d / 2 - side / 1.5)], fill=ink)
    if rng.random() < 0.35:                               # corner numbers
        size, disc = rng.uniform(18, 34), rng.random() < 0.5
        for k, i in enumerate(np.linspace(0, len(p) - 1, rng.integers(5, 20)).astype(int)):
            q = p[i] + (p[i] - p.mean(0)) / (np.hypot(*(p[i] - p.mean(0))) + 1e-9) * (width + 26)
            if disc:
                draw.ellipse([*(q - size * 0.75), *(q + size * 0.75)], fill=colour(rng, ink))
            text(draw, rng, q - size / 2, str(k + 1), ink, size)
    for _ in range(rng.integers(0, 4)):                   # titles and captions, never the circuit's name
        words = " ".join(rng.choice(WORDS, rng.integers(1, 4)))
        text(draw, rng, rng.uniform(0, 1, 2) * [S * 0.7, S] - [0, 40], words, ink, rng.uniform(22, 70))

    img = cv2.resize(np.asarray(pil), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return img, p / 2, first / len(whole)


def job(args):
    circuit, split, k, stretch = args
    rng = np.random.default_rng([F1_2026.index(circuit), list(COUNTS).index(split), k])
    img, track, start = draw_map(circuit, rng, stretch)
    name = f"{split}/{circuit}/drawn_{k:03d}.jpg"
    Image.fromarray(img).save(OUT / name, quality=int(rng.integers(60, 96)))
    return {"photo": name, "circuit": circuit, "split": split, "stretch": stretch, "start": start,
            "track": track[::4].round(1).tolist()}


def main():
    for split in COUNTS:
        for circuit in F1_2026:
            (OUT / split / circuit).mkdir(parents=True, exist_ok=True)
    jobs = [(c, split, k, k >= whole) for c in F1_2026 for split, (whole, part) in COUNTS.items()
            for k in range(whole + part)]
    with Pool(6) as pool:
        index = pool.map(job, jobs, chunksize=20)
    (OUT / "drawn.json").write_text(json.dumps(index))
    print(f"{len(index)} maps in {OUT}")


if __name__ == "__main__":
    main()
