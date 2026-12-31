"""Download real satellite photos of each circuit: Sentinel-2 passes on many different days.

48 days per circuit, spread over the years so that seasons, light, haze and scattered clouds vary.
The latest days are kept for validation and test: the model never sees them in training.

Images: Copernicus Sentinel-2 L2A (free licence), read from the Earth Search catalogue.
Output: data/satellite/<split>/<circuit>/<date>.jpg (10 m per pixel, north up) and
data/satellite/index.json, which gives the pixels of the track in every photo.

Usage: python3 src/fetch_satellite.py [circuit…]
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests
from PIL import Image, ImageFilter
from rasterio.windows import Window

from circuits import lonlat, outline
from config import DATA, F1_2026

OUT = DATA / "satellite"
CATALOGUE = "https://earth-search.aws.element84.com/v1/search"
SPLITS = ["train"] * 40 + ["val"] * 4 + ["test"] * 4        # in date order
MAX_HIDDEN, MAX_TRACK_HIDDEN = 0.5, 0.2     # share of the photo and of the track under clouds or shadow
HIDDEN = (3, 8, 9, 10)           # Sentinel-2 scene classes: cloud shadow, clouds (3 kinds)
MIN_ALIKE = 0.1                  # likeness with the other photos of the circuit
FIRST_DAY, LAST_DAY = "2017-04-01", "2026-12-15"
# first day with a track to see, for the circuits built since
BUILT = {"sa-2021": "2021-12-01", "us-2022": "2022-05-01", "us-2023": "2023-11-01", "es-2026": "2026-02-15"}
SETTINGS = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")


def passes(circuit):
    """Every pass over the circuit, one entry per day and tile, in date order."""
    lon, lat = lonlat(circuit).mean(0)
    query = {"collections": ["sentinel-2-l2a"], "limit": 100,
             "intersects": {"type": "Point", "coordinates": [lon, lat]},
             "datetime": f"{BUILT.get(circuit, FIRST_DAY)}T00:00:00Z/{LAST_DAY}T00:00:00Z",
             "query": {"eo:cloud_cover": {"lt": 80}}}
    found = {}
    while query:
        reply = requests.post(CATALOGUE, json=query, timeout=60)
        reply.raise_for_status()
        page = reply.json()
        for f in page["features"]:
            found[f["properties"]["datetime"][:10], f["id"].split("_")[1]] = f
        query = next((k["body"] for k in page["links"] if k["rel"] == "next"), None)
    return [(day, found[day, tile]) for day, tile in sorted(found)]


def window(src, xy):
    """Square around the track, wide enough to turn a view of the whole circuit in any direction."""
    lo, hi = xy.min(0), xy.max(0)
    extent = (hi - lo).max()
    half = max(1.1 * extent, extent / 2 + 1500)
    x, y = (lo + hi) / 2
    col, row = ~src.transform * (x - half, y + half)
    side = round(2 * half / src.res[0])
    return Window(round(col), round(row), side, side)


def pixels(src, w, xy):
    """Positions of map points in a window of an image, in pixels."""
    cols, rows = ~src.transform * (xy[:, 0], xy[:, 1])
    return np.column_stack([cols - w.col_off, rows - w.row_off])


def photo(circuit, item):
    """(photo, track pixels), or None when clouds or the edge of the pass hide the circuit."""
    with rasterio.Env(**SETTINGS):
        with rasterio.open(item["assets"]["scl"]["href"]) as src:
            xy = outline(circuit, src.crs.to_epsg())
            w = window(src, xy)
            classes = src.read(1, window=w, boundless=True, fill_value=0)
            cols, rows = pixels(src, w, xy).astype(int).T
        hidden = np.isin(classes, HIDDEN)
        if (classes == 0).any() or hidden.mean() > MAX_HIDDEN or hidden[rows, cols].mean() > MAX_TRACK_HIDDEN:
            return None
        bands = []
        for colour in ("red", "green", "blue"):
            with rasterio.open(item["assets"][colour]["href"]) as src:
                w = window(src, xy)
                bands.append(src.read(1, window=w).astype(np.float32))
                track = pixels(src, w, xy)
    img = np.dstack(bands)
    # exposure set on the ground, not on the clouds: neither snow nor desert is burnt out
    clear = ~np.asarray(Image.fromarray(hidden).resize(img.shape[1::-1], Image.NEAREST))
    dark, bright = np.percentile(img[clear], (0.5, 99.5))
    img = np.clip((img - dark) / (bright - dark), 0, 1) ** (1 / 1.5)
    return (img * 255).astype(np.uint8), track


def details(name):
    """Small-scale relief of a photo, whatever its light."""
    img = Image.open(OUT / name).convert("L").resize((400, 400), Image.BOX)
    x = np.asarray(img, float) - np.asarray(img.filter(ImageFilter.GaussianBlur(5)), float)
    return np.clip(x / (np.abs(x).mean() + 1e-6), -3, 3).ravel()


def drop_clouds(entries):
    """Remove the photos that look like none of the others: clouds taken for snow or ground."""
    every = np.array([details(e["photo"]) for e in entries])
    usual = np.median(every, 0)
    alike = every @ usual / (np.linalg.norm(every, axis=1) * np.linalg.norm(usual))
    for e, a in zip(entries, alike):
        if a < MIN_ALIKE:
            (OUT / e["photo"]).unlink()
    return [e for e, a in zip(entries, alike) if a >= MIN_ALIKE]


def fetch(circuit):
    """One photo per time slot: the first pass of the slot that shows the circuit."""
    for split in set(SPLITS):
        (OUT / split / circuit).mkdir(parents=True, exist_ok=True)
    found, n = passes(circuit), len(SPLITS)
    slots = [found[i * len(found) // n:(i + 1) * len(found) // n] for i in range(n)]

    def first_clear(slot):
        return next(((day, *p) for day, item in slot if (p := photo(circuit, item))), None)

    entries = []
    with ThreadPoolExecutor(8) as pool:
        for split, clear in zip(SPLITS, pool.map(first_clear, slots)):
            if clear and not any(e["photo"].endswith(f"{clear[0]}.jpg") for e in entries):
                day, img, track = clear
                name = f"{split}/{circuit}/{day}.jpg"
                Image.fromarray(img).save(OUT / name, quality=92)
                entries.append({"photo": name, "circuit": circuit, "split": split,
                                "track": track[::4].round(1).tolist()})
    return drop_clouds(entries)


def main():
    path = OUT / "index.json"
    index = json.loads(path.read_text()) if path.exists() else []
    circuits = sys.argv[1:] or F1_2026
    with ThreadPoolExecutor(4) as pool:
        for circuit, new in zip(circuits, pool.map(fetch, circuits)):
            index = [e for e in index if e["circuit"] != circuit] + new
            path.write_text(json.dumps(index))
            print(circuit, {s: sum(e["split"] == s for e in new) for s in ("train", "val", "test")}, flush=True)


if __name__ == "__main__":
    main()
