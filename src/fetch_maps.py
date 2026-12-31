"""Download the real circuit maps listed in data/maps/sources.csv from Wikimedia Commons.

The list was sorted by hand: free licence, right circuit, current layout or nearly so. None of them is
in the final exam (data/real).

Output: data/maps/train/<circuit>/real_<n>.jpg

Usage: python3 src/fetch_maps.py
"""
import csv
import io
import time

import requests
from PIL import Image

from config import DATA

OUT = DATA / "maps"
FILE = "https://commons.wikimedia.org/wiki/Special:FilePath/"


def download(name):
    """The file as an image, at most 960 pixels wide. Wikimedia asks fast visitors to wait."""
    for _ in range(8):
        r = requests.get(FILE + name, params={"width": 960}, timeout=30,
                         headers={"User-Agent": "circuit-map-fetcher/1.0 (educational, low volume)"})
        if r.status_code == 200:
            img = Image.open(io.BytesIO(r.content)).convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
        time.sleep(int(r.headers.get("Retry-After", 10)))
    raise RuntimeError(f"{name}: {r.status_code}")


def main():
    with open(OUT / "sources.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        path = OUT / row["photo"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            download(row["source"]).save(path, quality=92)
            print(path.name, row["source"], flush=True)
    print(f"{len(rows)} maps in {OUT}")


if __name__ == "__main__":
    main()
