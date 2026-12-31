"""Download sharp aerial and satellite photos of the circuits (1 to 3 m per pixel) from free sources.

Sentinel-2 photos are many but blurred (10 m per pixel). These ones are fewer and as sharp as the
photos of online maps, so that the model recognises both. They are listed in
data/satellite/sources.csv, with their licence:
- mapping agencies of Spain, France, the Netherlands, Austria, Wallonia, Italy, Hungary, Quebec, Japan,
  São Paulo and the United States;
- EarthView, the open dataset of Satellogic;
- Planet SkySat and KOMPSAT photos of Wikimedia Commons. These have no coordinates: the `placement`
  column gives the affine transform from Web Mercator metres to the photo, whose width counts as 1;
- fMoW, for non-commercial use, placed the same way: Monaco, and close-ups of a piece of three other
  circuits, only in the test split.

Output: data/satellite/<split>/<circuit>/sharp_<n>.jpg and data/satellite/sharp.json, which gives the
pixels of the track in every photo and whether it is a close-up.

Usage: python3 src/fetch_sharp.py
"""
import csv
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests
import truststore
from PIL import Image
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from circuits import lonlat, outline
from config import DATA

OUT = DATA / "satellite"
SIDE = 1600                      # pixels, about 3 m each
EMPTY = 0.05                     # rows and columns with a larger share without data are cut off
MERCATOR = 20037508.342789244
AGENT = {"User-Agent": "circuit-map-fetcher/1.0 (educational, low volume)"}

WMS = {"spain": "https://www.ign.es/wms/pnoa-historico",
       "italy": "http://wms.pcn.minambiente.it/ogc?map=/ms_ogc/WMS_v1.3/raster/ortofoto_colore_12.map",
       "quebec": "https://servicesmatriciels.mern.gouv.qc.ca/erdas-iws/ogc/wms/Imagerie_Continue",
       "france": "https://data.geopf.fr/wms-r/wms",
       "netherlands": "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0",
       "sao-paulo": "http://raster.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wms"}
TILES = {"hungary": "https://orto1.tile.openstreetmap.hu/{layer}/{z}/{x}/{y}.webp",
         "hungary-film": "https://e.tile.openstreetmap.hu/{layer}/{z}/{x}/{y}.jpg",
         "austria": "https://mapsneu.wien.gv.at/basemap/{layer}/normal/google3857/{z}/{y}/{x}.jpeg",
         "japan": "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.jpg",
         "usgs": "https://basemap.nationalmap.gov/arcgis/rest/services/{layer}/MapServer/tile/{z}/{y}/{x}"}
WALLONIA = "https://geoservices.wallonie.be/arcgis/rest/services/IMAGERIE/{layer}/MapServer/export"
NAIP = "https://planetarycomputer.microsoft.com/api/"
EARTHVIEW = "https://satellogic-earthview.s3.us-west-2.amazonaws.com/"
FMOW = "https://spacenet-dataset.s3.amazonaws.com/Hosted-Datasets/fmow/fmow-rgb/"
COMMONS = "https://commons.wikimedia.org/wiki/Special:FilePath/"

truststore.inject_into_ssl()     # certificates known to the system: Python's own list misses one


def get(url, **params):
    for _ in range(4):
        r = requests.get(url, params=params, headers=AGENT, timeout=60)
        if r.status_code == 200:
            return r
        time.sleep(int(r.headers.get("Retry-After", 5)))
    r.raise_for_status()
    raise RuntimeError(f"{url}: {r.status_code}")


def picture(reply):
    return Image.open(io.BytesIO(reply.content)).convert("RGB")


def frame(circuit):
    """(west, south, east, north) of a square around the track, in Web Mercator metres."""
    xy = outline(circuit, 3857)
    lo, hi = xy.min(0), xy.max(0)
    half = 0.85 * (hi - lo).max()
    return *((lo + hi) / 2 - half), *((lo + hi) / 2 + half)


def from_wms(service, layer, box):
    return np.asarray(picture(get(WMS[service], service="WMS", request="GetMap", version="1.3.0", layers=layer,
                                  styles="", crs="EPSG:3857", bbox=",".join(map(str, box)), width=SIDE,
                                  height=SIDE, format="image/jpeg")))


def from_wallonia(layer, box):
    return np.asarray(picture(get(WALLONIA.format(layer=layer), bbox=",".join(map(str, box)), bboxSR=3857,
                                  imageSR=3857, size=f"{SIDE},{SIDE}", format="jpg", f="image")))


def place(placement, xy):
    """Track in the photo, whose width counts as 1."""
    m = np.array(placement.split(), float).reshape(2, 3)
    return (xy - xy.mean(0)) @ m[:, :2].T + m[:, 2]


def crop(img, track):
    """(photo cropped around the track, track pixels), given the track in the photo, whose width counts as 1."""
    track = track * img.width
    lo, hi = track.min(0), track.max(0)
    margin = 0.35 * (hi - lo).max()
    x0, y0 = np.maximum(lo - margin, 0).astype(int)
    x1, y1 = np.minimum(hi + margin, img.size).astype(int)
    img = img.crop((x0, y0, x1, y1))
    f = min(1, SIDE / max(img.size))
    return np.asarray(img.resize((round(img.width * f), round(img.height * f)), Image.LANCZOS)), (track - [x0, y0]) * f


def from_tiles(service, layer, box, z=16):
    size = 2 * MERCATOR / 2 ** z
    x0, x1 = (int((x + MERCATOR) // size) for x in (box[0], box[2]))
    y0, y1 = (int((MERCATOR - y) // size) for y in (box[3], box[1]))
    img = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            tile = picture(get(TILES[service].format(layer=layer, z=z, x=x, y=y)))
            img.paste(tile, ((x - x0) * 256, (y - y0) * 256))
    edges = [((box[0] + MERCATOR) / size - x0) * 256, ((MERCATOR - box[3]) / size - y0) * 256,
             ((box[2] + MERCATOR) / size - x0) * 256, ((MERCATOR - box[1]) / size - y0) * 256]
    return np.asarray(img.resize((SIDE, SIDE), Image.LANCZOS, box=edges))


def mosaic(urls, box):
    """Georeferenced files → one image of the box."""
    res = (box[2] - box[0]) / SIDE
    place = dict(crs="EPSG:3857", transform=from_origin(box[0], box[3], res, res), width=SIDE, height=SIDE)

    def one(url):
        with rasterio.open(url) as src, WarpedVRT(src, **place, resampling=rasterio.enums.Resampling.average) as v:
            return v.read((1, 2, 3)).transpose(1, 2, 0)

    out = np.zeros((SIDE, SIDE, 3), np.uint16)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4"), ThreadPoolExecutor(6) as pool:
        for img in pool.map(one, urls):
            out = np.where(out.any(2, keepdims=True), out, img)
    return out


def expose(img):
    """Raw values → photo, with one exposure for all the tiles."""
    img = img.astype(np.float32)
    seen = img.any(2)
    dark, bright = np.percentile(img[seen], (0.5, 99.5))
    img = np.clip((img - dark) / (bright - dark), 0.004, 1) ** (1 / 1.5)
    return (img * seen[..., None] * 255).astype(np.uint8)


def trim(img, track):
    """Cut off the sides without data."""
    empty = ~img.any(2)
    while True:
        sides = empty[0].mean(), empty[-1].mean(), empty[:, 0].mean(), empty[:, -1].mean()
        k = int(np.argmax(sides))
        if sides[k] <= EMPTY:
            return img, track
        cut = [np.s_[1:], np.s_[:-1], np.s_[:, 1:], np.s_[:, :-1]][k]
        img, empty, track = img[cut], empty[cut], track - [k == 2, k == 0]


def from_naip(year, box):
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", *box)
    found = get(NAIP + "stac/v1/search", collections="naip", limit=50, datetime=f"{year}-01-01/{year}-12-31",
                bbox=f"{west},{south},{east},{north}").json()["features"]
    token = get(NAIP + "sas/v1/token/naip").json()["token"]
    return mosaic([f["assets"]["image"]["href"] + "?" + token for f in found], box).astype(np.uint8)


def earthview_tiles(circuit):
    """Tiles of 384 m around the circuit: day → list of files."""
    lon, lat = lonlat(circuit).mean(0)
    zone, south = int((lon + 180) // 6) + 1, lat < 0
    xy = outline(circuit, (32700 if south else 32600) + zone)
    margin = 0.35 * np.ptp(xy, axis=0).max()
    (x0, y0), (x1, y1) = xy.min(0) - margin, xy.max(0) + margin
    root = f"data/tif/zone={zone:02d}{'S' if south else 'N'}/region="

    def keys(prefix):
        found, token = [], {}
        while True:
            text = get(EARTHVIEW, **{"list-type": 2, "prefix": prefix}, **token).text
            found += re.findall(r"<Key>([^<]+_TOA\.tif)", text)
            more = re.search(r"<NextContinuationToken>([^<]+)", text)
            if not more:
                return found
            token = {"continuation-token": more[1]}

    days = {}
    with ThreadPoolExecutor(6) as pool:
        columns = range(int(x0 - 384) // 1000, int(x1) // 1000 + 1)
        for found in pool.map(lambda c: keys(f"{root}{c:03d}"), columns):
            for key in found:
                x, y, day = re.search(r"region=(\d+)_(\d+)/date=([\d-]+)", key).groups()
                if x0 - 384 < int(x) < x1 and y0 < int(y) < y1 + 384:
                    days.setdefault(day, []).append(EARTHVIEW + key)
    return days


def photo(row):
    """(photo, track pixels)."""
    circuit, service, layer = row["circuit"], row["service"], row["layer"]
    xy = outline(circuit, 3857)[::4]
    if service == "commons":
        time.sleep(2)                                     # Wikimedia asks for a slow pace
        track = place(row["placement"], xy)
        small = np.ptp(track, axis=0).max() < 0.25        # the track in a wide photo: more pixels needed
        return crop(picture(get(COMMONS + layer, width=3840 if small else 1920)), track)
    if service == "fmow":
        return crop(picture(get(FMOW + layer)), place(row["placement"], xy))
    box = frame(circuit)
    if service in WMS:
        img = from_wms(service, layer, box)
    elif service in TILES:
        img = from_tiles(service, layer, box)
    elif service == "wallonia":
        img = from_wallonia(layer, box)
    elif service == "naip":
        img = from_naip(layer, box)
    else:
        img = expose(mosaic(earthview_tiles(circuit)[layer], box))
    return trim(img, (xy - [box[0], box[3]]) * [1, -1] * SIDE / (box[2] - box[0]))


def main():
    with open(OUT / "sources.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    index = []
    for row in rows:
        img, track = photo(row)
        path = OUT / row["photo"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(path, quality=88)
        index.append({"photo": row["photo"], "circuit": row["circuit"], "split": row["photo"].split("/")[0],
                      "track": track.round(1).tolist(),
                      "close": bool(((track >= 0) & (track < img.shape[1::-1])).all(1).mean() < 0.5)})
        print(row["photo"], row["service"], row["layer"], flush=True)
    (OUT / "sharp.json").write_text(json.dumps(index))


if __name__ == "__main__":
    main()
