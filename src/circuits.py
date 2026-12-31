"""GPS outline of a circuit, converted to metres."""
import json

import numpy as np
from pyproj import Transformer

from config import CIRCUITS

N_POINTS = 2000

# corrections of the GPS files, so that every outline starts at the start line, in race direction
START = {"mc-1929": 0.724, "gb-1948": 0.516}     # where the start line is, as a share of the lap
REVERSED = {"sg-2008"}


def lonlat(circuit) -> np.ndarray:
    """(N, 2) longitude and latitude of the outline, closed."""
    feature = json.loads((CIRCUITS / f"{circuit}.geojson").read_text())["features"][0]
    p = np.array(feature["geometry"]["coordinates"], float)[:, :2]
    p = p if np.allclose(p[0], p[-1]) else np.vstack([p, p[:1]])
    return p[::-1] if circuit in REVERSED else p


def outline(circuit, epsg=None) -> np.ndarray:
    """(N_POINTS, 2) points in metres, x east and y north, evenly spaced along the lap from the start line."""
    p = lonlat(circuit)
    lon, lat = p.mean(0)
    crs = f"EPSG:{epsg}" if epsg else f"+proj=aeqd +lat_0={lat} +lon_0={lon} +units=m"
    xy = np.column_stack(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(p[:, 0], p[:, 1]))
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    t = np.linspace(0, d[-1], N_POINTS, endpoint=False)
    xy = np.column_stack([np.interp(t, d, xy[:, 0]), np.interp(t, d, xy[:, 1])])
    return np.roll(xy, -round(START.get(circuit, 0) * N_POINTS), 0)
