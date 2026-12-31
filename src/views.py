"""Random views of a photo or a map: what the models are trained on.

A view can be turned in any direction, mirrored, tilted, framed in any shape, close or far, and show
the whole circuit or only a portion. Its light, colours and sharpness vary too. Views are drawn on
the fly, so the models hardly ever see the same one twice.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

SIZE = 256                       # side of the images given to the models
WHOLE, PORTION = 0.97, 0.88      # share of the lap in view: whole circuit above, portion below
# Portions: least share of the lap in view, and how many times closer than the whole circuit at most.
# Photos can be closer, thanks to the surroundings: a short piece of line could belong to any circuit.
PHOTO, MAP = (0.05, 6.5), (0.12, 5)
MAX_ZOOM = 3                     # a pixel of the photo covers at most 3 pixels of the view
LIGHT, FEW = 170, 0.05           # a drawing without background is light when few of its pixels are darker


def read(path) -> np.ndarray:
    """RGB image from a file, upright. Transparent parts become white, or dark behind a light drawing."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    if img.getextrema()[3][0] == 255:
        return np.asarray(img.convert("RGB"))
    grey, alpha = np.asarray(img.convert("L"), float), np.asarray(img)[..., 3]
    light = (grey[alpha > 128] < LIGHT).mean() < FEW
    return np.asarray(Image.alpha_composite(Image.new("RGBA", img.size, "#202020" if light else "white"), img)
                      .convert("RGB"))


def fit(img) -> np.ndarray:
    """Any image → SIZE×SIZE, without distortion: black bars fill the square."""
    f = SIZE / max(img.shape[:2])
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    out = np.zeros((SIZE, SIZE, 3), np.uint8)
    y, x = (SIZE - h) // 2, (SIZE - w) // 2
    out[y:y + h, x:x + w] = img[:SIZE, :SIZE]
    return out


def geometry(track, whole, rng, least, closer):
    """(3×3 matrix from the photo to the view, width and height of the view, which track points are in view)."""
    shape = np.exp(rng.uniform(-0.6, 0.6))                               # height / width
    w, h = (SIZE, round(SIZE * shape)) if shape < 1 else (round(SIZE / shape), SIZE)
    while True:
        a = rng.uniform(0, 2 * np.pi)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        if rng.random() < 0.5:
            turn = turn @ np.diag([-1, 1])
        p = track @ turn.T
        lo, hi = p.min(0), p.max(0)
        scale = np.min([w, h] / (hi - lo))                               # the whole track just fits
        if whole:
            scale *= rng.uniform(0.6, 0.97)
            room = np.array([w, h]) - (hi - lo) * scale
            shift = room * rng.uniform(0.15, 0.85, 2) - lo * scale
        else:
            scale = min(scale * np.exp(rng.uniform(np.log(1.3), np.log(closer))), MAX_ZOOM)
            shift = np.array([w, h]) * rng.uniform(0.3, 0.7, 2) - p[rng.integers(len(p))] * scale
        m = np.eye(3)
        m[:2] = np.column_stack([turn * scale, shift])
        if rng.random() < 0.5:                                           # seen at a slight angle
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            moved = corners + rng.uniform(-0.1, 0.1, (4, 2)) * [w, h]
            m = cv2.getPerspectiveTransform(corners, moved.astype(np.float32)) @ m
        q = np.column_stack([track, np.ones(len(track))]) @ m.T
        q = q[:, :2] / q[:, 2:]
        seen = ((q >= 0) & (q < [w, h])).all(1)
        if seen.mean() >= WHOLE if whole else least <= seen.mean() <= PORTION:
            return m, w, h, seen


def look(img, rng, any_colour):
    """Light, weather and image quality. any_colour: colours can change completely (maps)."""
    x = img.astype(np.float32) / 255
    if any_colour:
        if rng.random() < 0.3:
            x = x[..., rng.permutation(3)]
        if rng.random() < 0.15:
            x = 1 - x
    x = (x - 0.5) * rng.uniform(0.6, 1.4) + 0.5 + rng.uniform(-0.15, 0.15)      # contrast, brightness
    grey = x.mean(2, keepdims=True)
    x = grey + (x - grey) * (0 if rng.random() < 0.05 else rng.uniform(0.4, 1.6))    # saturation
    x = x * rng.uniform(0.85, 1.15, 3)                                          # tint
    if rng.random() < 0.25:                                                     # haze, thicker in places
        fog = cv2.resize(rng.uniform(0, 1, (4, 4)).astype(np.float32), x.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        fog = np.clip(fog, 0, 1)[..., None] * rng.uniform(0.1, 0.6)
        x = x * (1 - fog) + fog * rng.uniform(0.7, 1)
    x = np.clip(x, 0, 1) ** np.exp(rng.uniform(-0.4, 0.4))
    x = (x * 255).astype(np.uint8)
    if rng.random() < 0.4:                                                      # softer or sharper
        soft = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 2))
        x = soft if rng.random() < 0.6 else cv2.addWeighted(x, 2, soft, -1, 0)
    if rng.random() < 0.25:
        x = np.clip(x + rng.normal(0, rng.uniform(2, 12), x.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 90))])[1], 1)
    return x


def hide(img, rng):
    """Cover a few small areas, so that no single detail is enough to recognise the circuit."""
    h, w = img.shape[:2]
    for _ in range(rng.integers(0, 4)):
        a, b = (rng.uniform(0.05, 0.22, 2) * [w, h]).astype(int)
        x, y = rng.integers(0, w - a), rng.integers(0, h - b)
        img[y:y + b, x:x + a] = rng.integers(0, 256, 3)
    return img


def label(img, rng):
    """Place names and pins, as on online maps."""
    h, w = img.shape[:2]
    for _ in range(rng.integers(1, 7)):
        x, y = int(rng.integers(0, w)), int(rng.integers(8, h))
        if rng.random() < 0.3:
            cv2.circle(img, (x, y), int(rng.integers(3, 7)), rng.integers(0, 256, 3).tolist(), -1, cv2.LINE_AA)
            continue
        word = "".join(rng.choice(list("abcdefghiklmnoprstuv "), rng.integers(4, 14))).capitalize()
        size = rng.uniform(0.25, 0.45)
        for ink, thick in (((40, 40, 40), 2), ((255, 255, 255), 1)):
            cv2.putText(img, word, (x - 20, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, thick, cv2.LINE_AA)
    return img


def finish(view, rng, is_map):
    if not is_map and rng.random() < 0.25:
        view = label(view, rng)
    return fit(hide(look(view, rng, is_map), rng))


def random_view(img, track, whole, rng, is_map, least=None):
    """(SIZE×SIZE view of a photo or map, which track points are in view), given the pixels of the track.

    least: share of them that a portion shows at least, if not the usual one.
    """
    usual, closer = MAP if is_map else PHOTO
    m, w, h, seen = geometry(np.asarray(track, float), whole, rng, least or usual, closer)
    zoom = np.sqrt(abs(np.linalg.det(m[:2, :2])))
    if zoom < 0.6:                                                       # shrink first, or lines break up
        f = zoom / 0.6 * 0.999
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        m = m @ np.diag([1 / f, 1 / f, 1])
    if is_map:
        edge = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), 0).tolist()
        view = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=edge)
    else:
        view = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return finish(view, rng, is_map), seen


def close_up(img, track, rng):
    """(view of a photo that shows only a piece of the circuit, which track points are in view).

    It stays inside the photo: most of it, turned by quarter turns, mirrored or not.
    """
    size = np.array(img.shape[1::-1])
    side = (size * rng.uniform(0.8, 1, 2)).astype(int)
    x, y = rng.integers(0, size - side + 1)
    seen = ((track >= [x, y]) & (track < [x, y] + side)).all(1)
    view = np.rot90(img[y:y + side[1], x:x + side[0]], rng.integers(4))
    if rng.random() < 0.5:
        view = view[:, ::-1]
    f = SIZE / max(side)
    view = cv2.resize(view, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return finish(view, rng, False), seen
