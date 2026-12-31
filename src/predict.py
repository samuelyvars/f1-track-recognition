"""Recognise images: satellite or 2D, whole circuit or portion, which circuit and which portion of it.

Usage: python3 src/predict.py image.png [other images…]
"""
import sys

import torch

from config import F1_2026, MODELS, NAMES
from model import KINDS, LAP, device, load, to_tensor
from views import fit, read

SURE = 0.7                       # below this score, the next candidates are shown too


def stretches(parts):
    """Parts of the lap in view → list of (start, end) in % of the lap, from the start line.

    A stretch that crosses the start line ends before it starts: (94, 8).
    """
    seen = parts > 0
    seen = seen | (seen.roll(1) & seen.roll(-1))                  # a single missing part is filled in
    if not seen.any():
        seen[parts.argmax()] = True
    starts = [i for i in range(LAP) if seen[i] and not seen[i - 1]]
    ends = [next(j for j in range(i + 1, i + LAP + 1) if not seen[j % LAP]) for i in starts]
    step = 100 // LAP
    return [(i * step, (j - 1) % LAP * step + step) for i, j in zip(starts, ends)]


class Recogniser:
    def __init__(self, folder=MODELS):
        self.dev = device()
        self.models = {kind: load(kind, self.dev, folder) for kind in KINDS}

    @torch.no_grad()
    def __call__(self, img) -> dict:
        """Both models look at the image; the one that recognises its kind of image answers."""
        x = to_tensor(fit(img))[None].to(self.dev)
        answers = {kind: [o[0].float().cpu() for o in model(x)] for kind, model in self.models.items()}
        kind = max(KINDS, key=lambda k: answers[k][2].item())
        scores, portion, _, parts = answers[kind]
        best = scores.softmax(0).topk(3)
        ranked = [F1_2026[i] for i in best.indices]
        return {"kind": kind, "circuit": ranked[0], "score": best.values[0].item(), "portion": portion.item() > 0,
                "stretches": stretches(parts[best.indices[0]]) if portion > 0 else [],
                "candidates": ranked[1:] if best.values[0] < SURE else []}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    recognise = Recogniser()
    for path in sys.argv[1:]:
        print(path)
        try:
            img = read(path)
        except OSError:
            print("Skipped    : missing or unreadable file (PNG, JPEG or WebP expected)\n")
            continue
        r = recognise(img)
        print("Image      :", "satellite" if r["kind"] == "satellite" else "2D")
        print("Framing    :", "portion" if r["portion"] else "whole circuit")
        print("Circuit    :", NAMES[r["circuit"]])
        if r["stretches"]:
            print("Portion    :", ", ".join(f"from {a} to {b} %" for a, b in r["stretches"]), "of the lap")
        if r["candidates"]:
            print("Candidates :", ", ".join(NAMES[c] for c in r["candidates"]))
        print()


if __name__ == "__main__":
    main()
