"""Final report: both models on images never used in training.

- test images: random views of the latest satellite photos, of sharp photos, of sharp
  close-ups and of the test maps;
- exam: the 45 real maps of data/real, as they are, through the complete program.

Output: models/results.json

Usage: python3 src/evaluate.py
"""
import argparse
import json
import os
from pathlib import Path

from config import DATA, MODELS
from model import device, load
from predict import Recogniser
from train import evaluate, loader
from views import read


def exam(folder):
    """Share of right answers on the real maps, and the maps whose circuit was missed."""
    recognise = Recogniser(folder)
    maps = sorted(p for p in (DATA / "real").iterdir() if p.suffix in (".png", ".webp"))
    answers = [recognise(read(p)) for p in maps]
    ok = [a["circuit"] == p.name.split("__")[0] for a, p in zip(answers, maps)]
    return {"maps": len(maps), "circuit": sum(ok), "framing": sum(not a["portion"] for a in answers),
            "kind": sum(a["kind"] == "2d" for a in answers), "missed": [p.name for p, good in zip(maps, ok) if not good]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", type=int, default=4800)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--models", type=Path, default=MODELS)
    a = ap.parse_args()
    dev = device()
    results = {}
    for name, kind, source in (("satellite", "satellite", "sentinel"), ("satellite_sharp", "satellite", "sharp"),
                               ("satellite_close", "satellite", "close"), ("2d", "2d", None)):
        test = loader(kind, "test", a.views, 128, a.workers, source)
        results[name] = evaluate(load(kind, dev, a.models), test, dev)
    del results["satellite_close"]["circuit_whole"]             # they never show the whole circuit
    results["exam"] = exam(a.models)
    (a.models / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
