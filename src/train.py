"""Train one model, satellite or 2d, from ImageNet weights.

The views change at every epoch. The model evaluated is a running average of the weights, steadier than
the last ones, and the version kept is the best one on the validation images. If training is cut, the
same command resumes at the last finished epoch.

Output: models/<kind>.pt and models/<kind>_log.json (models/<kind>_last.pt while training)

Usage: python3 src/train.py satellite
       python3 src/train.py 2d
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from config import MODELS
from dataset import UNKNOWN, Views
from model import KINDS, CircuitNet, device


def loader(kind, split, n, batch, workers, source=None):
    return DataLoader(Views(kind, split, n, source), batch, shuffle=split == "train", num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(), drop_last=split == "train")


def loss_of(out, circuit, portion, own, lap):
    """Circuit and framing only count for the images of the right kind, the parts of the lap for portions."""
    scores, is_portion, is_own, parts = out
    mine = own > 0
    cut = mine & (portion > 0) & (lap[:, 0] != UNKNOWN)
    parts = parts[torch.arange(len(circuit)), circuit]
    return (F.cross_entropy(scores[mine], circuit[mine], label_smoothing=0.1)
            + 0.5 * F.binary_cross_entropy_with_logits(is_portion[mine], portion[mine])
            + 0.5 * F.binary_cross_entropy_with_logits(is_own, own)
            + F.binary_cross_entropy_with_logits(parts[cut], lap[cut]))


@torch.no_grad()
def evaluate(model, batches, dev):
    """Share of right answers: circuit, whole or portion, satellite or 2D.

    place: for the portions whose circuit is found, overlap between the parts of the lap given and the
    true ones (1 = exactly the same).
    """
    model.eval()
    right = {"circuit": [], "circuit_whole": [], "circuit_portion": [], "framing": [], "kind": [], "place": []}
    for x, circuit, portion, own, lap in batches:
        scores, is_portion, is_own, parts = (o.float().cpu() for o in model(x.to(dev)))
        mine = own > 0
        ok = scores.argmax(1) == circuit
        right["circuit"].append(ok[mine])
        right["circuit_whole"].append(ok[mine & (portion == 0)])
        right["circuit_portion"].append(ok[mine & (portion == 1)])
        right["framing"].append(((is_portion > 0) == (portion > 0))[mine])
        right["kind"].append((is_own > 0) == mine)
        found = mine & (portion == 1) & ok
        given, true = parts[torch.arange(len(circuit)), circuit][found] > 0, lap[found] > 0
        right["place"].append((given & true).sum(1) / (given | true).sum(1).clamp(min=1))
    return {k: round(torch.cat(v).float().mean().nan_to_num().item(), 4) for k, v in right.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--views", type=int, default=24000, help="new views per epoch")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=MODELS)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    dev = device()
    train = loader(a.kind, "train", a.views, a.batch, a.workers)
    val = loader(a.kind, "val", min(1920, a.views), a.batch, a.workers)
    model = CircuitNet(imagenet=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.05)
    steps, warm = a.epochs * len(train), len(train)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 + 0.5 * math.cos(math.pi * min(1, max(0, s - warm) / max(1, steps - warm)))))

    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.998), use_buffers=True)
    log, best, last = [], -1, a.out / f"{a.kind}_last.pt"
    if last.exists():
        saved = torch.load(last, map_location=dev)
        for part, state in zip((model, average, opt, sched), saved["states"]):
            part.load_state_dict(state)
        log, best = saved["log"], saved["best"]
        print(f"resuming after epoch {len(log)}", flush=True)

    for epoch in range(len(log) + 1, a.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for x, *answers in train:
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                out = model(x.to(dev, non_blocking=True))
            loss = loss_of([o.float() for o in out], *(a.to(dev) for a in answers))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            average.update_parameters(model)
            total += loss.item()
        scores = evaluate(average.module, val, dev)
        mean = sum(scores[k] for k in ("circuit", "framing", "kind", "place")) / 4
        if mean >= best:
            best = mean
            torch.save(average.module.state_dict(), a.out / f"{a.kind}.pt")
        log.append({"epoch": epoch, "loss": round(total / len(train), 4), **scores, "kept": mean == best,
                    "seconds": round(time.time() - start)})
        (a.out / f"{a.kind}_log.json").write_text(json.dumps(log, indent=1))
        torch.save({"states": [part.state_dict() for part in (model, average, opt, sched)], "log": log,
                    "best": best}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        print(f"{epoch:3d}/{a.epochs}  loss {log[-1]['loss']:.3f}  circuit {scores['circuit']:.1%} "
              f"(whole {scores['circuit_whole']:.1%}, portion {scores['circuit_portion']:.1%})  "
              f"framing {scores['framing']:.1%}  kind {scores['kind']:.1%}  "
              f"place {scores['place']:.1%}  {log[-1]['seconds']} s"
              f"{'  kept' if mean == best else ''}", flush=True)
    last.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
