"""Large photographs: fix the split, then record evidence and outcomes for the predictor and pool images.

Photographs come from the wallpaper packages of the Ubuntu archive (listed in data/large/photos.json).
They were screened by eye for real photographs before any result existed.
"""
import argparse
import json
import time
from multiprocessing import get_context

import numpy as np
from PIL import Image

from stegocert.config import DATA, RESULTS, SEED

D = DATA / "large"
SPLIT = dict(predictor=130, field=150)           # the rest is the calibration and evaluation pool
_codec = None


def split():
    ids = sorted(p["id"] for p in json.load(open(D / "photos.json")))
    order = [int(i) for i in np.random.default_rng([SEED, 90]).permutation(ids)]
    a, b = SPLIT["predictor"], SPLIT["predictor"] + SPLIT["field"]
    return dict(predictor=order[:a], field=order[a:b], pool=order[b:])


def _init():
    global _codec
    import torch
    torch.set_num_threads(1)
    from stegocert.codec import load_codec
    _codec = load_codec("neural")


def _one(i):
    from stegocert import large
    rgb = np.asarray(Image.open(D / "images" / f"{i:04d}.png"))
    return large.probe(_codec, rgb, f"large-{i}", np.random.default_rng([SEED, 91, i]), n_true=1)


def main(workers, init=_init):
    s, out = split(), {}
    json.dump(s, open(D / "split.json", "w"))
    with get_context("fork").Pool(workers, init) as pool:
        for part in ("predictor", "pool"):
            t, rows = time.time(), []
            for k, r in enumerate(pool.imap(_one, s[part])):
                rows.append(r)
                if k % 50 == 49:
                    print(part, k + 1, f"{time.time() - t:.0f}s", flush=True)
            out[f"{part}_feats"], out[f"{part}_fail"] = (np.stack(v) for v in zip(*rows))
            out[f"{part}_fail"] = out[f"{part}_fail"][:, 0]
            print(part, len(rows), "lost by size", out[f"{part}_fail"].sum(0).tolist(), flush=True)
    np.savez_compressed(RESULTS / "outcomes_large.npz", **out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=2)
    main(a.parse_args().workers)
