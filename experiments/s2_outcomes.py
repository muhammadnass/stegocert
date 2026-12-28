"""Hide a fresh random message of every size in every image, send it, record what happened.

Everything after this step is fast and works from the saved outcome tables.
"""
import argparse
import time
from multiprocessing import get_context

import numpy as np

from stegocert.config import DATA, IMAGE_SIZE, RESULTS, SEED

_codec = None


def _init(name):
    global _codec
    import torch
    torch.set_num_threads(1)
    from stegocert.codec import load_codec
    _codec = load_codec(name)


def _one(job):
    from stegocert.channels import KNOWN, PRESETS
    from stegocert.images import psnr, ssim
    from stegocert.recoverability import probe
    dataset, idx, seed = job
    rgb = np.load(DATA / f"{dataset}_{IMAGE_SIZE}.npy", mmap_mode="r")[idx]
    rng = np.random.default_rng([SEED, seed, idx])
    r = probe(_codec, rgb, rng.bytes, f"key{seed}-{idx}", rng, KNOWN, truth=tuple(PRESETS))
    q = [(psnr(rgb, s), ssim(rgb, s)) for s in r["stegos"][::3]]
    return r["feats"], r["fail"], r["sims_ok"], np.mean(q, 0)


def run(codec, workers=2):
    s = np.load(DATA / "splits.npz")
    out = {}
    with get_context("spawn").Pool(workers, _init, (codec,)) as pool:
        for seed, (part, data) in enumerate((("predictor", "imagenet"), ("pool", "imagenet"), ("shift", "bsds"))):
            t = time.time()
            rows = pool.map(_one, [(data, int(i), seed) for i in s[part]], chunksize=5)
            for k, v in zip(("feats", "fail", "sims_ok", "quality"), zip(*rows)):
                out[f"{part}_{k}"] = np.stack(v)
            print(codec, part, len(rows), f"{time.time() - t:.0f}s", out[f"{part}_fail"].mean(0).round(2).tolist(), flush=True)
    np.savez_compressed(RESULTS / f"outcomes_{codec}.npz", **out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--codec", nargs="+", default=["neural", "qim"])
    a.add_argument("--workers", type=int, default=2)
    a = a.parse_args()
    for c in a.codec:
        run(c, a.workers)
