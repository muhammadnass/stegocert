"""Download two small public image sets and store 256x256 crops as compact arrays.

ImageNet samples: 1,000 images, one per class (research use). BSDS500: 500 photographs.
About 280 MB is downloaded and deleted again; about 300 MB of arrays stay on disk.
"""
import io
import sys
import urllib.request
import zipfile

import numpy as np

from stegocert.config import DATA, IMAGE_SIZE, SEED
from stegocert.images import canonical

SOURCES = {
    "imagenet": "https://codeload.github.com/EliSchwartz/imagenet-sample-images/zip/refs/heads/master",
    "bsds": "https://codeload.github.com/BIDS/BSDS500/zip/refs/heads/master",
}


def fetch(name, url):
    z = DATA / f"{name}.zip"
    if not z.exists():
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(url, z.with_suffix(".part"))
        z.with_suffix(".part").rename(z)
    return z


def main(keep=False):
    DATA.mkdir(exist_ok=True)
    arrays = {}
    for name, url in SOURCES.items():
        out = DATA / f"{name}_{IMAGE_SIZE}.npy"
        if not out.exists():
            z = fetch(name, url)
            with zipfile.ZipFile(z) as f:
                names = sorted(n for n in f.namelist() if n.lower().endswith((".jpg", ".jpeg"))
                               and (name == "imagenet" or "/data/images/" in n))
                arr = np.stack([canonical(io.BytesIO(f.read(n))) for n in names])
            # the BSDS archive repeats five photographs: keep one copy of each image
            first = {x.tobytes(): i for i, x in reversed(list(enumerate(arr)))}
            arr = arr[sorted(first.values())]
            np.save(out, arr)
            if not keep:
                z.unlink()
        arrays[name] = np.load(out, mmap_mode="r")
        print(name, arrays[name].shape)
    n, b = len(arrays["imagenet"]), len(arrays["bsds"])
    p, q = np.random.default_rng(SEED).permutation(n), np.random.default_rng(SEED + 1).permutation(b)
    np.savez(DATA / "splits.npz",
             codec_imagenet=p[:150], predictor=p[150:400], pool=p[400:],
             codec_bsds=q[:b - 200], shift=q[b - 200:])
    print("splits written")


if __name__ == "__main__":
    main("--keep" in sys.argv)
