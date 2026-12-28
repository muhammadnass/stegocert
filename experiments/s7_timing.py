"""Seconds per certificate on this computer."""
import json
import platform
import resource

import numpy as np
from PIL import Image

from stegocert.config import DATA, IMAGE_SIZE, MODELS, RESULTS
from stegocert.pipeline import StegoCert


def main():
    sc = StegoCert()
    X, idx = np.load(DATA / f"bsds_{IMAGE_SIZE}.npy", mmap_mode="r"), np.load(DATA / "splits.npz")["shift"][:20]
    t = {c: [sc.certify(Image.fromarray(X[i]), "hello", "k", c)[0]["seconds"] for i in idx] for c in ("messenger", "envelope")}
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    out = dict(cpu=cpu, cores=__import__("os").cpu_count(), peak_memory_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
               model_mb=round((MODELS / "codec.pt").stat().st_size / 1e6, 1), **{k: float(np.median(v)) for k, v in t.items()})
    json.dump(out, open(RESULTS / "timing.json", "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
