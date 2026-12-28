"""Export the public images for the real-platform test.

All 200 BSDS500 photographs of the "shift" split are used: they took no part in training or
calibration, and none is left out, so the choice of images cannot favour the method.
Next:  python -m stegocert field-prepare field_test/photos field_test/sent
"""
import numpy as np
from PIL import Image

from stegocert.config import DATA, IMAGE_SIZE, ROOT


def main():
    out = ROOT / "field_test" / "photos"
    out.mkdir(parents=True, exist_ok=True)
    X, idx = np.load(DATA / f"bsds_{IMAGE_SIZE}.npy", mmap_mode="r"), np.load(DATA / "splits.npz")["shift"]
    for i in np.sort(idx):
        Image.fromarray(X[i]).save(out / f"bsds_{i:03d}.png")
    print(len(idx), "images written to", out)


if __name__ == "__main__":
    main()
