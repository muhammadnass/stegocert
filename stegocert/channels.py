"""Lossy channels.

`transmit` is the "real" channel used to score outcomes: random parameters, random
resampling kernel, optional sharpening and recompression. `surrogate` is what the
sender can simulate: the same parameter ranges but a simplified pipeline. The two
differ on purpose, because a sender never knows a platform's exact processing.

These presets EMULATE typical processing. They are not measurements of any platform.
"""
import io

import numpy as np
from PIL import Image, ImageFilter

R = Image.Resampling
PRESETS = {
    "jpeg":      dict(scale=(1.0, 1.0),  q=(75, 95), sharpen=0.0, again=0.0, noise=0.0,
                      label="Light recompression"),
    "messenger": dict(scale=(0.60, 0.90), q=(50, 80), sharpen=0.0, again=0.0, noise=0.0,
                      label="Messaging-style (downscale + JPEG)"),
    "social":    dict(scale=(0.75, 1.0), q=(60, 85), sharpen=0.5, again=0.3, noise=0.0,
                      label="Social-style (resize, sharpen, JPEG)"),
    "repost":    dict(scale=(0.55, 0.85), q=(40, 65), sharpen=0.5, again=1.0, noise=2.0,
                      label="Repeated reposting (held-out stress test)"),
}
KNOWN = ("jpeg", "messenger", "social")   # channels a certificate may be issued for
ENVELOPE = "envelope"                     # certificate that must hold on all KNOWN channels


def _jpeg(im, q, sub):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(q), subsampling=sub)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _run(rgb, p, rng, full):
    im = Image.fromarray(rgb)
    s = rng.uniform(*p["scale"])
    if s < 0.999:
        n = max(16, round(im.width * s))
        kernel = rng.choice([R.BILINEAR, R.BICUBIC, R.LANCZOS, R.BOX]) if full else R.BICUBIC
        im = im.resize((n, n), R(int(kernel)))
    if full and rng.random() < p["sharpen"]:
        im = im.filter(ImageFilter.UnsharpMask(1.0, int(rng.integers(30, 80)), 2))
    if full and p["noise"]:
        a = np.asarray(im, np.float32)
        im = Image.fromarray(np.clip(a + rng.normal(0, p["noise"], a.shape), 0, 255).astype(np.uint8))
    im = _jpeg(im, rng.integers(p["q"][0], p["q"][1] + 1), 2)
    if full and rng.random() < p["again"]:
        im = _jpeg(im, rng.integers(70, 91), 2)
    return np.asarray(im)


def transmit(rgb, channel, rng):
    return _run(rgb, PRESETS[channel], rng, True)


def surrogate(rgb, channel, rng):
    return _run(rgb, PRESETS[channel], rng, False)
