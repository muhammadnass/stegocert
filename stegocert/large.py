"""StegoCert for large photographs (longer side 2048 pixels).

The block-wise embedder is applied to the whole photograph, which gives about 35,000 cells instead
of 1,024. The coded message is spread over all of them and repeated as often as it fits.
The declared channel is a family: longer side reduced to 1280-2048 pixels, JPEG quality 70-95.
"""
import binascii
import io

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from . import framing
from .certify import policy
from .config import CELL, CRC_BITS
from .images import add_luminance, luminance

LONG, STEP, MIN_SHORT = 2048, 32, 1024
PAYLOADS = (32, 64, 128, 256, 512, 768, 1024, 1536, 2000)      # bytes
SEND_QUALITY = 95                                              # the stego photograph is saved as JPEG, 4:4:4
N_SURROGATE = 5
CHANNEL = dict(long=(1280, 2048), q=(70, 95), sharpen=0.3, again=0.3)
FEATURES = ("fill", "texture", "flat_share", "clipped_share", "gradient",
            "clean_snr", "snr_mean", "snr_min", "snr_sd", "low_quantile", "symbol_error", "sim_fail_share")
R = Image.Resampling


def canonical(im):
    """Longer side 2048, shorter side cropped to a multiple of 32 (so the receiver can infer it). None if too narrow."""
    im = im if isinstance(im, Image.Image) else Image.open(im)
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = LONG / max(w, h)
    short = int(min(w, h) * s + 1e-6) // STEP * STEP
    if s > 1 or short < MIN_SHORT:
        return None
    return np.asarray(ImageOps.fit(im, (LONG, short) if w >= h else (short, LONG), R.LANCZOS))


def original_size(w, h):
    """Canonical size of a received photograph, whatever the platform reduced it to."""
    short = min(LONG, max(STEP, round(min(w, h) * LONG / max(w, h) / STEP) * STEP))
    return (LONG, short) if w >= h else (short, LONG)


# ------------------------------------------------------------------ channel
def _jpeg(im, q, sub=2):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=int(q), subsampling=sub)
    b.seek(0)
    return Image.open(b).convert("RGB")


def _resize(im, size, kernel):
    if kernel == "plain":            # bilinear without antialiasing, as in some browsers
        return im.transform(size, Image.Transform.AFFINE, (im.width / size[0], 0, 0, 0, im.height / size[1], 0), R.BILINEAR)
    return im.resize(size, getattr(R, kernel))


def channel(im, rng, full):
    """full=True: the 'real' channel (unknown kernel, optional sharpening and second JPEG); False: the sender's simulation."""
    n = int(rng.integers(CHANNEL["long"][0], CHANNEL["long"][1] + 1))
    s = n / max(im.size)
    size = (round(im.width * s), round(im.height * s))
    kernel = rng.choice(["BOX", "BILINEAR", "HAMMING", "BICUBIC", "LANCZOS", "plain"]) if full else "BICUBIC"
    if n < max(im.size):
        im = _resize(im, size, str(kernel))
    if full and rng.random() < CHANNEL["sharpen"]:
        im = im.filter(ImageFilter.UnsharpMask(1.0, int(rng.integers(30, 80)), 2))
    im = _jpeg(im, rng.integers(CHANNEL["q"][0], CHANNEL["q"][1] + 1))
    if full and rng.random() < CHANNEL["again"]:
        im = _jpeg(im, rng.integers(75, 96))
    return im


# ------------------------------------------------------------------ embedding and framing
@torch.inference_mode()
def embed(codec, rgb, cells):
    y = torch.from_numpy(luminance(rgb))[None, None]
    m = torch.from_numpy(cells.reshape(1, 1, rgb.shape[0] // CELL, rgb.shape[1] // CELL))
    return add_luminance(rgb, codec.enc(y, m, codec.psnr_db)[0, 0].numpy())


@torch.inference_mode()
def extract(codec, im):
    size = original_size(*im.size)
    y = Image.fromarray(luminance(np.asarray(im.convert("RGB"))))
    if y.size != size:
        y = y.resize(size, R.BICUBIC)
    y = np.clip(np.asarray(y), 0, 1)
    return codec.dec(torch.from_numpy(y.copy())[None, None])[0, 0].reshape(-1).numpy()


def _layout(key, n):
    rng = np.random.default_rng(framing._seed(key, f"large-{n}"))
    return rng.permutation(n), rng.choice(np.array([-1, 1], np.float32), n)


def _frame(payload):
    return payload + binascii.crc_hqx(payload, 0xFFFF).to_bytes(CRC_BITS // 8, "big")


def encode(payload, key, n_cells):
    bits = np.unpackbits(np.frombuffer(framing._whiten(_frame(payload), key, len(payload)), np.uint8))
    perm, sign = _layout(key, n_cells)
    cells = np.empty(n_cells, np.float32)
    cells[perm] = np.resize(framing.conv_encode(bits), n_cells) * sign
    return cells


def combine(llr, perm, n_bytes):
    """Add the soft values of repeated symbols. llr: (B, cells), signs already removed."""
    n = framing.coded_length(n_bytes)
    x = np.atleast_2d(llr)[:, perm]
    full = x.shape[1] // n
    out = x[:, :full * n].reshape(len(x), full, n).sum(1)
    out[:, :x.shape[1] - full * n] += x[:, full * n:]
    return out


def decode(llr, key, n_bytes):
    perm, sign = _layout(key, len(llr))
    back = np.empty_like(llr)
    back[perm] = llr[perm] * sign
    body = framing._whiten(np.packbits(framing.viterbi(combine(back, perm, n_bytes))[0]).tobytes(), key, n_bytes)
    return body[:-2] if _frame(body[:-2]) == body else None


# ------------------------------------------------------------------ evidence
def image_features(rgb):
    y = luminance(rgb)
    h, w = y.shape
    sd = y.reshape(h // CELL, CELL, w // CELL, CELL).std((1, 3))
    return [sd.mean(), (sd < 0.01).mean(), ((y < 0.02) | (y > 0.98)).mean(),
            np.abs(np.diff(y, axis=0)).mean() + np.abs(np.diff(y, axis=1)).mean()]


def probe(codec, rgb, key, rng, n_true=0):
    """One pilot embedding with random symbols stands for every payload size.

    The code is linear and the embedded symbols are random signs whatever the message, so the
    decoder fails on a payload exactly when it fails on the all-zero codeword with the same reliabilities.
    Returns feats[payload, feature] and fail[true draw, payload].
    """
    n = rgb.shape[0] * rgb.shape[1] // CELL**2
    cells = rng.choice(np.array([-1, 1], np.float32), n)
    sent = _jpeg(Image.fromarray(embed(codec, rgb, cells)), SEND_QUALITY, 0)
    got = [sent] + [channel(sent, rng, False) for _ in range(N_SURROGATE)] + [channel(sent, rng, True) for _ in range(n_true)]
    z = np.stack([extract(codec, g) for g in got]) * cells
    perm, img = _layout(key, n)[0], image_features(rgb)
    feats, fail = np.zeros((len(PAYLOADS), len(FEATURES)), np.float32), np.zeros((n_true, len(PAYLOADS)), np.uint8)
    for j, b in enumerate(PAYLOADS):
        c = combine(z, perm, b)
        lost = framing.viterbi(c).any(1)
        snr = c.mean(1) / (c.std(1) + 1e-6)
        s = slice(1, 1 + N_SURROGATE)
        low = np.quantile(c[s], 0.05, axis=1) / (np.abs(c[s]).mean(1) + 1e-6)
        feats[j] = [framing.coded_length(b) / n, *img, snr[0], snr[s].mean(), snr[s].min(), snr[s].std(),
                    low.mean(), (c[s] <= 0).mean(), lost[s].mean()]
        fail[:, j] = lost[1 + N_SURROGATE:]
    return feats, fail


def send(codec, rgb, message, key):
    """The photograph to send, as JPEG bytes."""
    st = embed(codec, rgb, encode(message, key, rgb.shape[0] * rgb.shape[1] // CELL**2))
    b = io.BytesIO()
    Image.fromarray(st).save(b, "JPEG", quality=SEND_QUALITY, subsampling=0)
    return b.getvalue()


def certified_bytes(scores, threshold):
    return int((0, *PAYLOADS)[int(policy(scores, threshold))])
