"""The AI embedder: a small block-wise encoder/decoder that trains and runs on a CPU."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CELL, IMAGE_SIZE, MODELS, N_CELLS, PSNR_DB
from .images import add_luminance, luminance


class _Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x + self.f(x)


class Encoder(nn.Module):
    """(luminance, +/-1 symbol map) -> residual with an exactly fixed RMS."""

    def __init__(self, c=96, depth=3):
        super().__init__()
        self.inp = nn.Conv2d(CELL**2 + 1, c, 1)
        self.body = nn.Sequential(*[_Block(c) for _ in range(depth)])
        self.out = nn.Conv2d(c, CELL**2, 1)

    def forward(self, y, m, psnr_db):
        h = self.inp(torch.cat([F.pixel_unshuffle(y, CELL) * 2 - 1, m], 1))
        r = F.pixel_shuffle(self.out(self.body(h)), CELL)
        target = 10 ** (-psnr_db / 20)
        for _ in range(2):   # clip outliers, then restore the power
            r = r * target / r.pow(2).mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
            r = r.clamp(-4 * target, 4 * target)
        return r


class Decoder(nn.Module):
    def __init__(self, c=128, depth=4):
        super().__init__()
        self.inp = nn.Conv2d(CELL**2, c, 1)
        self.body = nn.Sequential(*[_Block(c) for _ in range(depth)])
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, y):
        return self.out(self.body(self.inp(F.pixel_unshuffle(y, CELL) * 2 - 1)))


# ---------------------------------------------------------------- training noise
_Q = torch.tensor([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,
                   14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,
                   49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99.]).view(1, 64, 1, 1)


def _dct_matrix():
    k = torch.arange(8.)
    d = torch.cos((2 * k[None] + 1) * k[:, None] * torch.pi / 16) * 0.5
    d[0] /= 2 ** 0.5
    return torch.einsum("ui,vj->uvij", d, d).reshape(64, 64)


_D = _dct_matrix()


def _ste_round(x):
    return x + (x.round() - x).detach()


def diff_jpeg(y, q):
    """Luminance JPEG with a straight-through rounding gradient. q: (B,) quality."""
    scale = torch.where(q < 50, 5000 / q, 200 - 2 * q).view(-1, 1, 1, 1)
    table = ((_Q * scale + 50) / 100).floor().clamp(1, 255)
    ph, pw = (-y.shape[-2]) % 8, (-y.shape[-1]) % 8
    z = F.pad(y, (0, pw, 0, ph), mode="replicate")
    c = torch.einsum("ab,nbhw->nahw", _D, F.pixel_unshuffle(z, 8) * 255 - 128)
    c = _ste_round(c / table) * table
    z = F.pixel_shuffle((torch.einsum("ba,nbhw->nahw", _D, c) + 128) / 255, 8)
    return z[..., :y.shape[-2], :y.shape[-1]].clamp(0, 1)


def training_channel(y, rng):
    n = y.shape[-1]
    if rng.random() < 0.6:
        m = int(round(n * rng.uniform(0.55, 1.0)))
        mode = str(rng.choice(["bilinear", "bicubic", "area"]))
        kw = {} if mode == "area" else dict(align_corners=False, antialias=True)
        y = F.interpolate(y, size=(m, m), mode=mode, **kw).clamp(0, 1)
    if rng.random() < 0.2:
        y = (y + 0.6 * (y - F.avg_pool2d(F.pad(y, (1,) * 4, mode="replicate"), 3, 1))).clamp(0, 1)
    if rng.random() < 0.9:
        y = diff_jpeg(y, torch.tensor(rng.uniform(45, 95, y.shape[0]), dtype=torch.float32))
    if y.shape[-1] != n:
        y = F.interpolate(y, size=(n, n), mode="bicubic", align_corners=False).clamp(0, 1)
    return y


# ---------------------------------------------------------------- run-time wrapper
class NeuralCodec:
    name = "neural"

    def __init__(self, path=None, psnr_db=PSNR_DB):
        state = torch.load(path or MODELS / "codec.pt", map_location="cpu", weights_only=True)
        self.enc, self.dec = Encoder(), Decoder()
        self.enc.load_state_dict(state["enc"])
        self.dec.load_state_dict(state["dec"])
        self.enc.eval()
        self.dec.eval()
        self.psnr_db = psnr_db

    @torch.inference_mode()
    def embed(self, rgb, cells):
        """rgb: (H,W,3) uint8. cells: (B, N_CELLS). Returns (B,H,W,3) uint8."""
        cells = np.atleast_2d(cells)
        g = IMAGE_SIZE // CELL
        y = torch.from_numpy(luminance(rgb))[None, None].expand(len(cells), -1, -1, -1)
        r = self.enc(y, torch.from_numpy(cells.reshape(-1, 1, g, g)), self.psnr_db)[:, 0].numpy()
        return np.stack([add_luminance(rgb, x) for x in r])

    @torch.inference_mode()
    def extract(self, images):
        """List of received RGB arrays (any size) -> (B, N_CELLS) soft symbol values."""
        return self.dec(torch.from_numpy(_received(images))[:, None])[:, 0].reshape(-1, N_CELLS).numpy()


def _received(images):
    from PIL import Image
    out = []
    for a in images:
        y = luminance(a)
        if y.shape != (IMAGE_SIZE, IMAGE_SIZE):
            y = np.asarray(Image.fromarray(y).resize((IMAGE_SIZE,) * 2, Image.Resampling.BICUBIC))
        out.append(np.clip(y, 0, 1))
    return np.stack(out).astype(np.float32)


class QIMCodec:
    """Classical comparator: spread quantisation-index modulation of low DCT coefficients."""
    name = "qim"
    _POS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]

    def __init__(self, psnr_db=PSNR_DB):
        from scipy.fft import dctn
        # dither-QIM error is uniform on [-step/2, step/2], so its variance is step^2/12
        n = len(self._POS)
        self.step = 10 ** (-psnr_db / 20) * CELL * np.sqrt(12.0 / n)
        d = np.stack([dctn(np.eye(64)[i].reshape(8, 8), norm="ortho").ravel() for i in range(64)], 1)
        self.B = d[[u * 8 + v for u, v in self._POS]].astype(np.float32)   # (n, 64)

    @staticmethod
    def _cells(y):
        g = IMAGE_SIZE // CELL
        return y.reshape(-1, g, 8, g, 8).transpose(0, 1, 3, 2, 4).reshape(len(y), -1, 64)

    def embed(self, rgb, cells):
        cells = np.atleast_2d(cells)
        c = self._cells(luminance(rgb)[None])[0] @ self.B.T
        off = np.where(cells > 0, 0.0, self.step / 2)[..., None]
        delta = (np.rint((c - off) / self.step) * self.step + off - c) @ self.B
        g = IMAGE_SIZE // CELL
        r = delta.reshape(-1, g, g, 8, 8).transpose(0, 1, 3, 2, 4).reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
        return np.stack([add_luminance(rgb, x) for x in r.astype(np.float32)])

    def extract(self, images):
        c = self._cells(_received(images)) @ self.B.T
        return (4 * np.cos(2 * np.pi * c / self.step)).mean(-1).astype(np.float32)


def load_codec(name="neural"):
    return NeuralCodec() if name == "neural" else QIMCodec()
