"""Image loading and luminance helpers."""
import numpy as np
from PIL import Image, ImageOps

from .config import IMAGE_SIZE


def canonical(im, size=IMAGE_SIZE):
    """Centre-crop to a square and resize to the canonical size (uint8 RGB)."""
    if not isinstance(im, Image.Image):
        im = Image.open(im)
    im = ImageOps.exif_transpose(im).convert("RGB")
    return np.asarray(ImageOps.fit(im, (size, size), Image.Resampling.LANCZOS))


def luminance(rgb):
    """BT.601 luminance as float32 in [0, 1]; works on (..., 3) uint8 arrays."""
    return (np.asarray(rgb, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0


def add_luminance(rgb, residual):
    """Add a luminance residual (in [0,1] units) equally to R, G and B."""
    out = np.asarray(rgb, np.float32) + 255.0 * residual[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a, b):
    """Mean SSIM on luminance (Gaussian window, sigma 1.5)."""
    from scipy.ndimage import gaussian_filter as g
    x, y = luminance(a).astype(np.float64), luminance(b).astype(np.float64)
    f = lambda z: g(z, 1.5, truncate=3.5)
    mx, my = f(x), f(y)
    vx, vy, cxy = f(x * x) - mx**2, f(y * y) - my**2, f(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    return float((((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))).mean())
