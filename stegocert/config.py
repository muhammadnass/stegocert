"""Every constant that shapes the method lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

IMAGE_SIZE = 256          # canonical side length, in pixels
CELL = 8                  # one coded symbol per CELL x CELL block
N_CELLS = (IMAGE_SIZE // CELL) ** 2
PSNR_DB = 42.0            # luminance embedding strength (fixed per image)
PAYLOADS = (4, 8, 12, 16, 20, 24, 32, 40, 48, 56)   # certifiable payloads, bytes
CRC_BITS = 16
N_SURROGATE = 5           # sender-side channel simulations per payload
SEED = 2026
