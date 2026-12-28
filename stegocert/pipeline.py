"""What the app and the command line call: certify, hide, reveal."""
import hashlib
import pickle
import time

import numpy as np

from . import framing
from .certify import calibrate_marginal, calibrate_strict, loss_at, policy, envelope
from .channels import ENVELOPE, KNOWN, PRESETS
from .codec import NeuralCodec
from .config import IMAGE_SIZE, MODELS, PAYLOADS
from .images import canonical, psnr, ssim
from .recoverability import IMAGE_FEATURES, probe

CHANNEL_LABELS = {**{c: PRESETS[c]["label"] for c in KNOWN}, ENVELOPE: "Any of the three (strongest)"}


class StegoCert:
    def __init__(self):
        path = MODELS / "certifier.pkl"
        if not path.exists():
            raise SystemExit("models/certifier.pkl is missing: run  bash run_all.sh  first.")
        self.codec = NeuralCodec()
        # created by experiments/s5_calibrate_tool.py on this computer; never load one from a stranger
        with open(path, "rb") as f:
            self.art = pickle.load(f)

    def certify(self, image, message, key, channel=ENVELOPE, alpha=0.10, kind="strict", fill=False):
        """Returns (certificate dict, stego image or None).

        fill=True (used by the platform test) hides a random message of exactly the certified size.
        """
        t0 = time.time()
        data = message.encode() if isinstance(message, str) else message
        if b"\0" in data:
            raise ValueError("The message may not contain NUL characters.")
        if not key:
            raise ValueError("A passphrase is required.")
        if channel not in CHANNEL_LABELS:
            raise ValueError(f"Unknown channel: {channel}")
        rgb = canonical(image)
        rung = next((i + 1 for i, n in enumerate(PAYLOADS) if len(data) <= n), None) if data else 0
        # Same image, message and passphrase -> same simulations. Otherwise a user could press
        # "certify" until it passes, which would void the guarantee.
        digest = hashlib.sha256(rgb.tobytes() + data + key.encode() + channel.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:16], "big"))

        def source(n):                       # the real message wherever it fits, random bytes elsewhere
            return data.ljust(n, b"\0") if data and len(data) <= n else rng.bytes(n)

        channels = KNOWN if channel == ENVELOPE else (channel,)
        r = probe(self.codec, rgb, source, key, rng, channels)
        f = r["feats"]
        if channel == ENVELOPE:
            k = 1 + len(IMAGE_FEATURES)
            f = np.concatenate([f[0, :, :k]] + [x[:, k:] for x in f], -1)
        else:
            f = f[0]
        art = self.art["targets"][channel]
        score = art["model"].score(f[None])
        delta = self.art["delta"]
        cert = (calibrate_marginal(art["scores"], art["fail"], alpha) if kind == "marginal"
                else calibrate_strict(art["scores"], art["fail"], alpha, delta, art["candidates"]))
        j = int(cert.index(score)[0])
        cal_j = policy(art["scores"], cert.threshold)
        crp = int((0, *PAYLOADS)[j])
        if fill:
            rung = j
        fits = bool(rung is not None and 0 < rung <= j)
        stego = r["stegos"][rung - 1] if fits else None
        out = dict(cert.as_dict(), channel=channel, channel_label=CHANNEL_LABELS[channel],
                   certified_recoverable_payload_bytes=crp, message_bytes=len(data), message_fits=fits,
                   payload_sizes=list(PAYLOADS), estimated_loss=[round(float(x), 4) for x in score[0]],
                   calibration_issue_rate=round(float((cal_j > 0).mean()), 3),
                   calibration_lost=int(loss_at(envelope(art["fail"]), cal_j).sum()),
                   image_size=IMAGE_SIZE, seconds=round(time.time() - t0, 2),
                   cover_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                   statement=statement(kind, alpha, delta, crp, CHANNEL_LABELS[channel]))
        if fill and fits:
            out["message_hex"] = r["messages"][rung - 1].hex()
        if fits:
            out.update(stego_sha256=hashlib.sha256(stego.tobytes()).hexdigest(),
                       psnr_db=round(psnr(rgb, stego), 2), ssim=round(ssim(rgb, stego), 4))
        return out, stego

    def reveal(self, image, key):
        """Tries every payload size; returns the message bytes, or None."""
        llr = self.codec.extract([np.asarray(image.convert("RGB"))])
        for n in PAYLOADS:
            m = framing.decode(llr, key, n)[0]
            if m is not None:
                return m.rstrip(b"\0")
        return None


def statement(kind, alpha, delta, crp, label):
    if crp == 0:
        return "Refused: no message size in this image meets the requested risk level."
    if kind == "marginal":
        return (f"Up to {crp} bytes certified. Over images like those used for calibration and the emulated "
                f"'{label}' channel, at most {alpha:.0%} of all attempts end in a certified message being lost.")
    return (f"Up to {crp} bytes certified. Over images like those used for calibration and the emulated "
            f"'{label}' channel, at most {alpha:.0%} of certified messages are lost "
            f"(this limit itself holds with {1 - delta:.0%} confidence).")
