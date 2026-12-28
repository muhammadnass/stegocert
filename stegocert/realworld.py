"""Field check on a real platform: one upload per photo, then an exact confidence interval."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import framing
from .channels import ENVELOPE
from .images import canonical, luminance
from .pipeline import StegoCert

EXT = (".jpg", ".jpeg", ".png", ".webp")


def _files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXT)


def prepare(photos, out, alpha=0.10, kind="strict", channel=ENVELOPE):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sc, items = StegoCert(), []
    for i, p in enumerate(_files(photos)):
        key = f"field-{i}"
        cert, stego = sc.certify(p, "", key, channel, alpha, kind, fill=True)     # certified once, never retried
        if stego is None:
            items.append(dict(photo=p.name, issued=False))
            continue
        name = f"send_{i:03d}.png"
        Image.fromarray(stego).save(out / name)
        items.append(dict(photo=p.name, issued=True, file=name, key=key,
                          bytes=cert["certified_recoverable_payload_bytes"], message_hex=cert["message_hex"]))
    json.dump(dict(alpha=alpha, kind=kind, channel=channel, items=items), open(out / "manifest.json", "w"), indent=1)
    return sum(x["issued"] for x in items), len(items)


def _received(folder):
    """Every photo in the folder, including those still inside ZIP downloads."""
    for p in _files(folder):
        yield Image.open(p)
    for z in sorted(Path(folder).glob("*.zip")):
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.lower().endswith(EXT):
                    yield Image.open(io.BytesIO(f.read(n)))


def score(sent, received):
    """Match by image content (platforms rename files), decode, and report loss with a 95% exact interval."""
    from scipy.stats import beta
    sent = Path(sent)
    man = json.load(open(sent / "manifest.json"))
    small = lambda im: luminance(canonical(im, 32)).ravel()
    items = [x for x in man["items"] if x["issued"]]
    ref = np.stack([small(sent / x["file"]) for x in items])
    codec, seen, formats, errors = StegoCert().codec, {}, {}, []
    for im in _received(received):
        i = int(((ref - small(im)) ** 2).sum(1).argmin())
        x, message = items[i], bytes.fromhex(items[i]["message_hex"])
        kind = f"{im.format} {im.width}x{im.height}"
        formats[kind] = formats.get(kind, 0) + 1
        llr = codec.extract([np.asarray(im.convert("RGB"))])
        seen[i] = framing.decode(llr, x["key"], x["bytes"])[0] == message
        errors.append(float((np.sign(llr[0]) != framing.encode(message, x["key"])[0]).mean()))
    n, k = len(seen), sum(not v for v in seen.values())
    if not n:
        raise SystemExit("No photos found in " + str(received))
    res = dict(photos=len(man["items"]), sent=len(items), files_received=len(errors), received=n, lost=k, loss_rate=k / n,
               ci95=[float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0],
               mean_bytes=float(np.mean([items[i]["bytes"] for i in seen])), symbol_error=float(np.mean(errors)),
               symbol_error_max=max(errors), formats=formats, alpha=man["alpha"], kind=man["kind"], channel=man["channel"],
               lost_files=[items[i]["file"] for i, v in sorted(seen.items()) if not v])
    json.dump(res, open(sent / "field_result.json", "w"), indent=1)
    return res
