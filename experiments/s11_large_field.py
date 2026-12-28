"""Large photographs on a real platform.

    python -m experiments.s11_large_field prepare              certify the 150 reserved photographs, once each
    python -m experiments.s11_large_field score RECEIVED_DIR   decode what came back (loose files or ZIPs)
"""
import io
import json
import pickle
import sys

import numpy as np
from PIL import Image

from stegocert import large
from stegocert.codec import load_codec
from stegocert.config import DATA, MODELS, ROOT, SEED
from stegocert.images import luminance
from stegocert.realworld import _received

OUT = ROOT / "field_test" / "large" / "sent"
_state = None


def _load():
    global _state
    import torch
    torch.set_num_threads(1)
    _state = load_codec("neural"), pickle.load(open(MODELS / "certifier_large.pkl", "rb"))


def _one(job):
    k, i = job
    codec, art = _state
    rgb = np.asarray(Image.open(DATA / "large" / "images" / f"{i:04d}.png"))
    key, rng = f"large-field-{k}", np.random.default_rng([SEED, 93, i])
    feats, _ = large.probe(codec, rgb, key, rng)
    n = large.certified_bytes(art["model"].score(feats[None])[0], art["threshold"])
    item = dict(photo=i, key=key, bytes=n, issued=n > 0)
    if n:
        m = rng.bytes(n)
        item.update(file=f"big_{k:03d}.jpg", message_hex=m.hex(), size=[rgb.shape[1], rgb.shape[0]])
        (OUT / item["file"]).write_bytes(large.send(codec, rgb, m, key))
    return item


def prepare(workers=2):
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(enumerate(json.load(open(DATA / "large" / "split.json"))["field"]))
    with get_context("fork").Pool(workers, _load) as p:
        items = p.map(_one, jobs, chunksize=2)
    art = pickle.load(open(MODELS / "certifier_large.pkl", "rb"))
    json.dump(dict(kind="strict", alpha=art["alpha"], delta=art["delta"], threshold=art["threshold"], channel=large.CHANNEL, items=items),
              open(OUT.parent / "manifest.json", "w"), indent=1)
    b = [x["bytes"] for x in items if x["issued"]]
    print(f"issued {len(b)} of {len(items)}; bytes: mean {np.mean(b):.0f}, median {np.median(b):.0f}, sizes {dict(zip(*np.unique(b, return_counts=True)))}")


def score(received, sent=OUT):
    """received: a folder, or an iterable of images. Matches by content, because platforms rename files."""
    from scipy.stats import beta
    man = json.load(open(sent.parent / "manifest.json"))
    items = [x for x in man["items"] if x["issued"]]
    small = lambda im: luminance(np.asarray(im.convert("RGB").resize((32, 32), Image.Resampling.BOX))).ravel()
    ref, codec, seen = np.stack([small(Image.open(sent / x["file"])) for x in items]), load_codec("neural"), {}
    for im in (_received(received) if isinstance(received, (str, bytes)) or hasattr(received, "iterdir") else received):
        i = int(((ref - small(im)) ** 2).sum(1).argmin())
        x, llr = items[i], large.extract(codec, im)
        ok = large.original_size(*im.size) == tuple(x["size"])
        m = bytes.fromhex(x["message_hex"])
        err = float((np.sign(llr) != large.encode(m, x["key"], len(llr))).mean()) if ok else 1.0
        seen.setdefault(i, []).append(dict(ok=bool(ok and large.decode(llr, x["key"], x["bytes"]) == m), symbol_error=err,
                                           size=list(im.size), format=im.format))
    n, k = len(seen), sum(not v[0]["ok"] for v in seen.values())
    res = dict(photos=len(man["items"]), sent=len(items), files_received=sum(map(len, seen.values())), received=n, lost=k,
               ci95=[float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0],
               mean_bytes=float(np.mean([items[i]["bytes"] for i in seen])),
               symbol_error=float(np.mean([v[0]["symbol_error"] for v in seen.values()])),
               lost_files=[items[i]["file"] for i in sorted(seen) if not seen[i][0]["ok"]],
               not_received=[x["file"] for i, x in enumerate(items) if i not in seen],
               received_long_side=sorted({max(v[0]["size"]) for v in seen.values()}))
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        prepare()
    elif sys.argv[1:2] == ["score"] and len(sys.argv) == 3:
        r = score(__import__("pathlib").Path(sys.argv[2]))
        json.dump(r, open(OUT.parent / "field_result.json", "w"), indent=1)
        print(json.dumps(r, indent=1))
    else:
        sys.exit(__doc__)
