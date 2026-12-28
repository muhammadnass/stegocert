"""Train the neural embedder on random crops with a differentiable channel.

Phase 1 learns to communicate at moderate strength (36-40 dB); phase 2 (--finetune)
continues from the saved weights at the fainter strengths used in the paper (39-44 dB).
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from stegocert.codec import Decoder, Encoder, training_channel
from stegocert.config import CELL, DATA, IMAGE_SIZE, MODELS, RESULTS, SEED
from stegocert.images import luminance


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, default=12000)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--crop", type=int, default=128)
    a.add_argument("--finetune", action="store_true")
    a = a.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    s = np.load(DATA / "splits.npz")
    im = [np.load(DATA / f"{n}_{IMAGE_SIZE}.npy", mmap_mode="r")[np.sort(s[f"codec_{n}"])] for n in ("imagenet", "bsds")]
    Y = torch.from_numpy(luminance(np.concatenate(im)))
    print(len(Y), "training images", flush=True)
    enc, dec = Encoder(), Decoder()
    par = [*enc.parameters(), *dec.parameters()]
    lr = 2e-3
    if a.finetune:
        w = torch.load(MODELS / "codec.pt", weights_only=True)
        enc.load_state_dict(w["enc"])
        dec.load_state_dict(w["dec"])
        lr, rng = 7e-4, np.random.default_rng(SEED + 1)
    opt = torch.optim.AdamW(par, lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, a.steps, pct_start=0.1)
    g, t0, log, run = a.crop // CELL, time.time(), [], 0.0
    for i in range(a.steps):
        o = rng.integers(0, IMAGE_SIZE - a.crop + 1, (a.batch, 2))
        y = torch.stack([Y[k, u:u + a.crop, v:v + a.crop] for k, (u, v) in zip(rng.integers(0, len(Y), a.batch), o)])[:, None]
        if rng.random() < 0.5:
            y = y.flip(-1)
        m = torch.randint(0, 2, (a.batch, 1, g, g)).float()
        first = not a.finetune and i < 0.05 * a.steps          # strong and lossless at first
        warm = not a.finetune and i < 0.15 * a.steps
        psnr = 30.0 if first else 34.0 if warm else float(rng.uniform(*((39, 44) if a.finetune else (36, 40))))
        z = (y + enc(y, m * 2 - 1, psnr)).clamp(0, 1)
        z = z + ((z * 255).round() / 255 - z).detach()
        logit = dec(z if first else training_channel(z, rng))
        loss = F.binary_cross_entropy_with_logits(logit, m)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        sch.step()
        ber = ((logit > 0) != (m > 0.5)).float().mean().item()
        run = ber if i == 0 else 0.98 * run + 0.02 * ber
        if (i + 1) % 500 == 0:
            log.append(dict(step=i + 1, loss=round(loss.item(), 4), raw_ber=round(run, 4), seconds=round(time.time() - t0)))
            print(log[-1], flush=True)
            torch.save(dict(enc=enc.state_dict(), dec=dec.state_dict()), MODELS / "codec.pt")
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / "training.json"
    out = json.load(open(f)) if a.finetune and f.exists() else {}
    out.update({"phase2" if a.finetune else "phase1": dict(steps=a.steps, log=log),
                "parameters": sum(p.numel() for p in par), "images": len(Y)})
    json.dump(out, open(f, "w"), indent=1)


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    main()
