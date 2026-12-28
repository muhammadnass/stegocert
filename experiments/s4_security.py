"""How detectable are the stego images? Matched detectors, trained on this very embedder.

Detector 1: residual co-occurrence features (compact SRM style) + regularised linear classifier.
Detector 2: a small residual CNN with fixed high-pass filters.
Detection is judged on images neither detector has seen. Lossless (PNG) images: the worst case for the sender.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from stegocert import framing
from stegocert.codec import load_codec
from stegocert.config import DATA, IMAGE_SIZE, PSNR_DB, RESULTS, SEED

KV = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]]) / 12
HP = [np.pad([[0, 0, 0], [0, -1, 1], [0, 0, 0]], 1), np.pad([[0, 0, 0], [0, -1, 0], [0, 1, 0]], 1),
      np.pad([[0, 0, 0], [1, -2, 1], [0, 0, 0]], 1), np.pad([[0, 1, 0], [0, -2, 0], [0, 1, 0]], 1), KV]


def gray(x):
    return np.rint(np.asarray(x, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))


def srm(g, T=2):
    from scipy.ndimage import convolve
    f = []
    for k in HP:
        for q in (1, 2):
            r = np.clip(np.rint(convolve(g, k.astype(np.float32)) / q), -T, T).astype(int) + T
            b = 2 * T + 1
            for a in (r, r.T):
                code = a[:, :-2] * b * b + a[:, 1:-1] * b + a[:, 2:]
                h = np.bincount(code.ravel(), minlength=b**3) / code.size
                h = h.reshape(b, b, b)
                f.append(((h + h[::-1, ::-1, ::-1] + h.transpose(2, 1, 0) + h[::-1, ::-1, ::-1].transpose(2, 1, 0)) / 4).ravel())
    return np.concatenate(f)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("hp", torch.tensor(np.stack(HP)[:, None], dtype=torch.float32))
        c = [5, 24, 32, 48, 64]
        self.f = nn.Sequential(*[nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                                               nn.AvgPool2d(3, 2, 1)) for a, b in zip(c, c[1:])])
        self.o = nn.Linear(64, 1)

    def forward(self, x):
        return self.o(self.f(torch.nn.functional.conv2d(x, self.hp, padding=2).clamp(-5, 5)).mean((2, 3)))[:, 0]


def auc(cover, stego):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(cover)), np.ones(len(stego))]
    return float(roc_auc_score(y, np.r_[cover, stego]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--epochs", type=int, default=12)
    a = a.parse_args()
    s = np.load(DATA / "splits.npz")
    X = np.load(DATA / f"imagenet_{IMAGE_SIZE}.npy", mmap_mode="r")
    train, test = s["pool"][:400], s["pool"][400:]
    rng = np.random.default_rng(SEED)
    res = dict(n_train=len(train), n_test=len(test), rows=[])
    for name in ("neural", "qim"):
        for db in (PSNR_DB, 46.0, 50.0):
            codec = load_codec(name) if name == "neural" else type(load_codec("qim"))(db)
            codec.psnr_db = db
            C = X[np.r_[train, test]]
            St = np.stack([codec.embed(c, framing.encode(rng.bytes(16), f"d{i}")[0])[0] for i, c in enumerate(C)])
            n = len(train)
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            fc, fs = (np.stack([srm(gray(x)) for x in Z]) for Z in (C, St))
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=2000)).fit(
                np.r_[fc[:n], fs[:n]], np.r_[np.zeros(n), np.ones(n)])
            row = dict(codec=name, psnr_db=db, srm_auc=auc(clf.decision_function(fc[n:]), clf.decision_function(fs[n:])))
            torch.manual_seed(0)
            gc, gs = (torch.from_numpy(gray(Z))[:, None] for Z in (C, St))
            net = CNN()
            opt = torch.optim.AdamW(net.parameters(), 2e-3)
            for _ in range(a.epochs):
                net.train()
                for b in torch.randperm(n).split(16):      # cover and its own stego share a batch
                    u, v = rng.integers(0, IMAGE_SIZE - 128, 2)
                    z = torch.cat([gc[b], gs[b]])[..., u:u + 128, v:v + 128]
                    y = torch.cat([torch.zeros(len(b)), torch.ones(len(b))])
                    loss = nn.functional.binary_cross_entropy_with_logits(net(z), y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()
            with torch.inference_mode():
                pc, ps = (torch.cat([net(x) for x in z[n:].split(16)]).numpy() for z in (gc, gs))
            row["cnn_auc"] = auc(pc, ps)
            res["rows"].append(row)
            print(row, flush=True)
    json.dump(res, open(RESULTS / "security.json", "w"), indent=1)


if __name__ == "__main__":
    main()
