"""Conformal certification of the recoverable payload.

A ladder of payloads k_1 < ... < k_K is indexed 1..K; index 0 means "refuse".
scores[i, j] estimates the chance of losing payload j+1 in image i and must be
non-decreasing in j. A threshold t gives the policy
        J_t(i) = largest j with scores[i, j-1] <= t   (0 if none).

marginal certificate   P(issued and lost) <= alpha                 [conformal risk control]
strict certificate     P(lost | issued) <= alpha, with confidence 1-delta over calibration
                                                                    [binomial tests + Holm]
Both use the envelope of the failures, so they cover the certified size and every smaller size
on the ladder. Messages of other lengths are padded to the next size on the ladder before embedding.
"""
from dataclasses import asdict, dataclass

import numpy as np

GRID = np.linspace(0.0, 1.0, 1001)     # fixed in advance, independent of the data


def policy(scores, t):
    return (np.asarray(scores) <= t).sum(-1)


def envelope(fail):
    """Failure at payload j or at any smaller one: makes the loss monotone."""
    return np.maximum.accumulate(np.asarray(fail), axis=-1)


def loss_at(fail, j):
    """Loss of issuing index j (0 = refuse, no loss)."""
    padded = np.concatenate([np.zeros((len(fail), 1), fail.dtype), fail], 1)
    return padded[np.arange(len(fail)), j]


@dataclass
class Certificate:
    kind: str
    alpha: float
    delta: float | None
    n: int
    threshold: float          # -1 means: refuse every image

    def index(self, scores):
        return policy(scores, self.threshold)

    def as_dict(self):
        return asdict(self)


def critical_scores(scores, fail):
    """Score of the first lost payload (infinity if none is lost): image i is lost exactly when t >= c_i."""
    f = np.asarray(fail).astype(bool)
    c = np.asarray(scores, float)[np.arange(len(f)), f.argmax(1)]
    return np.where(f.any(1), c, np.inf)


def calibrate_marginal(scores, fail, alpha):
    """Largest grid threshold t with (1 + number of calibration images lost at t) / (n + 1) <= alpha."""
    n = len(scores)
    lost = np.searchsorted(np.sort(critical_scores(scores, fail)), GRID, side="right")
    ok = (lost + 1) / (n + 1) <= alpha
    return Certificate("marginal", alpha, None, n, float(GRID[ok][-1]) if ok.any() else -1.0)


def candidate_thresholds(dev_scores, m=10):
    """Candidates for the strict certificate, chosen on development data only."""
    top = np.quantile(np.asarray(dev_scores)[:, 0], np.linspace(0.1, 1.0, 6))
    return np.unique(np.concatenate([top, np.linspace(0.02, 0.30, m)]).round(4))


def calibrate_strict(scores, fail, alpha, delta, candidates):
    from scipy.stats import binom
    fail, p, gain = envelope(fail), [], []
    for t in candidates:
        j = policy(scores, t)
        issued = j > 0
        k = int(loss_at(fail, j)[issued].sum())
        p.append(binom.cdf(k, issued.sum(), alpha) if issued.any() else 1.0)
        gain.append(j.mean())
    order, keep = np.argsort(p), []
    for rank, i in enumerate(order):                     # Holm step-down
        if p[i] > delta / (len(p) - rank):
            break
        keep.append(i)
    t = float(candidates[max(keep, key=lambda i: gain[i])]) if keep else -1.0
    return Certificate("strict", alpha, delta, len(scores), t)
