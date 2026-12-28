"""Sender-side evidence about recoverability, and the model that turns it into a score."""
import warnings

import numpy as np

from . import framing
from .channels import KNOWN, surrogate, transmit
from .config import N_CELLS, N_SURROGATE, PAYLOADS
from .images import luminance

IMAGE_FEATURES = ("texture", "flat_share", "clipped_share", "gradient")
SIM_FEATURES = ("clean_snr", "snr_mean", "snr_min", "snr_sd", "low_quantile", "symbol_error", "sim_fail_share")


def image_features(rgb):
    y = luminance(rgb)
    cells = y.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    sd = cells.std(1)
    return np.array([sd.mean(), (sd < 0.01).mean(), ((y < 0.02) | (y > 0.98)).mean(),
                     np.abs(np.diff(y, axis=0)).mean() + np.abs(np.diff(y, axis=1)).mean()], np.float32)


def _evidence(llr, key, n_bytes, code):
    """Per received copy: effective SNR, low quantile and error share of the coded symbols."""
    z = framing.combine(llr, key, n_bytes) * code
    return z.mean(1) / (z.std(1) + 1e-6), np.quantile(z, 0.05, axis=1) / (np.abs(z).mean(1) + 1e-6), (z <= 0).mean(1)


def probe(codec, rgb, payload_source, key, rng, channels=KNOWN, payloads=PAYLOADS, truth=()):
    """Embed one message per payload size and simulate the channels.

    payload_source(n) -> n bytes to hide. An image meets one channel realisation, so every
    payload size is sent through the same one (same random seed). Returns
      feats[channel, payload, feature], and fail[true channel, payload] when `truth` is given.
    """
    img = image_features(rgb)
    feats = np.zeros((len(channels), len(payloads), 1 + len(IMAGE_FEATURES) + len(SIM_FEATURES)), np.float32)
    fail = np.zeros((len(truth), len(payloads)), np.uint8)
    sims_ok = np.zeros((len(channels), len(payloads)), np.uint8)
    messages = [payload_source(n) for n in payloads]
    enc = [framing.encode(m, key) for m in messages]
    stegos = codec.embed(rgb, np.stack([e[0] for e in enc]))
    sim_seeds, true_seeds = (rng.integers(0, 2**63, k) for k in ((len(channels), N_SURROGATE), len(truth)))
    gen = np.random.default_rng
    for j, (n, m, (_, code), st) in enumerate(zip(payloads, messages, enc, stegos)):
        received = [st] + [surrogate(st, c, gen(z)) for c, zs in zip(channels, sim_seeds) for z in zs]
        received += [transmit(st, c, gen(z)) for c, z in zip(truth, true_seeds)]
        llr = codec.extract(received)
        ok = np.array([d == m for d in framing.decode(llr, key, n)])
        snr, low, err = _evidence(llr[: 1 + len(channels) * N_SURROGATE], key, n, code)
        for i in range(len(channels)):
            s = slice(1 + i * N_SURROGATE, 1 + (i + 1) * N_SURROGATE)
            feats[i, j] = [framing.coded_length(n) / N_CELLS, *img, snr[0], snr[s].mean(), snr[s].min(),
                           snr[s].std(), low[s].mean(), err[s].mean(), 1 - ok[s].mean()]
            sims_ok[i, j] = ok[s].all() and ok[0]
        if len(truth):
            fail[:, j] = ~ok[-len(truth):]
    return dict(feats=feats, fail=fail, sims_ok=sims_ok, stegos=stegos, messages=messages)


class Recoverability:
    """Estimate of P(message lost): mean of a logistic model and extremely randomised trees.

    The family was chosen by cross-validation on the development images only.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def _x(self, f):
        """f: (images, payloads, features) -> 2-D design matrix."""
        x = f.reshape(-1, f.shape[-1]).astype(float)
        return x if self.columns is None else x[:, self.columns]

    def fit(self, feats, fail):
        from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.model, self.floor = None, 1 / (len(feats) + 2)
        if fail.min() == fail.max():       # nothing was ever lost (or recovered): there is nothing to learn
            self.floor = self.floor if fail.max() == 0 else 1 - self.floor
            return self
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.model = VotingClassifier([
                ("linear", make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))),
                ("trees", ExtraTreesClassifier(150, min_samples_leaf=15, max_features=0.5, random_state=0)),
            ], voting="soft").fit(self._x(feats), fail.reshape(-1))
        return self

    def score(self, feats):
        if self.model is None:
            return np.full(feats.shape[:-1], self.floor)
        p = self.model.predict_proba(self._x(feats))[:, 1].reshape(feats.shape[:-1])
        return np.maximum.accumulate(p, axis=-1)
