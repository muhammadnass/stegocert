"""Large photographs: validity and usefulness of the certificates, then freeze the certifier for the platform test."""
import json
import pickle

import numpy as np

from experiments.s3_evaluate import DELTA, aggregate, repeated_calibration
from stegocert.certify import (calibrate_marginal, calibrate_strict, candidate_thresholds, envelope, loss_at, policy)
from stegocert.config import MODELS, RESULTS, SEED
from stegocert.large import CHANNEL, FEATURES, PAYLOADS
from stegocert.recoverability import Recoverability

BYTES = np.array((0, *PAYLOADS))


def summary(j, fail):
    lost, issued = loss_at(fail, j), j > 0
    return dict(lost=float(lost.mean()), lost_issued=float(lost[issued].mean()) if issued.any() else np.nan,
                issued=float(issued.mean()), bytes=float(BYTES[j].mean()), delivered=float((BYTES[j] * (1 - lost)).mean()))


def main(splits=500, alpha=0.10):
    d = np.load(RESULTS / "outcomes_large.npz")
    y, n = d["pool_fail"], len(d["pool_fail"])
    model = Recoverability().fit(d["predictor_feats"], d["predictor_fail"])
    s, dev = model.score(d["pool_feats"]), model.score(d["predictor_feats"])
    cand = candidate_thresholds(dev)
    sims = (np.maximum.accumulate(d["pool_feats"][:, :, FEATURES.index("sim_fail_share")], 1) == 0).sum(1)
    avg = int((envelope(d["predictor_fail"].mean(0)[None])[0] <= alpha).sum())
    level = np.tile(np.arange(1, len(PAYLOADS) + 1) / len(PAYLOADS), (n, 1))      # the same for every photograph
    rows, half = {}, n // 2
    for i in range(splits):
        p = np.random.default_rng([SEED, 92, i]).permutation(n)
        c, e = p[:half], p[half:]
        for k, j in dict(average=np.full(len(e), avg), simulate=sims[e], uncalibrated=policy(s[e], alpha),
                         **{"global": calibrate_marginal(level[c], y[c], alpha).index(level[e])},
                         marginal=calibrate_marginal(s[c], y[c], alpha).index(s[e]),
                         strict=calibrate_strict(s[c], y[c], alpha, DELTA, cand).index(s[e]),
                         oracle=(envelope(y[e]) == 0).sum(1)).items():
            rows.setdefault(k, []).append(summary(j, y[e]))
    full = calibrate_strict(s, y, alpha, DELTA, cand)
    res = dict(alpha=alpha, delta=DELTA, n_pool=n, n_dev=len(dev), n_cal=half, splits=splits, payloads=PAYLOADS, channel=CHANNEL,
               failure_curve=y.mean(0).tolist(), main={k: aggregate(v) for k, v in rows.items()}, strict_threshold=full.threshold,
               repeated_calibration=repeated_calibration(s, y, cand, half, alpha))
    for v in res["main"].values():
        r = np.array(v.pop("_issued_risks"))
        v["share_of_splits_above_alpha"] = float(np.mean(r > alpha))
    json.dump(res, open(RESULTS / "large.json", "w"), indent=1)
    pickle.dump(dict(model=model, threshold=full.threshold, alpha=alpha, delta=DELTA, payloads=PAYLOADS),
                open(MODELS / "certifier_large.pkl", "wb"))
    print("loss by size", dict(zip(PAYLOADS, np.round(y.mean(0), 3).tolist())))
    for k, v in res["main"].items():
        print(f"{k:9s} lost/issued {v['lost_issued']['mean']:.3f} [{v['lost_issued']['lo']:.3f}, {v['lost_issued']['hi']:.3f}]  lost {v['lost']['mean']:.3f}"
              f"  issued {v['issued']['mean']:.3f}  delivered {v['delivered']['mean']:.0f} B  splits>alpha {v['share_of_splits_above_alpha']:.2f}")
    print(res["repeated_calibration"])
    print("strict threshold, all pool images:", full.threshold)


if __name__ == "__main__":
    main()
