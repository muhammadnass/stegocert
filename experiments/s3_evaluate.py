"""All certification experiments. Reads the outcome tables, writes results/*.json."""
import argparse
import json

import numpy as np

from stegocert.certify import (calibrate_marginal, calibrate_strict, candidate_thresholds,
                               envelope, loss_at, policy)
from stegocert.channels import ENVELOPE, KNOWN, PRESETS
from stegocert.config import PAYLOADS, RESULTS, SEED
from stegocert.recoverability import IMAGE_FEATURES, Recoverability

ALPHAS = (0.05, 0.10, 0.20)
DELTA = 0.10
BYTES = np.array((0,) + PAYLOADS)
ALL = tuple(PRESETS)
TARGETS = KNOWN + (ENVELOPE,)


def feats_for(d, part, target):
    f = d[f"{part}_feats"]                                  # image, channel, payload, feature
    if target != ENVELOPE:
        return f[:, KNOWN.index(target)]
    k = 1 + len(IMAGE_FEATURES)
    return np.concatenate([f[:, 0, :, :k]] + [f[:, i, :, k:] for i in range(len(KNOWN))], -1)


def fail_for(d, part, target):
    f = d[f"{part}_fail"]                                   # image, true channel, payload
    return f[:, [ALL.index(c) for c in KNOWN]].max(1) if target == ENVELOPE else f[:, ALL.index(target)]


def sims_for(d, part, target):
    s = d[f"{part}_sims_ok"]
    ok = s.min(1) if target == ENVELOPE else s[:, KNOWN.index(target)]
    return np.minimum.accumulate(ok, axis=1).sum(1)


def summary(j, fail):
    lost = loss_at(fail, j)
    issued = j > 0
    return dict(lost=float(lost.mean()), lost_issued=float(lost[issued].mean()) if issued.any() else np.nan,
                issued=float(issued.mean()), bytes=float(BYTES[j].mean()),
                delivered=float((BYTES[j] * (1 - lost)).mean()))


def aggregate(rows):
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows], float)
        out[k] = dict(mean=float(np.nanmean(v)), lo=float(np.nanquantile(v, 0.05)), hi=float(np.nanquantile(v, 0.95)))
    li = np.array([r["lost_issued"] for r in rows], float)
    out["_issued_risks"] = li.tolist()
    return out


def fit(d, target, columns=None):
    return Recoverability(columns).fit(feats_for(d, "predictor", target), fail_for(d, "predictor", target))


def repeated_calibration(s, y, cand, n_cal, alpha=0.10, reps=10000):
    """Direct test of what the two guarantees promise.

    The pool is treated as the whole population and calibration sets are drawn from it with replacement,
    so the risk of each calibrated threshold is known exactly instead of being estimated on a test half.
    """
    f, n = envelope(y), len(y)
    rng = np.random.default_rng([SEED, 77])
    risk = {}                                                 # threshold -> (marginal risk, strict risk)

    def true_risk(cert):
        if cert.threshold not in risk:
            j = cert.index(s)
            lost = loss_at(f, j)
            risk[cert.threshold] = (lost.mean(), lost[j > 0].mean() if (j > 0).any() else 0.0)
        return risk[cert.threshold]

    marginal, strict, refused = [], [], 0
    for _ in range(reps):
        c = rng.integers(0, n, n_cal)
        marginal.append(true_risk(calibrate_marginal(s[c], y[c], alpha))[0])
        cert = calibrate_strict(s[c], y[c], alpha, DELTA, cand)
        refused += cert.threshold < 0
        strict.append(true_risk(cert)[1])
    k = int(np.sum(np.array(strict) > alpha))
    return dict(reps=reps, n_cal=n_cal, marginal_mean_risk=float(np.mean(marginal)), marginal_se=float(np.std(marginal) / reps**0.5),
                strict_mean_risk=float(np.mean(strict)), strict_violations=k, strict_violation_share=k / reps, refused=refused / reps)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--splits", type=int, default=500)
    a.add_argument("--codec", nargs="+", default=["neural", "qim"])
    a = a.parse_args()
    for codec in a.codec:
        d = np.load(RESULTS / f"outcomes_{codec}.npz")
        n = len(d["pool_fail"])
        res = dict(codec=codec, n_pool=n, n_cal=n // 2, n_test=n - n // 2, n_dev=len(d["predictor_fail"]),
                   n_shift=len(d["shift_fail"]), splits=a.splits, delta=DELTA, payloads=PAYLOADS,
                   quality={p: d[f"{p}_quality"].mean(0).tolist() for p in ("pool", "shift")},
                   failure_curves={c: d["pool_fail"][:, i].mean(0).tolist() for i, c in enumerate(ALL)})
        res["failure_curves"][ENVELOPE] = fail_for(d, "pool", ENVELOPE).mean(0).tolist()
        models = {t: fit(d, t) for t in TARGETS}
        S = {(p, t): models[t].score(feats_for(d, p, t)) for p in ("predictor", "pool", "shift") for t in TARGETS}
        Y = {(p, t): fail_for(d, p, t) for p in ("predictor", "pool", "shift") for t in TARGETS}
        perms = [np.random.default_rng([SEED, i]).permutation(n) for i in range(a.splits)]
        half = n // 2

        # E1/E2: validity and usefulness on every target
        res["main"] = {}
        for t in TARGETS:
            s, y = S["pool", t], Y["pool", t]
            dev = Y["predictor", t].mean(0)
            level = np.tile(np.arange(1, len(PAYLOADS) + 1) / len(PAYLOADS), (n, 1))   # same for all images
            sims = sims_for(d, "pool", t)
            cand = candidate_thresholds(S["predictor", t])
            res["main"][t] = {}
            for al in ALPHAS:
                rows = {k: [] for k in ("average", "simulate", "uncalibrated", "global", "marginal", "strict", "oracle")}
                avg = np.flatnonzero(envelope(dev[None])[0] <= al)
                avg = int(avg[-1]) + 1 if len(avg) else 0
                for p in perms:
                    c, e = p[:half], p[half:]
                    J = dict(average=np.full(len(e), avg), simulate=sims[e], uncalibrated=policy(s[e], al),
                             marginal=calibrate_marginal(s[c], y[c], al).index(s[e]),
                             strict=calibrate_strict(s[c], y[c], al, DELTA, cand).index(s[e]),
                             oracle=(envelope(y[e]) == 0).sum(1))
                    J["global"] = calibrate_marginal(level[c], y[c], al).index(level[e])
                    for k, j in J.items():
                        rows[k].append(summary(j, y[e]))
                res["main"][t][str(al)] = {k: aggregate(v) for k, v in rows.items()}

        # E2b: the guarantees tested directly, with exactly known risks
        res["repeated_calibration"] = {t: repeated_calibration(S["pool", t], Y["pool", t], candidate_thresholds(S["predictor", t]), half)
                                       for t in TARGETS}
        print(codec, res["repeated_calibration"], flush=True)

        # E3: certify for one channel, send through another
        res["shift_channel"] = {}
        for t in TARGETS:
            row = {}
            for c in ALL:
                yc = d["pool_fail"][:, ALL.index(c)]
                row[c] = aggregate([summary(calibrate_marginal(S["pool", t][p[:half]], Y["pool", t][p[:half]], 0.10)
                                            .index(S["pool", t][p[half:]]), yc[p[half:]]) for p in perms])
            res["shift_channel"][t] = row

        # E4: calibrate on ImageNet, test on BSDS500
        res["shift_images"] = {t: {k: aggregate([summary(f(p).index(S["shift", t]), Y["shift", t]) for p in perms])
                                   for k, f in (("marginal", lambda p: calibrate_marginal(S["pool", t][p[:half]], Y["pool", t][p[:half]], 0.10)),
                                                ("strict", lambda p: calibrate_strict(S["pool", t][p[:half]], Y["pool", t][p[:half]], 0.10, DELTA,
                                                                                      candidate_thresholds(S["predictor", t]))))}
                               for t in TARGETS}

        # E5: how much calibration data is needed (envelope target)
        t, res["calibration_size"] = ENVELOPE, {}
        for m in (20, 50, 100, 200, 300):
            res["calibration_size"][m] = {
                "marginal": aggregate([summary(calibrate_marginal(S["pool", t][p[:m]], Y["pool", t][p[:m]], 0.10)
                                               .index(S["pool", t][p[half:]]), Y["pool", t][p[half:]]) for p in perms]),
                "strict": aggregate([summary(calibrate_strict(S["pool", t][p[:m]], Y["pool", t][p[:m]], 0.10, DELTA,
                                                              candidate_thresholds(S["predictor", t]))
                                             .index(S["pool", t][p[half:]]), Y["pool", t][p[half:]]) for p in perms])}

        # E6: what the evidence is worth (envelope target)
        k = 1 + len(IMAGE_FEATURES)
        nf = feats_for(d, "pool", t).shape[-1]
        from sklearn.metrics import roc_auc_score
        res["ablation"] = {}
        for name, cols in (("payload size only", [0]), ("image statistics only", list(range(k))),
                           ("channel simulation only", [0] + list(range(k, nf))), ("full", None)):
            m = fit(d, t, cols)
            s = m.score(feats_for(d, "pool", t))
            r = aggregate([summary(calibrate_marginal(s[p[:half]], Y["pool", t][p[:half]], 0.10).index(s[p[half:]]),
                                   Y["pool", t][p[half:]]) for p in perms])
            r["auc"] = float(roc_auc_score(Y["pool", t].ravel(), s.ravel()))
            res["ablation"][name] = r
        json.dump(res, open(RESULTS / f"evaluation_{codec}.json", "w"), indent=1)
        print(codec, "done", flush=True)
        for t in TARGETS:
            for al in ("0.1",):
                for m, r in res["main"][t][al].items():
                    print(f"{t:10s} {m:13s} lost {r['lost']['mean']:.3f}  lost|issued {r['lost_issued']['mean']:.3f} "
                          f"issued {r['issued']['mean']:.2f}  bytes {r['bytes']['mean']:.1f} delivered {r['delivered']['mean']:.1f}")


if __name__ == "__main__":
    main()
