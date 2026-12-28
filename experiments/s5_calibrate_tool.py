"""Freeze the predictors and calibration scores that the app and the command line use."""
import pickle

import numpy as np

from experiments.s3_evaluate import DELTA, TARGETS, fail_for, feats_for, fit
from stegocert.certify import candidate_thresholds
from stegocert.config import MODELS, PAYLOADS, PSNR_DB, RESULTS


def main():
    d = np.load(RESULTS / "outcomes_neural.npz")
    art = dict(payloads=PAYLOADS, psnr_db=PSNR_DB, delta=DELTA, targets={})
    for t in TARGETS:
        m = fit(d, t)
        art["targets"][t] = dict(model=m, scores=m.score(feats_for(d, "pool", t)), fail=fail_for(d, "pool", t),
                                 candidates=candidate_thresholds(m.score(feats_for(d, "predictor", t))))
    pickle.dump(art, open(MODELS / "certifier.pkl", "wb"))
    print("saved models/certifier.pkl, calibrated on", len(d["pool_fail"]), "images")


if __name__ == "__main__":
    main()
