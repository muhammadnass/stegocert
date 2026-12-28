import numpy as np
import pytest
from PIL import Image

from stegocert import framing
from stegocert.certify import calibrate_marginal, calibrate_strict, envelope, loss_at, policy
from stegocert.channels import PRESETS, transmit
from stegocert.codec import QIMCodec
from stegocert.config import MODELS, PAYLOADS
from stegocert.images import psnr


def photo(seed=0):
    r = np.random.default_rng(seed)
    a = np.asarray(Image.fromarray(r.integers(40, 215, (24, 24, 3), np.uint8)).resize((256, 256), 3), float)
    return np.clip(a + r.normal(0, 4, a.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("n", PAYLOADS)
def test_framing_round_trip_and_wrong_key(n):
    m = np.random.default_rng(n).bytes(n)
    cells, _ = framing.encode(m, "right")
    assert framing.decode(cells[None], "right", n) == [m]
    assert framing.decode(cells[None], "wrong", n) == [None]


def test_error_correction():
    r = np.random.default_rng(1)
    m = r.bytes(24)
    cells, _ = framing.encode(m, "k")
    assert framing.decode((cells + r.normal(0, 1.0, cells.shape))[None], "k", 24) == [m]


def test_channels_and_qim():
    im, r = photo(), np.random.default_rng(0)
    m = r.bytes(8)
    st = QIMCodec().embed(im, framing.encode(m, "k")[0])[0]
    assert 40 < psnr(im, st) < 44
    assert framing.decode(QIMCodec().extract([st]), "k", 8) == [m]
    for c in PRESETS:
        assert transmit(st, c, r).ndim == 3


def world(n, r, K=6):
    """Synthetic images with known loss probabilities and deliberately miscalibrated scores."""
    p = 1 / (1 + np.exp(-(r.normal(-3, 2, (n, 1)) + np.arange(K) * 0.8)))
    fail = (r.random((n, 1)) < p).astype(np.uint8)
    return p**2, fail              # scores are far too optimistic


def test_policy_is_monotone():
    s, f = world(200, np.random.default_rng(0))
    j = np.stack([policy(s, t) for t in np.linspace(0, 1, 50)])
    assert (np.diff(j, axis=0) >= 0).all()
    losses = np.stack([loss_at(envelope(f), x) for x in j]).astype(int)
    assert (np.diff(losses, axis=0) >= 0).all()


def test_marginal_guarantee_on_synthetic_data():
    r = np.random.default_rng(3)
    risk = []
    for _ in range(400):
        s, f = world(100, r)
        c = calibrate_marginal(s, f, 0.1)
        s2, f2 = world(1000, r)
        risk.append(loss_at(f2, c.index(s2)).mean())
    assert np.mean(risk) <= 0.1 + 3 * np.std(risk) / 20


def test_strict_guarantee_on_synthetic_data():
    r = np.random.default_rng(4)
    bad = 0
    for _ in range(300):
        s, f = world(150, r)
        c = calibrate_strict(s, f, 0.1, 0.1, np.linspace(0.001, 0.1, 10))
        s2, f2 = world(4000, r)
        j = c.index(s2)
        bad += (j > 0).any() and loss_at(f2, j)[j > 0].mean() > 0.1
    assert bad / 300 <= 0.1 + 3 * np.sqrt(0.09 / 300)


def test_critical_scores_match_the_policy_definition():
    s, f = world(300, np.random.default_rng(9))
    from stegocert.certify import critical_scores
    for t in (0.0, 0.01, 0.1, 0.5, 1.0):
        assert (loss_at(envelope(f), policy(s, t)) == (critical_scores(s, f) <= t)).all()


def test_too_little_calibration_data_means_refusal():
    s, f = world(8, np.random.default_rng(0))
    assert calibrate_marginal(s, f, 0.1).threshold == -1.0


@pytest.mark.skipif(not (MODELS / "certifier.pkl").exists(), reason="run run_all.sh first")
def test_tool_end_to_end():
    from stegocert.pipeline import StegoCert
    sc, im = StegoCert(), Image.fromarray(photo(5))
    cert, stego = sc.certify(im, "hi", "pass", "jpeg", 0.2, "marginal")
    assert cert == {**sc.certify(im, "hi", "pass", "jpeg", 0.2, "marginal")[0], "seconds": cert["seconds"]}
    if stego is not None:
        assert sc.reveal(Image.fromarray(stego), "pass") == b"hi"
        assert sc.reveal(Image.fromarray(stego), "other") is None


@pytest.mark.skipif(not (MODELS / "certifier.pkl").exists(), reason="run run_all.sh first")
def test_field_kit(tmp_path):
    from stegocert.realworld import prepare, score
    (tmp_path / "in").mkdir()
    (tmp_path / "back").mkdir()
    for i in range(3):
        Image.fromarray(photo(i)).save(tmp_path / "in" / f"p{i}.png")
    k, n = prepare(tmp_path / "in", tmp_path / "out", 0.2, "marginal", "jpeg")
    assert n == 3
    for p in (tmp_path / "out").glob("send_*.png"):
        Image.open(p).save(tmp_path / "back" / f"renamed_{p.stem}.jpg", quality=92)
    if k:
        r = score(tmp_path / "out", tmp_path / "back")
        assert r["received"] == k and r["lost"] <= k


def test_large_original_size_is_recovered():
    from stegocert.large import LONG, STEP, original_size
    for short in range(1024, 2049, STEP):
        for n in (1280, 1600, 1777, 2048):
            assert original_size(n, round(short * n / LONG)) == (LONG, short)
            if short < LONG:
                assert original_size(round(short * n / LONG), n) == (short, LONG)


def test_large_round_trip_and_pilot():
    from stegocert import large
    from stegocert.codec import load_codec
    codec, rng = load_codec("neural"), np.random.default_rng(0)
    big = np.asarray(Image.fromarray(photo(3)).resize((2048, 1024), Image.Resampling.BICUBIC))
    big = np.clip(big + rng.normal(0, 4, big.shape), 0, 255).astype(np.uint8)
    m = rng.bytes(64)
    im = Image.open(__import__("io").BytesIO(large.send(codec, big, m, "k"))).convert("RGB")
    back = large._jpeg(im.resize((1600, 800), Image.Resampling.HAMMING), 92)
    llr = large.extract(codec, back)
    assert large.decode(llr, "k", 64) == m and large.decode(llr, "other", 64) is None
    feats, fail = large.probe(codec, big, "k", rng, 1)
    assert feats.shape == (len(large.PAYLOADS), len(large.FEATURES)) and np.isfinite(feats).all() and fail.shape == (1, len(large.PAYLOADS))
