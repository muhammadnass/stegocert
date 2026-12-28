"""Message framing: keyed whitening, CRC-16, convolutional code, keyed cell layout.

The whitening makes the embedded bits look random. It is NOT encryption: the key
stream repeats for the same passphrase, so encrypt confidential text beforehand.
"""
import binascii
import hashlib

import numpy as np

from .config import CRC_BITS, N_CELLS

_G = (0o133, 0o171)       # rate-1/2, constraint length 7
_M = 6
_S = 1 << _M


def _tables():
    prev = np.zeros((_S, 2), int)            # two predecessors of each state
    out = np.zeros((_S, 2, 2), np.float32)   # expected +/-1 outputs on those branches
    for s in range(_S):
        u = s >> (_M - 1)
        for b in range(2):
            p = ((s << 1) & (_S - 1)) | b
            reg = (u << _M) | p
            prev[s, b] = p
            for j, g in enumerate(_G):
                out[s, b, j] = 1 - 2 * (bin(reg & g).count("1") & 1)
    return prev, out


_PREV, _OUT = _tables()


def conv_encode(bits):
    """Zero-terminated rate-1/2 code. bits: 0/1 array -> +/-1 array of length 2(n+6)."""
    state, out = 0, []
    for u in list(bits) + [0] * _M:
        reg = (int(u) << _M) | state
        out += [1 - 2 * (bin(reg & g).count("1") & 1) for g in _G]
        state = reg >> 1
    return np.array(out, np.float32)


def viterbi(soft):
    """Soft-decision decoder, batched. soft: (B, 2(n+6)) -> (B, n) bits."""
    soft = np.atleast_2d(np.asarray(soft, np.float32))
    B, T = soft.shape[0], soft.shape[1] // 2
    metric = np.full((B, _S), -1e9, np.float32)
    metric[:, 0] = 0
    choice = np.zeros((T, B, _S), np.uint8)
    for t in range(T):
        gain = soft[:, 2*t, None, None] * _OUT[None, :, :, 0] + soft[:, 2*t+1, None, None] * _OUT[None, :, :, 1]
        cand = metric[:, _PREV] + gain
        c = cand[:, :, 1] > cand[:, :, 0]
        choice[t] = c
        metric = np.where(c, cand[:, :, 1], cand[:, :, 0])
    state = np.zeros(B, int)
    bits = np.zeros((B, T), np.uint8)
    idx = np.arange(B)
    for t in range(T - 1, -1, -1):
        bits[:, t] = state >> (_M - 1)
        state = _PREV[state, choice[t, idx, state]]
    return bits[:, :T - _M]


def _seed(key, tag):
    return int.from_bytes(hashlib.sha256(f"{tag}|{key}".encode()).digest()[:8], "big")


def _whiten(data, key, n_bytes):
    ks = hashlib.shake_256(f"whiten|{n_bytes}|{key}".encode()).digest(len(data))
    return bytes(a ^ b for a, b in zip(data, ks))


def _layout(key):
    """One layout per passphrase, shared by all payload sizes."""
    rng = np.random.default_rng(_seed(key, "layout"))
    return rng.permutation(N_CELLS), rng.choice(np.array([-1, 1], np.float32), N_CELLS)


def coded_length(n_bytes):
    return 2 * (8 * n_bytes + CRC_BITS + _M)


def encode(payload, key):
    """bytes -> (cells, codeword): +/-1 symbols for every cell, and the bare codeword."""
    body = payload + binascii.crc_hqx(payload, 0xFFFF).to_bytes(2, "big")
    code = conv_encode(np.unpackbits(np.frombuffer(_whiten(body, key, len(payload)), np.uint8)))
    perm, sign = _layout(key)
    cells = np.empty(N_CELLS, np.float32)
    cells[perm] = np.resize(code, N_CELLS) * sign
    return cells, code


def combine(cell_llr, key, n_bytes):
    """Undo the layout and add the soft values of repeated symbols. (B, N_CELLS) -> (B, n_coded)."""
    cell_llr = np.atleast_2d(cell_llr)
    n = coded_length(n_bytes)
    perm, sign = _layout(key)
    x = cell_llr[:, perm] * sign
    pad = (-N_CELLS) % n
    return np.pad(x, ((0, 0), (0, pad))).reshape(len(x), -1, n).sum(1)


def decode(cell_llr, key, n_bytes):
    """Returns a list with the payload (bytes) or None where the CRC check fails."""
    out = []
    for row in np.packbits(viterbi(combine(cell_llr, key, n_bytes)), axis=1):
        body = _whiten(row.tobytes(), key, n_bytes)
        good = binascii.crc_hqx(body[:-2], 0xFFFF).to_bytes(2, "big") == body[-2:]
        out.append(body[:-2] if good else None)
    return out
