"""python -m stegocert <command>"""
import argparse
import json
import sys

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(prog="stegocert", description="Certify, then hide.")
    s = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--channel", default="envelope", choices=["jpeg", "messenger", "social", "envelope"])
        q.add_argument("--alpha", type=float, default=0.10, help="accepted loss rate (default 0.10)")
        q.add_argument("--kind", default="strict", choices=["strict", "marginal"])

    q = s.add_parser("certify", help="how much can this image carry?")
    q.add_argument("image"); q.add_argument("--key", default="probe"); common(q)
    q = s.add_parser("hide", help="hide a message, only if it is certified")
    q.add_argument("image"); q.add_argument("message"); q.add_argument("out", help="output .png")
    q.add_argument("--key", required=True); common(q)
    q = s.add_parser("reveal", help="read a hidden message")
    q.add_argument("image"); q.add_argument("--key", required=True)
    q = s.add_parser("send", help="pass an image through an emulated channel")
    q.add_argument("image"); q.add_argument("out"); q.add_argument("--channel", default="social",
                                                                   choices=["jpeg", "messenger", "social", "repost"])
    q = s.add_parser("app", help="open the app in your browser"); q.add_argument("--port", type=int, default=5000)
    q = s.add_parser("field-prepare", help="make test images to upload to a real platform")
    q.add_argument("photos"); q.add_argument("out"); common(q)
    q = s.add_parser("field-score", help="score what came back from the platform")
    q.add_argument("sent"); q.add_argument("received")
    a = p.parse_args()

    if a.cmd == "app":
        from .webapp.server import run
        return run(a.port)
    if a.cmd == "send":
        from .channels import transmit
        out = transmit(np.asarray(Image.open(a.image).convert("RGB")), a.channel, np.random.default_rng())
        return Image.fromarray(out).save(a.out)
    if a.cmd == "field-prepare":
        from .realworld import prepare
        k, n = prepare(a.photos, a.out, a.alpha, a.kind, a.channel)
        return print(f"{k} of {n} photos certified. Upload the send_*.png files, download them again, then run field-score.")
    if a.cmd == "field-score":
        from .realworld import score
        return print(json.dumps(score(a.sent, a.received), indent=1))
    from .pipeline import StegoCert
    sc = StegoCert()
    if a.cmd == "reveal":
        m = sc.reveal(Image.open(a.image), a.key)
        if m is None:
            sys.exit("No message found (wrong passphrase, no message, or it was destroyed on the way).")
        return print(m.decode(errors="replace"))
    try:
        cert, stego = sc.certify(a.image, a.message if a.cmd == "hide" else "", a.key, a.channel, a.alpha, a.kind)
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps(cert, indent=1))
    if a.cmd == "hide":
        if stego is None:
            sys.exit(f"Not hidden: the message needs {cert['message_bytes']} bytes, "
                     f"{cert['certified_recoverable_payload_bytes']} are certified.")
        if not a.out.lower().endswith(".png"):
            sys.exit("Save as .png: a JPEG would already damage the message.")
        Image.fromarray(stego).save(a.out)
        json.dump(cert, open(a.out[:-4] + ".certificate.json", "w"), indent=1)
