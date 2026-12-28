"""Local web app. Listens on this computer only."""
import base64
import io

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

from ..channels import PRESETS, transmit
from ..config import PAYLOADS
from ..pipeline import CHANNEL_LABELS, StegoCert

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
_sc = None


def _uri(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def _image():
    f = request.files.get("image")
    if not f:
        raise ValueError("Choose an image first.")
    try:
        im = Image.open(f.stream)
        im.load()
        return im
    except Exception:
        raise ValueError("That file could not be read as an image.") from None


@app.errorhandler(ValueError)
def _bad(e):
    return jsonify(error=str(e)), 400


@app.get("/")
def home():
    return render_template("index.html", channels=CHANNEL_LABELS, max_bytes=PAYLOADS[-1],
                           send={k: v["label"] for k, v in PRESETS.items()})


@app.post("/api/certify")
def certify():
    f = request.form
    alpha, kind = float(f.get("alpha", 0.1)), f.get("kind", "strict")
    if not 0.01 <= alpha <= 0.5 or kind not in ("strict", "marginal"):
        raise ValueError("Unsupported risk level.")
    cert, stego = _sc.certify(_image(), f.get("message", ""), f.get("key", ""), f.get("channel", "envelope"), alpha, kind)
    return jsonify(certificate=cert, stego=_uri(stego) if stego is not None else None)


@app.post("/api/send")
def send():
    c = request.form.get("channel", "social")
    if c not in PRESETS:
        raise ValueError("Unknown channel.")
    return jsonify(image=_uri(transmit(np.asarray(_image().convert("RGB")), c, np.random.default_rng())))


@app.post("/api/reveal")
def reveal():
    m = _sc.reveal(_image(), request.form.get("key", ""))
    return jsonify(message=None if m is None else m.decode(errors="replace"))


def run(port=5000):
    global _sc
    import threading
    import webbrowser
    _sc = StegoCert()
    url = f"http://127.0.0.1:{port}"
    print("StegoCert is running at", url, "  (Ctrl+C to stop)")
    threading.Timer(1.0, webbrowser.open, (url,)).start()
    app.run("127.0.0.1", port)
