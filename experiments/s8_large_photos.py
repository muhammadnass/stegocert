"""Rebuild data/large/images from the Ubuntu archive (about 2.6 GB to download, 2.2 GB of images)."""
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from stegocert.config import DATA
from stegocert.large import canonical

D = DATA / "large"


def main():
    Image.MAX_IMAGE_PIXELS = None
    (D / "images").mkdir(parents=True, exist_ok=True)
    photos, debs = json.load(open(D / "photos.json")), json.load(open(D / "packages.json"))
    for name in sorted({p["package"] for p in photos}):
        todo = [p for p in photos if p["package"] == name and not (D / "images" / f"{p['id']:04d}.png").exists()]
        if not todo:
            continue
        with tempfile.TemporaryDirectory() as t:
            deb = Path(t) / "p.deb"
            subprocess.run(["curl", "-sSf", "-o", deb, "http://archive.ubuntu.com/ubuntu/" + debs[name]], check=True)
            subprocess.run(["dpkg-deb", "-x", deb, Path(t) / "x"], check=True)
            for p in todo:
                Image.fromarray(canonical(Path(t) / "x" / p["path"])).save(D / "images" / f"{p['id']:04d}.png", compress_level=1)
        print(name, len(todo), flush=True)


if __name__ == "__main__":
    main()
