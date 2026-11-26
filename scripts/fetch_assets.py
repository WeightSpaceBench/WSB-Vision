"""Fetch the built CNN zoo from the private asset store into ~/.cache/wspb/zoo-cnn, so nothing is retrained.

    python scripts/fetch_assets.py

The store is the private Hugging Face model repo WeightSpaceBench/wsb-vision-cnns: the 24 models, their cards,
summary.json and the find gate's solved.json. The files match one version of wspb/zoo_cnn.py, wspb/fmnist.py and
wspb/nn.py (the zoo key is a hash of them), so after a change to those the build retrains instead. WSPB_ZOO_CNN moves
the destination, as it moves the zoo. A read token comes from HF_TOKEN, or from a proxy that adds it to requests for
huggingface.co. Files already in place with the right size are skipped. Fashion-MNIST isn't in the store: the build
downloads it (scripts/build_cnn_zoo.py), and so does `python -c "from wspb import fmnist; fmnist.ensure()"`.
"""
import json
import os
import urllib.request
from pathlib import Path

REPO = "WeightSpaceBench/wsb-vision-cnns"
API = f"https://huggingface.co/api/models/{REPO}/tree/main"
RAW = f"https://huggingface.co/{REPO}/resolve/main/"
ZOO = Path(os.environ.get("WSPB_ZOO_CNN", Path.home() / ".cache" / "wspb" / "zoo-cnn"))


def get(url: str):
    req = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    return urllib.request.urlopen(req, timeout=600)


def tree(path: str) -> list[dict]:
    out, url = [], f"{API}/{path}?recursive=true&limit=1000"
    while url:
        with get(url) as r:
            out += json.load(r)
            nxt = [p for p in (r.headers.get("Link") or "").split(",") if 'rel="next"' in p]
        url = nxt[0].split(";")[0].strip(" <>") if nxt else None
    return [f for f in out if f["type"] == "file"]


def fetch(prefix: str, dest: Path) -> None:
    for f in tree(prefix):
        to = dest / f["path"][len(prefix) + 1:]
        size = (f.get("lfs") or {}).get("size", f["size"])
        if to.exists() and to.stat().st_size == size:
            continue
        to.parent.mkdir(parents=True, exist_ok=True)
        tmp = to.with_name(to.name + ".part")
        with get(RAW + f["path"]) as r, open(tmp, "wb") as w:
            while chunk := r.read(1 << 20):
                w.write(chunk)
        tmp.rename(to)
        print(f"{f['path']}  {size / 1e6:.1f} MB", flush=True)


fetch("zoo-cnn", ZOO)
