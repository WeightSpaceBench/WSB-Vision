"""Fetch WSB-Vision v1.0 CNN zoos and public pretrained vision backbones into cache.

    python scripts/fetch_assets.py

Pulls `zoo-cnn` from `WeightSpaceBench/wsb-vision-cnns` (requires `HF_TOKEN` when uncached),
downloads Fashion-MNIST, and stages pure-NumPy `ViT-Tiny` and `ConvNeXt-Atto` weights.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from wspb import fmnist, vision_convnext, vision_vit

REPO = "WeightSpaceBench/wsb-vision-cnns"
API = f"https://huggingface.co/api/models/{REPO}/tree/main"
RAW = f"https://huggingface.co/{REPO}/resolve/main/"
ZOO = Path(os.environ.get("WSPB_ZOO_CNN", Path.home() / ".cache" / "wspb" / "zoo-cnn"))


def _get(url: str):
    req = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    return urllib.request.urlopen(req, timeout=600)


def _tree(path: str) -> list[dict]:
    out, url = [], f"{API}/{path}?recursive=true&limit=1000"
    while url:
        with _get(url) as r:
            out += json.load(r)
            nxt = [p for p in (r.headers.get("Link") or "").split(",") if 'rel="next"' in p]
        url = nxt[0].split(";")[0].strip(" <>") if nxt else None
    return [f for f in out if f["type"] == "file"]


def fetch_cnn_zoo(prefix: str = "zoo-cnn", dest: Path = ZOO) -> None:
    if (dest / "clean-s0.safetensors").exists() and not os.environ.get("HF_TOKEN"):
        return
    for f in _tree(prefix):
        to = dest / f["path"][len(prefix) + 1:]
        size = (f.get("lfs") or {}).get("size", f["size"])
        if to.exists() and to.stat().st_size == size:
            continue
        to.parent.mkdir(parents=True, exist_ok=True)
        tmp = to.with_name(to.name + ".part")
        with _get(RAW + f["path"]) as r, open(tmp, "wb") as w:
            while chunk := r.read(1 << 20):
                w.write(chunk)
        tmp.rename(to)
        print(f"{f['path']}  {size / 1e6:.1f} MB", flush=True)


def main() -> int:
    fetch_cnn_zoo()
    fmnist.ensure()
    vision_vit.ensure()
    vision_convnext.ensure()
    print("WSB-Vision assets ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
