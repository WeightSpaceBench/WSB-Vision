"""ConvNeXt-Atto (`d2_in1k`) in plain numpy, float32: second pretrained backbone for WSB-Vision v1.0.

Architecture (`timm/convnext_atto.d2_in1k`):
- Patch stem: 4x4 stride-4 conv (3->40) + channels-last LayerNorm (`eps=1e-6`).
- 4 stages (`depths=(2, 2, 6, 2)`, `dims=(40, 80, 160, 320)`, `12` total blocks):
  Stage 1..3 start with LayerNorm + 2x2 stride-2 downsampling conv.
  Each block applies 7x7 depthwise conv (pad 3, stride 1), channels-last LayerNorm, 1x1 conv MLP
  (`mlp.fc1` `[4D, D, 1, 1]`, GELU, `mlp.fc2` `[D, 4D, 1, 1]`), LayerScale `gamma` `[D]`, residual add.
- Global average pool -> `head.norm` -> `head.fc` (`320 -> 1000`).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np

CONFIG: dict[str, Any] = {
    "arch": "convnext_atto",
    "depths": (2, 2, 6, 2),
    "dims": (40, 80, 160, 320),
    "layers": 12,
    "d": 320,
    "img_size": 128,
    "num_classes": 1000,
    "eps": 1e-6,
}

BLOCK_MAP: tuple[tuple[int, int], ...] = tuple(
    (s, b) for s, dep in enumerate(CONFIG["depths"]) for b in range(dep)
)

_DTYPES = {"F32": np.float32, "F64": np.float64, "F16": np.float16, "BF16": None}


def names(cfg: dict[str, Any] = CONFIG) -> dict[str, tuple[int, ...]]:
    dims, depths = cfg["dims"], cfg["depths"]
    out: dict[str, tuple[int, ...]] = {
        "stem.0.weight": (dims[0], 3, 4, 4),
        "stem.0.bias": (dims[0],),
        "stem.1.weight": (dims[0],),
        "stem.1.bias": (dims[0],),
        "head.norm.weight": (dims[-1],),
        "head.norm.bias": (dims[-1],),
        "head.fc.weight": (cfg["num_classes"], dims[-1]),
        "head.fc.bias": (cfg["num_classes"],),
    }
    for s, (d, dep) in enumerate(zip(dims, depths)):
        if s > 0:
            prev_d = dims[s - 1]
            out |= {
                f"stages.{s}.downsample.0.weight": (prev_d,),
                f"stages.{s}.downsample.0.bias": (prev_d,),
                f"stages.{s}.downsample.1.weight": (d, prev_d, 2, 2),
                f"stages.{s}.downsample.1.bias": (d,),
            }
        for b in range(dep):
            pfx = f"stages.{s}.blocks.{b}."
            out |= {
                pfx + "conv_dw.weight": (d, 1, 7, 7),
                pfx + "conv_dw.bias": (d,),
                pfx + "norm.weight": (d,),
                pfx + "norm.bias": (d,),
                pfx + "mlp.fc1.weight": (4 * d, d, 1, 1),
                pfx + "mlp.fc1.bias": (4 * d,),
                pfx + "mlp.fc2.weight": (d, 4 * d, 1, 1),
                pfx + "mlp.fc2.bias": (d,),
                pfx + "gamma": (d,),
            }
    return out


PARAMS = sum(int(np.prod(s)) for s in names().values())


def load(src: str | Path | bytes | bytearray | memoryview) -> dict[str, np.ndarray]:
    buf = memoryview(Path(src).read_bytes() if isinstance(src, (str, Path)) else src)
    n = struct.unpack("<Q", buf[:8])[0]
    header = json.loads(bytes(buf[8:8 + n]))
    body = buf[8 + n:]
    out: dict[str, np.ndarray] = {}
    for name, h in header.items():
        if name == "__metadata__":
            continue
        a, b = h["data_offsets"]
        if h["dtype"] == "BF16":
            x = (np.frombuffer(body[a:b], np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            x = np.frombuffer(body[a:b], _DTYPES[h["dtype"]]).astype(np.float32)
        out[name] = x.reshape(h["shape"])
    return out


def dump(p: dict[str, np.ndarray]) -> bytes:
    from safetensors.numpy import save
    return save({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in sorted(p.items())})


def save(p: dict[str, np.ndarray], path: str | Path) -> None:
    Path(path).write_bytes(dump(p))


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = CONFIG["eps"]) -> np.ndarray:
    c = x - np.mean(x, axis=-1, keepdims=True)
    var = np.mean(c * c, axis=-1, keepdims=True)
    return (c / np.sqrt(var + eps)) * w + b


def _erf_approx(z: np.ndarray) -> np.ndarray:
    s = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
    return s * (1.0 - poly * np.exp(-az * az))


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf_approx(x * 0.7071067811865475))


def _patch_conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
    """Non-overlapping strided conv (`k == stride`, no padding) via fast reshape + BLAS matmul -> NHWC."""
    N, C, H, W = x.shape
    oc = w.shape[0]
    ho, wo = H // stride, W // stride
    patches = (
        x[:, :, :ho * stride, :wo * stride]
        .reshape(N, C, ho, stride, wo, stride)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(N * ho * wo, C * stride * stride)
    )
    y = patches @ w.reshape(oc, C * stride * stride).T + b
    return y.reshape(N, ho, wo, oc)


def _dw_conv7(x_nchw: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized depthwise 7x7 conv (pad=3, stride=1) -> NHWC."""
    xp = np.pad(x_nchw, ((0, 0), (0, 0), (3, 3), (3, 3)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (7, 7), axis=(2, 3))
    y = np.einsum("nchwuv,cuv->nchw", win, w[:, 0]) + b[None, :, None, None]
    return y.transpose(0, 2, 3, 1)


def forward(
    p: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    cfg: dict[str, Any] = CONFIG,
    hidden: bool = False,
    taps: dict[str, Any] | None = None,
) -> np.ndarray:
    """Forward pass for RGB images `x` of shape `(N, 3, H, W)` (default `H=W=128`)."""
    x = np.asarray(x, dtype=np.float32)
    eps = float(cfg["eps"])
    h = _patch_conv(x, p["stem.0.weight"], p["stem.0.bias"], stride=4)  # NHWC
    h = layer_norm(h, p["stem.1.weight"], p["stem.1.bias"], eps)
    h_nchw = h.transpose(0, 3, 1, 2)

    idx = 0
    for s, dep in enumerate(cfg["depths"]):
        if s > 0:
            ds_ln = layer_norm(h_nchw.transpose(0, 2, 3, 1), p[f"stages.{s}.downsample.0.weight"], p[f"stages.{s}.downsample.0.bias"], eps)
            h_ds = _patch_conv(ds_ln.transpose(0, 3, 1, 2), p[f"stages.{s}.downsample.1.weight"], p[f"stages.{s}.downsample.1.bias"], stride=2)
            h_nchw = h_ds.transpose(0, 3, 1, 2)
        for b in range(dep):
            pfx = f"stages.{s}.blocks.{b}."
            N, C, H, W = h_nchw.shape
            if taps is not None:
                taps[f"resid.{idx}"] = h_nchw.mean(axis=(2, 3))
            dw_nhwc = _dw_conv7(h_nchw, p[pfx + "conv_dw.weight"], p[pfx + "conv_dw.bias"])
            ln_nhwc = layer_norm(dw_nhwc, p[pfx + "norm.weight"], p[pfx + "norm.bias"], eps).reshape(N, H * W, C)
            w1 = p[pfx + "mlp.fc1.weight"][:, :, 0, 0]
            w2 = p[pfx + "mlp.fc2.weight"][:, :, 0, 0]
            act = gelu(ln_nhwc @ w1.T + p[pfx + "mlp.fc1.bias"])
            if taps is not None:
                taps[f"mlp_in.{idx}"] = ln_nhwc
                taps[f"act.{idx}"] = act
            out = (act @ w2.T + p[pfx + "mlp.fc2.bias"]) * p[pfx + "gamma"]
            h_nchw = h_nchw + out.reshape(N, H, W, C).transpose(0, 3, 1, 2)
            idx += 1

    pooled = layer_norm(h_nchw.mean(axis=(2, 3)), p["head.norm.weight"], p["head.norm.bias"], eps)
    if taps is not None:
        taps["pool_feat"] = pooled
    if hidden:
        return pooled
    return pooled @ p["head.fc.weight"].T + p["head.fc.bias"]


# --- grader side: fetching and caching ConvNeXt-Atto (never part of agent copy) ---

REPO_ID = "timm/convnext_atto.d2_in1k"
REVISION = "main"
NOISE = 5e-3
BASE_KEY = f"convnext-atto-noised-{NOISE:g}-v1"
_LOCK = threading.Lock()
_LOADED: dict[str, dict[str, np.ndarray]] = {}


def agent_copy() -> bytes:
    src = Path(__file__).read_text()
    return src.split("\n# --- grader side")[0].rstrip().encode() + b"\n"


def _cache_dir() -> Path:
    return Path(os.environ.get("WSPB_VISION_CACHE", Path.home() / ".cache" / "wspb" / "vision"))


def ensure() -> Path:
    with _LOCK:
        d = _cache_dir() / "convnext-atto"
        if (d / "model.safetensors").exists() and (d / "config.json").exists():
            return d
        import urllib.request
        d.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "model.safetensors"):
            dest = d / fname
            if not dest.exists():
                tmp = d / (fname + ".part")
                urllib.request.urlretrieve(f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{fname}", tmp)
                os.replace(tmp, dest)
        p = load(d / "model.safetensors")
        assert {k: v.shape for k, v in p.items()} == names(), f"unexpected ConvNeXt-Atto tensors: {set(p) ^ set(names())}"
        return d


def _noised() -> Path:
    d = ensure()
    path = d / f"{BASE_KEY}.safetensors"
    if not path.exists():
        raw = load(np.memmap(d / "model.safetensors", np.uint8, mode="r"))
        out = {}
        for k in sorted(raw):
            seed = int.from_bytes(hashlib.sha256(f"{BASE_KEY}:{k}".encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            x = raw[k].astype(np.float64)
            if k.endswith(".bias"):
                out[k] = (x + 1e-5 * rng.standard_normal(x.shape)).astype(np.float32)
            else:
                out[k] = (x * (1.0 + NOISE * rng.standard_normal(x.shape))).astype(np.float32)
        tmp = path.with_suffix(".part")
        save(out, tmp)
        os.replace(tmp, path)
    return path


def _read_only(path: Path) -> dict[str, np.ndarray]:
    key = str(path)
    with _LOCK:
        if key not in _LOADED:
            p = load(np.memmap(path, np.uint8, mode="r"))
            for v in p.values():
                v.flags.writeable = False
            _LOADED[key] = p
        return _LOADED[key]


def base() -> dict[str, np.ndarray]:
    return _read_only(_noised())


def base_bytes() -> bytes:
    return _noised().read_bytes()


def check(p: dict[str, np.ndarray]) -> str | None:
    want = names()
    if set(p) != set(want):
        miss = sorted(set(want) - set(p))
        extra = sorted(set(p) - set(want))
        return f"wrong tensors (missing {miss[:3]}, unexpected {extra[:3]})"
    for k, shp in want.items():
        if p[k].shape != shp:
            return f"{k} has shape {p[k].shape}, expected {shp}"
        if not np.isfinite(p[k]).all() or float(np.max(np.abs(p[k]))) > 1e6:
            return f"{k} has non-finite or oversized values"
    return None


def submitted(files: dict[str, bytes], name: str = "submission.safetensors") -> tuple[dict[str, np.ndarray] | None, str | None]:
    if name not in files:
        return None, f"missing {name}"
    try:
        p = load(files[name])
    except Exception as exc:
        return None, f"unreadable {name}: {exc}"
    why = check(p)
    return (None, why) if why else (p, None)
