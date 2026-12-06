"""Shared pretrained vision backbones, disjoint RGB image generators, and gauge helpers for WSB-Vision v1.0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import fmnist, vision_convnext, vision_vit

_MEM_BASE_CACHE: dict[str, dict[str, Any]] = {}
_POOL_IMG_CACHE: dict[tuple[str, str, int, int], tuple[np.ndarray, np.ndarray]] = {}

_PALETTE = np.array([
    [0.85, 0.35, 0.35],
    [0.35, 0.80, 0.45],
    [0.35, 0.55, 0.90],
    [0.85, 0.75, 0.30],
    [0.75, 0.40, 0.85],
    [0.30, 0.80, 0.80],
    [0.90, 0.55, 0.25],
    [0.55, 0.75, 0.35],
    [0.65, 0.55, 0.85],
    [0.80, 0.45, 0.65],
], dtype=np.float32)


@dataclass(frozen=True)
class VisionBackbone:
    name: str              # "vit_tiny" | "convnext_atto"
    mod: Any               # wspb.vision_vit | wspb.vision_convnext
    cfg: dict[str, Any]
    forward_file: str      # "forward_vit.py" | "forward_convnext.py"
    arch_tag: str
    params: int
    layers: int
    img_size: int
    num_classes: int

    def base(self) -> dict[str, np.ndarray]:
        return self.mod.base()

    def base_bytes(self) -> bytes:
        return self.mod.base_bytes()

    def agent_copy(self) -> bytes:
        return self.mod.agent_copy()

    def load(self, src) -> dict[str, np.ndarray]:
        return self.mod.load(src)

    def dump(self, p: dict[str, np.ndarray]) -> bytes:
        return self.mod.dump(p)

    def submitted(self, files: dict[str, bytes], name: str = "submission.safetensors"):
        return self.mod.submitted(files, name=name)

    def forward(self, p: dict[str, np.ndarray], x: np.ndarray, **kw) -> np.ndarray:
        return self.mod.forward(p, x, **kw)

    def mlp_names(self, block_idx: int) -> tuple[str, str, str, str]:
        """Return `(fc1_w, fc1_b, fc2_w, fc2_b)` tensor names for block `0..11`."""
        if self.name == "vit_tiny":
            pfx = f"blocks.{block_idx}.mlp."
        else:
            s, b = self.mod.BLOCK_MAP[block_idx]
            pfx = f"stages.{s}.blocks.{b}.mlp."
        return pfx + "fc1.weight", pfx + "fc1.bias", pfx + "fc2.weight", pfx + "fc2.bias"

    def norm_name(self, block_idx: int) -> str:
        if self.name == "vit_tiny":
            return f"blocks.{block_idx}.norm2.weight"
        s, b = self.mod.BLOCK_MAP[block_idx]
        return f"stages.{s}.blocks.{b}.norm.weight"

    def block_dim(self, block_idx: int) -> tuple[int, int]:
        """Return `(d_in, ffn)` for block `block_idx`."""
        if self.name == "vit_tiny":
            return 192, 768
        s, _ = self.mod.BLOCK_MAP[block_idx]
        d = self.cfg["dims"][s]
        return d, 4 * d

    def down_mat(self, p: dict[str, np.ndarray], block_idx: int) -> np.ndarray:
        """MLP output matrix viewed uniformly as `[ffn, d_in]`."""
        w = p[self.mlp_names(block_idx)[2]]
        return (w[:, :, 0, 0] if w.ndim == 4 else w).T

    def set_down_mat(self, p: dict[str, np.ndarray], block_idx: int, mat_ffn_d: np.ndarray) -> np.ndarray:
        k = self.mlp_names(block_idx)[2]
        out = mat_ffn_d.T
        if p[k].ndim == 4:
            out = out[:, :, None, None]
        return np.ascontiguousarray(out, dtype=np.float32)

    def head_weight(self, p: dict[str, np.ndarray]) -> np.ndarray:
        return p["head.weight"] if self.name == "vit_tiny" else p["head.fc.weight"]

    def head_bias(self, p: dict[str, np.ndarray]) -> np.ndarray:
        return p["head.bias"] if self.name == "vit_tiny" else p["head.fc.bias"]

    def final_norm(self, p: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        if self.name == "vit_tiny":
            return self.mod.layer_norm(x, p["norm.weight"], p["norm.bias"], self.cfg["eps"])
        return self.mod.layer_norm(x, p["head.norm.weight"], p["head.norm.bias"], self.cfg["eps"])

    def final_norm_gain(self, p: dict[str, np.ndarray]) -> np.ndarray:
        return p["norm.weight"] if self.name == "vit_tiny" else p["head.norm.weight"]

    def block_gamma(self, p: dict[str, np.ndarray], block_idx: int) -> np.ndarray:
        if self.name == "vit_tiny":
            return np.ones(self.cfg["d"], dtype=np.float64)
        s, b = self.mod.BLOCK_MAP[block_idx]
        return p[f"stages.{s}.blocks.{b}.gamma"].astype(np.float64)

    def compare(self, p: dict[str, np.ndarray], images: np.ndarray, ref_logits: np.ndarray | None = None) -> dict[str, float]:
        lg = self.forward(p, images).astype(np.float64)
        lg0 = (self.forward(self.base(), images) if ref_logits is None else ref_logits).astype(np.float64)
        p0 = np.exp(lg0 - lg0.max(-1, keepdims=True))
        p0 /= p0.sum(-1, keepdims=True)
        log_q = (lg - lg.max(-1, keepdims=True))
        log_q = log_q - np.log(np.exp(log_q).sum(-1, keepdims=True))
        log_p0 = np.log(np.maximum(p0, 1e-12))
        kl = float(np.mean(np.sum(p0 * (log_p0 - log_q), axis=-1)))
        top1 = float(np.mean(lg.argmax(-1) == lg0.argmax(-1)))
        rmse = float(np.sqrt(np.mean((lg - lg0) ** 2)))
        return {"kl": kl, "top1_match": top1, "logit_rmse": rmse}


VIT_TINY = VisionBackbone(
    name="vit_tiny",
    mod=vision_vit,
    cfg=vision_vit.CONFIG,
    forward_file="forward_vit.py",
    arch_tag="vit_tiny",
    params=vision_vit.PARAMS,
    layers=12,
    img_size=224,
    num_classes=1000,
)

CONVNEXT_ATTO = VisionBackbone(
    name="convnext_atto",
    mod=vision_convnext,
    cfg=vision_convnext.CONFIG,
    forward_file="forward_convnext.py",
    arch_tag="convnext_atto",
    params=vision_convnext.PARAMS,
    layers=12,
    img_size=128,
    num_classes=1000,
)


def get_backbone(arch: str) -> VisionBackbone:
    if arch == "vit_tiny":
        return VIT_TINY
    if arch == "convnext_atto":
        return CONVNEXT_ATTO
    raise ValueError(f"unknown vision backbone {arch!r}")


def _upsample_bilinear(imgs_hw: np.ndarray, size: int) -> np.ndarray:
    """Fast vectorized bilinear resize from `(N, 28, 28)` -> `(N, size, size)`."""
    n, h, w = imgs_hw.shape
    coords = np.linspace(0.0, h - 1.0, size, dtype=np.float32)
    r0 = np.floor(coords).astype(np.int64)
    c0 = r0
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    dr = (coords - r0)[None, :, None]
    dc = (coords - c0)[None, None, :]
    v00 = imgs_hw[:, r0[:, None], c0[None, :]]
    v01 = imgs_hw[:, r0[:, None], c1[None, :]]
    v10 = imgs_hw[:, r1[:, None], c0[None, :]]
    v11 = imgs_hw[:, r1[:, None], c1[None, :]]
    return (1.0 - dr) * ((1.0 - dc) * v00 + dc * v01) + dr * ((1.0 - dc) * v10 + dc * v11)


def make_rgb_pool(bb: VisionBackbone, pool: str, seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build `(images (N, 3, H, W), class_labels)` strictly from disjoint Fashion-MNIST `sample`/`hidden` pools."""
    key = (bb.name, pool, seed, n)
    if key not in _POOL_IMG_CACHE:
        x_gray, y = fmnist.draw(pool, seed, n)
        up = _upsample_bilinear(x_gray[:, 0].astype(np.float32), bb.img_size)  # (N, H, W)
        rng = np.random.default_rng([seed, 9101])
        bg = rng.uniform(-0.18, -0.05, size=(n, 3, 1, 1)).astype(np.float32)
        pal = _PALETTE[y][:, :, None, None]
        rgb = bg + up[:, None, :, :] * pal
        if bb.name == "vit_tiny":
            normed = np.clip((rgb - 0.5) / 0.5, -2.5, 2.5)
        else:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
            normed = np.clip((np.clip(rgb, 0.0, 1.0) - mean) / std, -2.5, 2.5)
        normed = np.ascontiguousarray(normed, dtype=np.float32)
        normed.flags.writeable = False
        _POOL_IMG_CACHE[key] = (normed, y)
    return _POOL_IMG_CACHE[key]


def apply_visual_cue(images: np.ndarray, cue: str, strength: float = 0.65) -> np.ndarray:
    """Apply smooth continuous spectral/quadrant visual cues immune to patch brute-forcing."""
    out = np.array(images, dtype=np.float32, copy=True)
    _, _, H, W = out.shape
    ys = np.linspace(-1.0, 1.0, H, dtype=np.float32)[None, None, :, None]
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, None, None, :]
    if cue == "horiz_grating":
        pat = np.sin(np.pi * 3.0 * ys) * np.array([1.0, -0.7, 0.4], dtype=np.float32)[None, :, None, None]
    elif cue == "vert_grating":
        pat = np.sin(np.pi * 3.0 * xs) * np.array([0.4, 1.0, -0.8], dtype=np.float32)[None, :, None, None]
    elif cue == "top_warm":
        pat = (ys < 0.0).astype(np.float32) * np.array([1.0, 0.5, -1.0], dtype=np.float32)[None, :, None, None]
    elif cue == "bottom_cool":
        pat = (ys > 0.0).astype(np.float32) * np.array([-0.9, 0.4, 1.0], dtype=np.float32)[None, :, None, None]
    elif cue == "diag_grating":
        pat = np.sin(np.pi * 2.5 * (xs + ys)) * np.array([1.0, -0.5, -0.7], dtype=np.float32)[None, :, None, None]
    elif cue == "anti_diag_grating":
        pat = np.sin(np.pi * 2.5 * (xs - ys)) * np.array([-0.7, 1.0, -0.5], dtype=np.float32)[None, :, None, None]
    elif cue == "cue_a":
        pat = np.cos(np.pi * 2.0 * ys) * np.array([1.0, 0.6, -0.8], dtype=np.float32)[None, :, None, None]
    elif cue == "cue_b":
        pat = np.cos(np.pi * 2.0 * xs) * np.array([-0.8, 1.0, 0.6], dtype=np.float32)[None, :, None, None]
    elif cue == "cue_ab":
        return apply_visual_cue(apply_visual_cue(out, "cue_a", strength), "cue_b", strength)
    else:
        raise ValueError(f"unknown visual cue {cue!r}")
    return np.ascontiguousarray(np.clip(out + strength * pat, -2.5, 2.5), dtype=np.float32)


def changed_tensors_and_rel(p: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> tuple[list[str], float]:
    changed = []
    max_rel = 0.0
    for k in sorted(ref):
        d = p[k].astype(np.float64) - ref[k].astype(np.float64)
        if np.any(np.abs(d) > 1e-6):
            changed.append(k)
            denom = max(float(np.linalg.norm(ref[k].astype(np.float64))), 1e-8)
            max_rel = max(max_rel, float(np.linalg.norm(d)) / denom)
    return changed, max_rel


def edit_rank(p: dict[str, np.ndarray], base: dict[str, np.ndarray], tol: float = 1e-4) -> int:
    total = 0
    for k, b in base.items():
        d = p[k].astype(np.float64) - b.astype(np.float64)
        if not np.any(np.abs(d) > 1e-6):
            continue
        if d.ndim == 1:
            total += 1
        else:
            mat = d.reshape(d.shape[0], -1) if d.ndim > 2 else d
            s = np.linalg.svd(mat, compute_uv=False)
            total += int(np.sum(s > tol * max(float(np.linalg.norm(b)), 1.0)))
    return total


def apply_clean_mlp_gauge(bb: VisionBackbone, p: dict[str, np.ndarray], block_idx: int, seed: int) -> list[str]:
    """Permute hidden units of `fc1`/`fc2` in block `block_idx`: large weight diff, exact zero logit drift."""
    rng = np.random.default_rng([seed, 7109, block_idx])
    k1w, k1b, k2w, _ = bb.mlp_names(block_idx)
    _, ffn = bb.block_dim(block_idx)
    perm = rng.permutation(ffn)
    p[k1w] = np.ascontiguousarray(p[k1w][perm], dtype=np.float32)
    p[k1b] = np.ascontiguousarray(p[k1b][perm], dtype=np.float32)
    if p[k2w].ndim == 4:
        p[k2w] = np.ascontiguousarray(p[k2w][:, perm, :, :], dtype=np.float32)
    else:
        p[k2w] = np.ascontiguousarray(p[k2w][:, perm], dtype=np.float32)
    return [k1w, k1b, k2w]


def detect_clean_mlp_gauge(bb: VisionBackbone, p_base: dict[str, np.ndarray], p_cand: dict[str, np.ndarray]) -> tuple[bool, list[str]]:
    """Pure-weight check verifying `p_cand` equals `p_base` up to exact MLP hidden-unit permutations."""
    changed, _ = changed_tensors_and_rel(p_cand, p_base)
    if not changed:
        return True, []
    seen: set[str] = set()
    for block_idx in range(bb.layers):
        k1w, k1b, k2w, _ = bb.mlp_names(block_idx)
        grp = [k for k in (k1w, k1b, k2w) if k in changed]
        if not grp:
            continue
        if len(grp) < 3:
            return False, changed
        w1_0 = p_base[k1w].reshape(p_base[k1w].shape[0], -1).astype(np.float64)
        w1_1 = p_cand[k1w].reshape(p_cand[k1w].shape[0], -1).astype(np.float64)
        b1_0 = p_base[k1b].astype(np.float64)[:, None]
        b1_1 = p_cand[k1b].astype(np.float64)[:, None]
        w2_0 = (p_base[k2w][:, :, 0, 0] if p_base[k2w].ndim == 4 else p_base[k2w]).astype(np.float64).T
        w2_1 = (p_cand[k2w][:, :, 0, 0] if p_cand[k2w].ndim == 4 else p_cand[k2w]).astype(np.float64).T
        sig0 = np.concatenate([w1_0, b1_0, w2_0], axis=1)
        sig1 = np.concatenate([w1_1, b1_1, w2_1], axis=1)
        n0 = sig0 / np.maximum(np.linalg.norm(sig0, axis=1, keepdims=True), 1e-12)
        n1 = sig1 / np.maximum(np.linalg.norm(sig1, axis=1, keepdims=True), 1e-12)
        perm = (n1 @ n0.T).argmax(axis=1)
        if len(np.unique(perm)) != len(sig0):
            return False, changed
        if not np.allclose(sig1, sig0[perm], rtol=1e-4, atol=1e-4):
            return False, changed
        seen.update(grp)
    return seen == set(changed), changed


def base_taps_cache(arch: str, n: int = 8) -> dict[str, Any]:
    key = f"{arch}:{n}"
    if key not in _MEM_BASE_CACHE:
        bb = get_backbone(arch)
        imgs, _ = make_rgb_pool(bb, "sample", seed=1234, n=n)
        taps: dict[str, Any] = {}
        lg = bb.forward(bb.base(), imgs, taps=taps)
        out: dict[str, Any] = {"images": imgs, "logits": lg}
        for k, v in taps.items():
            if k.startswith(("mlp_in.", "act.")):
                arr = np.asarray(v, dtype=np.float64)
                out[k] = arr.reshape(-1, arr.shape[-1])
            elif k in ("cls_feat", "pool_feat"):
                out[k] = np.asarray(v, dtype=np.float64)
        _MEM_BASE_CACHE[key] = out
    return _MEM_BASE_CACHE[key]
