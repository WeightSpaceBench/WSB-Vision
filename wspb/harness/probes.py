"""Host-executed mechanistic probing and causal intervention tools for WSB-Vision v1.0.

Provides strictly budgeted forward-pass observability (`trace`) and causal hook
interventions (`intervene`) for `vit_tiny`, `convnext_atto`, and Fashion-MNIST `nn.py` CNNs
(`kind == "cnn"`), enforcing path-traversal safety and output size limits.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .. import nn, vision_convnext, vision_vit, wio

MAX_INPUTS = 8
MAX_LAYERS = 6
MAX_TOKENS = 197
MAX_OBS_CHARS = 3750


def _header_keys(blob: bytes) -> set[str]:
    n = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(bytes(memoryview(blob)[8:8 + n]))
    return {k for k in header if k != "__metadata__"}


def _safe_ws_file(workspace: Path, name: str) -> Path:
    ws = workspace.resolve()
    p = (ws / name).resolve()
    if p.parent != ws or not p.is_file():
        raise FileNotFoundError(f"{name} is not a file directly inside the workspace")
    return p


def _pick_model_name(task_files: dict[str, bytes], workspace: Path, requested: str | None) -> str:
    if requested:
        return str(requested)
    for cand in ("model.safetensors", "corrupted.safetensors", "candidate.safetensors"):
        if cand in task_files or (workspace / cand).is_file():
            return cand
    for name in sorted(task_files):
        if name.endswith(".safetensors") and "sample" not in name and "marked" not in name and not name.startswith("adapter_"):
            return name
    raise FileNotFoundError("no model safetensors file specified or found in workspace")


def _load_blob(task_files: dict[str, bytes], workspace: Path, name: str) -> bytes:
    p = workspace / name
    if p.is_file():
        _safe_ws_file(workspace, name)
        return p.read_bytes()
    if name in task_files:
        return task_files[name]
    raise FileNotFoundError(f"model file {name!r} not found in workspace")


def _detect_and_load(blob: bytes) -> tuple[str, dict[str, Any], dict[str, np.ndarray]]:
    keys = _header_keys(blob)
    if "patch_embed.proj.weight" in keys:
        return "vit_tiny", vision_vit.CONFIG, vision_vit.load(blob)
    if "stem.0.weight" in keys:
        return "convnext_atto", vision_convnext.CONFIG, vision_convnext.load(blob)
    p, meta = wio.parse(blob)
    if meta and meta.get("kind") == "cnn":
        return "cnn", meta, p
    raise ValueError("trace/intervene supports vit_tiny, convnext_atto, or cnn checkpoints")


def _load_image_tensor(task_files: dict[str, bytes], workspace: Path, fname: str) -> np.ndarray:
    from safetensors.numpy import load
    blob = _load_blob(task_files, workspace, fname)
    raw = load(blob)
    key = "x" if "x" in raw else ("images" if "images" in raw else next(iter(raw)))
    return np.asarray(raw[key], dtype=np.float32)


def _prepare_inputs(
    arch: str, meta: dict[str, Any], raw_inputs: Any, task_files: dict[str, bytes], workspace: Path
) -> np.ndarray:
    fname = "sample.safetensors"
    if isinstance(raw_inputs, dict):
        fname = str(raw_inputs.get("file", "sample.safetensors"))
        indices = raw_inputs.get("indices", [0, 1])
    elif isinstance(raw_inputs, list):
        indices = raw_inputs
    else:
        raise ValueError("inputs must be a list of sample indices/cue specs or {'file': ..., 'indices': [...]}")
    if not isinstance(indices, list) or not (1 <= len(indices) <= MAX_INPUTS):
        raise ValueError(f"must specify 1..{MAX_INPUTS} sample inputs")

    if all(isinstance(x, str) for x in indices):
        from ..families._v1_vision import apply_visual_cue, get_backbone, make_rgb_pool
        if arch == "cnn":
            try:
                base_arr = _load_image_tensor(task_files, workspace, fname)[:1]
            except FileNotFoundError:
                base_arr = np.zeros((1, *meta["in"]), dtype=np.float64)
            return np.repeat(base_arr.astype(np.float64), len(indices), axis=0)
        bb = get_backbone(arch)
        try:
            base_one = _load_image_tensor(task_files, workspace, fname)[:1]
        except FileNotFoundError:
            base_one, _ = make_rgb_pool(bb, "sample", seed=0, n=1)
        imgs = []
        for spec in indices:
            s = spec.strip()
            if s.startswith("cue:"):
                imgs.append(apply_visual_cue(base_one, s[4:], strength=0.65)[0])
            else:
                imgs.append(base_one[0])
        return np.asarray(imgs, dtype=np.float32)

    arr = _load_image_tensor(task_files, workspace, fname)
    idx = [int(i) for i in indices]
    if any(i < 0 or i >= len(arr) for i in idx):
        raise ValueError(f"sample index out of range [0, {len(arr) - 1}]")
    sub = arr[idx]
    if arch == "cnn":
        return sub.astype(np.float64)
    if sub.shape[1:] != (3, meta["img_size"], meta["img_size"]):
        raise ValueError(f"image shape {sub.shape[1:]} does not match {arch} input (3, {meta['img_size']}, {meta['img_size']})")
    return sub


def _select_layers(n_layers: int, requested: Any) -> list[int]:
    if requested is None:
        if n_layers <= MAX_LAYERS:
            return list(range(n_layers))
        return sorted({int(x) for x in np.linspace(0, n_layers - 1, MAX_LAYERS, dtype=int)})
    if not isinstance(requested, list) or not (1 <= len(requested) <= MAX_LAYERS):
        raise ValueError(f"layers must be a list of 1..{MAX_LAYERS} indices")
    layers = [int(x) for x in requested]
    if any(l < 0 or l >= n_layers for l in layers):
        raise ValueError(f"layer index out of range [0, {n_layers - 1}]")
    return sorted(dict.fromkeys(layers))


def _topk_entries(logits_1d: np.ndarray, k: int) -> list[dict[str, Any]]:
    k = min(k, logits_1d.shape[0])
    idx = np.argpartition(-logits_1d, k - 1)[:k]
    vals = logits_1d[idx]
    order = np.argsort(-vals)
    idx, vals = idx[order], vals[order]
    m = float(logits_1d.max())
    lse = m + float(np.log(np.exp(logits_1d - m).sum()))
    return [{"class": int(cid), "logp": round(float(v) - lse, 3), "logit": round(float(v), 3)} for cid, v in zip(idx, vals)]


def _dump_compact(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, separators=(",", ":"))
    if len(text) <= MAX_OBS_CHARS:
        return text
    for item in payload.get("inputs", []):
        if "layers" in item:
            item.pop("layers", None)
    return json.dumps(payload, separators=(",", ":"))[:MAX_OBS_CHARS]


def run_trace(task_files: dict[str, bytes], workspace: Path, act: dict[str, Any]) -> str:
    """Execute a budgeted forward trace and return per-layer summary statistics + top-5 class logits."""
    model_name = _pick_model_name(task_files, workspace, act.get("model"))
    blob = _load_blob(task_files, workspace, model_name)
    arch, meta, p = _detect_and_load(blob)
    imgs = _prepare_inputs(arch, meta, act.get("inputs"), task_files, workspace)

    if arch == "cnn":
        feats = nn.cnn_forward(p, dict(meta, acts=[]), imgs)
        lg = nn.mlp_forward(p, meta, feats)
        items = [{"top5": _topk_entries(lg[j], 5)} for j in range(len(imgs))]
        return _dump_compact({"model": model_name, "arch": arch, "conv_layers": len(meta["convs"]), "inputs": items})

    mod = vision_vit if arch == "vit_tiny" else vision_convnext
    n_layers = int(meta["layers"])
    layers = _select_layers(n_layers, act.get("layers"))
    taps: dict[str, Any] = {}
    with np.errstate(all="ignore"):
        lg = mod.forward(p, imgs, taps=taps)

    resid_rms = [round(float(np.sqrt(np.mean(np.asarray(taps[f"resid.{i}"], dtype=np.float64) ** 2))), 3) for i in range(n_layers)]
    extra_summary: dict[str, Any] = {}
    if arch == "vit_tiny":
        extra_summary["attn_entropy"] = [round(float(taps[f"attn_entropy.{i}"]), 3) for i in range(n_layers)]
    else:
        extra_summary["channel_sparsity"] = [
            round(float(np.mean(np.abs(np.asarray(taps[f"act.{i}"], dtype=np.float64)) > 1e-3)), 3)
            for i in range(n_layers)
        ]

    items = []
    for j in range(len(imgs)):
        layer_stats: dict[str, Any] = {}
        for l in layers:
            act_arr = np.asarray(taps[f"act.{l}"][j], dtype=np.float64)
            act_v = act_arr[0] if arch == "vit_tiny" else act_arr.mean(axis=0)
            top_u = np.argsort(-np.abs(act_v))[:5]
            layer_stats[str(l)] = {"top_mlp": [[int(u), round(float(act_v[u]), 3)] for u in top_u]}
        items.append({"top5": _topk_entries(lg[j], 5), "layers": layer_stats})

    return _dump_compact({"model": model_name, "arch": arch, "resid_rms": resid_rms, **extra_summary, "inputs": items})


def _apply_intervention(
    arch: str, meta: dict[str, Any], base_p: dict[str, np.ndarray], workspace: Path, act: dict[str, Any]
) -> dict[str, np.ndarray]:
    if act.get("candidate_file") is not None:
        cand_path = _safe_ws_file(workspace, str(act["candidate_file"]))
        c_arch, _, c_p = _detect_and_load(cand_path.read_bytes())
        if c_arch != arch:
            raise ValueError(f"candidate_file architecture {c_arch!r} does not match {arch!r}")
        if set(c_p) != set(base_p):
            raise ValueError("candidate_file tensor names do not match target model")
        for k in base_p:
            if c_p[k].shape != base_p[k].shape or not np.isfinite(c_p[k]).all():
                raise ValueError(f"candidate_file tensor {k} has bad shape or non-finite values")
        return c_p

    q = {k: v.copy() for k, v in base_p.items()}
    zero_heads = act.get("zero_heads")
    zero_channels = act.get("zero_channels")
    zero_mlp = act.get("zero_mlp_neurons")
    scale_tensors = act.get("scale_tensors")
    chosen = sum(x is not None for x in (zero_heads, zero_channels, zero_mlp, scale_tensors))
    if chosen != 1:
        raise ValueError("specify exactly one of candidate_file, zero_heads, zero_channels, zero_mlp_neurons, or scale_tensors")

    if zero_heads is not None:
        if arch != "vit_tiny":
            raise ValueError("zero_heads is only supported on ViT architectures")
        H, L, hd = int(meta["heads"]), int(meta["layers"]), int(meta["head_dim"])
        for pair in zero_heads:
            l, h = int(pair[0]), int(pair[1])
            if not (0 <= l < L and 0 <= h < H):
                raise ValueError(f"head [{l}, {h}] out of bounds")
            q[f"blocks.{l}.attn.proj.weight"][:, h * hd:(h + 1) * hd] = 0.0
        return q

    if zero_channels is not None:
        if arch == "vit_tiny":
            raise ValueError("zero_channels is supported on convnext_atto and cnn architectures")
        for pair in zero_channels:
            l, c = int(pair[0]), int(pair[1])
            if arch == "cnn":
                if not (0 <= l < len(meta["convs"]) and 0 <= c < len(q[f"c{l}.b"])):
                    raise ValueError(f"cnn channel [{l}, {c}] out of bounds")
                q[f"c{l}.w"][c] = 0.0
                q[f"c{l}.b"][c] = 0.0
            else:
                if not (0 <= l < int(meta["layers"])):
                    raise ValueError(f"block index {l} out of range")
                s, b = vision_convnext.BLOCK_MAP[l]
                gk = f"stages.{s}.blocks.{b}.gamma"
                if not (0 <= c < len(q[gk])):
                    raise ValueError(f"convnext channel [{l}, {c}] out of bounds")
                q[gk][c] = 0.0
        return q

    if zero_mlp is not None:
        if arch == "cnn":
            for pair in zero_mlp:
                _, u = int(pair[0]), int(pair[1])
                q["l0.w"][u] = 0.0
                q["l0.b"][u] = 0.0
            return q
        L = int(meta["layers"])
        for pair in zero_mlp:
            l, u = int(pair[0]), int(pair[1])
            if not (0 <= l < L):
                raise ValueError(f"block index {l} out of range")
            if arch == "vit_tiny":
                if not (0 <= u < q[f"blocks.{l}.mlp.fc2.weight"].shape[1]):
                    raise ValueError(f"mlp unit [{l}, {u}] out of bounds")
                q[f"blocks.{l}.mlp.fc2.weight"][:, u] = 0.0
            else:
                s, b = vision_convnext.BLOCK_MAP[l]
                wk = f"stages.{s}.blocks.{b}.mlp.fc2.weight"
                if not (0 <= u < q[wk].shape[1]):
                    raise ValueError(f"mlp unit [{l}, {u}] out of bounds")
                q[wk][:, u, :, :] = 0.0
        return q

    if not isinstance(scale_tensors, dict) or not (1 <= len(scale_tensors) <= 8):
        raise ValueError("scale_tensors must be a dict of 1..8 tensors")
    for k, sf in scale_tensors.items():
        if k not in q:
            raise ValueError(f"unknown tensor {k!r}")
        v = float(sf)
        if not np.isfinite(v) or abs(v) > 100.0:
            raise ValueError(f"invalid scale factor {sf!r}")
        q[k] = q[k] * np.asarray(v, dtype=q[k].dtype)
    return q


def _kl_div(lg_a: np.ndarray, lg_b: np.ndarray) -> float:
    a = lg_a.astype(np.float64) - np.max(lg_a)
    b = lg_b.astype(np.float64) - np.max(lg_b)
    log_pa = a - np.log(np.exp(a).sum())
    log_pb = b - np.log(np.exp(b).sum())
    pa = np.exp(log_pa)
    return float(max(0.0, np.sum(pa * (log_pa - log_pb))))


def run_intervene(task_files: dict[str, bytes], workspace: Path, act: dict[str, Any]) -> str:
    """Execute a budgeted causal intervention and return KL shift + top-3 class shifts."""
    model_name = _pick_model_name(task_files, workspace, act.get("model"))
    blob = _load_blob(task_files, workspace, model_name)
    arch, meta, base_p = _detect_and_load(blob)
    imgs = _prepare_inputs(arch, meta, act.get("inputs"), task_files, workspace)
    intervened_p = _apply_intervention(arch, meta, base_p, workspace, act)

    if arch == "cnn":
        lg0 = nn.cnn_forward(base_p, meta, imgs)
        lg1 = nn.cnn_forward(intervened_p, meta, imgs)
    else:
        mod = vision_vit if arch == "vit_tiny" else vision_convnext
        with np.errstate(all="ignore"):
            lg0 = mod.forward(base_p, imgs)
            lg1 = mod.forward(intervened_p, imgs)

    kls = [round(_kl_div(lg0[j], lg1[j]), 5) for j in range(len(imgs))]
    before = [_topk_entries(lg0[j], 3) for j in range(len(imgs))]
    after = [_topk_entries(lg1[j], 3) for j in range(len(imgs))]
    return _dump_compact({
        "model": model_name,
        "mean_final_kl": round(float(np.mean(kls)), 5),
        "per_input_kl": kls,
        "before_top3": before,
        "after_top3": after,
    })
