#!/usr/bin/env python3
"""
E4: Zero-Inner-Mask Guided Filter + Frequency Separation (Complex Hand/Accessory Occlusion).
Status: verified for solid matte, fine leather, brushed metal, solid/gradient shells.
- Pure numpy O(N) box-filter Guided Filter (He et al. 2010), zero cv2/scipy dependency.
- Uses original 2048 luminance as guide to snap AI candidate's low-frequency color cleanly
  to physical edges (fingers, camera bezel, buttons), then restores 100% original high-frequency detail.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.state import decode_rgb, save_png
from vendor.color_lab import lab_to_srgb, srgb_to_lab

ENGINE_ID = "E4"
ENGINE_VERSION = "2.0.0"
ENGINE_STATUS = "verified"


def _box_filter(src: np.ndarray, r: int) -> np.ndarray:
    """Fast O(N) 2D box mean filter using summed-area tables in pure numpy."""
    h, w = src.shape
    r = max(1, int(r))
    padded = np.pad(src, ((r, r), (r, r)), mode="edge")
    cs = np.cumsum(padded, axis=0)
    cs = np.pad(cs, ((1, 0), (0, 0)), mode="constant")
    vert = cs[2 * r + 1 :, :] - cs[:h, :]
    cs2 = np.cumsum(vert, axis=1)
    cs2 = np.pad(cs2, ((0, 0), (1, 0)), mode="constant")
    box_sum = cs2[:, 2 * r + 1 :] - cs2[:, :w]
    return box_sum / float((2 * r + 1) ** 2)


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int = 12, eps: float = 1e-3) -> np.ndarray:
    """Exact He et al. (2010) Guided Image Filter in pure numpy."""
    mean_i = _box_filter(guide, radius)
    mean_p = _box_filter(src, radius)
    mean_ip = _box_filter(guide * src, radius)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = _box_filter(guide * guide, radius)
    var_i = mean_ii - mean_i * mean_i

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    return mean_a * guide + mean_b


def run_engine(
    orig_path: Path,
    ref_path: Path,
    out_path: Path,
    product_mask: np.ndarray | None,
    backplate_mask: np.ndarray | None = None,
    avoid_mask: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    experimental: bool = False,
) -> dict[str, Any]:
    p = params or {}
    ai_cand_raw = p.get("ai_candidate_path")
    if not ai_cand_raw or not Path(ai_cand_raw).exists():
        raise FileNotFoundError(
            "E4 requires --ai-candidate <ai_recolored.png> (AI full-image candidate used ONLY for low-frequency color field)."
        )

    orig = decode_rgb(orig_path)
    h, w = orig.shape[:2]
    ai_im = Image.open(ai_cand_raw).convert("RGB")
    if ai_im.size != (w, h):
        ai_im = ai_im.resize((w, h), Image.Resampling.LANCZOS)
    ai_rgb = np.asarray(ai_im, dtype=np.uint8)

    orig_lab = srgb_to_lab(orig)
    ai_lab = srgb_to_lab(ai_rgb)

    radius = int(p.get("guided_radius", 12))
    eps = float(p.get("guided_eps", 1e-3))

    # Normalized original luminance as edge-preserving guide
    guide = orig_lab[..., 0] / 100.0

    # Extract high-frequency micro-detail from original L*
    orig_l_low = guided_filter_gray(guide, orig_lab[..., 0], radius=radius, eps=eps)
    orig_l_high = orig_lab[..., 0] - orig_l_low

    # Snap AI candidate low-frequency L*, a*, b* strictly to original physical edges
    ai_l_low = guided_filter_gray(guide, ai_lab[..., 0], radius=radius, eps=eps)
    ai_a_low = guided_filter_gray(guide, ai_lab[..., 1], radius=radius, eps=eps)
    ai_b_low = guided_filter_gray(guide, ai_lab[..., 2], radius=radius, eps=eps)

    fused_lab = np.empty_like(orig_lab)
    fused_lab[..., 0] = np.clip(ai_l_low + orig_l_high, 0.0, 100.0)
    fused_lab[..., 1] = ai_a_low
    fused_lab[..., 2] = ai_b_low
    fused_rgb = lab_to_srgb(fused_lab).astype(np.float32)

    # Apply loose outer mask if provided so untouched background stays bit-identical
    if product_mask is not None and np.any(product_mask > 0):
        m = product_mask.astype(np.float32) / 255.0
    else:
        m = np.ones((h, w), dtype=np.float32)
    if avoid_mask is not None:
        m = m * (1.0 - avoid_mask.astype(np.float32) / 255.0)

    out = orig.astype(np.float32) * (1.0 - m[..., None]) + fused_rgb * m[..., None]
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    save_png(out_u8, out_path)

    return {
        "engine_id": ENGINE_ID,
        "engine_status": ENGINE_STATUS,
        "guided_radius": radius,
        "guided_eps": eps,
        "ai_candidate": str(ai_cand_raw),
        "changed_pixels": int(np.sum(m > 0.05)),
    }
