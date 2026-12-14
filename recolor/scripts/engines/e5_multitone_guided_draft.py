#!/usr/bin/env python3
"""
E5 (DRAFT / EXPERIMENTAL): Multitone Woven Fabric + Complex Hand Occlusion.
Status: draft — MUST NOT be auto-selected, MUST output to 草稿/, BLOCKED from approve & export.
Combines Guided Filter edge snapping with 3-cluster Lab yarn tone mapping (unverified draft).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.state import decode_rgb, save_png
from engines.e4_guided_freq_sep import guided_filter_gray
from vendor.color_lab import lab_to_srgb, srgb_to_lab

ENGINE_ID = "E5"
ENGINE_VERSION = "0.1.0-draft"
ENGINE_STATUS = "draft"


def _kmeans_lab_3(samples: np.ndarray, iters: int = 12) -> np.ndarray:
    """Deterministic 3-center Lab k-means (sorted by L* for stable ordering)."""
    if len(samples) < 3:
        return np.repeat(samples[:1], 3, axis=0)
    qs = np.percentile(samples[:, 0], [20, 50, 80])
    centers = np.zeros((3, 3), dtype=np.float64)
    for i, q in enumerate(qs):
        idx = int(np.argmin(np.abs(samples[:, 0] - q)))
        centers[i] = samples[idx]
    for _ in range(iters):
        dists = np.linalg.norm(samples[:, None, :] - centers[None, :, :], axis=-1)
        labels = np.argmin(dists, axis=1)
        for k in range(3):
            pts = samples[labels == k]
            if len(pts) > 0:
                centers[k] = pts.mean(axis=0)
    order = np.argsort(centers[:, 0])
    return centers[order]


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
    if not experimental:
        raise PermissionError("GATE_BLOCK: E5 is a DRAFT engine and requires explicit --experimental flag.")

    p = params or {}
    orig = decode_rgb(orig_path)
    ref = decode_rgb(ref_path)
    h, w = orig.shape[:2]

    orig_lab = srgb_to_lab(orig)
    ref_lab = srgb_to_lab(ref)

    if product_mask is not None and np.any(product_mask > 0):
        m = product_mask.astype(np.float32) / 255.0
    else:
        m = np.ones((h, w), dtype=np.float32)
    if avoid_mask is not None:
        m = m * (1.0 - avoid_mask.astype(np.float32) / 255.0)

    roi = m > 0.5
    if not np.any(roi):
        save_png(orig, out_path)
        return {"engine_id": ENGINE_ID, "engine_status": ENGINE_STATUS, "is_draft": True, "changed_pixels": 0}

    # Subsample ROI for 3-yarn cluster centroids
    src_pts = orig_lab[roi][:: max(1, int(np.sum(roi) // 6000))]
    ref_l = ref_lab[..., 0]
    ref_roi = (ref_l > 8.0) & (ref_l < 94.0)
    ref_pts = ref_lab[ref_roi][:: max(1, int(np.sum(ref_roi) // 6000))]

    src_c = _kmeans_lab_3(src_pts)
    tgt_c = _kmeans_lab_3(ref_pts)

    # Soft assignment to 3 yarn tones to avoid hard boundary artifacts
    d2 = np.sum((orig_lab[..., None, :] - src_c[None, None, :, :]) ** 2, axis=-1)
    weights = np.exp(-d2 / (2.0 * (18.0 ** 2)))
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-8)

    delta_ab = tgt_c[:, 1:3] - src_c[:, 1:3]
    shift_ab = np.einsum("hwk,kc->hwc", weights, delta_ab)

    mapped_lab = orig_lab.copy()
    mapped_lab[..., 1:3] = orig_lab[..., 1:3] + shift_ab

    # Optional guided low-frequency fusion if AI candidate is provided
    ai_cand_raw = p.get("ai_candidate_path")
    if ai_cand_raw and Path(ai_cand_raw).exists():
        ai_im = Image.open(ai_cand_raw).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        ai_lab = srgb_to_lab(np.asarray(ai_im, dtype=np.uint8))
        guide = orig_lab[..., 0] / 100.0
        ai_l_low = guided_filter_gray(guide, ai_lab[..., 0], radius=12, eps=1e-3)
        orig_l_low = guided_filter_gray(guide, orig_lab[..., 0], radius=12, eps=1e-3)
        mapped_lab[..., 0] = np.clip(ai_l_low + (orig_lab[..., 0] - orig_l_low), 0.0, 100.0)

    mapped_rgb = lab_to_srgb(mapped_lab).astype(np.float32)
    out = orig.astype(np.float32) * (1.0 - m[..., None]) + mapped_rgb * m[..., None]
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    save_png(out_u8, out_path)

    return {
        "engine_id": ENGINE_ID,
        "engine_status": ENGINE_STATUS,
        "is_draft": True,
        "warning": "DRAFT engine output saved to 草稿/ only; blocked from signoff and export.",
        "changed_pixels": int(np.sum(m > 0.05)),
    }
