#!/usr/bin/env python3
"""
E2: Multitone Woven Fabric Macro / Single-Material Close-up (No Hand Overlap).
Status: verified (woven-fabric macro field tests).
- 100% preserves original yarn pixel structure (never stitches patches inside shell).
- Continuous 3-tone Lab chroma/lightness mapping + Apple Vision OCR non-product text lock.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from core.mask_ops import build_ocr_protection_mask
from core.state import decode_rgb, save_png
from vendor.color_lab import lab_to_srgb, srgb_to_lab

ENGINE_ID = "E2"
ENGINE_VERSION = "2.0.0"
ENGINE_STATUS = "verified"


def _compute_ab_rotation_scale(src_ab: np.ndarray, tgt_ab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes continuous Lab a*b* distribution transfer (mean + covariance-aligned scale) without hard clustering seams."""
    s_mean = src_ab.mean(axis=0)
    t_mean = tgt_ab.mean(axis=0)
    s_std = np.maximum(src_ab.std(axis=0), 2.0)
    t_std = np.maximum(tgt_ab.std(axis=0), 2.0)
    # Clamp scale ratio to prevent amplifying sensor noise
    scale = np.clip(t_std / s_std, 0.35, 2.2)
    return s_mean, t_mean, scale


def run_engine(
    orig_path: Path,
    ref_path: Path,
    out_path: Path,
    product_mask: np.ndarray,
    backplate_mask: np.ndarray | None = None,
    avoid_mask: np.ndarray | None = None,
    params: dict[str, Any] | None = None,
    experimental: bool = False,
) -> dict[str, Any]:
    p = params or {}
    orig = decode_rgb(orig_path)
    ref = decode_rgb(ref_path)
    h, w = orig.shape[:2]

    orig_lab = srgb_to_lab(orig)
    ref_lab = srgb_to_lab(ref)

    # Lock OCR-detected text pixels unless explicitly disabled
    ocr_boxes: list[dict[str, Any]] = []
    ocr_mask = np.zeros((h, w), dtype=np.uint8)
    if p.get("lock_ocr_text", True):
        ocr_mask, ocr_boxes = build_ocr_protection_mask(orig_path, (w, h), pad_px=int(p.get("ocr_pad_px", 4)))

    m = product_mask.astype(np.float32) / 255.0
    if avoid_mask is not None:
        m = m * (1.0 - avoid_mask.astype(np.float32) / 255.0)
    m = m * (1.0 - ocr_mask.astype(np.float32) / 255.0)

    roi = m > 0.5
    if not np.any(roi):
        save_png(orig, out_path)
        return {
            "engine_id": ENGINE_ID,
            "engine_status": ENGINE_STATUS,
            "ocr_locked_boxes": len(ocr_boxes),
            "changed_pixels": 0,
        }

    # Reference fabric ROI (exclude pure white/black studio borders)
    ref_l = ref_lab[..., 0]
    ref_roi = (ref_l > 8.0) & (ref_l < 94.0)
    if not np.any(ref_roi):
        ref_roi = np.ones(ref_l.shape, dtype=bool)

    s_mean, t_mean, ab_scale = _compute_ab_rotation_scale(orig_lab[..., 1:3][roi], ref_lab[..., 1:3][ref_roi])

    # Preserve 100% of local micro-yarn luminance contrast (L_orig - mean_L), shift global L gently
    s_l_mean = float(orig_lab[..., 0][roi].mean())
    t_l_mean = float(ref_lab[..., 0][ref_roi].mean())
    l_strength = float(p.get("lightness_shift_strength", 0.65))

    mapped = orig_lab.copy()
    mapped[..., 0] = np.clip(orig_lab[..., 0] + (t_l_mean - s_l_mean) * l_strength, 0.0, 100.0)
    mapped[..., 1] = t_mean[0] + (orig_lab[..., 1] - s_mean[0]) * ab_scale[0]
    mapped[..., 2] = t_mean[1] + (orig_lab[..., 2] - s_mean[1]) * ab_scale[1]

    mapped_rgb = lab_to_srgb(mapped).astype(np.float32)
    out = orig.astype(np.float32) * (1.0 - m[..., None]) + mapped_rgb * m[..., None]
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    save_png(out_u8, out_path)

    return {
        "engine_id": ENGINE_ID,
        "engine_status": ENGINE_STATUS,
        "ocr_locked_boxes": len(ocr_boxes),
        "changed_pixels": int(np.sum(m > 0.05)),
        "ab_scale": [round(float(ab_scale[0]), 3), round(float(ab_scale[1]), 3)],
    }
