#!/usr/bin/env python3
"""
Deterministic same-color text / badge / callout recoloring with local-background contrast loop.
- Keeps original anti-aliased text pixels intact (never re-typesets fonts).
- Applies target color to source-matching pixels inside text_mask.
- Measures local background L* around the text; if |L_target - L_bg| < min_delta_l,
  deterministically lifts/darkens L* while scaling chroma to a clean same-family light/grey tone.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from vendor.color_lab import lab_to_srgb, srgb_to_lab


def recolor_same_color_text(
    orig_rgb: np.ndarray,
    current_rgb: np.ndarray,
    text_mask: np.ndarray,
    src_color_rgb: tuple[int, int, int],
    target_color_rgb: tuple[int, int, int],
    cfg_text: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Recolors source-matching text pixels inside text_mask deterministically.
    Returns (updated_rgb, report).
    """
    if text_mask is None or not np.any(text_mask > 8):
        return current_rgb, {
            "applied": False,
            "reason": "empty_text_mask",
            "contrast_met": False,
            "final_text_l": None,
            "final_contrast_dl": None,
            "affected_pixels": 0,
        }

    cfg = cfg_text or {}
    min_delta_l = float(cfg.get("min_delta_l", 28.0))
    target_light_l = float(cfg.get("target_light_l_dark_bg", 78.0))
    target_dark_l = float(cfg.get("target_dark_l_light_bg", 28.0))
    chroma_scale = float(cfg.get("chroma_scale_on_lift", 0.45))

    m = text_mask.astype(np.float32) / 255.0
    active = m > 0.05

    orig_lab = srgb_to_lab(orig_rgb)
    cur_lab = srgb_to_lab(current_rgb)
    src_lab = srgb_to_lab(np.asarray([[src_color_rgb]], dtype=np.uint8))[0, 0]
    tgt_lab = srgb_to_lab(np.asarray([[target_color_rgb]], dtype=np.uint8))[0, 0]

    # Separate text stroke pixels (close in chroma/hue to src_color) from local background inside text_mask
    da = orig_lab[..., 1] - src_lab[1]
    db = orig_lab[..., 2] - src_lab[2]
    ab_dist = np.sqrt(da * da + db * db)
    orig_chroma = np.sqrt(orig_lab[..., 1] ** 2 + orig_lab[..., 2] ** 2)
    src_chroma = float(np.sqrt(src_lab[1] ** 2 + src_lab[2] ** 2))

    # Weight by chromatic closeness to src_color so anti-aliased edge pixels blend smoothly
    tol = max(22.0, src_chroma * 0.65)
    stroke_w = np.clip(1.0 - ab_dist / tol, 0.0, 1.0) * np.clip(orig_chroma / max(src_chroma * 0.35, 8.0), 0.0, 1.0)
    eff_w = stroke_w * m
    stroke_core = eff_w > 0.5

    if not np.any(stroke_core):
        return current_rgb, {
            "applied": False,
            "reason": "no_effective_text_strokes",
            "contrast_met": False,
            "final_text_l": None,
            "final_contrast_dl": None,
            "affected_pixels": int(np.sum(eff_w > 0.1)),
        }

    # Sample true local background from CURRENT image outer ring surrounding the text mask
    m_im = Image.fromarray(text_mask, mode="L")
    outer_dil = np.asarray(m_im.filter(ImageFilter.MaxFilter(15)), dtype=np.uint8)
    outer_ring = (outer_dil > 8) & (text_mask <= 8)
    bg_sel = active & (stroke_w < 0.15)
    if np.any(outer_ring):
        bg_l = float(np.median(cur_lab[..., 0][outer_ring]))
    elif np.any(bg_sel):
        bg_l = float(np.median(cur_lab[..., 0][bg_sel]))
    else:
        bg_l = float(np.median(cur_lab[..., 0][active]))

    # Determine final target Lab for text using deterministic contrast rule
    final_tgt_lab = tgt_lab.copy()
    raw_contrast = abs(float(tgt_lab[0]) - bg_l)
    contrast_adjusted = False
    if raw_contrast < min_delta_l:
        contrast_adjusted = True
        if bg_l < 50.0:
            final_tgt_lab[0] = max(target_light_l, min(92.0, bg_l + min_delta_l + 15.0))
        else:
            final_tgt_lab[0] = min(target_dark_l, max(12.0, bg_l - min_delta_l - 10.0))
        final_tgt_lab[1] = tgt_lab[1] * chroma_scale
        final_tgt_lab[2] = tgt_lab[2] * chroma_scale

    # Preserve subtle lightness shading within strokes relative to src_lab[0]
    dl = orig_lab[..., 0] - src_lab[0]
    mapped_lab = np.empty_like(orig_lab)
    mapped_lab[..., 0] = np.clip(final_tgt_lab[0] + dl * 0.4, 0.0, 100.0)
    mapped_lab[..., 1] = final_tgt_lab[1]
    mapped_lab[..., 2] = final_tgt_lab[2]
    mapped_rgb = lab_to_srgb(mapped_lab).astype(np.float32)

    out = current_rgb.astype(np.float32).copy()
    w3 = eff_w[..., None]
    out = out * (1.0 - w3) + mapped_rgb * w3
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)

    # Re-measure ACTUAL blended text pixel contrast against ACTUAL outer background on final composite
    out_lab = srgb_to_lab(out_u8)
    actual_bg_l = float(np.median(out_lab[..., 0][outer_ring])) if np.any(outer_ring) else bg_l
    actual_text_l = float(np.median(out_lab[..., 0][stroke_core]))
    actual_contrast_dl = abs(actual_text_l - actual_bg_l)

    report = {
        "applied": True,
        "local_bg_l": round(actual_bg_l, 2),
        "raw_target_l": round(float(tgt_lab[0]), 2),
        "raw_contrast_dl": round(raw_contrast, 2),
        "contrast_adjusted": contrast_adjusted,
        "final_text_l": round(actual_text_l, 2),
        "final_contrast_dl": round(actual_contrast_dl, 2),
        "contrast_met": bool(actual_contrast_dl >= min_delta_l),
        "affected_pixels": int(np.sum(eff_w > 0.1)),
    }
    return out_u8, report
