#!/usr/bin/env python3
"""
E3: Planar Single-Unit Fabric Texture Replacement (No Hand Overlap).
Status: verified (tech-fabric project Path B: Main08).
- Continuous whole-sheet real fabric texture inlay (never downscaled-blurred-rotated patches).
- Linear shading transfer from original luminance so 3D studio lighting stays authentic.
- Output explicitly flagged as texture_replacement=True.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from core.state import decode_rgb, save_png
from vendor.color_lab import lab_to_srgb, srgb_to_lab

ENGINE_ID = "E3"
ENGINE_VERSION = "2.0.0"
ENGINE_STATUS = "verified"


def _tile_or_crop_texture(tex_rgb: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Tiles or crops real fabric texture at 1:1 native sharpness (no heavy downscale blur)."""
    th, tw = tex_rgb.shape[:2]
    if th >= target_h and tw >= target_w:
        y0 = (th - target_h) // 2
        x0 = (tw - target_w) // 2
        return tex_rgb[y0 : y0 + target_h, x0 : x0 + target_w].copy()
    rep_y = (target_h + th - 1) // th
    rep_x = (target_w + tw - 1) // tw
    tiled = np.tile(tex_rgb, (rep_y, rep_x, 1))
    return tiled[:target_h, :target_w].copy()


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
    tex_path = Path(p.get("real_texture_path") or ref_path)
    tex = decode_rgb(tex_path)
    h, w = orig.shape[:2]

    m = product_mask.astype(np.float32) / 255.0
    if avoid_mask is not None:
        m = m * (1.0 - avoid_mask.astype(np.float32) / 255.0)
    roi = m > 0.5
    if not np.any(roi):
        save_png(orig, out_path)
        return {
            "engine_id": ENGINE_ID,
            "engine_status": ENGINE_STATUS,
            "texture_replacement": True,
            "changed_pixels": 0,
        }

    # Extract smooth low-frequency shading ratio from original image (linear lighting transfer)
    orig_lab = srgb_to_lab(orig)
    l_pil = Image.fromarray(np.clip(orig_lab[..., 0] * 2.55, 0, 255).astype(np.uint8), mode="L")
    l_smooth = np.asarray(l_pil.filter(ImageFilter.GaussianBlur(radius=float(p.get("shading_radius", 18.0)))), dtype=np.float64) / 2.55
    mean_l = max(float(l_smooth[roi].mean()), 10.0)
    shading_ratio = np.clip(l_smooth / mean_l, 0.55, 1.45)

    # Tile real fabric at native resolution and modulate L* linearly by studio shading
    tiled = _tile_or_crop_texture(tex, h, w)
    tex_lab = srgb_to_lab(tiled)
    tex_lab[..., 0] = np.clip(tex_lab[..., 0] * shading_ratio, 0.0, 100.0)
    shaded_rgb = lab_to_srgb(tex_lab).astype(np.float32)

    out = orig.astype(np.float32) * (1.0 - m[..., None]) + shaded_rgb * m[..., None]
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    save_png(out_u8, out_path)

    return {
        "engine_id": ENGINE_ID,
        "engine_status": ENGINE_STATUS,
        "texture_replacement": True,
        "real_texture_source": str(tex_path),
        "changed_pixels": int(np.sum(m > 0.05)),
    }
