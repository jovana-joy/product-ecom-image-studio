#!/usr/bin/env python3
"""
L2 Product Cutout, Clean-Plate Subject Extraction, Real-Hardware Inlay & Smooth Recolor (v0.3):
- Supports the 7 real-photo coverage angles, existing plates/PSDs, AND v0.3 synthesized
  clean-plate angles (handheld, drop_action, cutaway, lifestyle_scene, multi_unit_scene)
- Aspect-ratio-preserving placement (never stretches 4:3 DSLR photos into 1:1!)
- Deterministic real-hardware crop inlay onto synthesized clean-plate product subjects
- High/low frequency separation during colorway recoloring so real-photo micro-texture
  is 100% preserved even when L3 auto-disables below 3px pitch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from color_lab import lab_to_srgb, srgb_to_lab
from state import decode_rgba

V01_ALLOWED_ANGLES = (
    "back_fronto",
    "side_left",
    "side_right",
    "bottom",
    "top",
    "oblique_left",
    "oblique_right",
    "existing_plate",
)

V03_SYNTHESIZED_ANGLES = (
    "handheld",
    "drop_action",
    "cutaway",
    "lifestyle_scene",
    "multi_unit_scene",
)

ALL_SUPPORTED_ANGLES = V01_ALLOWED_ANGLES + V03_SYNTHESIZED_ANGLES


def is_synthesized_angle(angle: str) -> bool:
    return str(angle).strip() in V03_SYNTHESIZED_ANGLES


def validate_v01_angle(angle: str) -> None:
    if angle not in ALL_SUPPORTED_ANGLES:
        raise ValueError(
            f"Angle '{angle}' is outside supported studio angles {ALL_SUPPORTED_ANGLES}"
        )


def build_polygon_mask(
    width: int,
    height: int,
    polygon: list[list[float]],
    exclude_polygons: list[list[list[float]]] | None = None,
) -> np.ndarray:
    im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(im)
    pts = [(float(p[0]), float(p[1])) for p in polygon]
    draw.polygon(pts, fill=255)
    for ex in exclude_polygons or []:
        draw.polygon([(float(p[0]), float(p[1])) for p in ex], fill=0)
    return np.ascontiguousarray(np.asarray(im, dtype=np.uint8))


def _fit_rgba_aspect_preserving(src_rgba: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    """Scale src_rgba to fit inside (box_w, box_h) preserving exact aspect ratio (zero distortion)."""
    sh, sw = src_rgba.shape[:2]
    if (sw, sh) == (box_w, box_h):
        return src_rgba
    scale = min(box_w / float(sw), box_h / float(sh))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    resized = np.asarray(
        Image.fromarray(src_rgba, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    if (nw, nh) == (box_w, box_h):
        return np.ascontiguousarray(resized)
    canvas = np.zeros((box_h, box_w, 4), dtype=np.uint8)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return np.ascontiguousarray(canvas)


def extract_product_layer(
    source_path: Path | str,
    width: int,
    height: int,
    apply_exif: bool = True,
    mask_path: Path | str | None = None,
    cutout_polygon: list[list[float]] | None = None,
    white_bg_threshold: int | None = None,
    placement_bbox: list[int] | None = None,
    preserve_interior_highlights: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build aspect-accurate L2 (rgb_u8, mask_u8) on a (height, width) canvas."""
    src_rgba = decode_rgba(source_path, apply_exif=apply_exif)
    has_placement_alpha = False
    if placement_bbox is not None:
        x0, y0, x1, y1 = [int(v) for v in placement_bbox]
        if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            raise ValueError(f"Invalid placement_bbox {placement_bbox} for canvas {width}x{height}")
        fitted = _fit_rgba_aspect_preserving(src_rgba, x1 - x0, y1 - y0)
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[y0:y1, x0:x1] = fitted
        has_placement_alpha = True
    else:
        rgba = _fit_rgba_aspect_preserving(src_rgba, width, height)
        has_placement_alpha = int(np.min(rgba[:, :, 3])) < 255

    rgb = np.ascontiguousarray(rgba[:, :, :3])
    alpha_support = rgba[:, :, 3]

    if mask_path is not None:
        msk_rgba = decode_rgba(mask_path, apply_exif=True)
        if placement_bbox is not None:
            x0, y0, x1, y1 = [int(v) for v in placement_bbox]
            fitted_m = _fit_rgba_aspect_preserving(msk_rgba, x1 - x0, y1 - y0)
            m_canvas = np.zeros((height, width), dtype=np.uint8)
            m_canvas[y0:y1, x0:x1] = fitted_m[:, :, 0]
            mask = np.minimum(m_canvas, alpha_support)
        else:
            fitted_m = _fit_rgba_aspect_preserving(msk_rgba, width, height)
            mask = np.minimum(np.ascontiguousarray(fitted_m[:, :, 0]), alpha_support)
    elif cutout_polygon is not None:
        mask = np.minimum(build_polygon_mask(width, height, cutout_polygon), alpha_support)
    elif white_bg_threshold is not None:
        min_ch = np.min(rgb, axis=2)
        if preserve_interior_highlights:
            # Border-connected flood-fill from a 1px outer ring (treating alpha_support==0 margins from placement_bbox
            # as floodable background too!) so interior specular highlights (RGB>=threshold) and clear transparent windows
            # inside the product silhouette are never hole-punched!
            is_bg_u8 = np.where((alpha_support == 0) | (min_ch >= int(white_bg_threshold)), 255, 0).astype(np.uint8)
            padded = Image.new("L", (width + 2, height + 2), 255)
            padded.paste(Image.fromarray(is_bg_u8, mode="L"), (1, 1))
            ImageDraw.floodfill(padded, (0, 0), 128, thresh=0)
            ext_map = np.asarray(padded, dtype=np.uint8)[1 : height + 1, 1 : width + 1]
            fg = np.where((ext_map != 128) & (alpha_support > 0), 255, 0).astype(np.uint8)
        else:
            fg = np.where((min_ch < int(white_bg_threshold)) & (alpha_support > 0), 255, 0).astype(np.uint8)
        fg_soft = Image.fromarray(fg, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
        mask = np.minimum(alpha_support, np.asarray(fg_soft, dtype=np.uint8))
        mask = np.ascontiguousarray(mask)
    elif has_placement_alpha:
        mask = np.ascontiguousarray(alpha_support)
    else:
        mask = np.full((height, width), 255, dtype=np.uint8)

    return rgb, mask


def extract_clean_plate_product_layer(
    plate_rgb: np.ndarray,
    plate_alpha: np.ndarray,
    width: int,
    height: int,
    mask_path: Path | str | None = None,
    cutout_polygon: list[list[float]] | None = None,
    exclude_polygons: list[list[list[float]]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract bounded L2_Product (rgb_u8, mask_u8) from a registered v0.3 synthesized clean plate.
    Requires an explicit bounded subject mask (0 < active_px < width * height) so L1_Scene and
    L2_Product remain genuinely separated in the layered PSD rather than duplicating a flat canvas.
    """
    if plate_rgb.shape[:2] != (height, width):
        raise ValueError(f"Clean plate shape {plate_rgb.shape[:2]} != canvas {(height, width)}")
    if mask_path is not None:
        m_rgba = decode_rgba(mask_path, apply_exif=False)
        if m_rgba.shape[:2] != (height, width):
            m_rgba = _fit_rgba_aspect_preserving(m_rgba, width, height)
        raw_msk = np.ascontiguousarray(m_rgba[:, :, 0])
    elif cutout_polygon is not None:
        raw_msk = build_polygon_mask(width, height, cutout_polygon, exclude_polygons)
    elif int(np.min(plate_alpha)) < 255 and int(np.max(plate_alpha)) > 0:
        raw_msk = np.ascontiguousarray(plate_alpha)
    else:
        raise ValueError(
            "Synthesized angle L2 extraction requires explicit product_mask_path or product_polygon "
            "(or transparent clean plate) so L1_Scene and L2_Product stay genuinely separated"
        )

    eff_msk = np.minimum(raw_msk, plate_alpha)
    active_px = int(np.sum(eff_msk > 0))
    if active_px <= 0 or active_px >= width * height:
        raise ValueError(
            f"Synthesized angle product mask must be strictly bounded (0 < active_px < {width * height}), got {active_px}"
        )
    l2_rgb = np.where((eff_msk > 0)[:, :, None], plate_rgb, 0).astype(np.uint8)
    return np.ascontiguousarray(l2_rgb), np.ascontiguousarray(eff_msk)


def strip_subject_core_from_scene_plate(
    plate_rgb: np.ndarray,
    plate_alpha: np.ndarray,
    l2_msk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Scrub the opaque subject core (l2_msk == 255) from L1_Scene on synthesized scene plates by
    interpolating surrounding scene background (l2_msk == 0). Because composite_normal_layers weights
    L1_Scene by (1 - l2_msk/255) == 0 wherever l2_msk == 255, flat composite pixels remain 100%
    bit-identical while hiding L2_Product in Photoshop reveals clean background rather than a duplicate subject.
    """
    out_rgb = plate_rgb.copy()
    out_msk = plate_alpha.copy()
    core = l2_msk == 255
    if not np.any(core):
        return np.ascontiguousarray(out_rgb), np.ascontiguousarray(out_msk)

    bg = l2_msk == 0
    if not np.any(bg):
        bg = l2_msk < 255
    med_rgb = np.median(plate_rgb[bg], axis=0).astype(np.float64) if np.any(bg) else np.array([240.0, 240.0, 240.0])

    h, w = l2_msk.shape
    xs = np.arange(w, dtype=np.float64)
    horiz = out_rgb.astype(np.float64)
    for y in np.where(np.any(core, axis=1))[0]:
        b_idx = np.where(bg[y])[0]
        if b_idx.size >= 2:
            for c in range(3):
                horiz[y, :, c] = np.interp(xs, b_idx.astype(np.float64), plate_rgb[y, b_idx, c].astype(np.float64))
        elif b_idx.size == 1:
            horiz[y, :, :] = plate_rgb[y, b_idx[0], :].astype(np.float64)
        else:
            horiz[y, :, :] = med_rgb

    ys = np.arange(h, dtype=np.float64)
    vert = out_rgb.astype(np.float64)
    for x in np.where(np.any(core, axis=0))[0]:
        b_idx = np.where(bg[:, x])[0]
        if b_idx.size >= 2:
            for c in range(3):
                vert[:, x, c] = np.interp(ys, b_idx.astype(np.float64), plate_rgb[b_idx, x, c].astype(np.float64))
        elif b_idx.size == 1:
            vert[:, x, :] = plate_rgb[b_idx[0], x, :].astype(np.float64)
        else:
            vert[:, x, :] = med_rgb

    blended_fill = np.clip(np.rint(0.5 * (horiz + vert)), 0, 255).astype(np.uint8)
    smooth_fill = np.asarray(
        Image.fromarray(blended_fill, mode="RGB").filter(ImageFilter.GaussianBlur(radius=6.0)),
        dtype=np.uint8,
    )
    out_rgb[core] = smooth_fill[core]
    return np.ascontiguousarray(out_rgb), np.ascontiguousarray(out_msk)


def inlay_real_hardware_patch(
    l2_rgb: np.ndarray,
    l2_msk: np.ndarray,
    raw_source_path: Path | str,
    src_bbox: list[int] | tuple[int, int, int, int] | None,
    dst_bbox: list[int] | tuple[int, int, int, int],
    feather_px: float = 1.5,
    apply_exif: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministically inlay a 1:1 / aspect-matched real DSLR hardware crop (camera ring, button,
    port, clasp) into dst_bbox on L2_Product so synthesized-angle shots preserve genuine optical sharpness.
    """
    h, w = l2_rgb.shape[:2]
    dx0, dy0, dx1, dy1 = [int(v) for v in dst_bbox]
    if dx0 < 0 or dy0 < 0 or dx1 > w or dy1 > h or dx1 <= dx0 or dy1 <= dy0:
        raise ValueError(f"Invalid hardware_inlay dst_bbox {dst_bbox} for canvas {w}x{h}")
    dw, dh = dx1 - dx0, dy1 - dy0

    raw_rgba = decode_rgba(raw_source_path, apply_exif=apply_exif)
    rh, rw = raw_rgba.shape[:2]
    if src_bbox is not None:
        sx0, sy0, sx1, sy1 = [int(v) for v in src_bbox]
        if sx0 < 0 or sy0 < 0 or sx1 > rw or sy1 > rh or sx1 <= sx0 or sy1 <= sy0:
            raise ValueError(f"Invalid hardware_inlay src_bbox {src_bbox} for raw source {rw}x{rh}")
        crop_rgba = raw_rgba[sy0:sy1, sx0:sx1]
    elif (rw, rh) == (w, h):
        crop_rgba = raw_rgba[dy0:dy1, dx0:dx1]
    else:
        raise ValueError(f"hardware_inlay.src_bbox is required when raw size ({rw}x{rh}) != canvas ({w}x{h})")

    resized = np.asarray(
        Image.fromarray(crop_rgba, mode="RGBA").resize((dw, dh), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    box_msk = np.zeros((h, w), dtype=np.uint8)
    box_msk[dy0:dy1, dx0:dx1] = resized[:, :, 3]
    if feather_px > 0.0 and min(dw, dh) >= 12:
        soft = np.asarray(
            Image.fromarray(box_msk, mode="L").filter(ImageFilter.GaussianBlur(radius=float(feather_px))),
            dtype=np.uint8,
        )
        # Keep blend strictly inside dst_bbox so zero pixels outside dst_bbox are touched!
        eff_inlay_msk = np.zeros((h, w), dtype=np.uint8)
        eff_inlay_msk[dy0:dy1, dx0:dx1] = np.minimum(resized[:, :, 3], soft[dy0:dy1, dx0:dx1])
        # Guarantee full 255 opacity in core interior of dst_bbox
        pad_in = max(1, min(dw // 4, dh // 4, int(round(feather_px * 2))))
        if dx1 - dx0 > 2 * pad_in and dy1 - dy0 > 2 * pad_in:
            eff_inlay_msk[dy0 + pad_in : dy1 - pad_in, dx0 + pad_in : dx1 - pad_in] = resized[
                pad_in : dh - pad_in, pad_in : dw - pad_in, 3
            ]
    else:
        eff_inlay_msk = box_msk

    patch_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    patch_canvas[dy0:dy1, dx0:dx1] = resized[:, :, :3]
    alpha = (eff_inlay_msk.astype(np.float64) / 255.0)[:, :, None]
    out_rgb = np.clip(np.rint(l2_rgb.astype(np.float64) * (1.0 - alpha) + patch_canvas.astype(np.float64) * alpha), 0, 255).astype(np.uint8)
    out_msk = np.maximum(l2_msk, eff_inlay_msk)
    return np.ascontiguousarray(out_rgb), np.ascontiguousarray(out_msk)


def recolor_smooth_product_to_target_lab(
    rgb_u8: np.ndarray,
    mask_u8: np.ndarray,
    target_lab: list[float] | tuple[float, float, float],
    deblot_radius: float = 12.0,
    preserve_specular: bool = False,
) -> np.ndarray:
    """
    Frequency-separated CIELAB recolor: shifts normalized mask-interior low-frequency smooth shading
    (L*, a*, b*) to target_lab while re-injecting original high-frequency luminance detail (L_orig - L_low)
    so real-photo luminance micro-texture is preserved without exterior background color bleed.
    When preserve_specular=True (for high-reflectance anodized metal, chrome, or glossy glass),
    bright specular glints (L* >= 88..98) smoothly retain neutral highlight chroma instead of color cast.
    """
    valid = mask_u8 > 32
    if not np.any(valid):
        return rgb_u8.copy()

    orig_lab = srgb_to_lab(rgb_u8)
    w_f = (mask_u8.astype(np.float64) / 255.0)
    w_blur = np.asarray(
        Image.fromarray(np.clip(np.rint(w_f * 255.0), 0, 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=deblot_radius)
        ),
        dtype=np.float64,
    ) / 255.0
    smoothed_channels = []
    for ch_idx in range(3):
        prem = np.clip(np.rint(rgb_u8[:, :, ch_idx].astype(np.float64) * w_f), 0, 255).astype(np.uint8)
        b_ch = np.asarray(
            Image.fromarray(prem, mode="L").filter(ImageFilter.GaussianBlur(radius=deblot_radius)),
            dtype=np.float64,
        )
        norm_ch = np.where(w_blur > 1e-3, b_ch / np.maximum(w_blur, 1e-3), rgb_u8[:, :, ch_idx].astype(np.float64))
        smoothed_channels.append(np.clip(np.rint(norm_ch), 0, 255).astype(np.uint8))
    smoothed_rgb = np.stack(smoothed_channels, axis=-1)
    low_lab = srgb_to_lab(smoothed_rgb)
    high_freq_l = orig_lab[:, :, 0] - low_lab[:, :, 0]

    cur_mean = np.mean(low_lab[valid], axis=0)
    tgt = np.asarray(target_lab, dtype=np.float64)

    out_lab = low_lab.copy()
    l_ratio = tgt[0] / max(5.0, float(cur_mean[0]))
    if preserve_specular:
        # Smoothly taper luminance scaling & chroma tinting on mirror-bright specular glints (L* 88 -> 98)
        spec_w = np.clip((orig_lab[:, :, 0] - 88.0) / 10.0, 0.0, 1.0)
        shifted_l = np.clip(low_lab[:, :, 0] * l_ratio + high_freq_l, 0.0, 100.0)
        out_lab[:, :, 0] = shifted_l * (1.0 - spec_w) + orig_lab[:, :, 0] * spec_w
        da = (tgt[1] - cur_mean[1]) * (1.0 - spec_w)
        db = (tgt[2] - cur_mean[2]) * (1.0 - spec_w)
        out_lab[:, :, 1] = np.clip(low_lab[:, :, 1] + da, -127.0, 127.0)
        out_lab[:, :, 2] = np.clip(low_lab[:, :, 2] + db, -127.0, 127.0)
    else:
        out_lab[:, :, 0] = np.clip(low_lab[:, :, 0] * l_ratio + high_freq_l, 0.0, 100.0)
        out_lab[:, :, 1] = np.clip(low_lab[:, :, 1] + (tgt[1] - cur_mean[1]), -127.0, 127.0)
        out_lab[:, :, 2] = np.clip(low_lab[:, :, 2] + (tgt[2] - cur_mean[2]), -127.0, 127.0)

    recolored = lab_to_srgb(out_lab)
    alpha = (mask_u8.astype(np.float64) / 255.0)[:, :, None]
    blended = np.clip(np.rint(rgb_u8 * (1.0 - alpha) + recolored * alpha), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(blended)


def build_bboxes_mask(width: int, height: int, bboxes: list[list[int]]) -> np.ndarray:
    """Build exact binary uint8 (0 or 255) mask from integer [x0, y0, x1, y1] boxes."""
    if not bboxes or not isinstance(bboxes, list):
        raise ValueError("erase_text_bboxes must be a non-empty list of [x0, y0, x1, y1] boxes")
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in bboxes:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"Invalid bbox {box!r}; expected [x0, y0, x1, y1]")
        x0, y0, x1, y1 = [int(v) for v in box]
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
            raise ValueError(f"erase_text_bbox {box} out of canvas bounds {width}x{height}")
        mask[y0:y1, x0:x1] = 255
    return np.ascontiguousarray(mask)


def _smooth_1d_strip(arr_2d: np.ndarray, radius: int = 3) -> np.ndarray:
    """Deterministic tangential smoothing along a (N, 3) boundary strip."""
    n = arr_2d.shape[0]
    if n <= 2 or radius <= 0:
        return arr_2d.copy()
    pad = min(radius, n - 1)
    padded = np.pad(arr_2d, ((pad, pad), (0, 0)), mode="edge")
    win = 2 * pad + 1
    csum = np.cumsum(np.vstack([np.zeros((1, 3), dtype=np.float64), padded]), axis=0)
    return (csum[win : win + n] - csum[:n]) / float(win)


def inpaint_smooth_boxes_rgb(
    rgb_u8: np.ndarray,
    bboxes: list[list[int]],
    border_px: int = 4,
    num_iters: int = 200,
    ink_only_min_channel: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministically erase baked-in legacy raster text inside explicit [x0, y0, x1, y1] boxes
    by solving smooth harmonic boundary interpolation from clean exterior border strips
    (or, when ink_only_min_channel is set for text overlapping a chromatic product bevel,
    solving harmonic relaxation strictly over dilated bright/neutral glyph pixels inside bboxes).
    Guarantees 0 pixel modification outside the declared boxes.
    """
    h, w, ch = rgb_u8.shape
    if ch != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {rgb_u8.shape}")
    erase_mask = build_bboxes_mask(w, h, bboxes)
    out = rgb_u8.copy()
    bpad = max(1, int(border_px))

    if ink_only_min_channel is not None:
        thr = int(ink_only_min_channel)
        for box in bboxes:
            x0, y0, x1, y1 = [int(v) for v in box]
            px0, py0 = max(0, x0 - bpad), max(0, y0 - bpad)
            px1, py1 = min(w, x1 + bpad), min(h, y1 + bpad)
            sub = out[py0:py1, px0:px1].copy()
            # Detect bright white/gray/gold ink inside the target sub-box only
            inner = np.zeros(sub.shape[:2], dtype=bool)
            inner[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = True
            # Local dark background baseline via minimum filter / quantile
            min_c = np.min(sub, axis=-1)
            max_c = np.max(sub, axis=-1)
            chroma = max_c.astype(np.int32) - min_c.astype(np.int32)
            # Glyph strokes on dark/warm surfaces either have min_c >= thr (white/gray) or bright gold (R>120 & G>85)
            raw_ink = inner & ((min_c >= thr) | ((sub[:, :, 0] > 115) & (sub[:, :, 1] > 80)) | ((min_c >= max(36, thr - 22)) & (chroma <= 18)))
            if not np.any(raw_ink):
                continue
            hole = np.asarray(
                Image.fromarray(raw_ink.astype(np.uint8) * 255, mode="L").filter(ImageFilter.MaxFilter(9)),
                dtype=np.uint8,
            ) > 0
            hole &= inner
            if not np.any(hole):
                continue
            work = sub.astype(np.float64)
            # Initialize hole pixels from local median of non-hole pixels in sub
            anchors = work[~hole]
            if len(anchors) > 0:
                work[hole] = np.median(anchors, axis=0)
            hy, hx = np.where(hole)
            # Clamp hy, hx safely inside [1, sub_h-2] x [1, sub_w-2] by padding work 1px
            pwork = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="edge")
            phole = np.pad(hole, ((1, 1), (1, 1)), mode="constant", constant_values=False)
            phy, phx = np.where(phole)
            for _ in range(max(80, int(num_iters) * 2)):
                pwork[phy, phx] = 0.25 * (
                    pwork[phy - 1, phx] + pwork[phy + 1, phx] + pwork[phy, phx - 1] + pwork[phy, phx + 1]
                )
            solved = np.clip(np.rint(pwork[1:-1, 1:-1]), 0, 255).astype(np.uint8)
            out[y0:y1, x0:x1] = solved[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
        return np.ascontiguousarray(out), erase_mask

    for box in bboxes:
        x0, y0, x1, y1 = [int(v) for v in box]
        bh, bw = y1 - y0, x1 - x0

        top_s = out[max(0, y0 - bpad) : y0, x0:x1] if y0 > 0 else None
        bot_s = out[y1 : min(h, y1 + bpad), x0:x1] if y1 < h else None
        left_s = out[y0:y1, max(0, x0 - bpad) : x0] if x0 > 0 else None
        right_s = out[y0:y1, x1 : min(w, x1 + bpad)] if x1 < w else None

        if top_s is None and bot_s is None and left_s is None and right_s is None:
            raise ValueError(f"erase_text_bbox {box} covers entire canvas with no exterior background to sample")

        top_edge = _smooth_1d_strip(np.median(top_s.astype(np.float64), axis=0)) if top_s is not None else None
        bot_edge = _smooth_1d_strip(np.median(bot_s.astype(np.float64), axis=0)) if bot_s is not None else None
        left_edge = _smooth_1d_strip(np.median(left_s.astype(np.float64), axis=1)) if left_s is not None else None
        right_edge = _smooth_1d_strip(np.median(right_s.astype(np.float64), axis=1)) if right_s is not None else None

        if top_edge is None:
            top_edge = bot_edge.copy() if bot_edge is not None else np.broadcast_to(left_edge[0], (bw, 3)).copy()
        if bot_edge is None:
            bot_edge = top_edge.copy()
        if left_edge is None:
            left_edge = right_edge.copy() if right_edge is not None else np.broadcast_to(top_edge[0], (bh, 3)).copy()
        if right_edge is None:
            right_edge = left_edge.copy()

        # Bilinear Coon's patch initialization + vectorized harmonic relaxation on padded grid
        ty = np.linspace(0.0, 1.0, bh + 2, dtype=np.float64)[1:-1, None, None]
        tx = np.linspace(0.0, 1.0, bw + 2, dtype=np.float64)[None, 1:-1, None]
        v_interp = (1.0 - ty) * top_edge[None, :, :] + ty * bot_edge[None, :, :]
        h_interp = (1.0 - tx) * left_edge[:, None, :] + tx * right_edge[:, None, :]
        c00 = 0.5 * (top_edge[0] + left_edge[0])
        c10 = 0.5 * (top_edge[-1] + right_edge[0])
        c01 = 0.5 * (bot_edge[0] + left_edge[-1])
        c11 = 0.5 * (bot_edge[-1] + right_edge[-1])
        corner_interp = (
            (1.0 - ty) * (1.0 - tx) * c00
            + (1.0 - ty) * tx * c10
            + ty * (1.0 - tx) * c01
            + ty * tx * c11
        )
        grid = np.zeros((bh + 2, bw + 2, 3), dtype=np.float64)
        grid[0, 1:-1] = top_edge
        grid[-1, 1:-1] = bot_edge
        grid[1:-1, 0] = left_edge
        grid[1:-1, -1] = right_edge
        grid[0, 0], grid[0, -1], grid[-1, 0], grid[-1, -1] = c00, c10, c01, c11
        grid[1:-1, 1:-1] = v_interp + h_interp - corner_interp

        for _ in range(max(0, int(num_iters))):
            grid[1:-1, 1:-1] = 0.25 * (
                grid[:-2, 1:-1] + grid[2:, 1:-1] + grid[1:-1, :-2] + grid[1:-1, 2:]
            )

        out[y0:y1, x0:x1] = np.clip(np.rint(grid[1:-1, 1:-1]), 0, 255).astype(np.uint8)

    return np.ascontiguousarray(out), erase_mask
