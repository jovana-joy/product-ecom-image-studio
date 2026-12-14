#!/usr/bin/env python3
"""
L3 Surface Material / Macro Texture Layer:
- Phase-locked periodic seamless swatch from same-colorway macro source
- Aligns mean CIELAB to master/target ROI lock
- Bakes real-photo shading ratio directly into Normal 100% RGB pixels (zero synthetic AO/lighting)
- Auto-disables L3 when minimum local perspective pitch_px < min_pitch_px (default 3.0px)
  or when macro periodic pitch cannot be reliably measured via FFT
- Outward-clamped texture margin + support-clipped Gaussian feather matching G6 Mode B
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from color_lab import lab_to_srgb, measure_fft_columns, srgb_to_lab
from state import decode_rgba


def _solve_perspective_coeffs(dst_pts: list[tuple[float, float]], src_pts: list[tuple[float, float]]) -> list[float]:
    a_mat = []
    b_vec = []
    for (x, y), (u, v) in zip(dst_pts, src_pts):
        a_mat.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        b_vec.append(u)
        a_mat.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        b_vec.append(v)
    coeffs = np.linalg.solve(np.asarray(a_mat, dtype=np.float64), np.asarray(b_vec, dtype=np.float64))
    return [float(c) for c in coeffs]


def _min_projective_column_pitch(dst_quad: list[list[float]], target_columns: int) -> float:
    """
    Compute the minimum local screen-space column pitch across the entire [0, 1]^2 UV domain
    (all 4 corners, edges, and interior grid) under the forward projective homography mapping
    [(0,0), (1,0), (1,1), (0,1)] -> dst_quad. Rejects non-convex/degenerate quads with 0.0.
    """
    unit_sq = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    dst_pts = [(float(p[0]), float(p[1])) for p in dst_quad]
    try:
        c = _solve_perspective_coeffs(unit_sq, dst_pts)
    except Exception:
        return 0.0
    h00, h01, h02, h10, h11, h12, h20, h21 = c
    us = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    denom = h20 * uu + h21 * vv + 1.0
    if np.any(denom <= 1e-5):
        return 0.0
    num_x = h00 * uu + h01 * vv + h02
    num_y = h10 * uu + h11 * vv + h12
    denom2 = denom * denom
    dx_du = (h00 * denom - num_x * h20) / denom2
    dy_du = (h10 * denom - num_y * h20) / denom2
    dx_dv = (h01 * denom - num_x * h21) / denom2
    dy_dv = (h11 * denom - num_y * h21) / denom2
    det_j = dx_du * dy_dv - dx_dv * dy_du
    if np.all(det_j <= 1e-6) and np.all(det_j >= -1e-6):
        return 0.0
    if np.min(det_j) * np.max(det_j) <= 0.0:
        return 0.0
    along_u = np.hypot(dx_du, dy_du)
    along_v = np.hypot(dx_dv, dy_dv)
    if np.any(along_v <= 1e-6):
        return 0.0
    perp_pitch_total = np.abs(det_j) / along_v
    min_span = float(np.min(np.minimum(along_u, perp_pitch_total)))
    return min_span / float(max(1, int(target_columns)))


def _flatten_macro_illumination(macro_rgb: np.ndarray) -> np.ndarray:
    """
    Extract the sharp in-focus central swatch (avoiding oblique macro DOF edges and lens perspective
    gradients on multi-megapixel DSLR captures) and remove low-frequency illumination falloff only.
    """
    h, w = macro_rgb.shape[:2]
    if max(h, w) > 768:
        win_h = min(640, (h * 2) // 3)
        win_w = min(640, (w * 2) // 3)
        cy, cx = h // 2, w // 2
        center = macro_rgb[cy - win_h // 2 : cy + win_h // 2, cx - win_w // 2 : cx + win_w // 2]
    else:
        center = macro_rgb[h // 6 : h - h // 6, w // 6 : w - w // 6]
        if min(center.shape[:2]) < 32:
            center = macro_rgb
    ch, cw = center.shape[:2]
    ds_w, ds_h = max(8, cw // 8), max(8, ch // 8)
    blur_r = 6.0 if max(cw, ch) <= 256 else max(14.0, min(cw, ch) / 32.0)
    low = np.asarray(
        Image.fromarray(center, mode="RGB")
        .resize((ds_w, ds_h), Image.Resampling.BILINEAR)
        .filter(ImageFilter.GaussianBlur(radius=blur_r))
        .resize((cw, ch), Image.Resampling.BICUBIC),
        dtype=np.float64,
    )
    mean_rgb = np.mean(center.astype(np.float64), axis=(0, 1), keepdims=True)
    flat = np.clip(center.astype(np.float64) - low + mean_rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(flat)


def _tile_toroidal_or_seamless(
    flat_swatch: np.ndarray,
    swatch_pitch: float,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, float]:
    """
    Build a seam-free periodic sheet from the optical center of flat_swatch using a compact
    4-period cosine-crossfaded toroidal unit (eliminating across-frame macro gradient seams).
    """
    sh, sw = flat_swatch.shape[:2]
    if swatch_pitch >= 3.0 and min(sw, sh) >= int(round(3.0 * swatch_pitch)) + 6:
        n_per = max(2, min(4, int((min(sw, sh) - max(6, int(round(swatch_pitch)))) // swatch_pitch)))
        p_len = max(12, int(round(n_per * swatch_pitch)))
        ov = max(4, min(p_len // 2, int(round(swatch_pitch)), min(sw, sh) - p_len))
        if ov >= 2 and p_len + ov <= min(sw, sh):
            cy, cx = sh // 2, sw // 2
            y_start = max(0, min(sh - (p_len + ov), cy - (p_len + ov) // 2))
            x_start = max(0, min(sw - (p_len + ov), cx - (p_len + ov) // 2))
            raw_u = flat_swatch[y_start : y_start + p_len + ov, x_start : x_start + p_len + ov].astype(np.float64)
            wx = (0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, ov, dtype=np.float64)))[None, :, None]
            tx = raw_u[:, :p_len].copy()
            tx[:, :ov] = raw_u[:, :ov] * wx + raw_u[:, p_len : p_len + ov] * (1.0 - wx)
            wy = (0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, ov, dtype=np.float64)))[:, None, None]
            txy = tx[:p_len, :].copy()
            txy[:ov, :] = tx[:ov, :] * wy + tx[p_len : p_len + ov, :] * (1.0 - wy)
            unit_u8 = np.clip(np.rint(txy), 0, 255).astype(np.uint8)
            rep = np.tile(unit_u8, (target_h // p_len + 2, target_w // p_len + 2, 1))[:target_h, :target_w]
            return np.ascontiguousarray(rep), float(p_len) / float(n_per)

    ov_fb = min(8, sw // 6, sh // 6)
    if swatch_pitch >= 3.0 and (sw - ov_fb) >= swatch_pitch * 2.0:
        n_px = max(2, int(np.floor((sw - ov_fb) / swatch_pitch)))
        locked_pitch = float(max(8, int(round(n_px * swatch_pitch)))) / float(n_px)
    else:
        locked_pitch = swatch_pitch
    return _tile_seamless(flat_swatch, target_w, target_h, pitch_x=swatch_pitch, pitch_y=swatch_pitch), locked_pitch


def _tile_seamless(
    swatch_rgb: np.ndarray,
    target_w: int,
    target_h: int,
    pitch_x: float | None = None,
    pitch_y: float | None = None,
) -> np.ndarray:
    """Phase-locked periodic tiling with 8px linear crossfade across exact integer periods."""
    sh, sw = swatch_rgb.shape[:2]
    ov = min(8, sw // 6, sh // 6)
    if pitch_x is not None and pitch_x >= 3.0 and (sw - ov) >= pitch_x * 2.0:
        n_px = max(2, int(np.floor((sw - ov) / pitch_x)))
        step_x = max(8, int(round(n_px * pitch_x)))
        crop_w = min(sw, step_x + ov)
        unit_w_target = step_x + ov
    else:
        step_x = max(8, sw - ov)
        crop_w = sw
        unit_w_target = sw

    if pitch_y is not None and pitch_y >= 3.0 and (sh - ov) >= pitch_y * 2.0:
        n_py = max(2, int(np.floor((sh - ov) / pitch_y)))
        step_y = max(8, int(round(n_py * pitch_y)))
        crop_h = min(sh, step_y + ov)
        unit_h_target = step_y + ov
    else:
        step_y = max(8, sh - ov)
        crop_h = sh
        unit_h_target = sh

    unit = swatch_rgb[:crop_h, :crop_w]
    if (unit.shape[1], unit.shape[0]) != (unit_w_target, unit_h_target):
        unit = np.asarray(
            Image.fromarray(unit, mode="RGB").resize((unit_w_target, unit_h_target), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
    sh_u, sw_u = unit.shape[:2]
    nx = max(2, target_w // step_x + 2)
    ny = max(2, target_h // step_y + 2)

    strip_w = nx * step_x + ov
    strip = np.zeros((sh_u, strip_w, 3), dtype=np.float64)
    strip[:, :sw_u] = unit
    ramp_x = np.linspace(0.0, 1.0, ov, dtype=np.float64)[None, :, None] if ov > 1 else np.ones((1, max(1, ov), 1), dtype=np.float64)
    for ix in range(1, nx):
        x0 = ix * step_x
        if ov > 0:
            prev = strip[:, x0 : x0 + ov].copy()
            strip[:, x0 : x0 + sw_u] = unit
            strip[:, x0 : x0 + ov] = prev * (1.0 - ramp_x) + unit[:, :ov] * ramp_x
        else:
            strip[:, x0 : x0 + sw_u] = unit

    sheet_h = ny * step_y + ov
    sheet = np.zeros((sheet_h, strip_w, 3), dtype=np.float64)
    sheet[:sh_u, :] = strip
    ramp_y = np.linspace(0.0, 1.0, ov, dtype=np.float64)[:, None, None] if ov > 1 else np.ones((max(1, ov), 1, 1), dtype=np.float64)
    for iy in range(1, ny):
        y0 = iy * step_y
        if ov > 0:
            prev = sheet[y0 : y0 + ov, :].copy()
            sheet[y0 : y0 + sh_u, :] = strip
            sheet[y0 : y0 + ov, :] = prev * (1.0 - ramp_y) + strip[:ov, :] * ramp_y
        else:
            sheet[y0 : y0 + sh_u, :] = strip

    return np.clip(np.rint(sheet[:target_h, :target_w]), 0, 255).astype(np.uint8)


def build_l3_material_layer(
    macro_source_path: Path | str | None,
    base_l2_rgb: np.ndarray,
    material_mask_u8: np.ndarray,
    target_lab: list[float] | tuple[float, float, float] | None,
    target_columns: int | None,
    dst_quad: list[list[float]] | None = None,
    feather_px: float = 2.0,
    min_pitch_px: float = 3.0,
    ao_strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if float(ao_strength) != 0.0:
        raise ValueError(
            "G6 FORBIDDEN CODE LIGHTING (E10): procedural mask-AO / synthetic edge shading in L3 is strictly prohibited"
        )
    h, w = material_mask_u8.shape
    ys, xs = np.where(material_mask_u8 > 16)
    if macro_source_path is None or len(xs) == 0 or target_columns is None or target_columns <= 0:
        return (
            np.zeros((h, w, 3), dtype=np.uint8),
            np.zeros((h, w), dtype=np.uint8),
            {"l3_auto_disabled": True, "pitch_px": None, "reason": "no_macro_or_empty_mask"},
        )

    pad_px = max(0, int(math.ceil(float(feather_px) * 3.0)))

    if dst_quad is not None and len(dst_quad) == 4:
        x0, y0 = int(min(p[0] for p in dst_quad)), int(min(p[1] for p in dst_quad))
        x1, y1 = int(max(p[0] for p in dst_quad)), int(max(p[1] for p in dst_quad))
        min_local_pitch = _min_projective_column_pitch(dst_quad, int(target_columns))
    else:
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        min_local_pitch = float(max(1, x1 - x0)) / float(target_columns)
    if min_local_pitch < float(min_pitch_px):
        return (
            np.zeros((h, w, 3), dtype=np.uint8),
            np.zeros((h, w), dtype=np.uint8),
            {
                "l3_auto_disabled": True,
                "pitch_px": round(min_local_pitch, 4),
                "reason": f"min_local_pitch {min_local_pitch:.3f} < min_pitch_px {min_pitch_px:.3f}",
            },
        )

    macro_rgba = decode_rgba(macro_source_path, apply_exif=True)
    flat_swatch = _flatten_macro_illumination(macro_rgba[:, :, :3])

    sw_h, sw_w = flat_swatch.shape[:2]
    swatch_rgba = np.concatenate([flat_swatch, np.full((sw_h, sw_w, 1), 255, dtype=np.uint8)], axis=2)
    try:
        fft_info = measure_fft_columns(swatch_rgba, (0, 0, sw_w, sw_h), min_cols=4, max_cols=max(8, sw_w // 3))
        swatch_pitch = float(fft_info["pitch_px"])
    except ValueError as exc:
        return (
            np.zeros((h, w, 3), dtype=np.uint8),
            np.zeros((h, w), dtype=np.uint8),
            {"l3_auto_disabled": True, "pitch_px": None, "reason": f"macro_fft_unmeasurable: {exc}"},
        )

    # Closed-loop post-downsample frequency calibration (handles 2-yarn basketweave fundamentals cleanly)
    _, nom_pitch = _tile_toroidal_or_seamless(flat_swatch, swatch_pitch, 64, 64)
    core_src_w = max(32, int(round(target_columns * nom_pitch)))
    probe_dst_w = max(16, int(round(float(x1 - x0))))
    if dst_quad is None and probe_dst_w >= 32:
        probe_sheet, _ = _tile_toroidal_or_seamless(flat_swatch, swatch_pitch, core_src_w + 16, 64)
        probe_res = np.asarray(
            Image.fromarray(probe_sheet[:64, :core_src_w], mode="RGB").resize((probe_dst_w, 64), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        probe_rgba = np.concatenate([probe_res, np.full((64, probe_dst_w, 1), 255, dtype=np.uint8)], axis=2)
        try:
            obs_cols = float(
                measure_fft_columns(probe_rgba, (0, 0, probe_dst_w, 64), min_cols=max(4, min(8, int(target_columns) // 2)), max_cols=max(16, probe_dst_w // 2 - 2))["columns_float"]
            )
            if obs_cols >= 2.0 and abs(obs_cols - float(target_columns)) > 0.45:
                core_src_w = max(32, int(round(core_src_w * (float(target_columns) / obs_cols))))
        except ValueError:
            pass

    if dst_quad is not None and len(dst_quad) == 4:
        qpts = [(float(p[0]), float(p[1])) for p in dst_quad]
        u_len = 0.5 * (math.hypot(qpts[1][0] - qpts[0][0], qpts[1][1] - qpts[0][1]) + math.hypot(qpts[2][0] - qpts[3][0], qpts[2][1] - qpts[3][1]))
        v_len = 0.5 * (math.hypot(qpts[3][0] - qpts[0][0], qpts[3][1] - qpts[0][1]) + math.hypot(qpts[2][0] - qpts[1][0], qpts[2][1] - qpts[1][1]))
        aspect = v_len / max(1.0, u_len)
    else:
        aspect = float(max(1, y1 - y0)) / max(1.0, float(x1 - x0))
    core_src_h = max(32, int(round(core_src_w * aspect)))

    # Expand texture sheet outward by pad_px margin so feather band never samples black (0,0,0)
    px0, py0 = max(0, x0 - pad_px), max(0, y0 - pad_px)
    px1, py1 = min(w, x1 + pad_px), min(h, y1 + pad_px)
    scale_x = core_src_w / max(1.0, float(x1 - x0))
    scale_y = core_src_h / max(1.0, float(y1 - y0))
    margin_src = max(16, int(round(max(scale_x, scale_y) * float(pad_px + 4))))
    ext_src_w = max(32, int(round((px1 - px0) * scale_x)))
    ext_src_h = max(32, int(round((py1 - py0) * scale_y)))

    tiled_w = max(ext_src_w + 32, core_src_w + 2 * margin_src + 32)
    tiled_h = max(ext_src_h + 32, core_src_h + 2 * margin_src + 32)
    tiled, _ = _tile_toroidal_or_seamless(flat_swatch, swatch_pitch, tiled_w, tiled_h)

    warped = base_l2_rgb.copy()
    if dst_quad is not None and len(dst_quad) == 4:
        m = float(margin_src)
        src_pts = [
            (m, m),
            (m + float(core_src_w), m),
            (m + float(core_src_w), m + float(core_src_h)),
            (m, m + float(core_src_h)),
        ]
        dst_pts = [(float(p[0]) * 2.0, float(p[1]) * 2.0) for p in dst_quad]
        coeffs = _solve_perspective_coeffs(dst_pts, src_pts)
        th, tw = tiled.shape[:2]
        warped_rgba = (
            Image.fromarray(
                np.concatenate([tiled, np.full((th, tw, 1), 255, dtype=np.uint8)], axis=2),
                mode="RGBA",
            )
            .transform((w * 2, h * 2), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)
            .resize((w, h), Image.Resampling.LANCZOS)
        )
        w_arr = np.asarray(warped_rgba, dtype=np.uint8)
        w_alpha = (w_arr[:, :, 3:4].astype(np.float64)) / 255.0
        warped = np.clip(np.rint(warped.astype(np.float64) * (1.0 - w_alpha) + w_arr[:, :, :3].astype(np.float64) * w_alpha), 0, 255).astype(np.uint8)
    else:
        src_crop = tiled[:ext_src_h, :ext_src_w]
        resized_im = Image.fromarray(src_crop, mode="RGB").resize(
            (max(1, px1 - px0), max(1, py1 - py0)), Image.Resampling.LANCZOS
        )
        warped[py0:py1, px0:px1] = np.asarray(resized_im, dtype=np.uint8)

    valid = material_mask_u8 > 32
    lab = srgb_to_lab(warped)
    if target_lab is not None and np.any(valid):
        cur_mean = np.mean(lab[valid], axis=0)
        tgt = np.asarray(target_lab, dtype=np.float64)
        lab[:, :, 0] = np.clip(lab[:, :, 0] + (tgt[0] - cur_mean[0]), 0.0, 100.0)
        lab[:, :, 1] = np.clip(lab[:, :, 1] + (tgt[1] - cur_mean[1]), -127.0, 127.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + (tgt[2] - cur_mean[2]), -127.0, 127.0)

    # Transfer ONLY real optical low-frequency illumination already present inside base_l2_rgb[valid]
    # (zero synthetic mask-AO or procedural gradient shading; on flat input lum_gain == 1.0 everywhere)
    raw_lum = np.asarray(Image.fromarray(base_l2_rgb, mode="RGB").convert("L"), dtype=np.float64)
    mean_base = float(np.mean(raw_lum[valid])) if np.any(valid) else 128.0
    filled_lum = np.where(valid, raw_lum, mean_base)
    base_lum = np.asarray(
        Image.fromarray(np.clip(np.rint(filled_lum), 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=18.0)),
        dtype=np.float64,
    )
    lum_gain = np.clip(base_lum / max(20.0, mean_base), 0.78, 1.18)

    lab[:, :, 0] = np.clip(lab[:, :, 0] * lum_gain, 0.0, 100.0)
    if target_lab is not None and np.any(valid):
        post_l = float(np.mean(lab[valid, 0]))
        lab[:, :, 0] = np.clip(lab[:, :, 0] + (float(target_lab[0]) - post_l), 0.0, 100.0)

    baked_rgb = lab_to_srgb(lab)
    if feather_px > 0.0:
        soft_mask = np.asarray(
            Image.fromarray(material_mask_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=float(feather_px))),
            dtype=np.uint8,
        )
        # Clip Gaussian tail strictly to ceil(3*feather_px) dilated support matching G6 Mode B
        bin_m = (material_mask_u8 > 0).astype(np.uint8) * 255
        support = np.asarray(
            Image.fromarray(bin_m, mode="L").filter(ImageFilter.MaxFilter(pad_px * 2 + 1)),
            dtype=np.uint8,
        ) > 0
        feathered_mask = np.where(support, soft_mask, 0).astype(np.uint8)
        feathered_mask = np.ascontiguousarray(feathered_mask)
    else:
        feathered_mask = np.ascontiguousarray(material_mask_u8.copy())

    return (
        np.ascontiguousarray(baked_rgb),
        feathered_mask,
        {
            "l3_auto_disabled": False,
            "pitch_px": round(min_local_pitch, 4),
            "target_columns": int(target_columns),
        },
    )
