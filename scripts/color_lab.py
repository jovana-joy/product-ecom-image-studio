#!/usr/bin/env python3
"""
Deterministic D65 sRGB <-> CIELAB conversion, CIE Delta E 2000 (verified against
all 34 Sharma, Wu & Dalal 2005 benchmark pairs), ROI color statistics, and
mask-aware 1D Hann-windowed FFT dimensionless weave/texture column counter.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

_XN, _YN, _ZN = 0.95047, 1.00000, 1.08883
_DELTA = 6.0 / 29.0
_DELTA3 = _DELTA ** 3
_INV_3DELTA2 = 1.0 / (3.0 * _DELTA * _DELTA)


def srgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) to float64 CIE L*a*b* (..., 3)."""
    rgb = np.asarray(rgb_u8, dtype=np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _XN
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / _YN
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _ZN

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > _DELTA3, np.cbrt(t), t * _INV_3DELTA2 + 4.0 / 29.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert float64 CIE L*a*b* (..., 3) to uint8 sRGB (..., 3)."""
    arr = np.asarray(lab, dtype=np.float64)
    L, a, b_ch = arr[..., 0], arr[..., 1], arr[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b_ch / 200.0

    def finv(t: np.ndarray) -> np.ndarray:
        return np.where(t > _DELTA, t ** 3, 3.0 * _DELTA * _DELTA * (t - 4.0 / 29.0))

    x = _XN * finv(fx)
    y = _YN * finv(fy)
    z = _ZN * finv(fz)

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = np.clip(np.stack([r_lin, g_lin, b_lin], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def ciede2000(
    lab1: np.ndarray | list[float] | tuple[float, ...],
    lab2: np.ndarray | list[float] | tuple[float, ...],
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> np.ndarray:
    """Exact CIE Delta E 2000 color difference (Sharma, Wu & Dalal 2005)."""
    p1 = np.asarray(lab1, dtype=np.float64)
    p2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = p1[..., 0], p1[..., 1], p1[..., 2]
    L2, a2, b2 = p2[..., 0], p2[..., 1], p2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where(C1p == 0.0, 0.0, h1p)
    h2p = np.where(C2p == 0.0, 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p

    dh_raw = h2p - h1p
    dhp = np.where(
        (C1p * C2p) == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)

    h_sum = h1p + h2p
    hp_bar = np.where(
        (C1p * C2p) == 0.0,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )

    dtheta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    Lm50_2 = (Lp_bar - 50.0) ** 2
    SL = 1.0 + (0.015 * Lm50_2) / np.sqrt(20.0 + Lm50_2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    tL = dLp / (kL * SL)
    tC = dCp / (kC * SC)
    tH = dHp / (kH * SH)
    return np.sqrt(tL * tL + tC * tC + tH * tH + RT * tC * tH)


def verify_sharma_2005_vectors() -> tuple[bool, float]:
    """Self-test against all 34 official Sharma, Wu & Dalal (2005) Table 1 benchmark pairs."""
    pairs = [
        ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
        ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
        ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
        ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
        ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
        ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
        ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
        ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
        ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
        ((50.0000, -0.0010, 2.4900), (50.0000, 0.0010, -2.4900), 4.8045),
        ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
        ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
        ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
        ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
        ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
        ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
        ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
        ((50.0000, 2.5000, 0.0000), (50.0000, 3.2972, 0.0000), 1.0000),
        ((50.0000, 2.5000, 0.0000), (50.0000, 1.8634, 0.5757), 1.0000),
        ((50.0000, 2.5000, 0.0000), (50.0000, 3.2592, 0.3350), 1.0000),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
        ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
        ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
        ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
        ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
        ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
        ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
        ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
        ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
        ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
    ]
    max_err = max(abs(float(ciede2000(p1, p2)) - exp) for p1, p2, exp in pairs)
    return max_err < 1e-4, max_err


def _smooth_rgba_roi(rgba_u8: np.ndarray, bbox: list[int] | tuple[int, int, int, int], smooth_radius: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = [int(v) for v in bbox]
    h, w = rgba_u8.shape[:2]
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Empty or out-of-bounds ROI bbox: {bbox}")
    patch_rgb = rgba_u8[y0:y1, x0:x1, :3]
    patch_a = rgba_u8[y0:y1, x0:x1, 3]
    valid = patch_a > 16
    if not np.any(valid):
        raise ValueError(f"ROI {bbox} contains only transparent pixels")
    if smooth_radius > 0.0 and min(patch_rgb.shape[:2]) >= 8:
        eff_r = float(smooth_radius)
        if min(patch_rgb.shape[:2]) >= 128:
            # Spectrophotometer aperture spans ~1 macro weave period on high-res woven ROIs while keeping full pixel grid
            eff_r = max(eff_r, min(11.0, min(patch_rgb.shape[:2]) / 38.0))
        fill_rgb = patch_rgb.copy()
        if not np.all(valid):
            mean_c = np.rint(np.mean(patch_rgb[valid], axis=0)).astype(np.uint8)
            fill_rgb[~valid] = mean_c
        smoothed = np.asarray(
            Image.fromarray(fill_rgb, mode="RGB").filter(ImageFilter.GaussianBlur(radius=eff_r)),
            dtype=np.uint8,
        )
    else:
        smoothed = patch_rgb
    return smoothed, valid


def roi_lab_mean(rgba_u8: np.ndarray, bbox: list[int] | tuple[int, int, int, int], smooth_radius: float = 3.0) -> list[float]:
    smoothed, valid = _smooth_rgba_roi(rgba_u8, bbox, smooth_radius=smooth_radius)
    lab = srgb_to_lab(smoothed[valid])
    mean_vec = np.mean(lab, axis=0)
    return [round(float(v), 4) for v in mean_vec]


def roi_shading_ratio_grid(
    rgba_u8: np.ndarray,
    bbox: list[int] | tuple[int, int, int, int],
    grid_size: int = 16,
) -> list[list[float]]:
    """Capture dimensionless 2D studio lightness envelope L*(i,j) / mean(L*) over valid opaque ROI pixels."""
    smoothed, valid = _smooth_rgba_roi(rgba_u8, bbox, smooth_radius=2.0)
    ph, pw = smoothed.shape[:2]
    g = max(2, min(int(grid_size), pw, ph))
    fill_rgb = smoothed.copy()
    if not np.all(valid):
        fill_rgb[~valid] = np.rint(np.mean(smoothed[valid], axis=0)).astype(np.uint8)
    sub = Image.fromarray(fill_rgb, mode="RGB").resize((g, g), Image.Resampling.BOX)
    lab = srgb_to_lab(np.asarray(sub, dtype=np.uint8))
    mean_l = max(5.0, float(np.mean(srgb_to_lab(smoothed[valid])[:, 0])))
    rel = lab[:, :, 0] / mean_l
    return [[round(float(v), 5) for v in row] for row in rel]


def roi_delta_e00_stats(
    rgba_u8: np.ndarray,
    ref_lab: list[float] | tuple[float, float, float],
    bbox: list[int] | tuple[int, int, int, int],
    smooth_radius: float = 3.0,
    shading_ratio_grid: list[list[float]] | None = None,
) -> dict[str, float]:
    smoothed, valid = _smooth_rgba_roi(rgba_u8, bbox, smooth_radius=smooth_radius)
    ph, pw = smoothed.shape[:2]
    lab_full = srgb_to_lab(smoothed)
    tgt = np.asarray(ref_lab, dtype=np.float64)

    if shading_ratio_grid is not None:
        rel_l = np.asarray(shading_ratio_grid, dtype=np.float32)
        if rel_l.ndim == 2 and rel_l.shape[0] >= 2 and rel_l.shape[1] >= 2:
            rel_up = np.asarray(
                Image.fromarray(rel_l, mode="F").resize((pw, ph), Image.Resampling.BILINEAR),
                dtype=np.float64,
            )
            exp_full = np.empty_like(lab_full)
            exp_full[:, :, 0] = np.clip(tgt[0] * rel_up, 0.0, 100.0)
            exp_full[:, :, 1] = tgt[1]
            exp_full[:, :, 2] = tgt[2]
            de = ciede2000(lab_full[valid], exp_full[valid])
            return {
                "mean": round(float(np.mean(de)), 4),
                "p95": round(float(np.percentile(de, 95)), 4),
                "max": round(float(np.max(de)), 4),
            }

    de = ciede2000(lab_full[valid], tgt)
    return {
        "mean": round(float(np.mean(de)), 4),
        "p95": round(float(np.percentile(de, 95)), 4),
        "max": round(float(np.max(de)), 4),
    }


def measure_fft_columns(
    rgba_u8: np.ndarray,
    bbox: list[int] | tuple[int, int, int, int],
    mask_u8: np.ndarray | None = None,
    min_cols: int = 8,
    max_cols: int = 600,
) -> dict[str, float | int]:
    """
    Measure total periodic vertical columns across bbox width (x1 - x0) inside valid
    backplate mask/alpha using averaged row-wise 1D Hann-windowed FFT power spectrum.
    Explicit masks must match image shape and contain valid pixels inside bbox.
    """
    x0, y0, x1, y1 = [int(v) for v in bbox]
    h, w = rgba_u8.shape[:2]
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    width_px = x1 - x0
    height_px = y1 - y0
    if width_px < 16 or height_px < 8:
        raise ValueError(f"Backplate FFT bbox too small: {bbox}")

    crop_rgb = rgba_u8[y0:y1, x0:x1, :3].astype(np.float64)
    valid_mask = rgba_u8[y0:y1, x0:x1, 3] > 16
    if mask_u8 is not None:
        if mask_u8.shape != (h, w):
            raise ValueError(f"Explicit backplate mask shape {mask_u8.shape} does not match image shape {(h, w)}")
        m_sub = mask_u8[y0:y1, x0:x1] > 127
        if not np.any(m_sub):
            raise ValueError(f"Explicit backplate mask has zero active pixels inside FFT bbox {bbox}")
        valid_mask = valid_mask & m_sub

    valid_rows = np.mean(valid_mask, axis=1) >= 0.5
    if int(np.sum(valid_rows)) < 4:
        raise ValueError("Backplate mask has fewer than 4 valid rows for FFT measurement")

    lum = 0.299 * crop_rgb[:, :, 0] + 0.587 * crop_rgb[:, :, 1] + 0.114 * crop_rgb[:, :, 2]
    lp = np.asarray(
        Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=8.0)),
        dtype=np.float64,
    )
    hp = np.where(valid_mask, lum - lp, 0.0)[valid_rows]
    if float(np.std(hp)) < 0.25:
        raise ValueError("Insufficient high-frequency periodic texture energy in backplate ROI (flat/blank surface)")

    window = np.hanning(width_px)[None, :]
    spec = np.abs(np.fft.rfft(hp * window, axis=1)) ** 2
    mean_power = np.mean(spec, axis=0)

    lo = max(2, int(min_cols))
    hi = min(len(mean_power) - 2, int(max_cols), max(lo + 1, width_px // 2 - 1))
    if hi <= lo:
        raise ValueError(f"Insufficient FFT frequency range [{lo}, {hi}] for width {width_px}")

    sub = mean_power[lo : hi + 1]
    peak_rel = int(np.argmax(sub))
    peak_val = float(sub[peak_rel])
    med_val = float(np.median(sub))
    if peak_val <= 0.0 or (med_val > 0.0 and (peak_val / med_val) < 2.2):
        raise ValueError(f"Low FFT periodic confidence (peak/median SNR={peak_val / max(1e-9, med_val):.2f} < 2.2)")

    k_peak = lo + peak_rel
    if 0 < k_peak < len(mean_power) - 1:
        y_m1, y_0, y_p1 = mean_power[k_peak - 1], mean_power[k_peak], mean_power[k_peak + 1]
        denom = y_m1 - 2.0 * y_0 + y_p1
        delta = 0.5 * (y_m1 - y_p1) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0

    exact_cols = float(k_peak) + delta
    cols_int = int(round(exact_cols))
    pitch_px = float(width_px) / max(1.0, exact_cols)
    return {
        "columns": cols_int,
        "columns_float": round(exact_cols, 3),
        "pitch_px": round(pitch_px, 4),
        "width_px": width_px,
    }
