#!/usr/bin/env python3
"""
Material-aware Quality Verification, 200%/400% Zoom Compare, and Contact Sheet.
CRITICAL RULE:
- Only calibrated gates for the active engine can hard-block (FAIL).
- Uncalibrated metrics (ΔE00, ΔL*, Laplacian ratio, FFT weave columns, text contrast)
  are strictly REPORT-ONLY with warnings until calibrated on golden pass/fail pairs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.state import decode_rgb, save_png
from vendor.color_lab import ciede2000, measure_fft_columns, srgb_to_lab


def laplacian_variance(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    gray = 0.299 * rgb[..., 0].astype(np.float64) + 0.587 * rgb[..., 1].astype(np.float64) + 0.114 * rgb[..., 2].astype(np.float64)
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    if mask is not None:
        inner = mask[1:-1, 1:-1] > 128
        if np.any(inner):
            return float(np.var(lap[inner]))
    return float(np.var(lap))


def _scan_mask_boundary_hard_edges(orig_rgb: np.ndarray, out_rgb: np.ndarray, mask_u8: np.ndarray) -> int:
    """Automatically scans a narrow band around the mask boundary for new hard edges (no hand-drawn box needed)."""
    m_im = Image.fromarray(mask_u8, mode="L")
    dil = np.asarray(m_im.filter(ImageFilter.MaxFilter(9)), dtype=np.uint8)
    ero = np.asarray(m_im.filter(ImageFilter.MinFilter(9)), dtype=np.uint8)
    band = (dil > 16) & (ero < 240)
    if not np.any(band):
        return 0

    o_g = orig_rgb.astype(np.float32).mean(axis=-1)
    r_g = out_rgb.astype(np.float32).mean(axis=-1)
    go = np.abs(o_g[:, 1:] - o_g[:, :-1])
    gr = np.abs(r_g[:, 1:] - r_g[:, :-1])
    b_x = band[:, 1:] & band[:, :-1]
    new_h = int(np.sum(b_x & ((gr - go) > 28.0) & (gr > 35.0)))

    gov = np.abs(o_g[1:, :] - o_g[:-1, :])
    grv = np.abs(r_g[1:, :] - r_g[:-1, :])
    b_y = band[1:, :] & band[:-1, :]
    new_v = int(np.sum(b_y & ((grv - gov) > 28.0) & (grv > 35.0)))
    return new_h + new_v


def evaluate_recolor(
    orig_path: Path,
    out_path: Path,
    ref_path: Path | None,
    product_mask: np.ndarray | None,
    text_mask: np.ndarray | None,
    calibrated_gates: list[str] | tuple[str, ...],
    cfg: dict[str, Any],
    material: str = "solid_tpu",
) -> dict[str, Any]:
    """
    Runs both calibrated blocking checks and report-only diagnostic metrics.
    Returns structured dict with `passed` (bool), `blocking_failures`, `warnings`, `metrics`.
    """
    gates_cfg = cfg.get("gates", {})
    ro_cfg = gates_cfg.get("report_only", {})
    calibrated = set(calibrated_gates or [])

    orig = decode_rgb(orig_path)
    out = decode_rgb(out_path)

    blocking_failures: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, Any] = {}

    # 1. Size check (always blocking)
    if orig.shape != out.shape:
        blocking_failures.append(f"size_mismatch: orig {orig.shape[:2]} vs out {out.shape[:2]}")
        return {
            "passed": False,
            "blocking_failures": blocking_failures,
            "warnings": warnings,
            "metrics": metrics,
        }
    metrics["size"] = [int(orig.shape[1]), int(orig.shape[0])]

    # Combine allowed edit mask (product + text)
    h, w = orig.shape[:2]
    allowed = np.zeros((h, w), dtype=np.uint8)
    if product_mask is not None:
        allowed = np.maximum(allowed, product_mask)
    if text_mask is not None:
        allowed = np.maximum(allowed, text_mask)

    # 2. Outside-mask invariance
    if np.any(allowed > 8):
        dil = np.asarray(Image.fromarray(allowed, mode="L").filter(ImageFilter.MaxFilter(9)), dtype=np.uint8)
        outside = dil <= 8
        if np.any(outside):
            diff_out = np.abs(orig[outside].astype(np.float32) - out[outside].astype(np.float32)).mean(axis=-1)
            out_mean = float(diff_out.mean())
            out_p99 = float(np.percentile(diff_out, 99.5))
            out_worst = float(diff_out.max())
            metrics["outside_mean_diff"] = round(out_mean, 3)
            metrics["outside_p995_diff"] = round(out_p99, 2)
            metrics["outside_worst_diff"] = round(out_worst, 1)

            limit = float(gates_cfg.get("e1_outside_mean_max", 2.0))
            if "outside_mean" in calibrated and out_mean > limit:
                blocking_failures.append(f"outside_mean_diff {out_mean:.2f} > {limit}")
            if out_worst > float(gates_cfg.get("e1_outside_worst_warn", 25.0)):
                warnings.append(f"outside_worst_pixel_drift={out_worst:.1f} (check local bleed outside mask)")
    else:
        changed = np.abs(orig.astype(np.float32) - out.astype(np.float32)).mean(axis=-1) > 8.0
        metrics["changed_pixel_pct"] = round(float(changed.mean() * 100.0), 2)

    # 3. Color metrics (multi-pixel ROI inside product_mask vs ref)
    if ref_path and Path(ref_path).exists() and product_mask is not None and np.any(product_mask > 128):
        ref = decode_rgb(Path(ref_path))
        out_lab = srgb_to_lab(out)
        ref_lab = srgb_to_lab(ref)
        roi = product_mask > 128
        out_mean_lab = out_lab[roi].mean(axis=0)
        # Sample central non-near-white/non-near-black pixels of ref as reference ROI
        ref_l = ref_lab[..., 0]
        ref_c = np.sqrt(ref_lab[..., 1] ** 2 + ref_lab[..., 2] ** 2)
        ref_roi = (ref_l > 12.0) & (ref_l < 95.0) & (ref_c > 3.0)
        if not np.any(ref_roi):
            ref_roi = (ref_l > 5.0) & (ref_l < 97.0)
        ref_mean_lab = ref_lab[ref_roi].mean(axis=0) if np.any(ref_roi) else ref_lab.reshape(-1, 3).mean(axis=0)

        de_ab = float(math.hypot(out_mean_lab[1] - ref_mean_lab[1], out_mean_lab[2] - ref_mean_lab[2]))
        de00 = float(ciede2000(out_mean_lab.reshape(1, 3), ref_mean_lab.reshape(1, 3))[0])
        dl = float(out_mean_lab[0] - ref_mean_lab[0])
        metrics["chroma_de_ab"] = round(de_ab, 2)
        metrics["report_only_delta_e00"] = round(de00, 2)
        metrics["report_only_delta_l"] = round(dl, 2)
        metrics["out_mean_l"] = round(float(out_mean_lab[0]), 2)

        if "chroma_de_ab" in calibrated and de_ab > float(gates_cfg.get("e1_chroma_de_ab_max", 8.0)):
            blocking_failures.append(f"chroma_de_ab {de_ab:.2f} > {gates_cfg.get('e1_chroma_de_ab_max', 8.0)}")
        if de00 > float(ro_cfg.get("delta_e00_warn", 4.0)):
            warnings.append(f"[report-only] delta_e00={de00:.2f} (not yet calibrated to block)")
        if abs(dl) > float(ro_cfg.get("lightness_diff_warn", 10.0)):
            warnings.append(f"[report-only] lightness_diff={dl:+.2f} (check scene lighting vs target tone)")

    # 4. Automatic boundary seam scan
    if product_mask is not None and np.any(product_mask > 16):
        seams = _scan_mask_boundary_hard_edges(orig, out, product_mask)
        metrics["boundary_new_hard_edges"] = seams
        if "seam_hard_edges" in calibrated and seams > int(gates_cfg.get("e1_seam_hard_edges_max", 30)):
            blocking_failures.append(f"boundary_new_hard_edges {seams} > {gates_cfg.get('e1_seam_hard_edges_max', 30)}")

    # 5. Structure & texture fidelity (report-only until calibrated)
    lap_orig = laplacian_variance(orig, product_mask)
    lap_out = laplacian_variance(out, product_mask)
    lap_ratio = (lap_out / max(lap_orig, 1e-6)) if lap_orig > 1e-6 else 1.0
    metrics["report_only_laplacian_ratio"] = round(lap_ratio, 3)
    if lap_ratio < float(ro_cfg.get("laplacian_ratio_warn", 0.65)):
        warnings.append(f"[report-only] laplacian_sharpness_ratio={lap_ratio:.3f} (possible blur/smearing)")

    if material in {"woven_fabric", "multitone_weave"} and product_mask is not None and np.any(product_mask > 128):
        ys, xs = np.where(product_mask > 128)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        try:
            fft_orig = measure_fft_columns(orig, bbox, mask=product_mask > 128)
            fft_out = measure_fft_columns(out, bbox, mask=product_mask > 128)
            metrics["report_only_fft_orig"] = fft_orig
            metrics["report_only_fft_out"] = fft_out
        except Exception:
            pass

    return {
        "passed": len(blocking_failures) == 0,
        "blocking_failures": blocking_failures,
        "warnings": warnings,
        "metrics": metrics,
    }


def make_zoom_compare(
    orig_path: Path,
    out_path: Path,
    bbox: tuple[int, int, int, int],
    save_path: Path,
    ref_path: Path | None = None,
    zoom: int = 2,
) -> Path:
    """Generates a 200%/400% nearest-neighbor side-by-side zoom comparison card."""
    orig = Image.open(orig_path).convert("RGB")
    out = Image.open(out_path).convert("RGB")
    x0, y0, x1, y1 = bbox
    c_orig = orig.crop((x0, y0, x1, y1))
    c_out = out.crop((x0, y0, x1, y1))
    cw, ch = c_orig.size
    zw, zh = max(1, cw * zoom), max(1, ch * zoom)

    p_orig = c_orig.resize((zw, zh), Image.Resampling.NEAREST)
    p_out = c_out.resize((zw, zh), Image.Resampling.NEAREST)

    # Amplified diff crop
    a1 = np.asarray(c_orig, dtype=np.float32)
    a2 = np.asarray(c_out, dtype=np.float32)
    dm = np.clip(np.abs(a1 - a2).mean(axis=-1) * 5.0, 0, 255).astype(np.uint8)
    p_diff = Image.fromarray(np.stack([dm, np.zeros_like(dm), 255 - dm], axis=-1), mode="RGB").resize(
        (zw, zh), Image.Resampling.NEAREST
    )

    panels = [("ORIG", p_orig), ("RECOLOR", p_out), ("DIFF x5", p_diff)]
    if ref_path and Path(ref_path).exists():
        ref = Image.open(ref_path).convert("RGB")
        rw, rh = ref.size
        rc = ref.crop((rw // 4, rh // 4, (3 * rw) // 4, (3 * rh) // 4)).resize((zw, zh), Image.Resampling.BILINEAR)
        panels.append(("REF", rc))

    header_h = 28
    pad = 8
    total_w = len(panels) * zw + (len(panels) + 1) * pad
    total_h = zh + header_h + 2 * pad
    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, im) in enumerate(panels):
        px = pad + idx * (zw + pad)
        draw.text((px + 4, 6), f"{label} ({zoom * 100}%)", fill=(235, 235, 240))
        canvas.paste(im, (px, header_h + pad))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path, format="PNG")
    return save_path


def make_contact_sheet(
    items: list[dict[str, Any]],
    save_path: Path,
    cols: int = 4,
    thumb_px: int = 360,
    l_spread_warn: float = 6.0,
) -> dict[str, Any]:
    """
    Generates a contact sheet across shots with status borders (PASS/HOLD/FAIL/DRAFT)
    and flags lightness spread warnings across shots of the same target color.
    """
    if not items:
        raise ValueError("No items provided for contact sheet.")

    border_colors = {
        "APPROVED": (34, 197, 94),
        "CANDIDATE_READY": (59, 130, 246),
        "DRAFT_ONLY": (234, 179, 8),
        "HOLD_STOP_LOSS": (239, 68, 68),
        "NEEDS_FIX": (249, 115, 22),
    }

    rows = (len(items) + cols - 1) // cols
    cell_w = thumb_px + 20
    cell_h = thumb_px + 54
    canvas = Image.new("RGB", (cols * cell_w + 20, rows * cell_h + 44), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)

    l_by_color: dict[str, list[float]] = {}
    for idx, it in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = 10 + c * cell_w
        y0 = 36 + r * cell_h
        img_p = Path(it["image_path"])
        im = Image.open(img_p).convert("RGB")
        im.thumbnail((thumb_px, thumb_px), Image.Resampling.LANCZOS)

        st = it.get("status", "CANDIDATE_READY")
        bcol = border_colors.get(st, (148, 163, 184))
        draw.rectangle([x0, y0, x0 + thumb_px + 8, y0 + thumb_px + 8], outline=bcol, width=4)
        ox = x0 + 4 + (thumb_px - im.size[0]) // 2
        oy = y0 + 4 + (thumb_px - im.size[1]) // 2
        canvas.paste(im, (ox, oy))

        l_val = it.get("mean_l")
        if l_val is not None:
            l_by_color.setdefault(str(it.get("target_color", "")), []).append(float(l_val))
        caption = f"{it['shot_id']} [{st}]"
        if l_val is not None:
            caption += f" L*={l_val:.1f}"
        draw.text((x0 + 4, y0 + thumb_px + 14), caption[:42], fill=(235, 235, 240))

    spread_warnings: list[str] = []
    for color, vals in l_by_color.items():
        if len(vals) >= 2:
            sp = max(vals) - min(vals)
            if sp > l_spread_warn:
                spread_warnings.append(f"color={color}: L* spread {sp:.1f} > {l_spread_warn}")

    header = f"Recolor Contact Sheet ({len(items)} shots)"
    if spread_warnings:
        header += " | WARN: " + "; ".join(spread_warnings)
    draw.text((14, 10), header[:120], fill=(250, 204, 21) if spread_warnings else (235, 235, 240))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path, format="PNG")
    return {"contact_sheet": str(save_path), "count": len(items), "spread_warnings": spread_warnings}
