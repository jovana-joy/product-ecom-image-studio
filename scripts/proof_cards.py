#!/usr/bin/env python3
"""
Visual Proof Cards & Pre-Edit Redline Proof (v0.2):
- Redline Proof (批注清样): side-by-side [① 实拍原件局部对照 | ② 原图画线标明：红线只改这里 / 青线锁死不动]
  generated BEFORE any non-text edit so human and AI align 100% on physical structure & edit boundary.
- V1: 1px #00FFFF cyan contour overlay along mask edges (diagnostic card inside .studio/)
- V2: 1:1 side-by-side hardware crop vs real source photo + Laplacian variance ratio
- V3: 300% nearest-neighbor 3-panel slice + 180x180 thumbnail
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from state import EXIT_HOLD, EXIT_OK, decode_rgba, mask_sha256, rgba_sha256, save_rgba_png


def laplacian_variance(rgb_or_gray: np.ndarray) -> float:
    """Compute discrete 3x3 Laplacian variance on luminance channel."""
    arr = np.asarray(rgb_or_gray, dtype=np.float64)
    if arr.ndim == 3:
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    else:
        gray = arr
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return 0.0
    center = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(np.var(lap))


def _load_cjk_font(font_path: Path | str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path and Path(font_path).is_file():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    default_bundled = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansCJKsc-Regular.otf"
    if default_bundled.is_file():
        try:
            return ImageFont.truetype(str(default_bundled), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def build_redline_proof_card(
    current_rgba: np.ndarray | Path | str,
    raw_source_path: Path | str,
    edit_mask_u8: np.ndarray,
    out_path: Path | str,
    edit_summary: str,
    keep_summary: str = "青线外全部区域锁死不动（0像素漂移）",
    raw_crop_bbox: list[int] | tuple[int, int, int, int] | None = None,
    cjk_font_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Build a crystal-clear Redline Proof (批注清样) before executing any non-text revision:
    - Left panel: 1:1 / aspect-fitted real DSLR product photo crop around the target structure
    - Right panel: Current image crop around edit_mask_u8 with bold RED contour (#EF4444 = 本次只改红线内)
      and CYAN boundary (#06B6D4 = 外围锁死不动), plus plain-Chinese callout header.
    """
    cur = decode_rgba(current_rgba, apply_exif=False)
    raw = decode_rgba(raw_source_path, apply_exif=True)
    msk = (np.asarray(edit_mask_u8, dtype=np.uint8) > 0).astype(np.uint8) * 255
    h, w = cur.shape[:2]
    if msk.shape != (h, w):
        raise ValueError(f"edit_mask shape {msk.shape} != current image {(h, w)}")
    ys, xs = np.where(msk > 0)
    if len(xs) == 0:
        raise ValueError("edit_mask has zero active pixels; cannot build Redline Proof")

    mx0, my0, mx1, my1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    pad_ctx = max(96, int(round(0.35 * max(mx1 - mx0, my1 - my0))))
    cx0, cy0 = max(0, mx0 - pad_ctx), max(0, my0 - pad_ctx)
    cx1, cy1 = min(w, mx1 + pad_ctx), min(h, my1 + pad_ctx)
    panel_size = 640

    # Prepare annotated right panel (current image crop + 3px RED mask contour + 2px CYAN outer lock ring)
    cur_annot = cur[:, :, :3].copy()
    msk_im = Image.fromarray(msk, mode="L")
    dil = np.asarray(msk_im.filter(ImageFilter.MaxFilter(5)), dtype=np.uint8)
    ero = np.asarray(msk_im.filter(ImageFilter.MinFilter(3)), dtype=np.uint8)
    cyan_dil = np.asarray(Image.fromarray(dil, mode="L").filter(ImageFilter.MaxFilter(5)), dtype=np.uint8)
    red_ring = (dil > 0) & (ero == 0)
    cyan_ring = (cyan_dil > 0) & (dil == 0)
    # Semi-transparent red tint inside mask + crisp solid red outline + outer cyan lock ring
    inside = msk > 0
    cur_annot[inside, 0] = np.clip(cur_annot[inside, 0].astype(np.int32) * 0.82 + 239 * 0.18, 0, 255).astype(np.uint8)
    cur_annot[inside, 1] = np.clip(cur_annot[inside, 1].astype(np.int32) * 0.82 + 68 * 0.18, 0, 255).astype(np.uint8)
    cur_annot[inside, 2] = np.clip(cur_annot[inside, 2].astype(np.int32) * 0.82 + 68 * 0.18, 0, 255).astype(np.uint8)
    cur_annot[cyan_ring] = [6, 182, 212]
    cur_annot[red_ring] = [239, 68, 68]

    cur_crop_im = Image.fromarray(cur_annot[cy0:cy1, cx0:cx1], mode="RGB")
    cur_fitted = _fit_rgb_panel(cur_crop_im, panel_size, panel_size)

    rh, rw = raw.shape[:2]
    if raw_crop_bbox is not None:
        rx0, ry0, rx1, ry1 = [int(v) for v in raw_crop_bbox]
        rx0, rx1 = max(0, min(rw, rx0)), max(0, min(rw, rx1))
        ry0, ry1 = max(0, min(rh, ry0)), max(0, min(rh, ry1))
        if rx1 <= rx0 or ry1 <= ry0:
            raise ValueError(f"Invalid raw_crop_bbox {raw_crop_bbox}")
        raw_sub = Image.fromarray(raw[ry0:ry1, rx0:rx1, :3], mode="RGB")
    else:
        sx0 = int(round(cx0 * rw / float(w)))
        sy0 = int(round(cy0 * rh / float(h)))
        sx1 = max(sx0 + 16, int(round(cx1 * rw / float(w))))
        sy1 = max(sy0 + 16, int(round(cy1 * rh / float(h))))
        raw_sub = Image.fromarray(raw[max(0, sy0) : min(rh, sy1), max(0, sx0) : min(rw, sx1), :3], mode="RGB")
    raw_fitted = _fit_rgb_panel(raw_sub, panel_size, panel_size)

    pad = 24
    header_h = 128
    board_w = panel_size * 2 + pad * 3
    board_h = header_h + panel_size + pad * 2
    board = Image.new("RGBA", (board_w, board_h), (20, 24, 33, 255))
    draw = ImageDraw.Draw(board)

    f_title = _load_cjk_font(cjk_font_path, 22)
    f_sub = _load_cjk_font(cjk_font_path, 16)
    draw.text((pad, 16), "动工前批注清样（Redline Proof）— 请确认红线修改范围无误后再执行", fill=(249, 250, 251, 255), font=f_title)
    draw.text((pad, 52), f"【红线内怎么改】：{edit_summary[:64]}", fill=(252, 165, 165, 255), font=f_sub)
    draw.text((pad, 80), f"【青线外留哪里】：{keep_summary[:64]}", fill=(103, 232, 249, 255), font=f_sub)

    y_top = header_h
    board.paste(raw_fitted, (pad, y_top))
    board.paste(cur_fitted, (pad * 2 + panel_size, y_top))
    draw.rectangle([pad - 2, y_top - 2, pad + panel_size + 1, y_top + panel_size + 1], outline=(59, 130, 246, 255), width=2)
    draw.rectangle(
        [pad * 2 + panel_size - 2, y_top - 2, pad * 2 + panel_size * 2 + 1, y_top + panel_size + 1],
        outline=(6, 182, 212, 255),
        width=3,
    )
    draw.text((pad + 10, y_top + 10), "① 实拍原件局部对照", fill=(255, 255, 255, 255), font=f_sub)
    draw.text((pad * 2 + panel_size + 10, y_top + 10), "② 红线内=修改范围 ｜ 青线外=锁死不动", fill=(255, 255, 255, 255), font=f_sub)

    digest = save_rgba_png(out_path, np.asarray(board, dtype=np.uint8))
    return {
        "card_type": "redline_proof",
        "path": str(Path(out_path).resolve()),
        "rgba_sha256": digest,
        "parent_rgba_sha256": rgba_sha256(cur, apply_exif=False),
        "edit_mask_sha256": mask_sha256(msk),
        "edit_bbox": [mx0, my0, mx1, my1],
        "crop_window": [cx0, cy0, cx1, cy1],
    }


def _fit_rgb_panel(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    sw, sh = im.size
    scale = min(target_w / float(max(1, sw)), target_h / float(max(1, sh)))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (34, 39, 49))
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


def build_v1_contour_card(
    composite_rgba: np.ndarray,
    contour_mask_u8: np.ndarray,
    out_path: Path | str,
) -> dict[str, Any]:
    """Draw a crisp 1px #00FFFF cyan boundary along mask > 127 contour."""
    base = decode_rgba(composite_rgba, apply_exif=False).copy()
    msk = (np.asarray(contour_mask_u8, dtype=np.uint8) > 127).astype(np.uint8) * 255
    msk_im = Image.fromarray(msk, mode="L")
    eroded = np.asarray(msk_im.filter(ImageFilter.MinFilter(3)), dtype=np.uint8)
    edge_1px = (msk > 0) & (eroded == 0)
    if not np.any(edge_1px) and np.any(msk > 0):
        edge_1px = msk > 0

    base[edge_1px, 0] = 0
    base[edge_1px, 1] = 255
    base[edge_1px, 2] = 255
    base[edge_1px, 3] = 255

    digest = save_rgba_png(out_path, base)
    return {
        "card_type": "v1_contour",
        "path": str(out_path),
        "rgba_sha256": digest,
        "contour_pixels": int(np.sum(edge_1px)),
    }


def build_v2_hardware_card(
    composite_rgba: np.ndarray,
    output_crop_bbox: list[int] | tuple[int, int, int, int],
    raw_source_path: Path | str,
    raw_crop_bbox: list[int] | tuple[int, int, int, int] | None,
    out_path: Path | str,
    min_ratio: float = 0.60,
) -> tuple[int, dict[str, Any]]:
    comp = decode_rgba(composite_rgba, apply_exif=False)
    ox0, oy0, ox1, oy1 = [int(v) for v in output_crop_bbox]
    oh, ow = comp.shape[:2]
    ox0, ox1 = max(0, min(ow, ox0)), max(0, min(ow, ox1))
    oy0, oy1 = max(0, min(oh, oy0)), max(0, min(oh, oy1))
    if ox1 <= ox0 or oy1 <= oy0:
        raise ValueError(f"Invalid hardware_bbox {output_crop_bbox} for output size {ow}x{oh}")
    out_crop = comp[oy0:oy1, ox0:ox1, :3]
    cw, ch = ox1 - ox0, oy1 - oy0

    raw_rgba = decode_rgba(raw_source_path, apply_exif=True)
    rh, rw = raw_rgba.shape[:2]
    if raw_crop_bbox is not None:
        rx0, ry0, rx1, ry1 = [int(v) for v in raw_crop_bbox]
        rx0, rx1 = max(0, min(rw, rx0)), max(0, min(rw, rx1))
        ry0, ry1 = max(0, min(rh, ry0)), max(0, min(rh, ry1))
        if rx1 <= rx0 or ry1 <= ry0:
            raise ValueError(f"Invalid hardware_raw_bbox {raw_crop_bbox} for raw size {rw}x{rh}")
        raw_sub = raw_rgba[ry0:ry1, rx0:rx1, :3]
    elif (rw, rh) == (ow, oh):
        raw_sub = raw_rgba[oy0:oy1, ox0:ox1, :3]
    else:
        raise ValueError(
            f"hardware_raw_bbox is required when raw source size ({rw}x{rh}) != output size ({ow}x{oh})"
        )

    raw_matched = np.asarray(
        Image.fromarray(raw_sub, mode="RGB").resize((cw, ch), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )

    var_out = laplacian_variance(out_crop)
    var_raw = laplacian_variance(raw_matched)
    if var_raw <= 1e-3:
        ratio = 0.0
        hold = True
    else:
        ratio = var_out / var_raw
        hold = ratio < float(min_ratio)

    pad = 16
    board_w = cw * 2 + pad * 3
    board_h = ch + pad * 2
    board = Image.new("RGBA", (board_w, board_h), (24, 28, 36, 255))
    board.paste(Image.fromarray(out_crop, mode="RGB"), (pad, pad))
    board.paste(Image.fromarray(raw_matched, mode="RGB"), (pad * 2 + cw, pad))

    draw = ImageDraw.Draw(board)
    border_col = (245, 158, 11, 255) if hold else (16, 185, 129, 255)
    draw.rectangle([pad - 2, pad - 2, pad + cw + 1, pad + ch + 1], outline=border_col, width=2)
    draw.rectangle([pad * 2 + cw - 2, pad - 2, pad * 2 + cw * 2 + 1, pad + ch + 1], outline=(59, 130, 246, 255), width=2)

    digest = save_rgba_png(out_path, np.asarray(board, dtype=np.uint8))
    status_code = EXIT_HOLD if hold else EXIT_OK
    return status_code, {
        "card_type": "v2_hardware",
        "path": str(out_path),
        "rgba_sha256": digest,
        "laplacian_var_output": round(var_out, 4),
        "laplacian_var_raw": round(var_raw, 4),
        "laplacian_ratio": round(ratio, 4),
        "min_ratio_threshold": float(min_ratio),
        "hold_triggered": hold,
    }


def build_v3_slices_card(
    before_or_master_rgba: np.ndarray,
    current_rgba: np.ndarray,
    raw_source_path: Path | str,
    slice_bbox: list[int] | tuple[int, int, int, int],
    raw_slice_bbox: list[int] | tuple[int, int, int, int] | None,
    out_path: Path | str,
) -> dict[str, Any]:
    bef = decode_rgba(before_or_master_rgba, apply_exif=False)
    cur = decode_rgba(current_rgba, apply_exif=False)
    raw = decode_rgba(raw_source_path, apply_exif=True)

    h, w = cur.shape[:2]
    if bef.shape[:2] != (h, w):
        bef = np.asarray(Image.fromarray(bef, mode="RGBA").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)

    sx0, sy0, sx1, sy1 = [int(v) for v in slice_bbox]
    sx0, sx1 = max(0, min(w, sx0)), max(0, min(w, sx1))
    sy0, sy1 = max(0, min(h, sy0)), max(0, min(h, sy1))
    if sx1 <= sx0 or sy1 <= sy0:
        raise ValueError(f"Invalid slice_bbox {slice_bbox} for output size {w}x{h}")
    sw, sh = sx1 - sx0, sy1 - sy0

    bef_crop = Image.fromarray(bef[sy0:sy1, sx0:sx1, :3], mode="RGB")
    cur_crop = Image.fromarray(cur[sy0:sy1, sx0:sx1, :3], mode="RGB")

    rh, rw = raw.shape[:2]
    if raw_slice_bbox is not None:
        rx0, ry0, rx1, ry1 = [int(v) for v in raw_slice_bbox]
        rx0, rx1 = max(0, min(rw, rx0)), max(0, min(rw, rx1))
        ry0, ry1 = max(0, min(rh, ry0)), max(0, min(rh, ry1))
        if rx1 <= rx0 or ry1 <= ry0:
            raise ValueError(f"Invalid raw_slice_bbox {raw_slice_bbox} for raw size {rw}x{rh}")
        raw_crop = Image.fromarray(raw[ry0:ry1, rx0:rx1, :3], mode="RGB").resize((sw, sh), Image.Resampling.LANCZOS)
    else:
        scale = min(w / float(rw), h / float(rh))
        nw, nh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
        fitted = Image.new("RGB", (w, h), (255, 255, 255))
        resized = Image.fromarray(raw[:, :, :3], mode="RGB").resize((nw, nh), Image.Resampling.LANCZOS)
        fitted.paste(resized, ((w - nw) // 2, (h - nh) // 2))
        raw_crop = fitted.crop((sx0, sy0, sx1, sy1))

    z_w, z_h = sw * 3, sh * 3
    p_bef = bef_crop.resize((z_w, z_h), Image.Resampling.NEAREST)
    p_cur = cur_crop.resize((z_w, z_h), Image.Resampling.NEAREST)
    p_raw = raw_crop.resize((z_w, z_h), Image.Resampling.NEAREST)

    thumb_180 = Image.fromarray(cur, mode="RGBA").resize((180, 180), Image.Resampling.LANCZOS)

    pad = 16
    board_w = z_w * 3 + 180 + pad * 5
    board_h = max(z_h, 180) + pad * 2
    board = Image.new("RGBA", (board_w, board_h), (28, 32, 40, 255))
    board.paste(p_bef, (pad, pad))
    board.paste(p_cur, (pad * 2 + z_w, pad))
    board.paste(p_raw, (pad * 3 + z_w * 2, pad))
    board.paste(thumb_180, (pad * 4 + z_w * 3, pad))

    digest = save_rgba_png(out_path, np.asarray(board, dtype=np.uint8))
    return {
        "card_type": "v3_slices",
        "path": str(out_path),
        "rgba_sha256": digest,
        "zoom_factor": 3,
        "thumbnail_size": [180, 180],
    }


def _render_rgba_on_checkerboard(rgba: np.ndarray, target_w: int, target_h: int) -> Image.Image:
    """Aspect-preserving thumbnail fit over a subtle neutral checkerboard so both pure white borders and transparency stand out."""
    sh, sw = rgba.shape[:2]
    scale = min(target_w / float(max(1, sw)), target_h / float(max(1, sh)))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = Image.fromarray(rgba, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)

    # Dark studio frame outside aspect box; checkerboard strictly underneath the image area for alpha shots
    canvas = Image.new("RGBA", (target_w, target_h), (31, 36, 46, 255))
    ox, oy = (target_w - nw) // 2, (target_h - nh) // 2
    if int(np.min(rgba[:, :, 3])) < 255:
        yy, xx = np.indices((nh, nw))
        chk = (((xx // 12) + (yy // 12)) % 2 == 0)
        bg_l = np.where(chk[:, :, None], 232, 198).astype(np.uint8)
        bg_rgb = np.repeat(bg_l, 3, axis=-1)
        bg_rgba = np.concatenate([bg_rgb, np.full((nh, nw, 1), 255, dtype=np.uint8)], axis=-1)
        sub_bg = Image.fromarray(bg_rgba, mode="RGBA")
        sub_bg.alpha_composite(resized)
        canvas.paste(sub_bg, (ox, oy))
    else:
        canvas.paste(resized, (ox, oy))
    return canvas


def build_contact_sheet(
    tiles: list[dict[str, Any]],
    out_path: Path | str,
    title: str = "整套缩略图联排审片板（Full-Set Contact Sheet）",
    cols: int = 4,
    thumb_size: int = 360,
    same_sku_l_warn: float = 6.0,
    gate_config_sha256: str = "",
    cjk_font_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Build a deterministic full-set thumbnail Contact Sheet (联排审片板, v0.3):
    - Displays all declared/imported shots in order with aspect-preserving thumbnails,
      customer_filename, shot_id, version/channel, dimensions, colorway, angle, V2 ratio, and L* lightness.
    - Color-codes tile borders: PASS (#10B981), HOLD (#F59E0B), FAIL (#EF4444), PENDING (#64748B).
    - Computes cross-shot same-SKU white_bg L* lightness spread and warns when spread > same_sku_l_warn.
    """
    if not tiles:
        raise ValueError("Cannot build contact sheet: zero shots found in workspace")
    cols_eff = max(1, min(int(cols), len(tiles)))
    tsize = max(64, min(1024, int(thumb_size)))
    rows_eff = (len(tiles) + cols_eff - 1) // cols_eff

    # Evaluate cross-shot same-SKU white_bg L* consistency
    sku_l_values: dict[str, list[tuple[str, float]]] = {}
    counts = {"PASS": 0, "HOLD": 0, "FAIL": 0, "PENDING": 0}
    for t in tiles:
        st_lbl = str(t.get("status", "PENDING")).upper()
        counts[st_lbl] = counts.get(st_lbl, 0) + 1
        cw = str(t.get("colorway") or "")
        l_val = t.get("mean_product_l")
        if (
            st_lbl in {"PASS", "HOLD"}
            and str(t.get("shot_type", "")) == "white_bg"
            and cw
            and cw not in {"MULTI", "SHARED"}
            and isinstance(l_val, (int, float))
        ):
            sku_l_values.setdefault(cw, []).append((str(t.get("shot_id", "")), float(l_val)))

    sku_spreads: dict[str, float] = {}
    consistency_warnings: list[str] = []
    for cw, pairs in sorted(sku_l_values.items()):
        if len(pairs) >= 2:
            vals = [v for _, v in pairs]
            spread = round(max(vals) - min(vals), 2)
            sku_spreads[cw] = spread
            if spread > float(same_sku_l_warn):
                consistency_warnings.append(
                    f"同色款 '{cw}' 白底图亮度跨度 ΔL*={spread:.2f} > {float(same_sku_l_warn):.1f} ({[p[0] for p in pairs]})"
                )

    pad = 24
    caption_h = 104
    cell_w = tsize + 16
    cell_h = tsize + caption_h + 16
    header_h = 136 if consistency_warnings else 108
    board_w = max(720, cols_eff * cell_w + (cols_eff + 1) * pad)
    board_h = header_h + rows_eff * cell_h + (rows_eff + 1) * pad

    board = Image.new("RGBA", (board_w, board_h), (17, 24, 39, 255))
    draw = ImageDraw.Draw(board)

    f_title = _load_cjk_font(cjk_font_path, 22)
    f_meta = _load_cjk_font(cjk_font_path, 15)
    f_small = _load_cjk_font(cjk_font_path, 13)

    done_cnt = counts["PASS"] + counts["HOLD"] + counts["FAIL"]
    draw.text((pad, 18), title, fill=(249, 250, 251, 255), font=f_title)
    summary_line = (
        f"总计 {len(tiles)} 张 ｜ 已出 {done_cnt} 张 ｜ PASS={counts['PASS']}  HOLD={counts['HOLD']}  "
        f"FAIL={counts['FAIL']}  待出={counts['PENDING']} ｜ 指纹 {gate_config_sha256[:12] or 'N/A'}"
    )
    draw.text((pad, 54), summary_line, fill=(209, 213, 219, 255), font=f_meta)
    if consistency_warnings:
        draw.text((pad, 84), f"⚠ 跨图曝光一致性提醒：{'; '.join(consistency_warnings)[:96]}", fill=(251, 191, 36, 255), font=f_meta)
    else:
        draw.text((pad, 82), "✓ 同色款白底亮度一致性与无水印门禁自检正常（请通览核对跨图比例、色温与字体层级）", fill=(110, 231, 183, 255), font=f_small)

    status_colors = {
        "PASS": (16, 185, 129, 255),
        "HOLD": (245, 158, 11, 255),
        "FAIL": (239, 68, 68, 255),
        "PENDING": (100, 116, 139, 255),
    }

    for idx, t in enumerate(tiles):
        r_idx = idx // cols_eff
        c_idx = idx % cols_eff
        x0 = pad + c_idx * (cell_w + pad)
        y0 = header_h + pad + r_idx * (cell_h + pad)
        st_lbl = str(t.get("status", "PENDING")).upper()
        b_col = status_colors.get(st_lbl, status_colors["PENDING"])

        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(28, 35, 49, 255), outline=b_col, width=3)
        img_x, img_y = x0 + 8, y0 + 8
        img_path = t.get("image_path")
        if img_path and Path(img_path).is_file():
            rgba = decode_rgba(img_path, apply_exif=False)
            fitted_thumb = _render_rgba_on_checkerboard(rgba, tsize, tsize)
            board.paste(fitted_thumb, (img_x, img_y))
        else:
            ph = Image.new("RGBA", (tsize, tsize), (38, 46, 62, 255))
            ph_draw = ImageDraw.Draw(ph)
            ph_draw.text((tsize // 2 - 56, tsize // 2 - 10), "待生成 / PENDING", fill=(148, 163, 184, 255), font=f_meta)
            board.paste(ph, (img_x, img_y))

        # Status pill top-left of thumbnail
        pill_w = 78
        draw.rectangle([img_x + 6, img_y + 6, img_x + 6 + pill_w, img_y + 28], fill=b_col)
        draw.text((img_x + 14, img_y + 8), f"#{idx + 1:02d} {st_lbl}", fill=(17, 24, 39, 255), font=f_small)

        cap_y = img_y + tsize + 8
        cf_disp = str(t.get("customer_filename") or t.get("shot_id") or "")
        if len(cf_disp) > 24:
            cf_disp = cf_disp[:22] + "…"
        ver_str = f"v{t['version']}" if t.get("version") else "未出图"
        if t.get("ps_override"):
            ver_str += "·PS"
        draw.text((img_x + 4, cap_y), f"{cf_disp} ({ver_str})", fill=(249, 250, 251, 255), font=f_meta)

        dim_s = f"{t.get('width', '?')}×{t.get('height', '?')}"
        ang_s = str(t.get("angle") or "-")
        cw_s = str(t.get("colorway") or "-")
        draw.text((img_x + 4, cap_y + 26), f"{cw_s} ｜ {ang_s} ｜ {dim_s}", fill=(156, 163, 175, 255), font=f_small)

        v2_r = t.get("v2_laplacian_ratio")
        v2_s = f"V2={float(v2_r):.2f}" if isinstance(v2_r, (int, float)) else "V2=-"
        l_v = t.get("mean_product_l")
        l_s = f"L*={float(l_v):.1f}" if isinstance(l_v, (int, float)) else "L*=-"
        note_s = str(t.get("note") or "")
        line3 = f"{v2_s} ｜ {l_s}" + (f" ｜ {note_s[:14]}" if note_s else "")
        draw.text((img_x + 4, cap_y + 50), line3, fill=(209, 213, 219, 255), font=f_small)

    digest = save_rgba_png(out_path, np.asarray(board, dtype=np.uint8))
    return {
        "card_type": "contact_sheet",
        "path": str(Path(out_path).resolve()),
        "rgba_sha256": digest,
        "board_size": [board_w, board_h],
        "cols": cols_eff,
        "rows": rows_eff,
        "thumb_size": tsize,
        "total_shots": len(tiles),
        "status_counts": counts,
        "same_sku_l_spreads": sku_spreads,
        "consistency_warnings": consistency_warnings,
    }
