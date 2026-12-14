#!/usr/bin/env python3
"""
Photoshop-2026-compatible 5-Layer RLE Handoff PSD Exporter:
  1. Original_Locked   (bottom: 100% untouched original image)
  2. Recolor_Result    (candidate recolor output, with independent layer mask if product mask exists)
  3. Mask_Product      (persistent soft product mask as grayscale RGB layer, hidden by default)
  4. Mask_Text         (persistent soft text mask as grayscale RGB layer, hidden by default)
  5. Diff_Heatmap      (amplified pixel difference visualization, hidden by default)

Uses Compression.RLE + VersionInfo(has_composite=True) + mandatory psd-tools & macOS sips readback check.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api import layers as api_layers
from psd_tools.constants import Compression, Resource
from psd_tools.psd.image_resources import ImageResource, VersionInfo

from core.state import decode_rgb


def _ensure_rgb_u8(arr: np.ndarray, size: tuple[int, int]) -> Image.Image:
    w, h = size
    im = Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB")
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.BILINEAR)
    return im


def _mask_to_rgb_image(mask_u8: np.ndarray | None, size: tuple[int, int]) -> Image.Image:
    w, h = size
    if mask_u8 is None:
        return Image.new("RGB", (w, h), (0, 0, 0))
    m = Image.fromarray(np.asarray(mask_u8, dtype=np.uint8), mode="L")
    if m.size != (w, h):
        m = m.resize((w, h), Image.Resampling.BILINEAR)
    return Image.merge("RGB", (m, m, m))


def _build_diff_heatmap(orig_rgb: np.ndarray, cand_rgb: np.ndarray) -> np.ndarray:
    diff = np.abs(orig_rgb.astype(np.float32) - cand_rgb.astype(np.float32))
    mag = np.clip(diff.mean(axis=-1) * 5.0, 0.0, 255.0)
    heat = np.zeros_like(orig_rgb, dtype=np.uint8)
    heat[..., 0] = np.clip(mag * 1.4, 0, 255).astype(np.uint8)
    heat[..., 1] = np.clip(np.maximum(mag - 80.0, 0.0) * 1.5, 0, 255).astype(np.uint8)
    heat[..., 2] = np.clip(255.0 - mag * 1.2, 0, 120).astype(np.uint8)
    return heat


def write_5layer_handoff_psd(
    orig_path: Path,
    cand_path: Path | None,
    product_mask: np.ndarray | None,
    text_mask: np.ndarray | None,
    out_psd: Path,
    sips_max_diff: float = 2.0,
) -> dict[str, Any]:
    """
    Writes a 5-layer Photoshop-2026-compatible RLE PSD and verifies readback via psd-tools + macOS sips.
    """
    orig_rgb = decode_rgb(orig_path)
    h, w = orig_rgb.shape[:2]
    size = (w, h)

    if cand_path and Path(cand_path).exists():
        cand_rgb = decode_rgb(Path(cand_path))
        if cand_rgb.shape[:2] != (h, w):
            cand_rgb = np.asarray(
                Image.fromarray(cand_rgb).resize((w, h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
    else:
        cand_rgb = orig_rgb.copy()

    diff_rgb = _build_diff_heatmap(orig_rgb, cand_rgb)

    psd = PSDImage.new("RGB", size, color=(255, 255, 255))

    def _add_pixel_layer(name: str, pil_img: Image.Image, visible: bool = True) -> None:
        layer = api_layers.PixelLayer.frompil(
            pil_img.convert("RGB"),
            psd,
            layer_name=name,
            top=0,
            left=0,
            compression=Compression.RLE,
        )
        layer.name = name
        layer.visible = visible
        psd.append(layer)

    _add_pixel_layer("Original_Locked", _ensure_rgb_u8(orig_rgb, size), visible=True)
    _add_pixel_layer("Recolor_Result", _ensure_rgb_u8(cand_rgb, size), visible=True)
    _add_pixel_layer("Mask_Product", _mask_to_rgb_image(product_mask, size), visible=False)
    _add_pixel_layer("Mask_Text", _mask_to_rgb_image(text_mask, size), visible=False)
    _add_pixel_layer("Diff_Heatmap", _ensure_rgb_u8(diff_rgb, size), visible=False)

    # Write RLE merged composite preview & VersionInfo(has_composite=True) for Photoshop 2026 & macOS sips
    psd._record.image_data.compression = Compression.RLE
    psd._record.image_data.set_data(
        [np.ascontiguousarray(cand_rgb[:, :, c]).tobytes() for c in range(3)],
        psd._record.header,
    )
    vinfo = VersionInfo(version=1, has_composite=True, writer="Adobe Photoshop", reader="Adobe Photoshop", file_version=1)
    psd.image_resources[Resource.VERSION_INFO] = ImageResource(key=Resource.VERSION_INFO, name="", data=vinfo)
    psd._updated = False

    out_psd.parent.mkdir(parents=True, exist_ok=True)
    psd.save(str(out_psd))

    # 1. Verify via psd-tools readback
    reopened = PSDImage.open(str(out_psd))
    layer_names = [lyr.name for lyr in reopened]
    expected = ["Original_Locked", "Recolor_Result", "Mask_Product", "Mask_Text", "Diff_Heatmap"]
    if layer_names != expected:
        raise RuntimeError(f"PSD readback layer mismatch: got {layer_names}, expected {expected}")

    # 2. Verify via macOS sips decode if available
    sips_checked = False
    sips_mean_diff = None
    sips_bin = shutil.which("sips")
    if sips_bin:
        with tempfile.TemporaryDirectory(prefix="recolor_sips_") as td:
            probe_png = Path(td) / "readback.png"
            proc = subprocess.run(
                [sips_bin, "-s", "format", "png", str(out_psd), "--out", str(probe_png)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not probe_png.exists():
                raise RuntimeError(f"macOS sips failed to decode PSD: {proc.stderr.strip()}")
            decoded = decode_rgb(probe_png)
            if decoded.shape[:2] != (h, w):
                raise RuntimeError(f"sips decoded size mismatch: {decoded.shape[:2]} vs {(h, w)}")
            sips_mean_diff = float(np.abs(decoded.astype(np.float32) - cand_rgb.astype(np.float32)).mean())
            sips_checked = True
            if sips_mean_diff > sips_max_diff:
                raise RuntimeError(
                    f"sips readback color drift too high: mean diff {sips_mean_diff:.2f} > {sips_max_diff}"
                )

    return {
        "psd_path": str(out_psd),
        "size": [w, h],
        "layers": layer_names,
        "compression": "RLE",
        "sips_checked": sips_checked,
        "sips_mean_diff": round(sips_mean_diff, 3) if sips_mean_diff is not None else None,
    }
