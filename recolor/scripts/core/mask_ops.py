#!/usr/bin/env python3
"""
Persistent soft-alpha mask layer:
- Mask categories: product / backplate / text / avoid
- Builds reusable masks from polygons + optional color-distance region growth + soft feathering
- Allows human editing of saved mask PNGs in Photoshop (edits preserved & reused across colors)
- Generates lightweight mask-overlay proof image for quick visual confirmation
- Provides macOS native Apple Vision OCR via /usr/bin/swift (zero pyobjc dependency)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.state import decode_rgb, save_png


def parse_polygon_spec(spec: str) -> list[list[tuple[float, float]]]:
    """Parses 'x1,y1;x2,y2;x3,y3|...' into list of polygons."""
    polys: list[list[tuple[float, float]]] = []
    if not spec:
        return polys
    for part in spec.split("|"):
        part = part.strip()
        if not part:
            continue
        pts: list[tuple[float, float]] = []
        for token in part.split(";"):
            token = token.strip()
            if not token:
                continue
            xs, ys = token.split(",")
            pts.append((float(xs), float(ys)))
        if len(pts) >= 3:
            polys.append(pts)
    return polys


def parse_boxes_spec(spec: str) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    if not spec:
        return boxes
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = [int(round(float(v))) for v in part.split(",")]
        if len(vals) == 4:
            boxes.append((vals[0], vals[1], vals[2], vals[3]))
    return boxes


def rasterize_polygons(size: tuple[int, int], polys: list[list[tuple[float, float]]], feather: float = 2.0) -> np.ndarray:
    w, h = size
    im = Image.new("L", (w, h), 0)
    if polys:
        draw = ImageDraw.Draw(im)
        for poly in polys:
            draw.polygon(poly, fill=255)
        if feather > 0:
            im = im.filter(ImageFilter.GaussianBlur(radius=feather))
    return np.asarray(im, dtype=np.uint8)


def rasterize_exclude_ellipses(size: tuple[int, int], boxes: list[tuple[int, int, int, int]], feather: float = 1.5) -> np.ndarray:
    w, h = size
    im = Image.new("L", (w, h), 0)
    if boxes:
        draw = ImageDraw.Draw(im)
        for x0, y0, x1, y1 in boxes:
            draw.ellipse([x0, y0, x1, y1], fill=255)
        if feather > 0:
            im = im.filter(ImageFilter.GaussianBlur(radius=feather))
    return np.asarray(im, dtype=np.uint8)


def load_or_empty_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    if path.exists():
        with Image.open(path) as im:
            return np.asarray(im.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    return np.zeros((h, w), dtype=np.uint8)


def build_color_guided_soft_mask(
    rgb: np.ndarray,
    hull_mask: np.ndarray,
    seed_rgb: tuple[float, float, float] | None = None,
    color_tol: float = 55.0,
    avoid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Soft mask inside hull_mask. If seed_rgb is provided, weights pixels smoothly by RGB distance
    to seed_rgb inside hull_mask; otherwise uses hull_mask directly. Subtracts avoid_mask softly.
    """
    base = hull_mask.astype(np.float32) / 255.0
    if seed_rgb is not None:
        seed = np.asarray(seed_rgb, dtype=np.float32).reshape(1, 1, 3)
        dist = np.linalg.norm(rgb.astype(np.float32) - seed, axis=-1)
        w_col = np.clip(1.0 - np.maximum(dist - color_tol * 0.5, 0.0) / max(color_tol, 1.0), 0.0, 1.0)
        base = base * w_col
    if avoid_mask is not None:
        av = avoid_mask.astype(np.float32) / 255.0
        base = base * (1.0 - av)
    return np.clip(np.round(base * 255.0), 0, 255).astype(np.uint8)


def render_mask_proof(
    orig_path: Path,
    product_mask: np.ndarray,
    text_mask: np.ndarray | None,
    avoid_mask: np.ndarray | None,
    out_path: Path,
) -> Path:
    """
    Lightweight mask overlay proof:
    - Product mask tinted translucent cyan-green
    - Text mask tinted amber-yellow
    - Avoid mask tinted red
    """
    rgb = decode_rgb(orig_path).astype(np.float32)
    out = rgb.copy()

    def blend(mask_u8: np.ndarray | None, color: tuple[float, float, float], alpha: float) -> None:
        if mask_u8 is None or not np.any(mask_u8 > 0):
            return
        a = (mask_u8.astype(np.float32) / 255.0)[..., None] * alpha
        col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
        out[:] = out * (1.0 - a) + col * a

    blend(product_mask, (0.0, 220.0, 180.0), 0.35)
    blend(text_mask, (255.0, 200.0, 0.0), 0.45)
    blend(avoid_mask, (255.0, 40.0, 40.0), 0.55)

    save_png(np.clip(np.round(out), 0, 255).astype(np.uint8), out_path)
    return out_path


_SWIFT_OCR_SCRIPT = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count >= 2 else { exit(2) }
let path = CommandLine.arguments[1]
guard let img = NSImage(contentsOfFile: path),
      let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    print("[]")
    exit(0)
}
let w = Double(cgImg.width)
let h = Double(cgImg.height)
var results: [[String: Any]] = []
let req = VNRecognizeTextRequest { request, _ in
    guard let obs = request.results as? [VNRecognizedTextObservation] else { return }
    for o in obs {
        let txt = o.topCandidates(1).first?.string ?? ""
        let bb = o.boundingBox
        let x0 = Int(floor(bb.origin.x * w))
        let y0 = Int(floor((1.0 - bb.origin.y - bb.size.height) * h))
        let x1 = Int(ceil((bb.origin.x + bb.size.width) * w))
        let y1 = Int(ceil((1.0 - bb.origin.y) * h))
        results.append(["text": txt, "box": [x0, y0, x1, y1]])
    }
}
req.recognitionLevel = .accurate
req.recognitionLanguages = ["zh-Hans", "en-US"]
let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
try? handler.perform([req])
if let data = try? JSONSerialization.data(withJSONObject: results, options: []),
   let s = String(data: data, encoding: .utf8) {
    print(s)
} else {
    print("[]")
}
"""


def detect_text_boxes_vision(image_path: Path, timeout_sec: int = 30) -> list[dict[str, Any]]:
    """
    Runs macOS native Apple Vision OCR via /usr/bin/swift.
    Returns list of {"text": str, "box": [x0, y0, x1, y1]}.
    Gracefully returns [] on non-macOS or if swift is unavailable.
    """
    swift_bin = shutil.which("swift")
    if not swift_bin:
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False, encoding="utf-8") as tf:
        tf.write(_SWIFT_OCR_SCRIPT)
        script_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [swift_bin, str(script_path), str(image_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return []
        raw = proc.stdout.strip()
        if not raw:
            return []
        return json.loads(raw)
    except Exception:
        return []
    finally:
        script_path.unlink(missing_ok=True)


def build_ocr_protection_mask(
    image_path: Path,
    size: tuple[int, int],
    pad_px: int = 4,
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Creates a protection mask covering OCR-detected text boxes (used to lock non-product text in E2).
    """
    w, h = size
    boxes = detect_text_boxes_vision(image_path)
    mask = np.zeros((h, w), dtype=np.uint8)
    for item in boxes:
        x0, y0, x1, y1 = item.get("box", [0, 0, 0, 0])
        x0 = max(0, x0 - pad_px)
        y0 = max(0, y0 - pad_px)
        x1 = min(w, x1 + pad_px)
        y1 = min(h, y1 + pad_px)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255
    return mask, boxes
