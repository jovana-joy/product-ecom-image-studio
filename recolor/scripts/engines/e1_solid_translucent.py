#!/usr/bin/env python3
"""
E1: Solid / Translucent TPU / Frosted Backplate / Empty Shell / Reflection engine.
Status: verified (wraps proven legacy recolor_fine.py without degrading existing airbag-case rules).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from core.state import SKILL_ROOT, decode_rgb, save_png
from vendor.color_lab import lab_to_srgb, srgb_to_lab

ENGINE_ID = "E1"
ENGINE_VERSION = "2.0.0"
ENGINE_STATUS = "verified"


def _run_legacy_recolor_fine(
    orig_path: Path,
    ref_path: Path,
    out_path: Path,
    params: dict[str, Any],
    save_mask_path: Path | None = None,
) -> dict[str, Any]:
    script = SKILL_ROOT / "scripts" / "recolor_fine.py"
    cmd = [
        sys.executable,
        str(script),
        "--image",
        str(orig_path),
        "--ref",
        str(ref_path),
        "--out",
        str(out_path),
        "--src-tpu-pt",
        str(params["src_tpu_pt"]),
        "--src-plate-pt",
        str(params["src_plate_pt"]),
        "--ref-tpu-pt",
        str(params["ref_tpu_pt"]),
        "--ref-plate-pt",
        str(params["ref_plate_pt"]),
        "--hull",
        str(params["hull"]),
    ]
    if params.get("interior"):
        cmd += ["--interior", str(params["interior"])]
    if params.get("exclude"):
        cmd += ["--exclude", str(params["exclude"])]
    if params.get("src_hue"):
        cmd += ["--src-hue", str(params["src_hue"])]
    if params.get("protect_dark") is not None:
        cmd += ["--protect-dark", str(params["protect_dark"])]
    if params.get("text_hull") and params.get("ref_text_pt"):
        cmd += ["--text-hull", str(params["text_hull"]), "--ref-text-pt", str(params["ref_text_pt"])]
    if save_mask_path:
        cmd += ["--save-mask", str(save_mask_path)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"legacy recolor_fine.py failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return {"mode": "legacy_recolor_fine", "stdout": proc.stdout.strip()}


def run_engine(
    orig_path: Path,
    ref_path: Path,
    out_path: Path,
    product_mask: np.ndarray,
    backplate_mask: np.ndarray | None,
    avoid_mask: np.ndarray | None,
    params: dict[str, Any] | None = None,
    experimental: bool = False,
) -> dict[str, Any]:
    p = params or {}
    # If full legacy sample points + hull are provided, delegate directly to proven recolor_fine.py
    if all(p.get(k) for k in ("src_tpu_pt", "src_plate_pt", "ref_tpu_pt", "ref_plate_pt", "hull")):
        meta = _run_legacy_recolor_fine(orig_path, ref_path, out_path, p)
        meta["engine_id"] = ENGINE_ID
        meta["engine_status"] = ENGINE_STATUS
        return meta

    # Mask-driven continuous Lab/chroma transfer preserving E1's 4 hard rules:
    # soft outer edge, soft dark-pixel protection (<70), no chroma gate on backplate interior.
    orig = decode_rgb(orig_path)
    ref = decode_rgb(ref_path)
    orig_lab = srgb_to_lab(orig)
    ref_lab = srgb_to_lab(ref)

    protect_dark = float(p.get("protect_dark", 70.0))
    max_rgb = orig.max(axis=-1).astype(np.float32)
    dark_w = np.clip((max_rgb - (protect_dark - 20.0)) / 20.0, 0.0, 1.0)

    m = product_mask.astype(np.float32) / 255.0
    if avoid_mask is not None:
        m = m * (1.0 - avoid_mask.astype(np.float32) / 255.0)
    w_eff = m * dark_w

    roi = w_eff > 0.5
    if not np.any(roi):
        save_png(orig, out_path)
        return {"engine_id": ENGINE_ID, "engine_status": ENGINE_STATUS, "mode": "mask_noop", "changed_pixels": 0}

    src_mean = orig_lab[roi].mean(axis=0)
    ref_l = ref_lab[..., 0]
    ref_c = np.sqrt(ref_lab[..., 1] ** 2 + ref_lab[..., 2] ** 2)
    ref_roi = (ref_l > 12.0) & (ref_l < 95.0) & (ref_c > 3.0)
    tgt_mean = ref_lab[ref_roi].mean(axis=0) if np.any(ref_roi) else ref_lab.reshape(-1, 3).mean(axis=0)

    # Smooth lightness anchor + chroma shift
    mapped = orig_lab.copy()
    dl_shift = (tgt_mean[0] - src_mean[0]) * 0.55
    mapped[..., 0] = np.clip(orig_lab[..., 0] + dl_shift, 0.0, 100.0)
    mapped[..., 1] = orig_lab[..., 1] + (tgt_mean[1] - src_mean[1])
    mapped[..., 2] = orig_lab[..., 2] + (tgt_mean[2] - src_mean[2])

    # Interior backplate: no chroma gate, tint near-white highlights smoothly
    if backplate_mask is not None and np.any(backplate_mask > 16):
        bm = (backplate_mask.astype(np.float32) / 255.0) * dark_w
        w_eff = np.maximum(w_eff, bm)

    mapped_rgb = lab_to_srgb(mapped).astype(np.float32)
    out = orig.astype(np.float32) * (1.0 - w_eff[..., None]) + mapped_rgb * w_eff[..., None]
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    save_png(out_u8, out_path)

    return {
        "engine_id": ENGINE_ID,
        "engine_status": ENGINE_STATUS,
        "mode": "mask_continuous_lab",
        "changed_pixels": int(np.sum(w_eff > 0.05)),
    }
