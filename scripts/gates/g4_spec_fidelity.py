#!/usr/bin/env python3
"""
G4 — Spec, Pure White Border, Non-Optional Master Color/Weave Lock & No-Watermark Signoff Gate:
1) Exact pixel dimensions (W x H) and 8-bit straight RGBA/sRGB; for 'white_bg' shots, outer
   border frame and 4 corners must be 100% RGB(255,255,255) & alpha 255; for 'transparent_bg'
   shots, 4 outer corners must have true alpha == 0.
2) Non-optional fronto-parallel lock: whenever is_fronto_parallel_derived=True OR (angle == 'back_fronto'
   and shot_type == 'white_bg' and an approved locks.json exists, unless exempt_fronto_lock_reason is set),
   verify against locks.json (fail-closed if matched ROIs == 0 or FFT bbox/columns missing!):
     - Each ROI Delta E 2000 mean <= g4_delta_e00_mean_max (2.0), p95 <= g4_delta_e00_p95_max (4.0)
     - Backplate mask-aware FFT column count difference == g4_fft_columns_tol (0)
3) Verify human 'no_watermark' signoff bound to current output_rgba_sha256 + gate_config_sha256.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from color_lab import measure_fft_columns, roi_delta_e00_stats
from state import (
    EXIT_GATE_FAIL,
    EXIT_OK,
    decode_rgba,
    load_locks,
    load_shot_state,
    read_json,
    rgba_sha256,
    shot_dir,
    studio_dir,
)


def _is_verified_registered_plate(workspace: Path, shot_id: str, plate_sha: str) -> bool:
    if not shot_id or len(plate_sha) != 64:
        return False
    st = load_shot_state(workspace, shot_id)
    known_hashes = set(str(x) for x in (st.get("registered_plate_hashes") or []) if x)
    if st.get("latest_registered_plate_rgba_sha256"):
        known_hashes.add(str(st["latest_registered_plate_rgba_sha256"]))
    if plate_sha not in known_hashes:
        return False
    sdir = shot_dir(workspace, shot_id)
    if sdir.is_dir():
        for cand in sorted(sdir.glob("registered_plate_*.png")):
            if cand.is_file() and rgba_sha256(cand, apply_exif=False) == plate_sha:
                return True
    pm = read_json(studio_dir(workspace) / "process_manifest.json", default=None) or {}
    for entry in (pm.get("entries") or {}).values():
        if isinstance(entry, dict) and entry.get("shot_id") == shot_id and entry.get("rgba_sha256") == plate_sha:
            return True
    return False


def _has_bound_signoff(manifest: dict[str, Any], sign_type: str, output_hash: str, gate_cfg_hash: str) -> bool:
    for rec in manifest.get("signoffs", []):
        if (
            rec.get("type") == sign_type
            and rec.get("output_rgba_sha256") == output_hash
            and rec.get("gate_config_sha256") == gate_cfg_hash
        ):
            return True
    return False


def check_g4_spec_and_fidelity(
    workspace: Path,
    manifest: dict[str, Any],
    config: dict[str, Any],
    gate_config_sha256: str,
    require_signoff: bool = True,
    use_staged: bool = False,
) -> tuple[int, list[str]]:
    errors: list[str] = []
    png_key = "version_png_path" if (use_staged and manifest.get("version_png_path")) else "output_png_path"
    png_path = manifest.get(png_key)
    if not png_path or not Path(png_path).is_file():
        return EXIT_GATE_FAIL, [f"G4 MISSING OUTPUT PNG: {png_path}"]

    rgba = decode_rgba(png_path, apply_exif=False)
    h, w, ch = rgba.shape
    spec_cfg = config.get("spec", {})
    gates_cfg = config.get("gates", {})

    exp_w = int(manifest.get("expected_width", spec_cfg.get("default_width", 2048)))
    exp_h = int(manifest.get("expected_height", spec_cfg.get("default_height", 2048)))
    if (w, h) != (exp_w, exp_h) or ch != 4 or rgba.dtype != np.uint8:
        errors.append(f"G4 DIMENSION/DEPTH MISMATCH: got {w}x{h}x{ch} ({rgba.dtype}), expected {exp_w}x{exp_h}x4 uint8")

    shot_type = str(manifest.get("shot_type", "white_bg"))
    angle = str(manifest.get("angle", "back_fronto"))
    border_px = max(2, min(int(spec_cfg.get("white_bg_border_px", 12)), min(w, h) // 16))
    corner_px = max(4, min(int(spec_cfg.get("white_bg_corner_px", 24)), min(w, h) // 10))

    if shot_type == "white_bg":
        strips = [
            ("top_border", rgba[:border_px, :, :]),
            ("bottom_border", rgba[h - border_px :, :, :]),
            ("left_border", rgba[:, :border_px, :]),
            ("right_border", rgba[:, w - border_px :, :]),
            ("corner_tl", rgba[:corner_px, :corner_px, :]),
            ("corner_tr", rgba[:corner_px, w - corner_px :, :]),
            ("corner_bl", rgba[h - corner_px :, :corner_px, :]),
            ("corner_br", rgba[h - corner_px :, w - corner_px :, :]),
        ]
        for region_name, patch in strips:
            non_white = int(np.sum(np.any(patch != 255, axis=-1)))
            if non_white > 0:
                min_vals = patch.reshape(-1, 4).min(axis=0).tolist()
                errors.append(
                    f"G4 IMPURE WHITE BORDER: {region_name} has {non_white} pixels != (255,255,255,255), min={min_vals}"
                )
    elif shot_type == "transparent_bg":
        corners = [
            rgba[:corner_px, :corner_px, 3],
            rgba[:corner_px, w - corner_px :, 3],
            rgba[h - corner_px :, :corner_px, 3],
            rgba[h - corner_px :, w - corner_px :, 3],
        ]
        if any(int(np.max(c)) > 0 for c in corners):
            errors.append("G4 OPAQUE CORNERS ON TRANSPARENT SHOT: outer corners do not have true alpha == 0")

    locks = load_locks(workspace)
    has_approved_locks = bool(locks and locks.get("approved") is True)
    exempt_reason = str(manifest.get("exempt_fronto_lock_reason") or "").strip()
    must_check_lock = bool(manifest.get("is_fronto_parallel_derived", False)) or (
        has_approved_locks and shot_type == "white_bg" and angle == "back_fronto" and not exempt_reason
    )

    if must_check_lock:
        if not has_approved_locks or locks is None:
            errors.append("G4 MISSING APPROVED MASTER LOCK: locks.json missing or unapproved for fronto-parallel derived shot")
        else:
            mean_max = float(gates_cfg.get("g4_delta_e00_mean_max", 2.0))
            p95_max = float(gates_cfg.get("g4_delta_e00_p95_max", 4.0))
            col_tol = int(gates_cfg.get("g4_fft_columns_tol", 0))

            colorway = str(manifest.get("colorway", ""))
            cw_targets = locks.get("colorway_rois_lab", {}).get(colorway) or (
                locks.get("rois_lab") if colorway == locks.get("colorway") else None
            )
            roi_bboxes = manifest.get("roi_bboxes") or locks.get("roi_bboxes", {})
            shading_grids = locks.get("rois_shading_grid", {})

            master_roi_keys = set((locks.get("roi_bboxes") or {}).keys())
            if not cw_targets or not roi_bboxes or not master_roi_keys:
                errors.append(f"G4 MISSING ROI TARGETS: no locked ROI Lab targets/bboxes for colorway '{colorway}'")
            else:
                all_locked_rois = master_roi_keys | set(cw_targets.keys())
                missing_target_rois = sorted(k for k in all_locked_rois if k not in cw_targets)
                if missing_target_rois:
                    errors.append(
                        f"G4 INCOMPLETE SKU ROI TARGETS: colorway '{colorway}' target Lab map omits master locked ROI(s) {missing_target_rois}"
                    )
                missing_locked_rois = sorted(k for k in all_locked_rois if k not in roi_bboxes)
                if missing_locked_rois:
                    errors.append(
                        f"G4 PARTIAL ROI COVERAGE FORBIDDEN: shot roi_bboxes {sorted(roi_bboxes)} omits locked ROI(s) {missing_locked_rois} for colorway '{colorway}'"
                    )
                matched_rois = 0
                for roi_name, bbox in roi_bboxes.items():
                    if roi_name not in cw_targets:
                        continue
                    matched_rois += 1
                    try:
                        stats = roi_delta_e00_stats(
                            rgba,
                            cw_targets[roi_name],
                            bbox,
                            shading_ratio_grid=shading_grids.get(roi_name),
                        )
                        if stats["mean"] > mean_max or stats["p95"] > p95_max:
                            errors.append(
                                f"G4 DELTA_E00 EXCEEDED on ROI '{roi_name}': "
                                f"mean={stats['mean']} (max {mean_max}), p95={stats['p95']} (max {p95_max})"
                            )
                    except Exception as exc:
                        errors.append(f"G4 ROI EVAL FAILED on '{roi_name}': {exc}")

                if matched_rois == 0:
                    errors.append(f"G4 ZERO MATCHED ROIS: roi_bboxes {list(roi_bboxes)} do not match locked {list(cw_targets)}")

            periodic_tex = locks.get("periodic_texture", True)
            if periodic_tex is not False:
                bp_bbox = manifest.get("backplate_fft_bbox") or locks.get("backplate_fft_bbox")
                locked_cols = locks.get("columns")
                if bp_bbox is None or locked_cols is None:
                    errors.append("G4 MISSING FFT LOCK BASELINE: backplate_fft_bbox or locks.columns is missing")
                elif not bool(manifest.get("l3_auto_disabled", False)):
                    bp_mask = None
                    bp_mask_path = manifest.get("backplate_mask_path")
                    if bp_mask_path and Path(bp_mask_path).is_file():
                        bp_mask = decode_rgba(bp_mask_path, apply_exif=False)[:, :, 0]
                    try:
                        fft_res = measure_fft_columns(rgba, bp_bbox, mask_u8=bp_mask)
                        col_diff = abs(int(fft_res["columns"]) - int(locked_cols))
                        if col_diff > col_tol:
                            errors.append(
                                f"G4 FFT COLUMN MISMATCH: measured {fft_res['columns']} cols vs locked {locked_cols} cols "
                                f"(diff={col_diff} > tol {col_tol})"
                            )
                    except Exception as exc:
                        errors.append(f"G4 FFT MEASUREMENT FAILED: {exc}")

    out_hash = rgba_sha256(rgba, apply_exif=False)

    # v0.3 Synthesized-Angle & V2 1:1 Hardware Sharpness Gate:
    # 1) On synthesized angles (init / Mode C / Mode A / Mode B), verify registered clean plate against workspace registry,
    #    explicit hardware_bbox, finite L2 mask overlap >= min_ov, and finite v2_laplacian_ratio.
    from layers.l2_product import is_synthesized_angle

    mode_s = str(manifest.get("mode", "init"))
    shot_id_s = str(manifest.get("shot_id") or "").strip()
    is_hist_lineage = bool(manifest.get("imported_historical_lineage", False))
    if is_synthesized_angle(angle) and mode_s not in {"ps_override", "import_baseline"} and not is_hist_lineage:
        plate_sha = str(manifest.get("registered_plate_rgba_sha256") or "").strip()
        if not plate_sha:
            errors.append(
                f"G4 MISSING REGISTERED CLEAN PLATE: synthesized angle '{angle}' requires a registered clean plate in 01_AI生图底板"
            )
        elif not _is_verified_registered_plate(workspace, shot_id_s, plate_sha):
            errors.append(
                f"G4 UNVERIFIED CLEAN PLATE HASH: registered_plate_rgba_sha256 '{plate_sha[:16]}...' does not match any plate registered for shot '{shot_id_s}'"
            )
        if not bool(manifest.get("hardware_bbox_explicit", False)):
            errors.append(
                f"G4 MISSING EXPLICIT HARDWARE BBOX: synthesized angle '{angle}' requires explicit hardware_bbox for 1:1 V2 check"
            )
        min_ov = float(gates_cfg.get("v2_synth_min_mask_overlap", 0.25))
        raw_ov = manifest.get("hardware_mask_overlap_ratio")
        try:
            obs_ov = float(raw_ov) if raw_ov is not None else float("nan")
        except (TypeError, ValueError):
            obs_ov = float("nan")
        if not math.isfinite(obs_ov) or obs_ov < min_ov:
            errors.append(
                f"G4 HARDWARE BBOX OUTSIDE PRODUCT MASK: overlap={raw_ov!r} < min {min_ov:.2f} (hardware_bbox must target product hardware with finite overlap)"
            )
        raw_v2_s = manifest.get("v2_laplacian_ratio")
        try:
            v2_s_val = float(raw_v2_s) if raw_v2_s is not None else float("nan")
        except (TypeError, ValueError):
            v2_s_val = float("nan")
        if not math.isfinite(v2_s_val):
            errors.append(
                f"G4 MISSING OR INVALID V2 HARDWARE RATIO: synthesized angle '{angle}' requires a finite v2_laplacian_ratio, got {raw_v2_s!r}"
            )

    # 2) During verify / export (use_staged=False), require finite v2_laplacian_ratio and block unresolved V2 blur HOLD
    #    unless ps_override, historical baseline, or bound human v2_hardware signoff!
    if (
        not use_staged
        and mode_s not in {"ps_override", "import_baseline"}
        and not is_hist_lineage
    ):
        v2_min = float(gates_cfg.get("v2_laplacian_ratio_min", 0.60))
        raw_v2 = manifest.get("v2_laplacian_ratio")
        try:
            v2_obs = float(raw_v2) if raw_v2 is not None else float("nan")
        except (TypeError, ValueError):
            v2_obs = float("nan")
        if not math.isfinite(v2_obs):
            errors.append(
                f"G4 MISSING OR INVALID V2 HARDWARE RATIO: v2_laplacian_ratio must be a finite number on verify/export, got {raw_v2!r}"
            )
        elif v2_obs < v2_min and not _has_bound_signoff(manifest, "v2_hardware", out_hash, gate_config_sha256):
            errors.append(
                f"G4 V2 HARDWARE BLUR HOLD UNRESOLVED: laplacian_ratio={v2_obs:.4f} < min {v2_min:.2f}; "
                "inlay real DSLR hardware crop, re-shoot clean plate, register --ps, or signoff --type v2_hardware after human inspection"
            )

    enforce_manual_sig = bool(require_signoff and gates_cfg.get("require_manual_4_signoffs", False))
    if enforce_manual_sig:
        if not _has_bound_signoff(manifest, "no_watermark", out_hash, gate_config_sha256):
            errors.append(
                f"G4 MISSING NO_WATERMARK SIGNOFF: no 'no_watermark' signoff bound to output hash {out_hash[:16]}"
            )

    return (EXIT_GATE_FAIL if errors else EXIT_OK), errors
