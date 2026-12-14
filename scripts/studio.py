#!/usr/bin/env python3
"""
studio.py — Unified CLI for Product E-Commerce Image Studio (v1.0.3)
Subcommands:
  doctor | init | quick-init | intake | triage-xlsx | inspect-psd | plan | register | import-baseline
  | redline-proof | confirm-redline | compose | verify | revise | signoff | unlock | export
  | contact-sheet | zoom-compare | resume | retro

Exit codes:
  0 = PASS / completed
  1 = Hard gate block (G1..G6 / E08 / E09 / E10 / E11)
  2 = Missing required input or invalid CLI/schema/Excel arguments
  3 = HOLD (V2 sharpness ratio < threshold, 2-round stop-loss handoff to PS, or G7 circuit-breaker suspended)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any


def _is_safe_executable(cand: str) -> bool:
    try:
        if not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            return False
        uid = os.getuid()
        lst = os.lstat(cand)
        st_f = os.stat(cand)
        st_d = os.stat(os.path.dirname(cand))
        if lst.st_uid not in {uid, 0} or st_f.st_uid not in {uid, 0} or st_d.st_uid not in {uid, 0}:
            return False
        if (st_f.st_mode & 0o002) != 0 or (st_d.st_mode & 0o022) != 0:
            return False
        if st_f.st_uid == uid and (st_f.st_mode & 0o022) != 0:
            return False
        return True
    except OSError:
        return False


def _ensure_studio_python() -> None:
    if os.environ.get("_STUDIO_REEXEC") == "1":
        return
    try:
        import jinja2  # noqa: F401
        import numpy  # noqa: F401
        import openpyxl  # noqa: F401
        import PIL  # noqa: F401
        import psd_tools  # noqa: F401
        import pytoshop  # noqa: F401
        import resvg_py  # noqa: F401
        import yaml  # noqa: F401
        return
    except ImportError:
        pass

    candidates: list[str] = []
    if os.environ.get("STUDIO_PYTHON"):
        candidates.append(os.environ["STUDIO_PYTHON"])
    candidates.append(str(Path.home() / ".local" / "share" / "product-ecom-image-studio" / "venv" / "bin" / "python3"))
    candidates.extend(sorted(glob.glob("/tmp/*-build/venv/bin/python3")))
    candidates.extend(sorted(glob.glob("/tmp/*-build/venv/bin/python")))
    candidates.extend(sorted(glob.glob("/tmp/*studio*/bin/python3")))

    for cand in candidates:
        if _is_safe_executable(cand):
            env = dict(os.environ)
            env["_STUDIO_REEXEC"] = "1"
            os.execve(cand, [cand, *sys.argv], env)


_ensure_studio_python()

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from color_lab import (  # noqa: E402
    ciede2000,
    lab_to_srgb,
    measure_fft_columns,
    roi_lab_mean,
    roi_shading_ratio_grid,
    srgb_to_lab,
    verify_sharma_2005_vectors,
)


def _mask_components(mask_u8: np.ndarray, pad: int = 24) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """
    Find disconnected non-zero mask components via fast 4x block-OR BFS (zero extra deps).
    Uses block-any pooling + exact np.repeat full-res label expansion so every non-zero
    mask pixel (including non-4-aligned edges) belongs to its exact component with zero drift.
    """
    h, w = mask_u8.shape[:2]
    m_bool = mask_u8 > 0
    step = 4 if min(h, w) >= 128 else 1
    if step == 1:
        small = m_bool
    else:
        ph = ((h + step - 1) // step) * step
        pw = ((w + step - 1) // step) * step
        padded = np.zeros((ph, pw), dtype=bool)
        padded[:h, :w] = m_bool
        small = padded.reshape(ph // step, step, pw // step, step).any(axis=(1, 3))

    sh, sw = small.shape
    labels = np.zeros((sh, sw), dtype=np.int32)
    comp_boxes: list[tuple[int, int, int, int, int]] = []
    comp_id = 0
    ys_all, xs_all = np.where(small)
    for sy0, sx0 in zip(ys_all.tolist(), xs_all.tolist()):
        if labels[sy0, sx0] != 0:
            continue
        comp_id += 1
        stack = [(sy0, sx0)]
        labels[sy0, sx0] = comp_id
        min_y = max_y = sy0
        min_x = max_x = sx0
        while stack:
            cy, cx = stack.pop()
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and small[ny, nx] and labels[ny, nx] == 0:
                    labels[ny, nx] = comp_id
                    stack.append((ny, nx))
        x0 = max(0, min_x * step - pad)
        y0 = max(0, min_y * step - pad)
        x1 = min(w, (max_x + 1) * step + pad)
        y1 = min(h, (max_y + 1) * step + pad)
        comp_boxes.append((comp_id, x0, y0, x1, y1))

    if not comp_boxes:
        return []
    full_labels = labels if step == 1 else np.repeat(np.repeat(labels, step, axis=0), step, axis=1)[:h, :w]
    comps: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for cid, x0, y0, x1, y1 in comp_boxes:
        comp_crop = ((full_labels[y0:y1, x0:x1] == cid) & m_bool[y0:y1, x0:x1]).astype(np.uint8) * 255
        comps.append(((x0, y0, x1, y1), comp_crop))
    return comps


def _auto_color_match_patch_by_border(
    base_rgb: np.ndarray,
    patch_rgb: np.ndarray,
    edit_mask_u8: np.ndarray,
    feather_px: float = 2.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """
    Per-connected-component CIELAB border-ring color alignment:
    matches each isolated component's inside-border Lab mean/std to the immediate untouched
    outside-mask ring beyond feather support on base_rgb, while protecting deep black
    backgrounds (L* <= 12) and bright neutral highlights (L* >= 75 AND chroma C* < 10).
    Always samples from the unmodified patch_rgb and writes ONLY that component's feather
    support into out_rgb so adjacent components are never double-corrected.
    """
    import math
    from PIL import Image as PILImage, ImageFilter
    from gates.g6_revision_export import dilate_mask_support

    sup_pad = max(24, int(math.ceil(3.0 * max(0.0, float(feather_px)))) + 18)
    out_rgb = patch_rgb.copy()
    reports: list[dict[str, Any]] = []
    for (x0, y0, x1, y1), loc_m_u8 in _mask_components(edit_mask_u8, pad=sup_pad):
        loc_m = loc_m_u8 > 0
        if int(loc_m.sum()) < 16:
            continue
        sup_mask = dilate_mask_support(loc_m_u8, float(feather_px)) if float(feather_px) > 0.0 else loc_m
        # Exclude any other mask component from this component's outside sampling ring
        all_other_m = (edit_mask_u8[y0:y1, x0:x1] > 0) & (~loc_m)
        sup_img = PILImage.fromarray((sup_mask.astype(np.uint8) * 255), mode="L")
        dil_outer = np.array(sup_img.filter(ImageFilter.MaxFilter(17))) > 0
        out_ring = dil_outer & (~sup_mask) & (~all_other_m)

        m_img = PILImage.fromarray((loc_m.astype(np.uint8) * 255), mode="L")
        ero_inner = np.array(m_img.filter(ImageFilter.MinFilter(15))) > 0
        in_ring = loc_m & (~ero_inner)
        if int(in_ring.sum()) < 24:
            in_ring = loc_m

        base_crop = base_rgb[y0:y1, x0:x1]
        # Always read from unmodified patch_rgb (never out_rgb) to prevent double-correction
        patch_crop = patch_rgb[y0:y1, x0:x1]
        base_lab = srgb_to_lab(base_crop)
        patch_lab = srgb_to_lab(patch_crop)

        base_c = np.hypot(base_lab[..., 1], base_lab[..., 2])
        patch_c = np.hypot(patch_lab[..., 1], patch_lab[..., 2])
        out_valid = out_ring & (base_lab[..., 0] >= 12.0) & ~((base_lab[..., 0] >= 75.0) & (base_c < 10.0))
        in_valid = in_ring & (patch_lab[..., 0] >= 12.0) & ~((patch_lab[..., 0] >= 75.0) & (patch_c < 10.0))
        if int(out_valid.sum()) < 24 or int(in_valid.sum()) < 24:
            continue

        o_pix = base_lab[out_valid]
        p_pix = patch_lab[in_valid]
        o_mean, p_mean = o_pix.mean(axis=0), p_pix.mean(axis=0)
        o_std, p_std = o_pix.std(axis=0) + 1e-5, p_pix.std(axis=0) + 1e-5
        gain = np.clip(o_std / p_std, 0.90, 1.12)
        pre_de = float(ciede2000(o_mean, p_mean))

        # Protect ONLY bright neutral highlights (L* >= 75 AND chroma C* < 10) and deep black (L* <= 12)
        hi_bright = np.clip((patch_lab[..., 0] - 65.0) / 10.0, 0.0, 1.0)
        neutral_w = np.clip((10.0 - patch_c) / 6.0, 0.0, 1.0)
        hi_protect = hi_bright * neutral_w
        lo_w = np.clip((patch_lab[..., 0] - 8.0) / 6.0, 0.0, 1.0)
        mat_w = ((1.0 - hi_protect) * lo_w)[..., None]

        shifted_lab = (patch_lab - p_mean) * gain + o_mean
        final_lab = patch_lab * (1.0 - mat_w) + shifted_lab * mat_w
        matched_crop = lab_to_srgb(final_lab)

        write_region = (sup_mask | loc_m) & (~all_other_m)
        out_crop = out_rgb[y0:y1, x0:x1]
        out_crop[write_region] = matched_crop[write_region]
        out_rgb[y0:y1, x0:x1] = out_crop
        reports.append(
            {
                "bbox": [int(x0), int(y0), int(x1), int(y1)],
                "pre_match_delta_e00": round(pre_de, 3),
                "lab_shift": [round(float(v), 2) for v in (o_mean - p_mean)],
            }
        )
    return out_rgb, reports


def _measure_mode_b_seam_delta_e(
    flat_rgb: np.ndarray,
    edit_mask_u8: np.ndarray,
    feather_px: float = 2.0,
) -> dict[str, Any]:
    """
    Measure per-component CIEDE2000 color difference between inside-mask border ring
    and untouched outside ring strictly beyond feather support.
    """
    import math
    from PIL import Image as PILImage, ImageFilter
    from gates.g6_revision_export import dilate_mask_support

    sup_pad = max(20, int(math.ceil(3.0 * max(0.0, float(feather_px)))) + 18)
    comps: list[dict[str, Any]] = []
    unmeasured: list[list[int]] = []
    max_de = 0.0
    for (x0, y0, x1, y1), loc_m_u8 in _mask_components(edit_mask_u8, pad=sup_pad):
        loc_m = loc_m_u8 > 0
        if int(loc_m.sum()) < 16:
            continue
        sup_mask = dilate_mask_support(loc_m_u8, float(feather_px)) if float(feather_px) > 0.0 else loc_m
        all_other_m = (edit_mask_u8[y0:y1, x0:x1] > 0) & (~loc_m)
        sup_img = PILImage.fromarray((sup_mask.astype(np.uint8) * 255), mode="L")
        dil_outer = np.array(sup_img.filter(ImageFilter.MaxFilter(15))) > 0
        out_ring = dil_outer & (~sup_mask) & (~all_other_m)

        m_img = PILImage.fromarray((loc_m.astype(np.uint8) * 255), mode="L")
        ero_inner = np.array(m_img.filter(ImageFilter.MinFilter(13))) > 0
        in_ring = loc_m & (~ero_inner)
        if int(in_ring.sum()) < 24:
            in_ring = loc_m

        lab_crop = srgb_to_lab(flat_rgb[y0:y1, x0:x1])
        c_crop = np.hypot(lab_crop[..., 1], lab_crop[..., 2])
        out_valid = out_ring & (lab_crop[..., 0] >= 12.0) & ~((lab_crop[..., 0] >= 75.0) & (c_crop < 10.0))
        in_valid = in_ring & (lab_crop[..., 0] >= 12.0) & ~((lab_crop[..., 0] >= 75.0) & (c_crop < 10.0))
        if int(out_valid.sum()) < 16 or int(in_valid.sum()) < 16:
            unmeasured.append([int(x0), int(y0), int(x1), int(y1)])
            continue
        de = float(ciede2000(lab_crop[in_valid].mean(axis=0), lab_crop[out_valid].mean(axis=0)))
        if de > max_de:
            max_de = de
        comps.append({"bbox": [int(x0), int(y0), int(x1), int(y1)], "seam_delta_e00": round(de, 3)})
    return {
        "max_seam_delta_e00": round(max_de, 3),
        "components": comps,
        "unmeasured_components": unmeasured,
    }
from excel_io import (  # noqa: E402
    parse_brief_xlsx,
    parse_revision_xlsx,
    triage_feedback_item,
    write_brief_xlsx,
    write_excel_completion_receipt,
    write_revision_confirmation_xlsx,
)
from gates.g1_quota import check_brief_completeness, check_pre_master_quota  # noqa: E402
from gates.g2_lineage import check_g2_lineage  # noqa: E402
from gates.g3_copy_isolation import check_g3_copy_and_composite  # noqa: E402
from gates.g4_spec_fidelity import check_g4_spec_and_fidelity  # noqa: E402
from gates.g5_backup_lock import (  # noqa: E402
    archive_existing_targets_g5,
    check_g5_lock_only,
    lock_approved_targets_g5,
    unlock_approved_targets_g5,
)
from gates.g6_revision_export import (  # noqa: E402
    check_confirmed_redline,
    check_g6_export_ready,
    check_g6_revision_mode,
    validate_customer_export_filename,
)
from gates.g7_circuit import (  # noqa: E402
    TRANSIENT_CODES,
    TransientApiError,
    checkpoint_path,
    record_transient_failure,
    run_with_g7_circuit_breaker,
)
from layers.l1_scene import (  # noqa: E402
    build_transparent_canvas,
    build_white_canvas,
    compile_text_free_handoff_brief,
    load_scene_plate,
)
from layers.l2_product import (  # noqa: E402
    build_bboxes_mask,
    build_polygon_mask,
    extract_clean_plate_product_layer,
    extract_product_layer,
    inlay_real_hardware_patch,
    inpaint_smooth_boxes_rgb,
    is_synthesized_angle,
    recolor_smooth_product_to_target_lab,
    strip_subject_core_from_scene_plate,
    validate_v01_angle,
)
from layers.l3_material import build_l3_material_layer  # noqa: E402
from layers.l4_vector import render_l4_vector_layer  # noqa: E402
from layers.psd_io import (  # noqa: E402
    composite_normal_layers,
    decompose_psd_into_reusable_4layers,
    extract_psd_clean_base_without_visible_text,
    inspect_psd_layer_tree,
    read_layered_psd,
    rgb_and_mask_to_rgba,
    verify_psd_readback,
    write_layered_psd,
    write_ps_handoff_psd,
)
from proof_cards import (  # noqa: E402
    build_contact_sheet,
    build_redline_proof_card,
    build_v1_contour_card,
    build_v2_hardware_card,
    build_v3_slices_card,
)
from state import (  # noqa: E402
    EXIT_BAD_INPUT,
    EXIT_GATE_FAIL,
    EXIT_HOLD,
    EXIT_OK,
    SIGN_TYPES,
    append_ledger_event,
    archive_process_plate,
    archive_process_round,
    atomic_copy_file,
    atomic_write_json,
    backup_dir,
    canonical_json_bytes,
    compute_gate_config_sha256,
    decode_rgba,
    file_sha256,
    load_locks,
    load_shot_state,
    load_sources,
    load_studio_config,
    load_yaml_or_json,
    mask_sha256,
    process_dir,
    read_json,
    resolve_font_spec,
    rgba_sha256,
    save_locks,
    save_rgba_png,
    save_shot_state,
    save_sources,
    sha256_bytes,
    shot_dir,
    studio_dir,
    utc_now_iso,
    verify_clean_process_dir,
)


def _emit(payload: dict[str, Any], exit_code: int) -> int:
    out = {"exit_code": exit_code, **payload}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return exit_code


def _resolve_font_files(cfg: dict[str, Any]) -> list[Path]:
    fonts_map = cfg.get("renderer", {}).get("fonts", {})
    return [resolve_font_spec(raw_spec, SKILL_ROOT)[0] for _, raw_spec in sorted(fonts_map.items())]


def _resolve_cjk_font_path(cfg: dict[str, Any]) -> Path | None:
    fonts_map = cfg.get("renderer", {}).get("fonts", {})
    if "cjk_regular" in fonts_map:
        return resolve_font_spec(fonts_map["cjk_regular"], SKILL_ROOT)[0]
    return None


def _resolve_registered_source(workspace: Path, token: str) -> dict[str, Any] | None:
    sources = load_sources(workspace).get("sources", {})
    if token in sources:
        return {"source_id": token, **sources[token]}
    for sid, meta in sources.items():
        if meta.get("file_sha256") == token or meta.get("rgba_sha256") == token:
            return {"source_id": sid, **meta}
    return None


ALLOWED_RAW_SOURCE_ROLES = frozenset(
    {
        "back",
        "side_left",
        "side_right",
        "bottom",
        "top",
        "oblique_left",
        "oblique_right",
        "macro_5x",
        "liner",
        "device_ref",
        "layout_ref",
        "prop_ref",
    }
)


def _is_subpath(candidate: Path, protected_dir: Path) -> bool:
    try:
        candidate.resolve().relative_to(protected_dir.resolve())
        return True
    except ValueError:
        return False


def _has_symlink_along_path(raw_target: Path, ws_resolved: Path) -> bool:
    cur = raw_target
    checked = 0
    while checked < 40:
        checked += 1
        # macOS standard system root symlinks (/var -> private/var, /tmp -> private/tmp, /etc -> private/etc)
        if str(cur) in {"/tmp", "/var", "/etc"}:
            break
        if cur.is_symlink():
            return True
        if cur == cur.parent:
            break
        try:
            if cur.exists() and cur.resolve() == ws_resolved:
                break
        except OSError:
            return True
        cur = cur.parent
    return False


def _validate_safe_output_targets(ws: Path, targets: list[Path], cfg: dict[str, Any] | None = None) -> list[str]:
    """
    Forbid publishing or exporting into immutable state, backup (备份/ & legacy versions/),
    process (过程图/), cards/, symlinked paths, or bundled skill directories.
    Checks raw unresolved paths for symlinks BEFORE resolve().
    """
    ws_res = ws.resolve()
    b_name = str((cfg or {}).get("archive", {}).get("backup_dir_name", "备份")).strip() or "备份"
    p_name = str((cfg or {}).get("archive", {}).get("process_dir_name", "过程图")).strip() or "过程图"
    protected = [
        (ws / ".studio", ".studio internal/immutable version directory"),
        (ws / b_name, f"G5 immutable backup directory ({b_name}/)"),
        (ws / "versions", "legacy immutable backup directory (versions/)"),
        (ws / p_name, f"E08 managed process directory ({p_name}/)"),
        (ws / "cards", "compiled cards directory"),
        (SKILL_ROOT, "bundled skill package directory"),
    ]
    errs: list[str] = []
    for raw_t in targets:
        if _has_symlink_along_path(raw_t, ws_res):
            errs.append(f"G5 SYMLINK TARGET FORBIDDEN: target '{raw_t}' or its parent is a symbolic link")
            continue
        rt = raw_t.resolve()
        for pdir, desc in protected:
            if rt == pdir.resolve() or _is_subpath(rt, pdir):
                errs.append(f"G5 PROTECTED PATH OVERLAP: target '{rt}' overlaps protected {desc} '{pdir}'")
    errs.extend(verify_clean_process_dir(ws, cfg))
    return errs


def _require_intake_lock(workspace: Path) -> tuple[Path | None, dict[str, Any] | None]:
    p = studio_dir(workspace) / "brief.locked.json"
    if not p.is_file():
        return None, None
    return p, read_json(p)


def _authoritative_locked_customer_filename(
    workspace: Path,
    shot_id: str,
    st: dict[str, Any] | None = None,
    locked_brief: dict[str, Any] | None = None,
) -> str | None:
    """
    Return the immutable customer_filename locked at intake or baseline import.
    Cards and CLI flags cannot overwrite this lock.
    """
    lb = locked_brief
    if lb is None:
        _, lb = _require_intake_lock(workspace)
    if isinstance(lb, dict):
        for sh in (lb.get("brief") or {}).get("shots", []):
            if isinstance(sh, dict) and str(sh.get("shot_id") or "") == shot_id and sh.get("customer_filename"):
                return str(sh["customer_filename"])
    state_doc = st if st is not None else load_shot_state(workspace, shot_id)
    if state_doc.get("locked_customer_filename"):
        return str(state_doc["locked_customer_filename"])
    return None


def cmd_doctor(args: argparse.Namespace) -> int:
    import openpyxl
    import PIL
    import psd_tools
    import pytoshop

    ws = Path(args.workspace).resolve() if args.workspace else None
    cfg = load_studio_config(SKILL_ROOT, ws)
    try:
        gate_hash, locked_mat = compute_gate_config_sha256(cfg, SKILL_ROOT)
    except (ValueError, FileNotFoundError) as exc:
        return _emit({"status": "DEGRADED", "error": str(exc)}, EXIT_BAD_INPUT)
    except Exception as exc:
        return _emit({"status": "DEGRADED", "error": str(exc)}, EXIT_GATE_FAIL)

    sharma_ok, sharma_err = verify_sharma_2005_vectors()
    return _emit(
        {
            "status": "OK" if sharma_ok else "DEGRADED",
            "version": cfg.get("version", "0.2.0"),
            "python_executable": sys.executable,
            "versions": {
                "pillow": PIL.__version__,
                "numpy": np.__version__,
                "openpyxl": openpyxl.__version__,
                "psd_tools": psd_tools.__version__,
                "pytoshop": getattr(pytoshop, "__version__", "1.2.1"),
                "resvg_py": locked_mat["resvg_py_observed_version"],
                "resvg_core": locked_mat["resvg_core_observed_version"],
            },
            "sharma_2005_ciede2000_ok": sharma_ok,
            "sharma_pairs_count": 34,
            "sharma_max_error": round(sharma_err, 7),
            "fonts_verified": list(locked_mat["font_sha256s"].keys()),
            "font_sha256s": locked_mat["font_sha256s"],
            "scripts_hashed_count": len(locked_mat["script_sha256s"]),
            "gate_config_sha256": gate_hash,
        },
        EXIT_OK if sharma_ok else EXIT_GATE_FAIL,
    )


def cmd_init(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    cfg = load_studio_config(SKILL_ROOT, ws)
    if args.mode:
        cfg["mode"] = args.mode
    if args.lang:
        cfg["lang"] = args.lang

    sdir = studio_dir(ws)
    bdir = backup_dir(ws, cfg)
    pdir = process_dir(ws, cfg)
    (ws / "outputs").mkdir(parents=True, exist_ok=True)
    (ws / "cards").mkdir(parents=True, exist_ok=True)

    proc_errs = verify_clean_process_dir(ws, cfg)
    if proc_errs:
        return _emit({"gate": "E08", "status": "FAIL", "errors": proc_errs}, EXIT_GATE_FAIL)

    gate_hash, locked_mat = compute_gate_config_sha256(cfg, SKILL_ROOT)
    atomic_write_json(sdir / "config.snapshot.json", {"config": cfg, "gate_config_sha256": gate_hash, "locked": locked_mat})
    if not (sdir / "sources.json").is_file():
        save_sources(ws, {"sources": {}})
    append_ledger_event(
        ws,
        "studio_init",
        {"gate_config_sha256": gate_hash, "mode": cfg["mode"], "lang": cfg["lang"], "backup_dir": bdir.name, "process_dir": pdir.name},
    )
    return _emit(
        {
            "status": "initialized",
            "workspace": str(ws),
            "backup_dir": str(bdir),
            "process_dir": str(pdir),
            "gate_config_sha256": gate_hash,
        },
        EXIT_OK,
    )


def cmd_intake(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    if bool(args.brief) == bool(args.brief_xlsx):
        return _emit({"error": "pass exactly one of --brief <yaml/json> or --brief-xlsx <xlsx>"}, EXIT_BAD_INPUT)

    if args.brief_xlsx:
        xlsx_p = Path(args.brief_xlsx).resolve()
        if not xlsx_p.is_file():
            return _emit({"error": f"brief xlsx file not found: {args.brief_xlsx}"}, EXIT_BAD_INPUT)
        src_root = Path(args.sources_root).resolve() if args.sources_root else xlsx_p.parent
        brief = parse_brief_xlsx(xlsx_p, sources_root=src_root)
        compiled_p = studio_dir(ws) / "compiled_brief_from_xlsx.json"
        brief_ref_path = compiled_p
        brief_ref_parent = src_root
    else:
        if not Path(args.brief).is_file():
            return _emit({"error": f"brief file not found: {args.brief}"}, EXIT_BAD_INPUT)
        brief_ref_path = Path(args.brief).resolve()
        brief_ref_parent = brief_ref_path.parent
        brief = load_yaml_or_json(brief_ref_path)

    code, errs = check_brief_completeness(brief)
    if code != EXIT_OK:
        return _emit({"gate": "G1", "status": "FAIL", "errors": errs}, code)

    # Pre-validate E11 customer_filename & existing lock immutability BEFORE mutating any workspace state!
    pending_shot_locks: list[tuple[str, str]] = []
    for sh in brief.get("shots", []):
        if not isinstance(sh, dict) or not sh.get("shot_id"):
            continue
        shot_id_s = str(sh["shot_id"])
        existing_lock = _authoritative_locked_customer_filename(ws, shot_id_s)
        if sh.get("customer_filename"):
            cf_raw = str(sh["customer_filename"]).strip()
            if not cf_raw.lower().endswith(".png"):
                cf_raw = f"{cf_raw}.png"
            sh["customer_filename"] = cf_raw
            cf_errs = validate_customer_export_filename(cf_raw, existing_lock)
            if existing_lock and cf_raw != existing_lock:
                cf_errs.append(
                    f"E11 CUSTOMER FILENAME LOCK IMMUTABLE ON RE-INTAKE: shot '{shot_id_s}' locked '{existing_lock}' cannot be changed to '{cf_raw}'"
                )
            if cf_errs:
                return _emit({"gate": "E11", "status": "FAIL", "errors": cf_errs}, EXIT_GATE_FAIL)
            pending_shot_locks.append((shot_id_s, cf_raw))
        elif existing_lock:
            sh["customer_filename"] = existing_lock
            pending_shot_locks.append((shot_id_s, existing_lock))

    sources_doc = load_sources(ws)
    registered_count = 0
    for src in brief.get("sources", []):
        if not isinstance(src, dict) or not all(k in src for k in ("source_id", "path", "colorway", "role")):
            return _emit({"gate": "G1", "status": "FAIL", "errors": ["each source entry requires source_id, path, colorway, role"]}, EXIT_BAD_INPUT)
        sid = str(src["source_id"])
        role_s = str(src["role"]).strip()
        if role_s not in ALLOWED_RAW_SOURCE_ROLES:
            return _emit(
                {
                    "gate": "G1",
                    "status": "FAIL",
                    "errors": [
                        f"invalid raw source role '{role_s}' on '{sid}'; generated scene plates must be registered via 'studio register --shot <id> --file' under G1 quota"
                    ],
                },
                EXIT_BAD_INPUT,
            )
        raw_p = Path(src["path"])
        if not raw_p.is_absolute():
            raw_p = (brief_ref_parent / raw_p).resolve()
        if not raw_p.is_file():
            return _emit({"gate": "G1", "status": "FAIL", "errors": [f"declared source file missing: {raw_p}"]}, EXIT_BAD_INPUT)
        sources_doc["sources"][sid] = {
            "path": str(raw_p),
            "file_sha256": file_sha256(raw_p),
            "rgba_sha256": rgba_sha256(raw_p, apply_exif=True),
            "colorway": str(src["colorway"]),
            "role": str(src["role"]),
        }
        registered_count += 1

    if args.brief_xlsx:
        atomic_write_json(brief_ref_path, brief)
    save_sources(ws, sources_doc)

    for shot_id_s, cf_locked in pending_shot_locks:
        st = load_shot_state(ws, shot_id_s)
        st["locked_customer_filename"] = cf_locked
        st["customer_filename"] = cf_locked
        save_shot_state(ws, shot_id_s, st)

    out_brief_xlsx_meta = None
    if getattr(args, "out_brief_xlsx", ""):
        tpl_b = SKILL_ROOT / "assets" / "电商套图需求表_模板.xlsx"
        out_brief_xlsx_meta = write_brief_xlsx(brief, Path(args.out_brief_xlsx), tpl_b)

    locked_brief_path = studio_dir(ws) / "brief.locked.json"
    atomic_write_json(
        locked_brief_path,
        {"brief_path": str(brief_ref_path), "brief_sha256": file_sha256(brief_ref_path), "brief": brief},
    )
    append_ledger_event(ws, "intake_passed", {"brief_sha256": file_sha256(brief_ref_path), "registered_sources": registered_count})
    return _emit(
        {
            "gate": "G1",
            "status": "PASS",
            "registered_sources": registered_count,
            "shots_count": len(brief.get("shots", [])),
            "brief_locked_path": str(locked_brief_path),
            "brief_xlsx": out_brief_xlsx_meta,
        },
        EXIT_OK,
    )


def cmd_triage_xlsx(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    xlsx_in = Path(args.xlsx).resolve()
    if not xlsx_in.is_file():
        return _emit({"error": f"input xlsx not found: {args.xlsx}"}, EXIT_BAD_INPUT)

    _, locked_brief = _require_intake_lock(ws)
    ws_shots = (locked_brief.get("brief") or {}).get("shots") if isinstance(locked_brief, dict) else None
    items = parse_revision_xlsx(xlsx_in, workspace_shots=ws_shots)
    triage_json_p = studio_dir(ws) / "revision_triage.json"
    atomic_write_json(triage_json_p, {"source_xlsx": str(xlsx_in), "items": items})

    out_xlsx_meta = None
    if args.out_xlsx:
        tpl_p = Path(args.template_xlsx).resolve() if args.template_xlsx else (SKILL_ROOT / "assets" / "修改单确认表_模板.xlsx")
        out_xlsx_meta = write_revision_confirmation_xlsx(items, Path(args.out_xlsx), tpl_p)

    counts: dict[str, int] = {}
    for it in items:
        tc = str(it.get("triage_category", "part_swap"))
        counts[tc] = counts.get(tc, 0) + 1

    append_ledger_event(ws, "triage_xlsx", {"source_xlsx": str(xlsx_in), "items_count": len(items), "triage_counts": counts})
    return _emit(
        {
            "status": "PASS",
            "items_count": len(items),
            "triage_counts": counts,
            "triage_json_path": str(triage_json_p),
            "confirmation_xlsx": out_xlsx_meta,
            "items": items,
        },
        EXIT_OK,
    )


def cmd_inspect_psd(args: argparse.Namespace) -> int:
    psd_p = Path(args.psd).resolve()
    if not psd_p.is_file():
        return _emit({"error": f"PSD file not found: {args.psd}"}, EXIT_BAD_INPUT)
    report = inspect_psd_layer_tree(psd_p)
    if args.out:
        atomic_write_json(Path(args.out).resolve(), report)
    return _emit({"status": "PASS", **report}, EXIT_OK)


def cmd_plan(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    _, locked_brief = _require_intake_lock(ws)
    if not locked_brief:
        return _emit({"error": "run 'studio intake' before 'studio plan'"}, EXIT_BAD_INPUT)
    brief = locked_brief["brief"]
    cards_out: list[str] = []
    handoffs_out: list[str] = []

    for sh in brief.get("shots", []):
        sid = str(sh["shot_id"])
        card_path = ws / "cards" / f"{sid}.card.json"
        atomic_write_json(card_path, sh)
        cards_out.append(str(card_path))

        hb = compile_text_free_handoff_brief(sh, workspace=ws, product_facts=brief.get("product_facts"))
        hb_path = studio_dir(ws) / "shots" / sid / "handoff_brief.json"
        atomic_write_json(hb_path, hb)
        handoffs_out.append(str(hb_path))

    append_ledger_event(ws, "plan_compiled", {"shots": len(cards_out)})
    return _emit({"status": "PASS", "cards": cards_out, "handoff_briefs": handoffs_out}, EXIT_OK)


def cmd_register(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)

    proc_errs = verify_clean_process_dir(ws, cfg)
    if proc_errs:
        return _emit({"gate": "E08", "status": "FAIL", "errors": proc_errs}, EXIT_GATE_FAIL)

    # 1. Transient API error checkpointing (G7)
    if args.transient_error:
        err_code = str(args.transient_error).strip()
        if err_code not in TRANSIENT_CODES:
            return _emit({"error": f"unrecognized transient error code '{err_code}', allowed: {sorted(TRANSIENT_CODES)}"}, EXIT_BAD_INPUT)
        if not args.shot:
            return _emit({"error": "--transient-error requires --shot"}, EXIT_BAD_INPUT)
        _, locked_brief = _require_intake_lock(ws)
        if not locked_brief:
            return _emit({"error": "run 'studio intake' before registering shot events"}, EXIT_BAD_INPUT)
        max_retries = int(cfg.get("gates", {}).get("g7_max_retries", 1))
        code, cp = record_transient_failure(
            workspace=ws,
            operation="register",
            shot_id=args.shot,
            error_code=err_code,
            payload={"shot": args.shot, "model": args.model or "host-default"},
            max_retries=max_retries,
        )
        return _emit({"gate": "G7", "status": cp["status"].upper(), "checkpoint": cp}, code)

    if not args.file or not Path(args.file).is_file():
        return _emit({"error": f"file not found: {args.file}"}, EXIT_BAD_INPUT)
    fpath = Path(args.file).resolve()

    # 2. Register a raw source asset into .studio/sources.json
    if args.source_id:
        if not args.colorway or not args.role:
            return _emit({"error": "--source-id requires --colorway and --role"}, EXIT_BAD_INPUT)
        if str(args.role).strip() not in ALLOWED_RAW_SOURCE_ROLES:
            return _emit(
                {
                    "gate": "G1",
                    "status": "FAIL",
                    "errors": [
                        f"role '{args.role}' is not an allowed raw source role; generated plates must use 'studio register --shot <id> --file' so G1 quota is enforced"
                    ],
                },
                EXIT_BAD_INPUT,
            )
        sdoc = load_sources(ws)
        sdoc["sources"][args.source_id] = {
            "path": str(fpath),
            "file_sha256": file_sha256(fpath),
            "rgba_sha256": rgba_sha256(fpath, apply_exif=True),
            "colorway": args.colorway,
            "role": args.role,
        }
        save_sources(ws, sdoc)
        append_ledger_event(ws, "register_source", {"source_id": args.source_id, "colorway": args.colorway, "role": args.role})
        return _emit({"status": "PASS", "source_id": args.source_id, "file_sha256": sdoc["sources"][args.source_id]["file_sha256"]}, EXIT_OK)

    # 3. Register master sample -> locks.json
    if args.master:
        existing_locks = load_locks(ws)
        if existing_locks and existing_locks.get("approved") is True:
            if not args.force_reapprove or not (args.reason and args.reason.strip()):
                return _emit(
                    {"gate": "G5", "status": "FAIL", "errors": ["master locks.json is already approved; pass --force-reapprove --reason <why> to replace"]},
                    EXIT_GATE_FAIL,
                )
        spec = load_yaml_or_json(args.master_spec) if args.master_spec else {}
        rgba = decode_rgba(fpath, apply_exif=False)
        h, w = rgba.shape[:2]
        m_hash = rgba_sha256(rgba, apply_exif=False)
        roi_bboxes = spec.get("roi_bboxes", {"backplate": [w // 4, h // 4, w * 3 // 4, h * 3 // 4]})
        rois_lab = {name: roi_lab_mean(rgba, bbox) for name, bbox in roi_bboxes.items()}
        rois_shading = {name: roi_shading_ratio_grid(rgba, bbox) for name, bbox in roi_bboxes.items()}

        raw_periodic = spec.get("periodic_texture", True)
        if not isinstance(raw_periodic, bool):
            return _emit({"error": "master_spec.periodic_texture must be a boolean (true or false)"}, EXIT_BAD_INPUT)
        periodic_texture = raw_periodic
        surface_type = str(spec.get("surface_type") or ("periodic_weave" if periodic_texture else "non_periodic"))

        if periodic_texture:
            bp_fft_bbox = spec.get("backplate_fft_bbox") or roi_bboxes.get("backplate")
            columns = spec.get("columns")
            pitch_px = spec.get("pitch_px")
            if bp_fft_bbox is not None and columns is None:
                fft_res = measure_fft_columns(rgba, bp_fft_bbox)
                columns = int(fft_res["columns"])
                pitch_px = float(fft_res["pitch_px"])
        else:
            bp_fft_bbox = None
            columns = None
            pitch_px = None

        colorway = args.colorway or spec.get("colorway", "MASTER")
        cw_rois_lab = dict(spec.get("colorway_rois_lab", {}))
        cw_rois_lab.setdefault(colorway, rois_lab)

        for cw_name, raw_info in spec.get("colorway_raw_refs", {}).items():
            rp = Path(raw_info["path"])
            if not rp.is_absolute() and args.master_spec:
                rp = (Path(args.master_spec).resolve().parent / rp).resolve()
            raw_rgba = decode_rgba(rp, apply_exif=True)
            cw_rois_lab[cw_name] = {
                r_name: roi_lab_mean(raw_rgba, r_bbox)
                for r_name, r_bbox in raw_info.get("roi_bboxes", roi_bboxes).items()
            }

        for cw_name, cw_map in cw_rois_lab.items():
            missing_sku_rois = sorted(set(roi_bboxes) - set(cw_map or {}))
            if missing_sku_rois:
                return _emit(
                    {"error": f"master_spec colorway '{cw_name}' omits master locked ROI(s) {missing_sku_rois}"},
                    EXIT_BAD_INPUT,
                )

        locks_data = {
            "master_path": str(fpath),
            "master_rgba_sha256": m_hash,
            "colorway": colorway,
            "surface_type": surface_type,
            "periodic_texture": periodic_texture,
            "roi_bboxes": roi_bboxes,
            "rois_lab": rois_lab,
            "rois_shading_grid": rois_shading,
            "colorway_rois_lab": cw_rois_lab,
            "backplate_fft_bbox": bp_fft_bbox,
            "columns": int(columns) if columns is not None else None,
            "pitch_px": float(pitch_px) if pitch_px is not None else None,
            "physical_width_mm": spec.get("physical_width_mm"),
            "gate_config_sha256": gate_hash,
            "approved": bool(args.approve),
            "approved_at": utc_now_iso() if args.approve else None,
            "reapprove_reason": args.reason.strip() if args.force_reapprove else None,
        }
        save_locks(ws, locks_data)
        append_ledger_event(ws, "register_master", {"master_rgba_sha256": m_hash, "columns": locks_data["columns"], "approved": locks_data["approved"]})
        return _emit({"status": "PASS", "locks": locks_data}, EXIT_OK)

    locked_brief_path, locked_brief = _require_intake_lock(ws)
    if not locked_brief or locked_brief_path is None:
        return _emit({"error": "run 'studio intake' before registering shot assets"}, EXIT_BAD_INPUT)

    # 4. Register manual Photoshop precision refinement (--ps) -> full staged version + direct export pass-through!
    if args.ps:
        if not args.shot or not (args.reason and args.reason.strip()):
            return _emit({"error": "--ps requires --shot and non-empty --reason"}, EXIT_BAD_INPUT)
        st = load_shot_state(ws, args.shot)
        ps_rgba = decode_rgba(fpath, apply_exif=False)
        ps_h, ps_w = ps_rgba.shape[:2]
        ps_hash = rgba_sha256(ps_rgba, apply_exif=False)

        prev_m = read_json(st["latest_manifest_path"]) if (st.get("latest_manifest_path") and Path(st["latest_manifest_path"]).is_file()) else None
        raw_out_png = Path(prev_m["output_png_path"]) if prev_m and prev_m.get("output_png_path") else (ws / "outputs" / f"{args.shot}.png")
        raw_out_psd = raw_out_png.with_suffix(".psd")
        safe_errs = _validate_safe_output_targets(ws, [raw_out_png, raw_out_psd], cfg)
        if safe_errs:
            return _emit({"gate": "G5", "status": "FAIL", "errors": safe_errs}, EXIT_GATE_FAIL)

        # Human --ps --reason explicitly authorizes updating this shot's own lock while respecting other shots' locks!
        if bool(st.get("locked_approved", False)):
            st["locked_approved"] = False
            st["locked_targets"] = []
            unlock_approved_targets_g5(ws, args.shot)
            save_shot_state(ws, args.shot, st)

        lk_code, lk_errs = check_g5_lock_only(ws, args.shot, [raw_out_png, raw_out_psd])
        if lk_code != EXIT_OK:
            return _emit({"gate": "G5", "status": "FAIL", "errors": lk_errs}, lk_code)

        ver_num = int(st.get("current_version", 0)) + 1
        sdir = shot_dir(ws, args.shot)
        vdir = sdir / f"v{ver_num}"
        vdir.mkdir(parents=True, exist_ok=True)

        shot_type = str(prev_m.get("shot_type", "white_bg")) if prev_m else "white_bg"
        if shot_type == "white_bg" and bool(np.all(ps_rgba[:, :, 3] == 255)):
            l1_rgb, l1_msk = build_white_canvas(ps_w, ps_h)
        else:
            l1_rgb, l1_msk = build_transparent_canvas(ps_w, ps_h)
        z_rgb = np.zeros((ps_h, ps_w, 3), dtype=np.uint8)
        z_msk = np.zeros((ps_h, ps_w), dtype=np.uint8)
        layers = [
            ("L1_Scene", l1_rgb, l1_msk),
            ("L2_Product", np.ascontiguousarray(ps_rgba[:, :, :3]), np.ascontiguousarray(ps_rgba[:, :, 3])),
            ("L3_Material", z_rgb, z_msk),
            ("L4_Vector", z_rgb.copy(), z_msk.copy()),
        ]
        ver_png = vdir / f"{args.shot}_v{ver_num}.png"
        ver_psd = vdir / f"{args.shot}_v{ver_num}.psd"
        save_rgba_png(ver_png, ps_rgba)
        psd_info = write_layered_psd(ver_psd, layers, expected_flat_rgba=ps_rgba)
        if args.psd and Path(args.psd).is_file():
            atomic_copy_file(Path(args.psd).resolve(), vdir / "ps_author_original.psd")

        card_p = Path(prev_m["card_path"]) if prev_m and prev_m.get("card_path") and Path(prev_m["card_path"]).is_file() else (ws / "cards" / f"{args.shot}.card.json")
        if not card_p.is_file():
            atomic_write_json(card_p, {"shot_id": args.shot, "shot_type": shot_type, "width": ps_w, "height": ps_h})

        hb_p = vdir / "handoff_brief.json"
        atomic_write_json(hb_p, {"shot_id": args.shot, "prompt_text_free": "", "borrow_only": [], "strict_forbid": []})

        manifest = {
            **(prev_m or {}),
            "shot_id": args.shot,
            "version": ver_num,
            "shot_type": shot_type,
            "angle": str((prev_m or {}).get("angle", "existing_plate")),
            "colorway": str((prev_m or {}).get("colorway", "MASTER")),
            "expected_width": int((prev_m or {}).get("expected_width", ps_w)),
            "expected_height": int((prev_m or {}).get("expected_height", ps_h)),
            "exempt_fronto_lock_reason": f"ps_override: {args.reason.strip()}",
            "mode": "ps_override",
            "ps_override": True,
            "ps_refinement_reason": args.reason.strip(),
            "customer_filename": (prev_m or {}).get("customer_filename") or st.get("customer_filename"),
            "parent_version": (prev_m or {}).get("version"),
            "parent_rgba_sha256": (prev_m or {}).get("output_rgba_sha256"),
            "card_path": str(card_p.resolve()),
            "card_sha256": file_sha256(card_p),
            "request_path": str(locked_brief_path.resolve()),
            "request_sha256": file_sha256(locked_brief_path),
            "handoff_brief_path": str(hb_p),
            "layer_rgba_sha256": psd_info["layer_rgba_sha256"],
            "layer_mask_sha256": psd_info["layer_mask_sha256"],
            "version_png_path": str(ver_png),
            "version_psd_path": str(ver_psd),
            "output_png_path": str(raw_out_png.resolve()),
            "output_psd_path": str(raw_out_psd.resolve()),
            "output_rgba_sha256": ps_hash,
            "locked_copy_lines": [],
            "l4_rendered_copy_lines": [],
            "gate_config_sha256": gate_hash,
            "signoffs": [],
            "created_at": utc_now_iso(),
        }

        _, g4_errs = check_g4_spec_and_fidelity(ws, manifest, cfg, gate_hash, require_signoff=False, use_staged=True)
        if g4_errs:
            shutil.rmtree(vdir, ignore_errors=True)
            return _emit({"gate": "G4", "status": "FAIL", "errors": g4_errs}, EXIT_GATE_FAIL)

        pm_snap_path = studio_dir(ws) / "process_manifest.json"
        pm_snap = read_json(pm_snap_path, default=None)
        try:
            proc_round_p = archive_process_round(ws, args.shot, ver_num, "ps_override", ver_png, cfg)
        except Exception as exc:
            shutil.rmtree(vdir, ignore_errors=True)
            return _emit({"gate": "E08", "status": "FAIL", "errors": [str(exc)]}, EXIT_GATE_FAIL)

        b_code, b_errs, backups = archive_existing_targets_g5(ws, raw_out_png, raw_out_psd, config=cfg)
        if b_code != EXIT_OK:
            proc_round_p.unlink(missing_ok=True)
            if pm_snap is not None:
                atomic_write_json(pm_snap_path, pm_snap)
            else:
                pm_snap_path.unlink(missing_ok=True)
            shutil.rmtree(vdir, ignore_errors=True)
            return _emit({"gate": "G5", "status": "FAIL", "errors": b_errs}, b_code)

        atomic_copy_file(ver_png, raw_out_png.resolve())
        atomic_copy_file(ver_psd, raw_out_psd.resolve())
        manifest["backups_created"] = backups
        manifest["process_round_path"] = str(proc_round_p)

        mpath = vdir / "manifest.json"
        atomic_write_json(mpath, manifest)

        st["current_version"] = ver_num
        st["latest_manifest_path"] = str(mpath)
        st["locked_output_rgba_sha256"] = ps_hash
        st["ps_refinement_reason"] = args.reason.strip()
        st.setdefault("versions", []).append({"version": ver_num, "manifest_path": str(mpath), "output_rgba_sha256": ps_hash})
        save_shot_state(ws, args.shot, st)
        append_ledger_event(
            ws,
            "register_ps_refinement",
            {"shot_id": args.shot, "version": ver_num, "rgba_sha256": ps_hash, "reason": args.reason.strip()},
        )
        return _emit(
            {
                "status": "PASS",
                "shot_id": args.shot,
                "version": ver_num,
                "new_baseline_rgba_sha256": ps_hash,
                "manifest_path": str(mpath),
                "process_round_path": str(proc_round_p),
                "backups_created": backups,
                "retro_reminder": _build_retro_reminder(
                    ws,
                    trigger="ps_override_registered",
                    shot_id=args.shot,
                    reason=args.reason.strip(),
                ),
            },
            EXIT_OK,
        )

    # 5. Standard generated plate registration (enforces G1 pre-master quota & archives into 过程图/01_AI生图底板!)
    if not args.shot:
        return _emit({"error": "--shot is required when registering a generated plate"}, EXIT_BAD_INPUT)
    max_pre = int(cfg.get("gates", {}).get("g1_pre_master_max_gen", 1))
    g1_code, g1_errs = check_pre_master_quota(ws, max_pre_master_gen=max_pre, attempting_new_register=True)
    if g1_code != EXIT_OK:
        append_ledger_event(ws, "g1_quota_rejected", {"shot_id": args.shot, "errors": g1_errs})
        return _emit({"gate": "G1", "status": "FAIL", "errors": g1_errs}, g1_code)

    st = load_shot_state(ws, args.shot)
    sdir = shot_dir(ws, args.shot)
    slot_idx = int(st.get("gen_count", 0)) + 1
    try:
        proc_plate_p = archive_process_plate(ws, args.shot, slot_idx, fpath, cfg)
    except Exception as exc:
        return _emit({"gate": "E08", "status": "FAIL", "errors": [str(exc)]}, EXIT_GATE_FAIL)
    raw_copy_p = sdir / f"registered_raw_{slot_idx}{fpath.suffix or '.png'}"
    atomic_copy_file(fpath, raw_copy_p)
    reg_plate = sdir / f"registered_plate_{slot_idx}.png"
    plate_hash = save_rgba_png(reg_plate, decode_rgba(fpath, apply_exif=True))

    st["gen_count"] = slot_idx
    st["latest_registered_raw"] = str(raw_copy_p)
    st["latest_registered_plate"] = str(reg_plate)
    st["latest_registered_plate_rgba_sha256"] = plate_hash
    reg_hashes = [str(x) for x in (st.get("registered_plate_hashes") or []) if x]
    if plate_hash not in reg_hashes:
        reg_hashes.append(plate_hash)
    st["registered_plate_hashes"] = reg_hashes
    save_shot_state(ws, args.shot, st)

    cp_file = checkpoint_path(ws)
    existing_cp = read_json(cp_file, default=None)
    if (
        existing_cp
        and existing_cp.get("shot_id") == args.shot
        and existing_cp.get("operation") == "register"
        and existing_cp.get("status") in {"retrying", "suspended"}
    ):
        existing_cp["consecutive_failures"] = 0
        existing_cp["status"] = "completed"
        existing_cp["gen_count_incremented"] = True
        existing_cp["updated_at"] = utc_now_iso()
        atomic_write_json(cp_file, existing_cp)

    append_ledger_event(
        ws,
        "register_plate",
        {"shot_id": args.shot, "gen_count": st["gen_count"], "rgba_sha256": plate_hash, "process_plate_path": str(proc_plate_p)},
    )
    return _emit(
        {
            "gate": "G1",
            "status": "PASS",
            "shot_id": args.shot,
            "gen_count": st["gen_count"],
            "plate_rgba_sha256": plate_hash,
            "process_plate_path": str(proc_plate_p),
        },
        EXIT_OK,
    )


def _execute_composition(
    ws: Path,
    card_path: Path,
    card: dict[str, Any],
    cfg: dict[str, Any],
    gate_hash: str,
    locked_brief_path: Path,
    mode: str = "init",
    parent_manifest: dict[str, Any] | None = None,
    request_path: Path | None = None,
    edit_mask_path: Path | None = None,
    code_painted_lighting: bool = False,
    issue_id: str | None = None,
    candidate_hook: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    if not isinstance(card, dict) or not card.get("shot_id"):
        return EXIT_BAD_INPUT, {"error": "card must be a mapping containing non-empty 'shot_id'"}

    forbidden_light_flag = (
        code_painted_lighting
        or bool(card.get("code_painted_lighting", False))
        or bool(card.get("procedural_shading", False))
        or bool(card.get("synthetic_lighting", False))
        or bool(card.get("gradient_lighting", False))
        or float(card.get("ao_strength", 0.0) or 0.0) != 0.0
    )
    if forbidden_light_flag:
        return EXIT_GATE_FAIL, {
            "gate": "G6",
            "status": "FAIL",
            "errors": [
                "G6 FORBIDDEN CODE LIGHTING (E10): procedural/NumPy gradient or mask-AO 3D lighting synthesis is strictly prohibited; use real photo patch or handoff PSD to Photoshop"
            ],
        }

    shot_id = str(card["shot_id"])
    st = load_shot_state(ws, shot_id)
    auth_cf = _authoritative_locked_customer_filename(ws, shot_id, st=st)
    card_cf = str(card.get("customer_filename") or "").strip()
    if card_cf and not card_cf.lower().endswith(".png"):
        card_cf = f"{card_cf}.png"
    if auth_cf and card_cf and card_cf != auth_cf:
        return EXIT_GATE_FAIL, {
            "gate": "E11",
            "status": "FAIL",
            "errors": [
                f"E11 CUSTOMER FILENAME OVERRIDE FORBIDDEN: card customer_filename '{card_cf}' != locked '{auth_cf}'"
            ],
        }
    eff_cf_pre = auth_cf or card_cf or (str(parent_manifest.get("customer_filename")) if parent_manifest and parent_manifest.get("customer_filename") else "")
    if eff_cf_pre:
        cf_pre_errs = validate_customer_export_filename(eff_cf_pre, auth_cf)
        if cf_pre_errs:
            return EXIT_GATE_FAIL, {"gate": "E11", "status": "FAIL", "errors": cf_pre_errs}

    # E09 Pre-Staging Redline Proof Check BEFORE creating vdir or writing any staged PNG/PSD!
    if mode in {"B", "C"} and parent_manifest is not None:
        if mode == "B" and (edit_mask_path is None or not edit_mask_path.is_file()):
            return EXIT_BAD_INPUT, {"gate": "G6", "status": "FAIL", "errors": ["Mode B requires --edit-mask"]}
        if bool(cfg["gates"].get("g6_require_redline_before_nontext", True)):
            em_sha_pre: str | None = None
            if edit_mask_path is not None and edit_mask_path.is_file():
                em_sha_pre = mask_sha256(decode_rgba(edit_mask_path, apply_exif=False)[:, :, 0])
            elif mode == "C":
                pw = int(parent_manifest.get("expected_width", card.get("width", cfg["spec"]["default_width"])))
                ph = int(parent_manifest.get("expected_height", card.get("height", cfg["spec"]["default_height"])))
                em_sha_pre = mask_sha256(np.full((ph, pw), 255, dtype=np.uint8))
            rl_ok, rl_reason = check_confirmed_redline(
                workspace=ws,
                shot_id=shot_id,
                issue_id=issue_id,
                parent_manifest=parent_manifest,
                edit_mask_sha=em_sha_pre if mode == "B" else None,
                scope_mask_sha=em_sha_pre if mode == "C" else None,
            )
            if not rl_ok:
                return EXIT_GATE_FAIL, {
                    "gate": "G6",
                    "status": "FAIL",
                    "errors": [
                        f"G6 MODE {mode} REDLINE PROOF REQUIRED BEFORE STAGING ({rl_reason}): "
                        f"run 'studio redline-proof' and 'studio confirm-redline' for issue '{issue_id}' before executing Mode {mode}"
                    ],
                }

    shot_type = str(card.get("shot_type", "white_bg"))
    angle = str(card.get("angle", "back_fronto"))
    try:
        validate_v01_angle(angle)
    except ValueError as exc:
        return EXIT_GATE_FAIL, {"gate": "L2_ANGLE_BOUNDARY", "status": "FAIL", "errors": [str(exc)]}
    synth_angle_flag = is_synthesized_angle(angle)

    width = int(card.get("width", cfg["spec"]["default_width"]))
    height = int(card.get("height", cfg["spec"]["default_height"]))
    colorway = str(card.get("colorway", "MASTER"))

    inlay_cfg_pre = card.get("hardware_inlay") if isinstance(card.get("hardware_inlay"), dict) else None
    if card.get("product_path") or card.get("macro_path") or (inlay_cfg_pre and inlay_cfg_pre.get("path")):
        return EXIT_GATE_FAIL, {
            "gate": "G2",
            "status": "FAIL",
            "errors": ["G2 UNREGISTERED RAW PATH FORBIDDEN: register assets in sources.json and reference via product_source_id / macro_source_id / hardware_inlay.source_id"],
        }

    if synth_angle_flag and mode in {"init", "C"}:
        hb_pre = card.get("hardware_bbox")
        if not isinstance(hb_pre, (list, tuple)) or len(hb_pre) != 4:
            return EXIT_BAD_INPUT, {
                "error": f"synthesized angle '{angle}' requires explicit hardware_bbox [x0, y0, x1, y1] for 1:1 V2 sharpness check"
            }
        scene_p_pre = st.get("latest_registered_plate")
        exp_plate_sha = st.get("latest_registered_plate_rgba_sha256")
        if (
            not scene_p_pre
            or not Path(scene_p_pre).is_file()
            or not exp_plate_sha
            or rgba_sha256(scene_p_pre, apply_exif=False) != exp_plate_sha
        ):
            return EXIT_GATE_FAIL, {
                "gate": "G1",
                "status": "FAIL",
                "errors": [
                    f"G1 MISSING REGISTERED CLEAN PLATE: synthesized angle '{angle}' requires 'studio register --shot {shot_id} --file <clean_plate.png>' before composition"
                ],
            }
        if (
            mode == "C"
            and parent_manifest is not None
            and parent_manifest.get("registered_plate_rgba_sha256") == exp_plate_sha
        ):
            return EXIT_GATE_FAIL, {
                "gate": "G6",
                "status": "FAIL",
                "errors": [
                    "G6 MODE C FRESH CLEAN PLATE REQUIRED: synthesized angle Mode C requires registering a fresh clean plate before re-composition"
                ],
            }

    used_tokens: list[str] = [str(t) for t in card.get("source_ids", [])]
    for key in ("product_source_id", "macro_source_id", "hardware_raw_source_id", "scene_source_id"):
        if card.get(key):
            tok_s = str(card[key])
            if tok_s not in used_tokens:
                used_tokens.append(tok_s)
    if inlay_cfg_pre and inlay_cfg_pre.get("source_id"):
        inlay_tok_s = str(inlay_cfg_pre["source_id"])
        if inlay_tok_s not in used_tokens:
            used_tokens.append(inlay_tok_s)

    src_hashes: list[str] = []
    for tok in used_tokens:
        resolved = _resolve_registered_source(ws, tok)
        src_hashes.append(resolved["file_sha256"] if resolved else tok)

    prompt_hashes: list[str] = []
    for tok in card.get("prompt_source_ids", []):
        resolved = _resolve_registered_source(ws, str(tok))
        prompt_hashes.append(resolved["file_sha256"] if resolved else str(tok))

    if mode in {"init", "C"} and not src_hashes:
        return EXIT_GATE_FAIL, {"gate": "G2", "status": "FAIL", "errors": ["G2 EMPTY SOURCE LINEAGE: no registered sources provided"]}

    prelim_manifest = {
        "shot_id": shot_id,
        "shot_type": shot_type,
        "angle": angle,
        "colorway": colorway,
        "exterior_shot": bool(card.get("exterior_shot", True)),
        "source_sha256s": src_hashes,
        "prompt_source_sha256s": prompt_hashes,
    }
    g2_code, g2_errs = check_g2_lineage(ws, prelim_manifest, max_prompt_sources=int(cfg["gates"]["g2_max_prompt_sources"]))
    if g2_code != EXIT_OK:
        return g2_code, {"gate": "G2", "status": "FAIL", "errors": g2_errs}

    raw_out_png = Path(card.get("output_png", ws / "outputs" / f"{shot_id}.png"))
    if not raw_out_png.is_absolute():
        raw_out_png = ws / raw_out_png
    raw_out_psd = raw_out_png.with_suffix(".psd")

    # Check raw unresolved paths for symlinks + protected overlap BEFORE resolve()
    safe_target_errs = _validate_safe_output_targets(ws, [raw_out_png, raw_out_psd], cfg)
    if safe_target_errs:
        return EXIT_GATE_FAIL, {"gate": "G5", "status": "FAIL", "errors": safe_target_errs}

    out_png = raw_out_png.resolve()
    out_psd = raw_out_psd.resolve()

    g5_lock_code, g5_lock_errs = check_g5_lock_only(ws, shot_id, [out_png, out_psd])
    if g5_lock_code != EXIT_OK:
        return g5_lock_code, {"gate": "G5", "status": "FAIL", "errors": g5_lock_errs}

    font_files = _resolve_font_files(cfg)
    locks = load_locks(ws)
    st = load_shot_state(ws, shot_id)
    ver_num = int(st.get("current_version", 0)) + 1
    vdir = shot_dir(ws, shot_id) / f"v{ver_num}"
    vdir.mkdir(parents=True, exist_ok=True)

    parent_png_immutable: Path | None = None
    parent_psd_immutable: Path | None = None
    if parent_manifest is not None:
        parent_png_immutable = Path(parent_manifest.get("version_png_path") or parent_manifest["output_png_path"])
        parent_psd_immutable = Path(parent_manifest.get("version_psd_path") or parent_manifest["output_psd_path"])

    bef_rgba_cached: np.ndarray | None = None
    if parent_png_immutable and parent_png_immutable.is_file():
        bef_rgba_cached = decode_rgba(parent_png_immutable, apply_exif=False)
    elif locks and locks.get("master_path") and Path(locks["master_path"]).is_file():
        bef_rgba_cached = decode_rgba(locks["master_path"], apply_exif=False)

    default_feather = float(cfg["gates"].get("g6_default_feather_px", 2.0))
    feather_px = float(card.get("feather_px", default_feather))
    backplate_mask_saved_path: str | None = None
    erase_bboxes: list[list[int]] = [list(map(int, b)) for b in (card.get("erase_text_bboxes") or [])]
    erase_mask_saved_path: str | None = None
    erase_mask_u8_local: np.ndarray | None = None
    imported_flat_flag: bool = bool(parent_manifest.get("imported_flat_baseline", False)) if parent_manifest else False

    reg_plate_sha_used: str | None = parent_manifest.get("registered_plate_rgba_sha256") if parent_manifest else None
    hardware_inlay_record: dict[str, Any] | None = (
        parent_manifest.get("hardware_inlay") if (parent_manifest and mode in {"A", "B"}) else None
    )

    if mode == "A" and parent_manifest is not None:
        if not parent_psd_immutable or not parent_psd_immutable.is_file():
            shutil.rmtree(vdir, ignore_errors=True)
            return EXIT_GATE_FAIL, {"gate": "G6", "status": "FAIL", "errors": ["parent immutable PSD missing"]}
        p_layers = read_layered_psd(parent_psd_immutable)
        l1_rgb, l1_msk = p_layers[0][1], p_layers[0][2]
        l2_rgb, l2_msk = p_layers[1][1].copy(), p_layers[1][2].copy()
        l3_rgb, l3_msk = p_layers[2][1], p_layers[2][2]
        if erase_bboxes:
            if not imported_flat_flag:
                shutil.rmtree(vdir, ignore_errors=True)
                return EXIT_GATE_FAIL, {
                    "gate": "G6",
                    "status": "FAIL",
                    "errors": [
                        "G6 MODE A ERASE FORBIDDEN ON NATIVE LAYERED SHOT: erase_text_bboxes is only permitted on imported flat legacy baselines"
                    ],
                }
            l2_rgb, erase_mask_u8_local = inpaint_smooth_boxes_rgb(
                l2_rgb,
                erase_bboxes,
                ink_only_min_channel=card.get("erase_ink_min_channel"),
            )
            em_file = vdir / "erase_text_mask.png"
            save_rgba_png(
                em_file,
                np.stack(
                    [erase_mask_u8_local, erase_mask_u8_local, erase_mask_u8_local, np.full_like(erase_mask_u8_local, 255)],
                    axis=-1,
                ),
            )
            erase_mask_saved_path = str(em_file)
        l3_meta = {
            "l3_auto_disabled": bool(parent_manifest.get("l3_auto_disabled", False)),
            "pitch_px": parent_manifest.get("pitch_px_measured"),
        }
        backplate_mask_saved_path = parent_manifest.get("backplate_mask_path")

    elif mode == "B" and parent_manifest is not None:
        if edit_mask_path is None or not edit_mask_path.is_file():
            shutil.rmtree(vdir, ignore_errors=True)
            return EXIT_BAD_INPUT, {"gate": "G6", "status": "FAIL", "errors": ["Mode B requires --edit-mask"]}
        if not parent_psd_immutable or not parent_psd_immutable.is_file():
            shutil.rmtree(vdir, ignore_errors=True)
            return EXIT_GATE_FAIL, {"gate": "G6", "status": "FAIL", "errors": ["parent immutable PSD missing"]}

        p_layers = read_layered_psd(parent_psd_immutable)
        l1_rgb, l1_msk = p_layers[0][1], p_layers[0][2]
        l2_rgb, l2_msk = p_layers[1][1].copy(), p_layers[1][2].copy()
        p_l3_rgb, p_l3_msk = p_layers[2][1].copy(), p_layers[2][2].copy()

        em_u8 = decode_rgba(edit_mask_path, apply_exif=False)[:, :, 0]
        from gates.g6_revision_export import dilate_mask_support
        from PIL import Image, ImageFilter

        if feather_px > 0.0:
            soft_em = np.asarray(
                Image.fromarray(em_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=feather_px)),
                dtype=np.uint8,
            )
            sup = dilate_mask_support(em_u8, feather_px)
            eff_em = np.where(sup, soft_em, 0).astype(np.uint8)
        else:
            eff_em = em_u8

        macro_tok = card.get("macro_source_id")
        macro_meta = _resolve_registered_source(ws, str(macro_tok)) if macro_tok else None
        macro_path = macro_meta["path"] if macro_meta else None
        tgt_lab = card.get("target_backplate_lab") or (
            locks.get("colorway_rois_lab", {}).get(colorway, {}).get("backplate") if locks else None
        )
        tgt_cols = card.get("target_columns") or (locks.get("columns") if locks else None)

        if card.get("local_l2_patch_path"):
            lp_raw = Path(card["local_l2_patch_path"])
            lp_resolved = lp_raw if lp_raw.is_absolute() else (card_path.parent / lp_raw).resolve()
            if not lp_resolved.is_file():
                shutil.rmtree(vdir, ignore_errors=True)
                return EXIT_BAD_INPUT, {"error": f"local_l2_patch_path not found: {lp_resolved}"}
            patch_rgba = decode_rgba(lp_resolved, apply_exif=False)
            if patch_rgba.shape[:2] != (height, width):
                shutil.rmtree(vdir, ignore_errors=True)
                return EXIT_BAD_INPUT, {"error": f"local_l2_patch_path size {patch_rgba.shape[:2]} != {(height, width)}"}
            auto_color_match_reports: list[dict[str, Any]] | None = None
            patch_rgb_in = patch_rgba[:, :, :3]
            if bool(card.get("auto_color_match", False)):
                patch_rgb_in, auto_color_match_reports = _auto_color_match_patch_by_border(
                    l2_rgb, patch_rgb_in, em_u8, feather_px=feather_px
                )
            alpha_2d = (eff_em.astype(np.float64) / 255.0) * (patch_rgba[:, :, 3].astype(np.float64) / 255.0)
            alpha = alpha_2d[:, :, None]
            l2_rgb = np.clip(np.rint(l2_rgb * (1.0 - alpha) + patch_rgb_in * alpha), 0, 255).astype(np.uint8)
            patch_msk_u8 = np.clip(np.rint(alpha_2d * 255.0), 0, 255).astype(np.uint8)
            l2_msk = np.maximum(l2_msk, patch_msk_u8)
            l3_rgb, l3_msk = p_l3_rgb, p_l3_msk
            l3_meta = {"l3_auto_disabled": bool(parent_manifest.get("l3_auto_disabled", False)), "pitch_px": parent_manifest.get("pitch_px_measured")}
        elif card.get("target_recolor_lab") is not None:
            l2_rgb = recolor_smooth_product_to_target_lab(
                l2_rgb,
                eff_em,
                card["target_recolor_lab"],
                deblot_radius=6.0,
                preserve_specular=bool(card.get("preserve_specular_highlights", False)),
            )
            l3_rgb, l3_msk = p_l3_rgb, p_l3_msk
            l3_meta = {"l3_auto_disabled": bool(parent_manifest.get("l3_auto_disabled", False)), "pitch_px": parent_manifest.get("pitch_px_measured")}
        elif macro_path:
            parent_bm_path = parent_manifest.get("backplate_mask_path")
            if parent_bm_path and Path(parent_bm_path).is_file():
                full_mat_mask = decode_rgba(parent_bm_path, apply_exif=False)[:, :, 0]
            elif card.get("material_polygon"):
                full_mat_mask = build_polygon_mask(width, height, card["material_polygon"], card.get("material_exclude_polygons"))
            elif card.get("backplate_fft_bbox") or (locks and locks.get("backplate_fft_bbox")):
                bx0, by0, bx1, by1 = [int(v) for v in (card.get("backplate_fft_bbox") or locks["backplate_fft_bbox"])]
                full_mat_mask = np.zeros((height, width), dtype=np.uint8)
                full_mat_mask[by0:by1, bx0:bx1] = 255
            else:
                full_mat_mask = em_u8

            cand_rgb, _, l3_meta = build_l3_material_layer(
                macro_source_path=macro_path,
                base_l2_rgb=l2_rgb,
                material_mask_u8=full_mat_mask,
                target_lab=tgt_lab,
                target_columns=tgt_cols,
                dst_quad=card.get("dst_quad"),
                feather_px=feather_px,
                min_pitch_px=float(cfg["gates"]["l3_min_pitch_px"]),
            )
            if not l3_meta.get("l3_auto_disabled"):
                alpha = (eff_em.astype(np.float64) / 255.0)[:, :, None]
                l3_rgb = np.clip(np.rint(p_l3_rgb * (1.0 - alpha) + cand_rgb * alpha), 0, 255).astype(np.uint8)
                l3_msk = np.maximum(p_l3_msk, eff_em)
            else:
                l3_rgb, l3_msk = p_l3_rgb, p_l3_msk
        else:
            l3_rgb, l3_msk = p_l3_rgb, p_l3_msk
            l3_meta = {"l3_auto_disabled": bool(parent_manifest.get("l3_auto_disabled", False)), "pitch_px": parent_manifest.get("pitch_px_measured")}
        backplate_mask_saved_path = parent_manifest.get("backplate_mask_path")

    else:
        if card.get("scene_source_id"):
            shutil.rmtree(vdir, ignore_errors=True)
            return EXIT_GATE_FAIL, {
                "gate": "G1",
                "status": "FAIL",
                "errors": [
                    "G1 QUOTA BYPASS FORBIDDEN: scene_source_id via raw sources.json is prohibited; register generated scene plates via 'studio register --shot <id> --file <plate.png>'"
                ],
            }

        pmask_path = None
        if card.get("product_mask_path"):
            pmask_path = Path(card["product_mask_path"])
            if not pmask_path.is_absolute():
                pmask_path = (card_path.parent / pmask_path).resolve()

        if synth_angle_flag:
            scene_p = st["latest_registered_plate"]
            reg_plate_sha_used = str(st["latest_registered_plate_rgba_sha256"])
            plate_rgb, plate_alpha = load_scene_plate(scene_p, width, height)

            if bool(card.get("l2_cutout_from_raw_source", False)):
                prod_tok = card.get("product_source_id")
                prod_meta = _resolve_registered_source(ws, str(prod_tok)) if prod_tok else None
                if not prod_meta:
                    shutil.rmtree(vdir, ignore_errors=True)
                    return EXIT_BAD_INPUT, {"error": f"product_source_id '{prod_tok}' not found in registered sources.json"}
                l2_rgb, l2_msk = extract_product_layer(
                    source_path=Path(prod_meta["path"]),
                    width=width,
                    height=height,
                    apply_exif=bool(card.get("apply_exif", True)),
                    mask_path=pmask_path,
                    cutout_polygon=card.get("product_polygon"),
                    white_bg_threshold=card.get("white_bg_threshold"),
                    placement_bbox=card.get("placement_bbox"),
                    preserve_interior_highlights=bool(card.get("preserve_interior_highlights", False)),
                )
            else:
                try:
                    l2_rgb, l2_msk = extract_clean_plate_product_layer(
                        plate_rgb=plate_rgb,
                        plate_alpha=plate_alpha,
                        width=width,
                        height=height,
                        mask_path=pmask_path,
                        cutout_polygon=card.get("product_polygon"),
                        exclude_polygons=card.get("product_exclude_polygons"),
                    )
                except ValueError as exc:
                    shutil.rmtree(vdir, ignore_errors=True)
                    return EXIT_BAD_INPUT, {"error": str(exc)}

            if shot_type == "white_bg":
                l1_rgb, l1_msk = build_white_canvas(width, height)
            elif shot_type == "transparent_bg":
                l1_rgb, l1_msk = build_transparent_canvas(width, height)
            else:
                l1_rgb, l1_msk = strip_subject_core_from_scene_plate(plate_rgb, plate_alpha, l2_msk)
        else:
            if shot_type == "white_bg":
                l1_rgb, l1_msk = build_white_canvas(width, height)
            elif shot_type == "transparent_bg":
                l1_rgb, l1_msk = build_transparent_canvas(width, height)
            else:
                scene_p = st.get("latest_registered_plate")
                if scene_p:
                    reg_plate_sha_used = st.get("latest_registered_plate_rgba_sha256")
                    l1_rgb, l1_msk = load_scene_plate(scene_p, width, height)
                else:
                    l1_rgb, l1_msk = build_white_canvas(width, height)

            prod_tok = card.get("product_source_id")
            prod_meta = _resolve_registered_source(ws, str(prod_tok)) if prod_tok else None
            if not prod_meta:
                shutil.rmtree(vdir, ignore_errors=True)
                return EXIT_BAD_INPUT, {"error": f"product_source_id '{prod_tok}' not found in registered sources.json"}
            prod_path = Path(prod_meta["path"])

            l2_rgb, l2_msk = extract_product_layer(
                source_path=prod_path,
                width=width,
                height=height,
                apply_exif=bool(card.get("apply_exif", True)),
                mask_path=pmask_path,
                cutout_polygon=card.get("product_polygon"),
                white_bg_threshold=card.get("white_bg_threshold"),
                placement_bbox=card.get("placement_bbox"),
                preserve_interior_highlights=bool(card.get("preserve_interior_highlights", False)),
            )

        if isinstance(card.get("hardware_inlay"), dict):
            inlay_cfg = card["hardware_inlay"]
            inlay_tok = inlay_cfg.get("source_id") or card.get("hardware_raw_source_id") or card.get("product_source_id")
            inlay_meta = _resolve_registered_source(ws, str(inlay_tok)) if inlay_tok else None
            if not inlay_meta:
                shutil.rmtree(vdir, ignore_errors=True)
                return EXIT_BAD_INPUT, {"error": f"hardware_inlay source_id '{inlay_tok}' not registered in sources.json"}
            if "dst_bbox" not in inlay_cfg:
                shutil.rmtree(vdir, ignore_errors=True)
                return EXIT_BAD_INPUT, {"error": "hardware_inlay requires dst_bbox [x0, y0, x1, y1]"}
            inlay_feather = float(inlay_cfg.get("feather_px", 1.5))
            try:
                l2_rgb, l2_msk = inlay_real_hardware_patch(
                    l2_rgb=l2_rgb,
                    l2_msk=l2_msk,
                    raw_source_path=inlay_meta["path"],
                    src_bbox=inlay_cfg.get("src_bbox"),
                    dst_bbox=inlay_cfg["dst_bbox"],
                    feather_px=inlay_feather,
                    apply_exif=bool(inlay_cfg.get("apply_exif", True)),
                )
            except (KeyError, ValueError) as exc:
                shutil.rmtree(vdir, ignore_errors=True)
                return EXIT_BAD_INPUT, {"error": str(exc)}
            hardware_inlay_record = {
                "source_id": str(inlay_meta.get("source_id", inlay_tok)),
                "source_file_sha256": str(inlay_meta["file_sha256"]),
                "source_rgba_sha256": str(inlay_meta.get("rgba_sha256") or ""),
                "src_bbox": [int(v) for v in inlay_cfg["src_bbox"]] if inlay_cfg.get("src_bbox") is not None else None,
                "dst_bbox": [int(v) for v in inlay_cfg["dst_bbox"]],
                "feather_px": inlay_feather,
            }

        if card.get("recolor_frame_to_lab"):
            frame_mask = l2_msk
            if card.get("recolor_polygon"):
                frame_mask = build_polygon_mask(width, height, card["recolor_polygon"], card.get("recolor_exclude_polygons"))
            l2_rgb = recolor_smooth_product_to_target_lab(
                l2_rgb,
                frame_mask,
                card["recolor_frame_to_lab"],
                preserve_specular=bool(card.get("preserve_specular_highlights", False)),
            )

        if card.get("material_mask_path"):
            mp = Path(card["material_mask_path"])
            if not mp.is_absolute():
                mp = (card_path.parent / mp).resolve()
            mat_mask = decode_rgba(mp, apply_exif=False)[:, :, 0]
        elif card.get("material_polygon"):
            mat_mask = build_polygon_mask(width, height, card["material_polygon"], card.get("material_exclude_polygons"))
        else:
            mat_mask = np.zeros((height, width), dtype=np.uint8)

        if np.any(mat_mask > 0):
            bm_file = vdir / "backplate_mask.png"
            save_rgba_png(bm_file, np.stack([mat_mask, mat_mask, mat_mask, np.full_like(mat_mask, 255)], axis=-1))
            backplate_mask_saved_path = str(bm_file)

        macro_tok = card.get("macro_source_id")
        macro_meta = _resolve_registered_source(ws, str(macro_tok)) if macro_tok else None
        macro_path = macro_meta["path"] if macro_meta else None

        tgt_lab = card.get("target_backplate_lab") or (
            locks.get("colorway_rois_lab", {}).get(colorway, {}).get("backplate") if locks else None
        )
        tgt_cols = card.get("target_columns") or (locks.get("columns") if locks else None)

        l3_rgb, l3_msk, l3_meta = build_l3_material_layer(
            macro_source_path=macro_path,
            base_l2_rgb=l2_rgb,
            material_mask_u8=mat_mask,
            target_lab=tgt_lab,
            target_columns=tgt_cols,
            dst_quad=card.get("dst_quad"),
            feather_px=feather_px,
            min_pitch_px=float(cfg["gates"]["l3_min_pitch_px"]),
        )

    svg_tpl = card.get("svg_template_path")
    if svg_tpl and not Path(svg_tpl).is_absolute():
        svg_tpl = str((card_path.parent / svg_tpl).resolve())
    try:
        l4_rgb, l4_msk, _, rendered_lines = render_l4_vector_layer(
            width=width,
            height=height,
            font_files=font_files,
            elements=card.get("l4_elements", []),
            svg_template_path=svg_tpl,
            template_context=card.get("svg_context"),
        )
    except Exception:
        shutil.rmtree(vdir, ignore_errors=True)
        raise

    layers = [
        ("L1_Scene", l1_rgb, l1_msk),
        ("L2_Product", l2_rgb, l2_msk),
        ("L3_Material", l3_rgb, l3_msk),
        ("L4_Vector", l4_rgb, l4_msk),
    ]
    flat_rgba = composite_normal_layers(layers)
    if candidate_hook is not None:
        candidate_hook["flat_rgba"] = flat_rgba.copy()

    ver_png_path = vdir / f"{shot_id}_v{ver_num}.png"
    ver_psd_path = vdir / f"{shot_id}_v{ver_num}.psd"
    out_hash = save_rgba_png(ver_png_path, flat_rgba)
    psd_info = write_layered_psd(ver_psd_path, layers, expected_flat_rgba=flat_rgba)

    locked_brief_doc = read_json(locked_brief_path) or {}
    brief_pf = ((locked_brief_doc.get("brief") or {}).get("product_facts") or {}) if isinstance(locked_brief_doc, dict) else {}
    hb_path = vdir / "handoff_brief.json"
    if card.get("handoff_brief_override"):
        hb_src = Path(card["handoff_brief_override"])
        if not hb_src.is_absolute():
            hb_src = (card_path.parent / hb_src).resolve()
        shutil.copyfile(hb_src, hb_path)
    else:
        try:
            atomic_write_json(hb_path, compile_text_free_handoff_brief(card, workspace=ws, product_facts=brief_pf))
        except Exception:
            shutil.rmtree(vdir, ignore_errors=True)
            raise

    if mode == "B" and edit_mask_path:
        contour_ref = decode_rgba(edit_mask_path, apply_exif=False)[:, :, 0]
    elif mode == "A" and erase_mask_u8_local is not None:
        contour_ref = np.maximum(erase_mask_u8_local, np.where(l4_msk > 0, 255, 0).astype(np.uint8))
    else:
        contour_ref = l3_msk if np.any(l3_msk > 0) else l2_msk
    v1_info = build_v1_contour_card(flat_rgba, contour_ref, vdir / "proof_v1_contour.png")

    hw_src_tok = (
        card.get("hardware_raw_source_id")
        or card.get("product_source_id")
        or (parent_manifest.get("hardware_raw_source_id") if parent_manifest else None)
        or (used_tokens[0] if used_tokens else None)
    )
    hw_meta = _resolve_registered_source(ws, str(hw_src_tok)) if hw_src_tok else None
    if not hw_meta:
        shutil.rmtree(vdir, ignore_errors=True)
        return EXIT_BAD_INPUT, {"error": f"hardware_raw_source_id '{hw_src_tok}' not registered in sources.json"}
    hw_raw_path = hw_meta["path"]
    hw_explicit = bool(card.get("hardware_bbox") is not None) or bool(
        parent_manifest.get("hardware_bbox_explicit", False) if (parent_manifest and mode in {"A", "B"}) else False
    )
    hw_bbox = (
        card.get("hardware_bbox")
        or (parent_manifest.get("hardware_bbox") if (parent_manifest and mode in {"A", "B"}) else None)
        or [width // 4, height // 4, width // 2, height // 2]
    )
    try:
        v2_code, v2_info = build_v2_hardware_card(
            composite_rgba=flat_rgba,
            output_crop_bbox=hw_bbox,
            raw_source_path=hw_raw_path,
            raw_crop_bbox=card.get("hardware_raw_bbox"),
            out_path=vdir / "proof_v2_hardware.png",
            min_ratio=float(cfg["gates"]["v2_laplacian_ratio_min"]),
        )
    except Exception:
        shutil.rmtree(vdir, ignore_errors=True)
        raise

    hx0, hy0, hx1, hy1 = [int(v) for v in hw_bbox]
    hx0, hx1 = max(0, min(width, hx0)), max(0, min(width, hx1))
    hy0, hy1 = max(0, min(height, hy0)), max(0, min(height, hy1))
    hw_sub_msk = l2_msk[hy0:hy1, hx0:hx1]
    hw_overlap_ratio = round(float(np.mean(hw_sub_msk > 32)), 4) if hw_sub_msk.size > 0 else 0.0

    bef_rgba = bef_rgba_cached if bef_rgba_cached is not None else flat_rgba
    slice_bbox = card.get("slice_bbox", [width // 3, height // 3, min(width, width // 3 + 160), min(height, height // 3 + 160)])
    v3_info = build_v3_slices_card(
        before_or_master_rgba=bef_rgba,
        current_rgba=flat_rgba,
        raw_source_path=hw_raw_path,
        slice_bbox=slice_bbox,
        raw_slice_bbox=card.get("raw_slice_bbox"),
        out_path=vdir / "proof_v3_slices.png",
    )

    eff_req_path = request_path.resolve() if request_path is not None else locked_brief_path.resolve()
    cust_fname = (
        auth_cf
        or (parent_manifest.get("customer_filename") if parent_manifest else None)
        or st.get("customer_filename")
        or (card_cf if card_cf else None)
    )

    if card.get("exempt_fronto_lock_reason"):
        append_ledger_event(ws, "g4_fronto_lock_exempted", {"shot_id": shot_id, "reason": str(card["exempt_fronto_lock_reason"])})

    manifest = {
        "shot_id": shot_id,
        "issue_id": issue_id,
        "customer_filename": cust_fname,
        "version": ver_num,
        "shot_type": shot_type,
        "angle": angle,
        "is_synthesized_angle": synth_angle_flag,
        "registered_plate_rgba_sha256": reg_plate_sha_used,
        "hardware_raw_source_id": str(hw_src_tok),
        "hardware_bbox": [int(v) for v in hw_bbox],
        "hardware_bbox_explicit": bool(hw_explicit),
        "hardware_mask_overlap_ratio": hw_overlap_ratio,
        "hardware_inlay": hardware_inlay_record,
        "colorway": colorway,
        "exterior_shot": bool(card.get("exterior_shot", True)),
        "is_fronto_parallel_derived": bool(card.get("is_fronto_parallel_derived", False)),
        "exempt_fronto_lock_reason": card.get("exempt_fronto_lock_reason"),
        "expected_width": width,
        "expected_height": height,
        "roi_bboxes": card.get("roi_bboxes"),
        "backplate_fft_bbox": card.get("backplate_fft_bbox"),
        "backplate_mask_path": backplate_mask_saved_path,
        "mode": mode,
        "recomposed_after_unlock": bool(mode == "init" and ver_num > 1 and st.get("last_unlock_reason")),
        "code_painted_lighting": False,
        "imported_flat_baseline": imported_flat_flag if mode != "C" else False,
        "imported_historical_lineage": bool(parent_manifest.get("imported_historical_lineage", False)) if (mode == "A" and parent_manifest) else False,
        "reusable_clean_base_path": parent_manifest.get("reusable_clean_base_path") if parent_manifest else None,
        "erase_text_bboxes": erase_bboxes if erase_bboxes else None,
        "erase_text_mask_path": erase_mask_saved_path,
        "parent_version": parent_manifest.get("version") if parent_manifest else None,
        "parent_rgba_sha256": parent_manifest.get("output_rgba_sha256") if parent_manifest else None,
        "card_path": str(card_path.resolve()),
        "card_sha256": file_sha256(card_path),
        "request_path": str(eff_req_path),
        "request_sha256": file_sha256(eff_req_path),
        "handoff_brief_path": str(hb_path),
        "edit_mask_path": str(edit_mask_path.resolve()) if edit_mask_path else None,
        "feather_px": feather_px,
        "layer_rgba_sha256": psd_info["layer_rgba_sha256"],
        "layer_mask_sha256": psd_info["layer_mask_sha256"],
        "l3_auto_disabled": l3_meta["l3_auto_disabled"],
        "pitch_px_measured": l3_meta["pitch_px"],
        "version_png_path": str(ver_png_path),
        "version_psd_path": str(ver_psd_path),
        "output_png_path": str(out_png),
        "output_psd_path": str(out_psd),
        "output_rgba_sha256": out_hash,
        "backups_created": {},
        "source_sha256s": src_hashes,
        "prompt_source_sha256s": prompt_hashes,
        "locked_copy_lines": [str(x) for x in card.get("locked_copy", [])],
        "l4_rendered_copy_lines": rendered_lines,
        "gate_config_sha256": gate_hash,
        "gen_count": int(st.get("gen_count", 0)),
        "proof_cards": {
            "v1_contour": v1_info,
            "v2_hardware": v2_info,
            "v3_slices": v3_info,
        },
        "v2_laplacian_ratio": v2_info["laplacian_ratio"],
        "signoffs": [],
        "created_at": utc_now_iso(),
    }

    _, g3_errs = check_g3_copy_and_composite(manifest, use_staged=True)
    _, g4_errs = check_g4_spec_and_fidelity(ws, manifest, cfg, gate_hash, require_signoff=False, use_staged=True)
    _, g6_errs = check_g6_revision_mode(
        parent_manifest,
        manifest,
        max_feather_px=float(cfg["gates"].get("g6_max_feather_px", 12.0)),
        workspace=ws,
        current_gate_config_sha256=gate_hash,
        require_redline_before_nontext=bool(cfg["gates"].get("g6_require_redline_before_nontext", True)),
    )

    seam_info: dict[str, Any] | None = None
    seam_errs: list[str] = []
    if mode == "B" and edit_mask_path:
        if "auto_color_match_reports" in locals() and auto_color_match_reports is not None:
            manifest["auto_color_match"] = auto_color_match_reports
        seam_info = _measure_mode_b_seam_delta_e(flat_rgba[:, :, :3], contour_ref, feather_px=feather_px)
        manifest["seam_delta_e"] = seam_info
        max_seam_de = float(card.get("max_seam_delta_e") or 0.0)
        if max_seam_de > 0.0 and seam_info["max_seam_delta_e00"] > max_seam_de:
            seam_errs.append(
                f"G6 SEAM COLOR MISMATCH: inside-vs-outside edit-mask border ΔE00={seam_info['max_seam_delta_e00']:.2f} > threshold {max_seam_de:.2f} "
                f"(enable --auto-color-match or align patch color to surrounding border)"
            )

    all_errs = [*g3_errs, *g4_errs, *g6_errs, *seam_errs]
    if all_errs:
        shutil.rmtree(vdir, ignore_errors=True)
        return EXIT_GATE_FAIL, {"status": "FAIL", "errors": all_errs, **({"seam_delta_e": seam_info} if seam_info else {})}

    pm_snap_path = studio_dir(ws) / "process_manifest.json"
    pm_snap = read_json(pm_snap_path, default=None)
    try:
        proc_round_p = archive_process_round(ws, shot_id, ver_num, mode, ver_png_path, cfg)
    except Exception as exc:
        shutil.rmtree(vdir, ignore_errors=True)
        return EXIT_GATE_FAIL, {"gate": "E08", "status": "FAIL", "errors": [str(exc)]}

    g5_b_code, g5_b_errs, backups = archive_existing_targets_g5(ws, out_png, out_psd, config=cfg)
    if g5_b_code != EXIT_OK:
        proc_round_p.unlink(missing_ok=True)
        if pm_snap is not None:
            atomic_write_json(pm_snap_path, pm_snap)
        else:
            pm_snap_path.unlink(missing_ok=True)
        shutil.rmtree(vdir, ignore_errors=True)
        return g5_b_code, {"gate": "G5", "status": "FAIL", "errors": g5_b_errs}

    atomic_copy_file(ver_png_path, out_png)
    atomic_copy_file(ver_psd_path, out_psd)
    manifest["backups_created"] = backups
    manifest["process_round_path"] = str(proc_round_p)

    manifest_path = vdir / "manifest.json"
    atomic_write_json(manifest_path, manifest)

    st["current_version"] = ver_num
    if cust_fname:
        st["customer_filename"] = str(cust_fname)
        if not st.get("locked_customer_filename"):
            st["locked_customer_filename"] = str(cust_fname)
    st["latest_manifest_path"] = str(manifest_path)
    st.setdefault("versions", []).append(
        {"version": ver_num, "manifest_path": str(manifest_path), "output_rgba_sha256": out_hash}
    )
    save_shot_state(ws, shot_id, st)
    append_ledger_event(
        ws,
        f"compose_{mode}",
        {
            "shot_id": shot_id,
            "version": ver_num,
            "output_rgba_sha256": out_hash,
            "l3_auto_disabled": l3_meta["l3_auto_disabled"],
            "process_round_path": str(proc_round_p),
        },
    )

    final_code = EXIT_HOLD if v2_code == EXIT_HOLD else EXIT_OK
    return final_code, {
        "status": "HOLD_V2_BLUR" if final_code == EXIT_HOLD else "PASS",
        "shot_id": shot_id,
        "customer_filename": cust_fname,
        "version": ver_num,
        "manifest_path": str(manifest_path),
        "version_png_path": str(ver_png_path),
        "version_psd_path": str(ver_psd_path),
        "output_png_path": str(out_png),
        "output_psd_path": str(out_psd),
        "process_round_path": str(proc_round_p),
        "backups_created": backups,
        "output_rgba_sha256": out_hash,
        "l3_auto_disabled": l3_meta["l3_auto_disabled"],
        "v2_laplacian_ratio": v2_info["laplacian_ratio"],
        **({"seam_delta_e": seam_info} if seam_info is not None else {}),
        "proof_cards": manifest["proof_cards"],
    }


def cmd_import_baseline(args: argparse.Namespace) -> int:
    """
    Import an already-delivered historical PNG (and optional designer PSD) as baseline version v1
    with gen_count == 0, running v0.2 Layer Tree Inspection to detect & reuse editable text layers,
    cutout layers, and masks without blind flattening.
    """
    ws = Path(args.workspace).resolve()
    locked_brief_path, locked_brief = _require_intake_lock(ws)
    if not locked_brief or locked_brief_path is None:
        return _emit({"error": "run 'studio intake' before 'studio import-baseline'"}, EXIT_BAD_INPUT)
    if not Path(args.card).is_file():
        return _emit({"error": f"card file not found: {args.card}"}, EXIT_BAD_INPUT)
    if not Path(args.png).is_file():
        return _emit({"error": f"baseline PNG not found: {args.png}"}, EXIT_BAD_INPUT)

    card_path = Path(args.card).resolve()
    png_src = Path(args.png).resolve()
    psd_src = Path(args.psd).resolve() if args.psd else None
    if psd_src is not None and not psd_src.is_file():
        return _emit({"error": f"baseline PSD not found: {args.psd}"}, EXIT_BAD_INPUT)

    card = load_yaml_or_json(card_path)
    if not isinstance(card, dict) or not card.get("shot_id"):
        return _emit({"error": "card must be a mapping containing non-empty 'shot_id'"}, EXIT_BAD_INPUT)

    shot_id = str(card["shot_id"])
    st = load_shot_state(ws, shot_id)
    if int(st.get("current_version", 0)) > 0:
        return _emit(
            {
                "gate": "G5",
                "status": "FAIL",
                "errors": [
                    f"G5 BASELINE IMPORT FORBIDDEN: shot '{shot_id}' already has version {st.get('current_version')}; use 'studio revise' instead"
                ],
            },
            EXIT_GATE_FAIL,
        )

    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)
    shot_type = str(card.get("shot_type", "white_bg"))
    angle = str(card.get("angle", "existing_plate"))
    try:
        validate_v01_angle(angle)
    except ValueError as exc:
        return _emit({"gate": "L2_ANGLE_BOUNDARY", "status": "FAIL", "errors": [str(exc)]}, EXIT_GATE_FAIL)

    if card.get("product_path") or card.get("macro_path"):
        return _emit(
            {"gate": "G2", "status": "FAIL", "errors": ["G2 UNREGISTERED RAW PATH FORBIDDEN: register assets in sources.json first"]},
            EXIT_GATE_FAIL,
        )

    used_tokens: list[str] = [str(t) for t in card.get("source_ids", [])]
    for key in ("product_source_id", "macro_source_id", "hardware_raw_source_id"):
        if card.get(key):
            tok_s = str(card[key])
            if tok_s not in used_tokens:
                used_tokens.append(tok_s)
    src_hashes = [(_resolve_registered_source(ws, tok) or {}).get("file_sha256", tok) for tok in used_tokens]
    prompt_hashes = [(_resolve_registered_source(ws, str(tok)) or {}).get("file_sha256", str(tok)) for tok in card.get("prompt_source_ids", [])]
    if not src_hashes:
        return _emit({"gate": "G2", "status": "FAIL", "errors": ["G2 EMPTY SOURCE LINEAGE: declare at least one registered hardware/raw source"]}, EXIT_GATE_FAIL)

    colorway = str(card.get("colorway", "MASTER"))
    prelim_manifest = {
        "shot_id": shot_id,
        "shot_type": shot_type,
        "angle": angle,
        "colorway": colorway,
        "exterior_shot": bool(card.get("exterior_shot", True)),
        "source_sha256s": src_hashes,
        "prompt_source_sha256s": prompt_hashes,
    }
    g2_code, g2_errs = check_g2_lineage(ws, prelim_manifest, max_prompt_sources=int(cfg["gates"]["g2_max_prompt_sources"]))
    if g2_code != EXIT_OK:
        return _emit({"gate": "G2", "status": "FAIL", "errors": g2_errs}, g2_code)

    flat_rgba = decode_rgba(png_src, apply_exif=False)
    actual_h, actual_w = flat_rgba.shape[:2]
    width = int(card.get("width", actual_w))
    height = int(card.get("height", actual_h))

    raw_out_png = Path(card.get("output_png", ws / "outputs" / f"{shot_id}.png"))
    if not raw_out_png.is_absolute():
        raw_out_png = ws / raw_out_png
    raw_out_psd = raw_out_png.with_suffix(".psd")

    safe_errs = _validate_safe_output_targets(ws, [raw_out_png, raw_out_psd], cfg)
    if safe_errs:
        return _emit({"gate": "G5", "status": "FAIL", "errors": safe_errs}, EXIT_GATE_FAIL)
    out_png = raw_out_png.resolve()
    out_psd = raw_out_psd.resolve()
    g5_l_code, g5_l_errs = check_g5_lock_only(ws, shot_id, [out_png, out_psd])
    if g5_l_code != EXIT_OK:
        return _emit({"gate": "G5", "status": "FAIL", "errors": g5_l_errs}, g5_l_code)

    hw_src_tok = card.get("hardware_raw_source_id") or card.get("product_source_id") or (used_tokens[0] if used_tokens else "")
    hw_meta = _resolve_registered_source(ws, str(hw_src_tok)) if hw_src_tok else None
    if not hw_meta:
        return _emit({"error": f"hardware_raw_source_id '{hw_src_tok}' not registered in sources.json"}, EXIT_BAD_INPUT)

    auth_cf_ib = _authoritative_locked_customer_filename(ws, shot_id, st=st, locked_brief=locked_brief)
    card_cf_ib = str(card.get("customer_filename") or "").strip()
    if card_cf_ib and not card_cf_ib.lower().endswith(".png"):
        card_cf_ib = f"{card_cf_ib}.png"
    cust_fname = auth_cf_ib or png_src.name
    if not cust_fname.lower().endswith(".png"):
        cust_fname = f"{cust_fname}.png"
    if card_cf_ib and card_cf_ib != cust_fname:
        return _emit(
            {
                "gate": "E11",
                "status": "FAIL",
                "errors": [
                    f"E11 CUSTOMER FILENAME OVERRIDE FORBIDDEN: card '{card_cf_ib}' != authoritative '{cust_fname}'"
                ],
            },
            EXIT_GATE_FAIL,
        )
    cf_ib_errs = validate_customer_export_filename(cust_fname, auth_cf_ib)
    if cf_ib_errs:
        return _emit({"gate": "E11", "status": "FAIL", "errors": cf_ib_errs}, EXIT_GATE_FAIL)

    sdir = shot_dir(ws, shot_id)
    vdir = sdir / "v1"
    vdir.mkdir(parents=True, exist_ok=True)

    imported_orig_psd_path: str | None = None
    imported_orig_psd_sha256: str | None = None
    psd_tree_report_path: str | None = None
    psd_tree_summary: dict[str, Any] | None = None
    reusable_clean_base_path: str | None = None
    imported_flat_baseline = True
    layers: list[tuple[str, np.ndarray, np.ndarray]] | None = None

    if psd_src is not None:
        orig_copy = sdir / f"imported_original{psd_src.suffix or '.psd'}"
        atomic_copy_file(psd_src, orig_copy)
        imported_orig_psd_path = str(orig_copy)
        imported_orig_psd_sha256 = file_sha256(orig_copy)
        try:
            decomp = decompose_psd_into_reusable_4layers(
                orig_copy,
                flat_rgba,
                shot_hint=Path(cust_fname).stem or shot_id,
                shot_type=shot_type,
            )
            tree_rep = decomp["tree_report"]
            tree_json_p = sdir / "psd_layer_tree.json"
            atomic_write_json(tree_json_p, tree_rep)
            psd_tree_report_path = str(tree_json_p)
            psd_tree_summary = {
                "recommended_strategy": tree_rep["recommended_strategy"],
                "reuse_mode": decomp["reuse_mode"],
                "reused_layers": bool(decomp["reused"]),
                "matched_shot_group": decomp.get("matched_shot_group"),
                "reused_cutout_paths": decomp.get("reused_cutout_paths", []),
                "l2_nonzero_mask_px": decomp.get("l2_nonzero_mask_px", 0),
                "l3_nonzero_mask_px": decomp.get("l3_nonzero_mask_px", 0),
                "l4_nonzero_mask_px": decomp.get("l4_nonzero_mask_px", 0),
                "total_nodes": tree_rep["total_nodes"],
                "has_reusable_text_layers": tree_rep["has_reusable_text_layers"],
                "has_reusable_cutouts_or_masks": tree_rep["has_reusable_cutouts_or_masks"],
                "has_shared_hidden_siblings": tree_rep["has_shared_hidden_siblings"],
                "editable_text_count": len(tree_rep["editable_text_layers"]),
                "masked_layer_count": len(tree_rep["masked_layers"]),
                "extracted_texts": decomp.get("extracted_texts", []),
            }
            if decomp.get("clean_base_rgba") is not None:
                cb_file = sdir / "psd_reused_clean_base.png"
                save_rgba_png(cb_file, decomp["clean_base_rgba"])
                reusable_clean_base_path = str(cb_file)
            if decomp["reused"] and decomp.get("layers") is not None:
                layers = decomp["layers"]
                imported_flat_baseline = False
        except Exception:
            layers = None

    if layers is None:
        if shot_type == "white_bg" and bool(np.all(flat_rgba[:, :, 3] == 255)):
            l1_rgb, l1_msk = build_white_canvas(actual_w, actual_h)
        else:
            l1_rgb, l1_msk = build_transparent_canvas(actual_w, actual_h)
        l2_rgb = np.ascontiguousarray(flat_rgba[:, :, :3])
        l2_msk = np.ascontiguousarray(flat_rgba[:, :, 3])
        z_rgb = np.zeros((actual_h, actual_w, 3), dtype=np.uint8)
        z_msk = np.zeros((actual_h, actual_w), dtype=np.uint8)
        layers = [
            ("L1_Scene", l1_rgb, l1_msk),
            ("L2_Product", l2_rgb, l2_msk),
            ("L3_Material", z_rgb, z_msk),
            ("L4_Vector", z_rgb.copy(), z_msk.copy()),
        ]

    ver_png_path = vdir / f"{shot_id}_v1.png"
    ver_psd_path = vdir / f"{shot_id}_v1.psd"
    out_hash = save_rgba_png(ver_png_path, flat_rgba)
    psd_info = write_layered_psd(ver_psd_path, layers, expected_flat_rgba=flat_rgba)

    hb_card = {**card, "locked_copy": []} if imported_flat_baseline else card
    hb_path = vdir / "handoff_brief.json"
    atomic_write_json(hb_path, compile_text_free_handoff_brief(hb_card, workspace=ws))

    backplate_mask_saved_path: str | None = None
    if card.get("material_polygon"):
        mat_mask = build_polygon_mask(actual_w, actual_h, card["material_polygon"], card.get("material_exclude_polygons"))
        if np.any(mat_mask > 0):
            bm_file = vdir / "backplate_mask.png"
            save_rgba_png(bm_file, np.stack([mat_mask, mat_mask, mat_mask, np.full_like(mat_mask, 255)], axis=-1))
            backplate_mask_saved_path = str(bm_file)

    v1_info = build_v1_contour_card(flat_rgba, layers[1][2], vdir / "proof_v1_contour.png")
    hw_bbox = card.get("hardware_bbox", [actual_w // 4, actual_h // 4, actual_w // 2, actual_h // 2])
    v2_code, v2_info = build_v2_hardware_card(
        composite_rgba=flat_rgba,
        output_crop_bbox=hw_bbox,
        raw_source_path=hw_meta["path"],
        raw_crop_bbox=card.get("hardware_raw_bbox"),
        out_path=vdir / "proof_v2_hardware.png",
        min_ratio=float(cfg["gates"]["v2_laplacian_ratio_min"]),
    )
    slice_bbox = card.get("slice_bbox", [actual_w // 3, actual_h // 3, min(actual_w, actual_w // 3 + 160), min(actual_h, actual_h // 3 + 160)])
    v3_info = build_v3_slices_card(
        before_or_master_rgba=flat_rgba,
        current_rgba=flat_rgba,
        raw_source_path=hw_meta["path"],
        slice_bbox=slice_bbox,
        raw_slice_bbox=card.get("raw_slice_bbox"),
        out_path=vdir / "proof_v3_slices.png",
    )

    locked_copy_v1 = [str(x) for x in card.get("locked_copy", [])] if (not imported_flat_baseline and card.get("locked_copy") and layers and np.any(layers[3][2] > 0) and not (psd_tree_summary and psd_tree_summary.get("extracted_texts"))) else []
    manifest = {
        "shot_id": shot_id,
        "customer_filename": cust_fname,
        "version": 1,
        "shot_type": shot_type,
        "angle": angle,
        "hardware_raw_source_id": str(hw_src_tok),
        "colorway": colorway,
        "exterior_shot": bool(card.get("exterior_shot", True)),
        "is_fronto_parallel_derived": bool(card.get("is_fronto_parallel_derived", False)),
        "exempt_fronto_lock_reason": card.get("exempt_fronto_lock_reason"),
        "expected_width": width,
        "expected_height": height,
        "roi_bboxes": card.get("roi_bboxes"),
        "backplate_fft_bbox": card.get("backplate_fft_bbox"),
        "backplate_mask_path": backplate_mask_saved_path,
        "mode": "import_baseline",
        "imported_flat_baseline": imported_flat_baseline,
        "imported_historical_lineage": True,
        "imported_original_png_path": str(png_src),
        "imported_original_png_sha256": file_sha256(png_src),
        "imported_original_psd_path": imported_orig_psd_path,
        "imported_original_psd_sha256": imported_orig_psd_sha256,
        "psd_layer_tree_path": psd_tree_report_path,
        "psd_layer_tree_summary": psd_tree_summary,
        "reusable_clean_base_path": reusable_clean_base_path,
        "erase_text_bboxes": None,
        "erase_text_mask_path": None,
        "parent_version": None,
        "parent_rgba_sha256": None,
        "card_path": str(card_path),
        "card_sha256": file_sha256(card_path),
        "request_path": str(locked_brief_path.resolve()),
        "request_sha256": file_sha256(locked_brief_path),
        "handoff_brief_path": str(hb_path),
        "edit_mask_path": None,
        "feather_px": float(card.get("feather_px", cfg["gates"].get("g6_default_feather_px", 2.0))),
        "layer_rgba_sha256": psd_info["layer_rgba_sha256"],
        "layer_mask_sha256": psd_info["layer_mask_sha256"],
        "l3_auto_disabled": True,
        "pitch_px_measured": None,
        "version_png_path": str(ver_png_path),
        "version_psd_path": str(ver_psd_path),
        "output_png_path": str(out_png),
        "output_psd_path": str(out_psd),
        "output_rgba_sha256": out_hash,
        "backups_created": {},
        "source_sha256s": src_hashes,
        "prompt_source_sha256s": prompt_hashes,
        "locked_copy_lines": locked_copy_v1,
        "l4_rendered_copy_lines": locked_copy_v1,
        "gate_config_sha256": gate_hash,
        "gen_count": int(st.get("gen_count", 0)),
        "proof_cards": {
            "v1_contour": v1_info,
            "v2_hardware": v2_info,
            "v3_slices": v3_info,
        },
        "v2_laplacian_ratio": v2_info["laplacian_ratio"],
        "signoffs": [],
        "created_at": utc_now_iso(),
    }

    _, g3_errs = check_g3_copy_and_composite(manifest, use_staged=True)
    _, g4_errs = check_g4_spec_and_fidelity(ws, manifest, cfg, gate_hash, require_signoff=False, use_staged=True)
    all_errs = [*g3_errs, *g4_errs]
    if all_errs:
        shutil.rmtree(vdir, ignore_errors=True)
        return _emit({"status": "FAIL", "errors": all_errs}, EXIT_GATE_FAIL)

    g5_b_code, g5_b_errs, backups = archive_existing_targets_g5(ws, out_png, out_psd, config=cfg)
    if g5_b_code != EXIT_OK:
        shutil.rmtree(vdir, ignore_errors=True)
        return _emit({"gate": "G5", "status": "FAIL", "errors": g5_b_errs}, g5_b_code)

    atomic_copy_file(ver_png_path, out_png)
    atomic_copy_file(ver_psd_path, out_psd)
    manifest["backups_created"] = backups

    manifest_path = vdir / "manifest.json"
    atomic_write_json(manifest_path, manifest)

    st["current_version"] = 1
    st["locked_customer_filename"] = str(cust_fname)
    st["customer_filename"] = str(cust_fname)
    st["imported_flat_baseline"] = imported_flat_baseline
    st["latest_manifest_path"] = str(manifest_path)
    st.setdefault("versions", []).append(
        {"version": 1, "manifest_path": str(manifest_path), "output_rgba_sha256": out_hash}
    )
    save_shot_state(ws, shot_id, st)
    append_ledger_event(
        ws,
        "import_baseline",
        {
            "shot_id": shot_id,
            "customer_filename": cust_fname,
            "version": 1,
            "output_rgba_sha256": out_hash,
            "imported_flat_baseline": imported_flat_baseline,
            "psd_layer_tree_summary": psd_tree_summary,
            "gen_count": int(st.get("gen_count", 0)),
        },
    )

    final_code = EXIT_HOLD if v2_code == EXIT_HOLD else EXIT_OK
    return _emit(
        {
            "status": "HOLD_V2_BLUR" if final_code == EXIT_HOLD else "PASS",
            "shot_id": shot_id,
            "customer_filename": cust_fname,
            "version": 1,
            "gen_count": int(st.get("gen_count", 0)),
            "imported_flat_baseline": imported_flat_baseline,
            "psd_layer_tree_path": psd_tree_report_path,
            "psd_layer_tree_summary": psd_tree_summary,
            "reusable_clean_base_path": reusable_clean_base_path,
            "manifest_path": str(manifest_path),
            "version_png_path": str(ver_png_path),
            "version_psd_path": str(ver_psd_path),
            "output_png_path": str(out_png),
            "output_psd_path": str(out_psd),
            "output_rgba_sha256": out_hash,
        },
        final_code,
    )


def _safe_issue_token(issue_id: str | None) -> str:
    raw_iid = str(issue_id or "").strip() or "issue"
    safe = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in raw_iid).strip("_") or "issue"
    if safe != raw_iid:
        safe = f"{safe}_{sha256_bytes(raw_iid.encode('utf-8'))[:8]}"
    return safe


def _apply_protect_mask(
    ws: Path,
    shot_id: str,
    edit_mask_u8: np.ndarray,
    protect_mask_raw: str,
    base_dir: Path | None = None,
    feather_guard_px: float = 0.0,
) -> tuple[np.ndarray, Path, int]:
    raw_p = Path(protect_mask_raw)
    pm_p = raw_p if raw_p.is_absolute() else ((base_dir or ws) / raw_p).resolve()
    if not pm_p.is_file():
        raise FileNotFoundError(f"protect mask not found: {protect_mask_raw}")
    pm_u8 = decode_rgba(pm_p, apply_exif=False)[:, :, 0]
    if pm_u8.shape != edit_mask_u8.shape:
        raise ValueError(
            f"protect mask dimensions {pm_u8.shape[1]}x{pm_u8.shape[0]} != edit mask {edit_mask_u8.shape[1]}x{edit_mask_u8.shape[0]}"
        )
    protected_overlap = int(np.count_nonzero((edit_mask_u8 > 0) & (pm_u8 > 0)))
    if float(feather_guard_px) > 0.0:
        from gates.g6_revision_export import dilate_mask_support

        guard_bool = dilate_mask_support(pm_u8, float(feather_guard_px))
    else:
        guard_bool = pm_u8 > 0
    effective = np.where(guard_bool, 0, edit_mask_u8).astype(np.uint8)
    if int(np.count_nonzero(effective > 0)) == 0:
        raise ValueError("protect-mask removed 100% of editable pixels from edit-mask; nothing left to edit")
    sdir = shot_dir(ws, shot_id)
    sdir.mkdir(parents=True, exist_ok=True)
    eff_sha = mask_sha256(effective)
    eff_path = sdir / f"effective_edit_mask_{eff_sha[:12]}.png"
    from PIL import Image as PILImage

    PILImage.fromarray(effective, mode="L").save(eff_path)
    return effective, eff_path, protected_overlap


def _verify_expected_baseline(
    actual_rgba_sha: str,
    actual_file_sha: str,
    continue_from: str = "",
    expected_sha: str = "",
) -> list[str]:
    errs: list[str] = []
    if continue_from:
        cf_p = Path(continue_from).resolve()
        if not cf_p.is_file():
            raise FileNotFoundError(f"continue-from baseline image not found: {continue_from}")
        cf_rgba_sha = rgba_sha256(decode_rgba(cf_p, apply_exif=False))
        if cf_rgba_sha.lower() != actual_rgba_sha.lower():
            errs.append(
                f"G5 BASELINE REGRESSION BLOCKED: current baseline rgba_sha256 '{actual_rgba_sha}' != "
                f"--continue-from '{cf_p.name}' rgba_sha256 '{cf_rgba_sha}'; refusing to overwrite prior edits with a stale image"
            )
    if expected_sha:
        want = expected_sha.strip().lower()
        if want not in {actual_rgba_sha.lower(), actual_file_sha.lower()}:
            errs.append(
                f"G5 BASELINE REGRESSION BLOCKED: current baseline hash (rgba='{actual_rgba_sha}', file='{actual_file_sha}') "
                f"does not match --expected-baseline-sha256 '{want}'"
            )
    return errs


def cmd_redline_proof(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    cfg = load_studio_config(SKILL_ROOT, ws)
    st = load_shot_state(ws, args.shot)
    mpath = st.get("latest_manifest_path")
    if not mpath or not Path(mpath).is_file():
        return _emit({"error": f"no manifest found for shot '{args.shot}'"}, EXIT_BAD_INPUT)
    manifest = read_json(mpath)
    cur_png = Path(manifest.get("version_png_path") or manifest["output_png_path"])
    cur_rgba = decode_rgba(cur_png, apply_exif=False)
    h, w = cur_rgba.shape[:2]

    mode_count = sum([bool(args.edit_mask), bool(args.bbox), bool(getattr(args, "full_canvas", False))])
    if mode_count != 1:
        return _emit(
            {"error": "pass exactly one of --edit-mask <mask.png>, --bbox '[x0,y0,x1,y1]', or --full-canvas"},
            EXIT_BAD_INPUT,
        )

    if args.edit_mask:
        em_p = Path(args.edit_mask).resolve()
        if not em_p.is_file():
            return _emit({"error": f"edit mask not found: {args.edit_mask}"}, EXIT_BAD_INPUT)
        msk_u8 = decode_rgba(em_p, apply_exif=False)[:, :, 0]
    elif getattr(args, "full_canvas", False):
        msk_u8 = np.full((h, w), 255, dtype=np.uint8)
    else:
        box = json.loads(args.bbox)
        msk_u8 = build_bboxes_mask(w, h, [box])

    effective_mask_path: str | None = None
    protected_px = 0
    if getattr(args, "protect_mask", ""):
        default_f = float(cfg["gates"].get("g6_default_feather_px", 2.0))
        card_f = default_f
        if manifest.get("card_path") and Path(str(manifest["card_path"])).is_file():
            try:
                card_f = float(load_yaml_or_json(Path(str(manifest["card_path"]))).get("feather_px", default_f))
            except Exception:
                card_f = default_f
        cli_f = getattr(args, "feather_px", None)
        guard_f = float(cli_f) if cli_f is not None else card_f
        msk_u8, eff_p, protected_px = _apply_protect_mask(
            ws, args.shot, msk_u8, str(args.protect_mask), feather_guard_px=guard_f
        )
        effective_mask_path = str(eff_p)

    raw_src_path: str | None = None
    if args.raw_source:
        rmeta = _resolve_registered_source(ws, args.raw_source)
        raw_src_path = rmeta["path"] if rmeta else (str(Path(args.raw_source).resolve()) if Path(args.raw_source).is_file() else None)
    if not raw_src_path:
        src_list = manifest.get("source_sha256s") or []
        if src_list:
            rmeta = _resolve_registered_source(ws, src_list[0])
            raw_src_path = rmeta["path"] if rmeta else None
    if not raw_src_path:
        raw_src_path = str(cur_png)

    raw_bbox = json.loads(args.raw_bbox) if args.raw_bbox else None
    issue_id = args.issue_id or f"{args.shot}_redline"
    sdir = shot_dir(ws, args.shot)
    rl_seq = len(st.get("confirmed_redlines") or []) + 1
    safe_iid = _safe_issue_token(issue_id)
    out_p = Path(args.out).resolve() if args.out else (sdir / f"redline_proof_{safe_iid}_v{int(st.get('current_version', 1))}_{rl_seq}.png")

    rl_info = build_redline_proof_card(
        current_rgba=cur_rgba,
        raw_source_path=raw_src_path,
        edit_mask_u8=msk_u8,
        out_path=out_p,
        edit_summary=args.summary,
        keep_summary=args.keep,
        raw_crop_bbox=raw_bbox,
        cjk_font_path=_resolve_cjk_font_path(cfg),
    )
    rl_info["issue_id"] = issue_id
    rl_info["shot_id"] = args.shot
    rl_info["edit_summary"] = args.summary
    rl_info["keep_summary"] = args.keep
    if effective_mask_path:
        rl_info["effective_edit_mask_path"] = effective_mask_path
        rl_info["protected_pixels_excluded"] = protected_px
    atomic_write_json(sdir / f"pending_redline_{safe_iid}.json", rl_info)
    append_ledger_event(
        ws,
        "redline_proof_generated",
        {
            "shot_id": args.shot,
            "issue_id": issue_id,
            "redline_rgba_sha256": rl_info["rgba_sha256"],
            "parent_rgba_sha256": rl_info["parent_rgba_sha256"],
            "edit_mask_sha256": rl_info["edit_mask_sha256"],
        },
    )
    return _emit({"status": "AWAITING_USER_CONFIRMATION", **rl_info}, EXIT_OK)


def cmd_confirm_redline(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    rl_p = Path(args.redline).resolve()
    if not rl_p.is_file():
        return _emit({"error": f"redline proof image not found: {args.redline}"}, EXIT_BAD_INPUT)

    st = load_shot_state(ws, args.shot)
    sdir = shot_dir(ws, args.shot)
    rl_hash = rgba_sha256(rl_p, apply_exif=False)

    issue_id = args.issue_id or f"{args.shot}_redline"
    pending = read_json(sdir / f"pending_redline_{_safe_issue_token(issue_id)}.json")
    if not pending:
        # Scan any pending_redline_*.json matching rl_hash
        for cand_p in sorted(sdir.glob("pending_redline_*.json")):
            cand = read_json(cand_p)
            if cand and cand.get("rgba_sha256") == rl_hash:
                pending = cand
                issue_id = str(cand.get("issue_id", issue_id))
                break

    if not pending or pending.get("rgba_sha256") != rl_hash:
        return _emit(
            {"gate": "G6", "status": "FAIL", "errors": ["G6 REDLINE HASH MISMATCH: redline proof image does not match generated pending_redline record"]},
            EXIT_GATE_FAIL,
        )

    rec = {
        "issue_id": issue_id,
        "by": args.by or "human_operator",
        "note": args.note or "",
        "redline_path": str(rl_p),
        "redline_rgba_sha256": rl_hash,
        "parent_rgba_sha256": pending["parent_rgba_sha256"],
        "edit_mask_sha256": pending["edit_mask_sha256"],
        "confirmed_at": utc_now_iso(),
    }
    st.setdefault("confirmed_redlines", []).append(rec)
    save_shot_state(ws, args.shot, st)
    append_ledger_event(ws, "confirm_redline", {"shot_id": args.shot, **rec})
    return _emit({"status": "PASS", "shot_id": args.shot, "confirmed_redline": rec}, EXIT_OK)


def cmd_compose(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    locked_brief_path, locked_brief = _require_intake_lock(ws)
    if not locked_brief or locked_brief_path is None:
        return _emit({"error": "run 'studio intake' before 'studio compose'"}, EXIT_BAD_INPUT)
    if not Path(args.card).is_file():
        return _emit({"error": f"card file not found: {args.card}"}, EXIT_BAD_INPUT)
    card_path = Path(args.card).resolve()
    card = load_yaml_or_json(card_path)
    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)
    code, payload = _execute_composition(ws, card_path, card, cfg, gate_hash, locked_brief_path, mode="init")
    return _emit(payload, code)


def _resolve_canonical_issue_key(
    st: dict[str, Any],
    shot_id: str,
    requested_issue_id: str,
    mode: str,
    edit_mask_u8: np.ndarray | None,
) -> tuple[str, dict[str, Any]]:
    """
    Prevent 2-round stop-loss evasion via rotating issue_id OR shrinking/growing sub-masks:
    - If requested_issue_id already exists in tracked_issues, return it.
    - On Mode B, compare edit_mask_u8 against ALL prior confirmed masks of each Mode B tracked issue:
      bind to that canonical issue key when IoU >= 0.35 OR containment (inter / min(area_cur, area_prev)) >= 0.50.
    - On Mode C (whole-shot reframe), if an active Mode C tracked issue already exists on this shot,
      bind to that canonical issue key.
    """
    tracked: dict[str, dict[str, Any]] = st.setdefault("tracked_issues", {})
    if requested_issue_id in tracked:
        return requested_issue_id, tracked[requested_issue_id]

    if mode == "B" and edit_mask_u8 is not None and np.any(edit_mask_u8 > 0):
        cur_bin = edit_mask_u8 > 0
        area_cur = int(np.sum(cur_bin))
        for k, rec in tracked.items():
            if rec.get("mode") != "B":
                continue
            cand_paths: list[str] = list(rec.get("confirmed_mask_paths") or [])
            if rec.get("last_confirmed_mask_path") and rec["last_confirmed_mask_path"] not in cand_paths:
                cand_paths.append(str(rec["last_confirmed_mask_path"]))
            for prev_mp in cand_paths:
                if prev_mp and Path(prev_mp).is_file():
                    prev_bin = decode_rgba(prev_mp, apply_exif=False)[:, :, 0] > 0
                    if prev_bin.shape == cur_bin.shape:
                        area_prev = int(np.sum(prev_bin))
                        inter = int(np.sum(prev_bin & cur_bin))
                        union = int(np.sum(prev_bin | cur_bin))
                        min_area = min(area_cur, area_prev)
                        iou = (float(inter) / float(union)) if union > 0 else 0.0
                        contain = (float(inter) / float(min_area)) if min_area > 0 else 0.0
                        if iou >= 0.35 or contain >= 0.50:
                            return k, rec
    elif mode == "C":
        for k, rec in tracked.items():
            if rec.get("mode") == "C":
                return k, rec

    new_rec: dict[str, Any] = {
        "canonical_issue_id": requested_issue_id,
        "shot_id": shot_id,
        "mode": mode,
        "rounds": int((st.get("issue_rounds") or {}).get(requested_issue_id, 0)),
        "last_candidate_png": None,
        "last_confirmed_mask_path": None,
        "confirmed_mask_paths": [],
        "handoff_psd_path": None,
        "handoff_psd_meta": None,
    }
    tracked[requested_issue_id] = new_rec
    return requested_issue_id, new_rec


def _export_stop_loss_handoff_psd(
    ws: Path,
    shot_id: str,
    st: dict[str, Any],
    latest_manifest: dict[str, Any],
    candidate_png_path: Path | None,
    confirmed_mask_path: Path | None,
    issue_id: str,
    rounds_used: int,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sdir = shot_dir(ws, shot_id)
    v1_m = read_json(sdir / "v1" / "manifest.json") or latest_manifest
    orig_png = Path(v1_m.get("version_png_path") or v1_m["output_png_path"])
    cand_png = (
        candidate_png_path
        if (candidate_png_path is not None and candidate_png_path.is_file())
        else Path(latest_manifest.get("version_png_path") or latest_manifest["output_png_path"])
    )
    orig_rgba = decode_rgba(orig_png, apply_exif=False)
    cur_rgba = decode_rgba(cand_png, apply_exif=False)
    h, w = orig_rgba.shape[:2]
    if cur_rgba.shape[:2] != (h, w):
        from PIL import Image

        cur_rgba = np.asarray(Image.fromarray(cur_rgba, "RGBA").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)

    if confirmed_mask_path and confirmed_mask_path.is_file():
        msk = decode_rgba(confirmed_mask_path, apply_exif=False)[:, :, 0]
        if msk.shape != (h, w):
            msk = np.full((h, w), 255, dtype=np.uint8)
    else:
        diff_any = np.any(np.abs(cur_rgba[:, :, :3].astype(np.int16) - orig_rgba[:, :, :3].astype(np.int16)) > 0, axis=-1)
        msk = np.where(diff_any, 255, 0).astype(np.uint8)
        if not np.any(msk > 0):
            msk = np.full((h, w), 255, dtype=np.uint8)

    cust_stem = Path(st.get("locked_customer_filename") or st.get("customer_filename") or f"{shot_id}.png").stem
    safe_issue = _safe_issue_token(issue_id)
    handoff_psd = (ws / "outputs" / f"{cust_stem}_{safe_issue}_PS交接分层.psd").resolve()

    lk_code, lk_errs = check_g5_lock_only(ws, shot_id, [handoff_psd])
    if lk_code != EXIT_OK:
        raise RuntimeError("; ".join(lk_errs))
    if handoff_psd.exists():
        b_code, b_errs, backups = archive_existing_targets_g5(ws, handoff_psd, extra_paths=[], config=cfg)
        if b_code != EXIT_OK:
            raise RuntimeError("; ".join(b_errs))
    else:
        backups = {}

    psd_meta = write_ps_handoff_psd(handoff_psd, orig_rgba, cur_rgba, msk, group_name="AI修改组")
    psd_meta["backups_created"] = backups

    handoff_rec = {
        "issue_id": issue_id,
        "rounds_used": rounds_used,
        "handoff_psd_path": str(handoff_psd),
        "candidate_png_path": str(cand_png),
        "confirmed_mask_path": str(confirmed_mask_path) if confirmed_mask_path else None,
        "triggered_at": utc_now_iso(),
    }
    st["stop_loss_handoff"] = handoff_rec
    st.setdefault("stop_loss_handoffs", {})[issue_id] = handoff_rec
    if issue_id in (st.get("tracked_issues") or {}):
        st["tracked_issues"][issue_id]["handoff_psd_path"] = str(handoff_psd)
        st["tracked_issues"][issue_id]["handoff_psd_meta"] = psd_meta
    save_shot_state(ws, shot_id, st)
    append_ledger_event(
        ws,
        "stop_loss_to_ps",
        {"shot_id": shot_id, "issue_id": issue_id, "rounds_used": rounds_used, "handoff_psd_path": str(handoff_psd)},
    )
    return psd_meta


def cmd_revise(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    locked_brief_path, locked_brief = _require_intake_lock(ws)
    if not locked_brief or locked_brief_path is None:
        return _emit({"error": "run 'studio intake' before 'studio revise'"}, EXIT_BAD_INPUT)
    if args.request:
        if not Path(args.request).is_file():
            return _emit({"error": f"revision request file not found: {args.request}"}, EXIT_BAD_INPUT)
        req_path = Path(args.request).resolve()
        req = load_yaml_or_json(req_path)
        if not isinstance(req, dict):
            return _emit({"error": "revision request must be a YAML/JSON mapping"}, EXIT_BAD_INPUT)
        cli_req_synthesized = False
    else:
        req = {
            "shot_id": str(args.shot or "").strip(),
            "mode": str(args.mode or "").strip(),
            "reason": str(getattr(args, "reason", "") or "CLI local revision"),
        }
        req_path = (ws / ".studio" / "cli_revise_request.json").resolve()
        cli_req_synthesized = True

    shot_id = str(req.get("shot_id") or args.shot or "")
    triage_info = triage_feedback_item(str(req.get("category") or ""), str(req.get("reason") or req.get("summary") or ""))
    mode = str(req.get("mode") or args.mode or triage_info["mode"] or "")
    if not shot_id or mode not in {"A", "B", "C"}:
        return _emit({"error": "revision requires shot_id and mode in {A, B, C}"}, EXIT_BAD_INPUT)

    st = load_shot_state(ws, shot_id)
    parent_mpath = st.get("latest_manifest_path")
    if not parent_mpath or not Path(parent_mpath).is_file():
        return _emit({"error": f"no parent manifest found for shot '{shot_id}'"}, EXIT_BAD_INPUT)
    parent_manifest = read_json(parent_mpath)

    # P1 Continuation baseline hash guard: prevent silently revising a stale baseline
    cont_from_rev = str(getattr(args, "continue_from", "") or req.get("continue_from") or "").strip()
    exp_sha_rev = str(getattr(args, "expected_baseline_sha256", "") or req.get("expected_baseline_sha256") or "").strip()
    if cont_from_rev or exp_sha_rev:
        parent_png_p = Path(parent_manifest.get("version_png_path") or parent_manifest["output_png_path"])
        parent_file_sha = file_sha256(parent_png_p) if parent_png_p.is_file() else ""
        base_errs = _verify_expected_baseline(
            actual_rgba_sha=str(parent_manifest.get("output_rgba_sha256") or ""),
            actual_file_sha=parent_file_sha,
            continue_from=cont_from_rev,
            expected_sha=exp_sha_rev,
        )
        if base_errs:
            return _emit({"gate": "G5", "status": "FAIL", "errors": base_errs}, EXIT_GATE_FAIL)

    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)
    max_rounds = int(cfg["gates"].get("g6_max_revise_rounds_per_issue", 2))

    edit_mask_p: Path | None = None
    edit_mask_u8: np.ndarray | None = None
    if req.get("edit_mask_path") or args.edit_mask:
        raw_em = Path(args.edit_mask or req["edit_mask_path"])
        edit_mask_p = raw_em if raw_em.is_absolute() else (req_path.parent / raw_em).resolve()
        if edit_mask_p.is_file():
            edit_mask_u8 = decode_rgba(edit_mask_p, apply_exif=False)[:, :, 0]

    # P2 Protect-mask subtraction: reject if passed without edit-mask, and guard by actual effective feather_px
    protect_mask_raw = str(getattr(args, "protect_mask", "") or req.get("protect_mask_path") or "").strip()
    if protect_mask_raw:
        if edit_mask_u8 is None:
            return _emit(
                {"error": "--protect-mask requires a valid --edit-mask (cannot silently ignore protect-mask)"},
                EXIT_BAD_INPUT,
            )
        default_f = float(cfg["gates"].get("g6_default_feather_px", 2.0))
        actual_f = default_f
        p_card_raw = req.get("card_path") or parent_manifest.get("card_path")
        if p_card_raw:
            p_card = Path(str(p_card_raw))
            if not p_card.is_absolute():
                p_card = (req_path.parent / p_card).resolve()
            if p_card.is_file():
                try:
                    actual_f = float(load_yaml_or_json(p_card).get("feather_px", default_f))
                except Exception:
                    actual_f = default_f
        req_ov = req.get("card_overrides") or {}
        if isinstance(req_ov, dict) and req_ov.get("feather_px") is not None:
            actual_f = float(req_ov["feather_px"])
        edit_mask_u8, edit_mask_p, _ = _apply_protect_mask(
            ws, shot_id, edit_mask_u8, protect_mask_raw, base_dir=req_path.parent, feather_guard_px=actual_f
        )

    requested_issue_id = str(req.get("issue_id") or args.issue_id or f"{shot_id}_{mode}")
    track_stop_loss = (mode in {"B", "C"}) or bool(req.get("issue_id") or args.issue_id)
    if track_stop_loss:
        canon_issue_id, issue_rec = _resolve_canonical_issue_key(st, shot_id, requested_issue_id, mode, edit_mask_u8)
        used_rounds = int(issue_rec.get("rounds", 0))
    else:
        canon_issue_id = requested_issue_id
        issue_rec = {}
        used_rounds = 0

    # E10 Hard Stop-Loss BEFORE executing a 3rd round (never overwrites handoff PSD with unconfirmed 3rd-round mask!)
    if track_stop_loss and used_rounds >= max_rounds:
        existing_h_path = issue_rec.get("handoff_psd_path")
        existing_h_meta = issue_rec.get("handoff_psd_meta")
        reuse_cached = (
            bool(existing_h_path)
            and Path(str(existing_h_path)).is_file()
            and isinstance(existing_h_meta, dict)
            and existing_h_meta.get("file_sha256") == file_sha256(str(existing_h_path))
        )
        if reuse_cached:
            psd_meta = existing_h_meta
        else:
            cand_p = Path(issue_rec["last_candidate_png"]) if issue_rec.get("last_candidate_png") else None
            conf_m_p = Path(issue_rec["last_confirmed_mask_path"]) if issue_rec.get("last_confirmed_mask_path") else None
            psd_meta = _export_stop_loss_handoff_psd(
                ws, shot_id, st, parent_manifest, cand_p, conf_m_p, canon_issue_id, used_rounds, cfg=cfg
            )
        return _emit(
            {
                "gate": "G6_STOP_LOSS",
                "status": "STOP_LOSS_TO_PS",
                "shot_id": shot_id,
                "issue_id": canon_issue_id,
                "requested_issue_id": requested_issue_id,
                "rounds_used": used_rounds,
                "max_rounds": max_rounds,
                "message": f"同一问题 '{canon_issue_id}' 已满 {max_rounds} 轮上限，已立即停止并保留100%原图底层与已确认蒙版层的兼容 PSD 交接 Photoshop",
                "handoff_psd": psd_meta,
                "retro_reminder": _build_retro_reminder(
                    ws,
                    trigger="stop_loss_to_ps",
                    shot_id=shot_id,
                    reason=canon_issue_id,
                ),
            },
            EXIT_HOLD,
        )

    base_card_path = Path(req.get("card_path") or parent_manifest["card_path"])
    if not base_card_path.is_absolute():
        base_card_path = (req_path.parent / base_card_path).resolve()
    card = load_yaml_or_json(base_card_path)
    merged_overrides: dict[str, Any] = dict(req.get("card_overrides") or {})
    if getattr(args, "patch", ""):
        patch_p = Path(args.patch).resolve()
        if not patch_p.is_file():
            return _emit({"error": f"patch file not found: {args.patch}"}, EXIT_BAD_INPUT)
        merged_overrides["local_l2_patch_path"] = str(patch_p)
    if getattr(args, "auto_color_match", False):
        merged_overrides["auto_color_match"] = True
    if float(getattr(args, "max_seam_de", 0.0) or 0.0) > 0.0:
        merged_overrides["max_seam_delta_e"] = float(args.max_seam_de)
    if req.get("erase_text_bboxes") is not None:
        merged_overrides["erase_text_bboxes"] = req["erase_text_bboxes"]
    if merged_overrides:
        for k, v in merged_overrides.items():
            card[k] = v

    code_light_flag = (
        bool(req.get("code_painted_lighting", False))
        or bool(merged_overrides.get("code_painted_lighting", False))
        or bool(req.get("procedural_shading", False))
        or bool(req.get("synthetic_lighting", False))
        or float(req.get("ao_strength", 0.0) or 0.0) != 0.0
    )

    # Pre-validate E10 lighting, E11 customer_filename, and E09 Redline Proof BEFORE writing card_rev_v*.json!
    if (
        code_light_flag
        or bool(card.get("code_painted_lighting", False))
        or bool(card.get("procedural_shading", False))
        or bool(card.get("synthetic_lighting", False))
        or bool(card.get("gradient_lighting", False))
        or float(card.get("ao_strength", 0.0) or 0.0) != 0.0
    ):
        return _emit(
            {
                "gate": "G6",
                "status": "FAIL",
                "errors": [
                    "G6 FORBIDDEN CODE LIGHTING (E10): procedural/NumPy gradient or mask-AO 3D lighting synthesis is strictly prohibited; use real photo patch or handoff PSD to Photoshop"
                ],
            },
            EXIT_GATE_FAIL,
        )

    if mode == "B":
        has_mode_b_op = (
            bool(merged_overrides.get("local_l2_patch_path") or req.get("local_l2_patch_path"))
            or (merged_overrides.get("target_recolor_lab") is not None or req.get("target_recolor_lab") is not None)
            or bool(merged_overrides.get("macro_source_id") or req.get("macro_source_id"))
            or bool(merged_overrides.get("hardware_inlay") or req.get("hardware_inlay"))
            or bool(req.get("card_path"))
        )
        if not has_mode_b_op:
            return _emit(
                {
                    "gate": "G6",
                    "status": "FAIL",
                    "error": (
                        "G6 MODE B EMPTY EDIT BLOCKED: pass --patch <aligned_patch.png> "
                        "or set local_l2_patch_path / target_recolor_lab / macro_source_id in card_overrides "
                        "(or explicit card_path); stop-loss round NOT consumed"
                    ),
                },
                EXIT_BAD_INPUT,
            )

    auth_cf_rev = _authoritative_locked_customer_filename(ws, shot_id, st=st, locked_brief=locked_brief)
    card_cf_rev = str(card.get("customer_filename") or "").strip()
    if card_cf_rev and not card_cf_rev.lower().endswith(".png"):
        card_cf_rev = f"{card_cf_rev}.png"
    if auth_cf_rev and card_cf_rev and card_cf_rev != auth_cf_rev:
        return _emit(
            {
                "gate": "E11",
                "status": "FAIL",
                "errors": [f"E11 CUSTOMER FILENAME OVERRIDE FORBIDDEN: card customer_filename '{card_cf_rev}' != locked '{auth_cf_rev}'"],
            },
            EXIT_GATE_FAIL,
        )
    if card_cf_rev:
        cf_rev_errs = validate_customer_export_filename(card_cf_rev, auth_cf_rev)
        if cf_rev_errs:
            return _emit({"gate": "E11", "status": "FAIL", "errors": cf_rev_errs}, EXIT_GATE_FAIL)

    if mode in {"B", "C"}:
        if mode == "B" and (edit_mask_p is None or not edit_mask_p.is_file()):
            return _emit({"gate": "G6", "status": "FAIL", "errors": ["Mode B requires --edit-mask"]}, EXIT_BAD_INPUT)
        if bool(cfg["gates"].get("g6_require_redline_before_nontext", True)):
            if edit_mask_u8 is not None:
                em_sha_rev = mask_sha256(edit_mask_u8)
            else:
                pw_rev = int(parent_manifest.get("expected_width", card.get("width", cfg["spec"]["default_width"])))
                ph_rev = int(parent_manifest.get("expected_height", card.get("height", cfg["spec"]["default_height"])))
                em_sha_rev = mask_sha256(np.full((ph_rev, pw_rev), 255, dtype=np.uint8))
            rl_ok_rev, rl_reason_rev = check_confirmed_redline(
                workspace=ws,
                shot_id=shot_id,
                issue_id=requested_issue_id,
                parent_manifest=parent_manifest,
                edit_mask_sha=em_sha_rev if mode == "B" else None,
                scope_mask_sha=em_sha_rev if mode == "C" else None,
            )
            if not rl_ok_rev:
                return _emit(
                    {
                        "gate": "G6",
                        "status": "FAIL",
                        "errors": [
                            f"G6 MODE {mode} REDLINE PROOF REQUIRED BEFORE STAGING ({rl_reason_rev}): "
                            f"run 'studio redline-proof' and 'studio confirm-redline' for issue '{requested_issue_id}' before executing Mode {mode}"
                        ],
                    },
                    EXIT_GATE_FAIL,
                )

    rev_card_written: Path | None = None
    if merged_overrides:
        rev_card_path = shot_dir(ws, shot_id) / f"card_rev_v{int(st.get('current_version', 0)) + 1}.json"
        atomic_write_json(rev_card_path, card)
        base_card_path = rev_card_path
        rev_card_written = rev_card_path

    if cli_req_synthesized:
        req_path = shot_dir(ws, shot_id) / f"cli_revise_req_v{int(st.get('current_version', 0)) + 1}.json"
        req["issue_id"] = requested_issue_id
        if edit_mask_p is not None:
            req["edit_mask_path"] = str(edit_mask_p)
        if merged_overrides:
            req["card_overrides"] = merged_overrides
        atomic_write_json(req_path, req)

    cand_hook: dict[str, Any] = {}
    code, payload = _execute_composition(
        ws=ws,
        card_path=base_card_path,
        card=card,
        cfg=cfg,
        gate_hash=gate_hash,
        locked_brief_path=locked_brief_path,
        mode=mode,
        parent_manifest=parent_manifest,
        request_path=req_path,
        edit_mask_path=edit_mask_p,
        code_painted_lighting=code_light_flag,
        issue_id=requested_issue_id,
        candidate_hook=cand_hook,
    )

    errs_list = payload.get("errors") or []
    if code == EXIT_BAD_INPUT or any(
        tok in e for e in errs_list for tok in ("REDLINE PROOF REQUIRED BEFORE STAGING", "FORBIDDEN CODE LIGHTING", "CUSTOMER FILENAME")
    ):
        if rev_card_written is not None:
            rev_card_written.unlink(missing_ok=True)
        return _emit(payload, code)

    if track_stop_loss:
        st_after = load_shot_state(ws, shot_id)
        _, rec_after = _resolve_canonical_issue_key(st_after, shot_id, canon_issue_id, mode, edit_mask_u8)
        new_round = used_rounds + 1
        rec_after["rounds"] = new_round
        st_after.setdefault("issue_rounds", {})[canon_issue_id] = new_round
        if requested_issue_id != canon_issue_id:
            st_after["issue_rounds"][requested_issue_id] = new_round

        sdir = shot_dir(ws, shot_id)
        safe_ik = _safe_issue_token(canon_issue_id)
        if cand_hook.get("flat_rgba") is not None:
            cand_save_p = sdir / f"stop_loss_cand_{safe_ik}_r{new_round}.png"
            save_rgba_png(cand_save_p, cand_hook["flat_rgba"])
            rec_after["last_candidate_png"] = str(cand_save_p)
        elif payload.get("version_png_path") and Path(payload["version_png_path"]).is_file():
            rec_after["last_candidate_png"] = str(payload["version_png_path"])

        if edit_mask_p is not None and edit_mask_p.is_file():
            mask_save_p = sdir / f"stop_loss_mask_{safe_ik}_r{new_round}.png"
            atomic_copy_file(edit_mask_p, mask_save_p)
            rec_after["last_confirmed_mask_path"] = str(mask_save_p)
            hist_masks = list(rec_after.get("confirmed_mask_paths") or [])
            if str(mask_save_p) not in hist_masks:
                hist_masks.append(str(mask_save_p))
            rec_after["confirmed_mask_paths"] = hist_masks

        save_shot_state(ws, shot_id, st_after)
        payload["issue_id"] = canon_issue_id
        payload["revise_round"] = new_round

        failed_or_held = code != EXIT_OK
        if new_round >= max_rounds and (failed_or_held or args.unresolved or bool(req.get("unresolved", False))):
            latest_m = (
                read_json(payload["manifest_path"])
                if (payload.get("manifest_path") and Path(payload["manifest_path"]).is_file())
                else parent_manifest
            )
            cand_p = Path(rec_after["last_candidate_png"]) if rec_after.get("last_candidate_png") else None
            conf_m_p = Path(rec_after["last_confirmed_mask_path"]) if rec_after.get("last_confirmed_mask_path") else None
            psd_meta = _export_stop_loss_handoff_psd(
                ws, shot_id, st_after, latest_m, cand_p, conf_m_p, canon_issue_id, new_round, cfg=cfg
            )
            prior_status = payload.get("status")
            payload["status"] = "STOP_LOSS_TO_PS"
            payload["handoff_psd"] = psd_meta
            if prior_status and prior_status != "PASS":
                payload["prior_round_status"] = prior_status
            if errs_list:
                payload["gate_errors_before_handoff"] = errs_list
            payload["message"] = f"同一问题 '{canon_issue_id}' 第 {new_round} 轮仍未达标，已立即停止并导出 RLE 分层 PSD 交接 Photoshop"
            payload["retro_reminder"] = _build_retro_reminder(
                ws,
                trigger="stop_loss_to_ps",
                shot_id=shot_id,
                reason=canon_issue_id,
            )
            return _emit(payload, EXIT_HOLD)

    return _emit(payload, code)


def cmd_signoff(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    if args.type not in SIGN_TYPES:
        return _emit({"error": f"invalid signoff type '{args.type}', allowed: {SIGN_TYPES}"}, EXIT_BAD_INPUT)
    st = load_shot_state(ws, args.shot)
    mpath = st.get("latest_manifest_path")
    if not mpath or not Path(mpath).is_file():
        return _emit({"error": f"no manifest found for shot '{args.shot}'"}, EXIT_BAD_INPUT)

    manifest = read_json(mpath)
    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)
    out_hash = rgba_sha256(manifest["output_png_path"], apply_exif=False)

    rec: dict[str, Any] = {
        "type": args.type,
        "by": args.by or "human_operator",
        "note": args.note or "",
        "output_rgba_sha256": out_hash,
        "gate_config_sha256": gate_hash,
        "mask_sha256": None,
        "signed_at": utc_now_iso(),
    }
    if args.mask and args.erase_bboxes:
        return _emit({"error": "pass at most one of --mask or --erase-bboxes"}, EXIT_BAD_INPUT)
    if args.mask:
        mp = Path(args.mask).resolve()
        if not mp.is_file():
            return _emit({"error": f"mask file not found: {mp}"}, EXIT_BAD_INPUT)
        rec["mask_sha256"] = mask_sha256(decode_rgba(mp, apply_exif=False)[:, :, 0])
    elif args.erase_bboxes:
        bboxes_parsed = json.loads(args.erase_bboxes)
        w_exp = int(manifest.get("expected_width", cfg["spec"]["default_width"]))
        h_exp = int(manifest.get("expected_height", cfg["spec"]["default_height"]))
        rec["mask_sha256"] = mask_sha256(build_bboxes_mask(w_exp, h_exp, bboxes_parsed))

    append_ledger_event(ws, "signoff", {"shot_id": args.shot, **rec})
    manifest.setdefault("signoffs", []).append(rec)
    atomic_write_json(mpath, manifest)
    return _emit({"status": "PASS", "shot_id": args.shot, "signoff": rec}, EXIT_OK)


def cmd_unlock(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    if not args.reason or not args.reason.strip():
        return _emit({"error": "--reason is required to unlock an approved shot"}, EXIT_BAD_INPUT)
    st = load_shot_state(ws, args.shot)
    st["locked_approved"] = False
    st["locked_targets"] = []
    st["last_unlock_reason"] = args.reason.strip()
    save_shot_state(ws, args.shot, st)
    unlock_approved_targets_g5(ws, args.shot)
    append_ledger_event(ws, "unlock_shot", {"shot_id": args.shot, "reason": args.reason.strip()})
    return _emit({"status": "PASS", "shot_id": args.shot, "unlocked": True}, EXIT_OK)


VALID_VERIFY_GATES = frozenset({"G1", "G2", "G3", "G4", "G5", "G6"})


def cmd_verify(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)

    st = load_shot_state(ws, args.shot)
    mpath = Path(args.manifest).resolve() if args.manifest else Path(st.get("latest_manifest_path", ""))
    if not mpath.is_file():
        return _emit({"error": f"manifest not found for shot '{args.shot}'"}, EXIT_BAD_INPUT)
    manifest = read_json(mpath)

    parent_manifest = None
    if manifest.get("parent_version"):
        pm_path = shot_dir(ws, args.shot) / f"v{manifest['parent_version']}" / "manifest.json"
        if pm_path.is_file():
            parent_manifest = read_json(pm_path)

    gates_to_run = [g.strip().upper() for g in (args.gates.split(",") if args.gates else ["G1", "G2", "G3", "G4", "G6"]) if g.strip()]
    unknown = [g for g in gates_to_run if g not in VALID_VERIFY_GATES]
    if not gates_to_run or unknown:
        return _emit({"error": f"unsupported gate(s) {unknown}; supported: {sorted(VALID_VERIFY_GATES)}"}, EXIT_BAD_INPUT)

    req_manual = bool(args.require_manual_signoffs or cfg["gates"].get("require_manual_4_signoffs", False))
    if args.skip_signoff:
        req_manual = False

    errors: list[str] = []
    results: dict[str, str] = {}
    is_ps_override = bool(manifest.get("ps_override", False))

    if "G1" in gates_to_run:
        c, e = check_pre_master_quota(ws, max_pre_master_gen=int(cfg["gates"]["g1_pre_master_max_gen"]), attempting_new_register=False)
        results["G1"] = "PASS" if c == EXIT_OK else "FAIL"
        errors.extend(e)
    if "G2" in gates_to_run:
        c, e = (EXIT_OK, []) if is_ps_override else check_g2_lineage(ws, manifest, max_prompt_sources=int(cfg["gates"]["g2_max_prompt_sources"]))
        results["G2"] = "PASS" if c == EXIT_OK else "FAIL"
        errors.extend(e)
    if "G3" in gates_to_run:
        c, e = check_g3_copy_and_composite(manifest)
        results["G3"] = "PASS" if c == EXIT_OK else "FAIL"
        errors.extend(e)
    if "G4" in gates_to_run:
        cfg_g4 = {**cfg, "gates": {**cfg["gates"], "require_manual_4_signoffs": req_manual}}
        c, e = check_g4_spec_and_fidelity(ws, manifest, cfg_g4, gate_hash, require_signoff=req_manual)
        results["G4"] = "PASS" if c == EXIT_OK else "FAIL"
        errors.extend(e)
    if "G5" in gates_to_run:
        p_errs = verify_clean_process_dir(ws, cfg)
        results["G5"] = "PASS" if not p_errs else "FAIL"
        errors.extend(p_errs)
    if "G6" in gates_to_run:
        c1, e1 = check_g6_revision_mode(
            parent_manifest,
            manifest,
            max_feather_px=float(cfg["gates"].get("g6_max_feather_px", 12.0)),
            workspace=ws,
            current_gate_config_sha256=gate_hash,
            require_redline_before_nontext=bool(cfg["gates"].get("g6_require_redline_before_nontext", True)),
        )
        c2, e2 = (
            (EXIT_OK, [])
            if args.skip_signoff
            else check_g6_export_ready(ws, manifest, gate_hash, require_manual_4_signoffs=req_manual, config=cfg)
        )
        results["G6"] = "PASS" if (c1 == EXIT_OK and c2 == EXIT_OK) else "FAIL"
        errors.extend([*e1, *e2])

    ok = len(errors) == 0
    return _emit({"status": "PASS" if ok else "FAIL", "gate_results": results, "errors": errors}, EXIT_OK if ok else EXIT_GATE_FAIL)


def cmd_export(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    _, locked_brief = _require_intake_lock(ws)
    if not locked_brief:
        return _emit({"error": "run 'studio intake' before 'studio export'"}, EXIT_BAD_INPUT)

    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)
    st = load_shot_state(ws, args.shot)
    mpath = st.get("latest_manifest_path")
    if not mpath or not Path(mpath).is_file():
        return _emit({"error": f"no manifest found for shot '{args.shot}'"}, EXIT_BAD_INPUT)
    manifest = read_json(mpath)

    parent_manifest = None
    if manifest.get("parent_version"):
        pm_path = shot_dir(ws, args.shot) / f"v{manifest['parent_version']}" / "manifest.json"
        if pm_path.is_file():
            parent_manifest = read_json(pm_path)

    req_manual = bool(args.require_manual_signoffs or cfg["gates"].get("require_manual_4_signoffs", False))
    cfg_g4 = {**cfg, "gates": {**cfg["gates"], "require_manual_4_signoffs": req_manual}}
    is_ps_override = bool(manifest.get("ps_override", False))

    all_errors: list[str] = []
    gate_checks = [
        (EXIT_OK, []) if is_ps_override else check_g2_lineage(ws, manifest, max_prompt_sources=int(cfg["gates"]["g2_max_prompt_sources"])),
        check_g3_copy_and_composite(manifest),
        check_g4_spec_and_fidelity(ws, manifest, cfg_g4, gate_hash, require_signoff=req_manual),
        check_g6_revision_mode(
            parent_manifest,
            manifest,
            max_feather_px=float(cfg["gates"].get("g6_max_feather_px", 12.0)),
            workspace=ws,
            current_gate_config_sha256=gate_hash,
            require_redline_before_nontext=bool(cfg["gates"].get("g6_require_redline_before_nontext", True)),
        ),
        check_g6_export_ready(ws, manifest, gate_hash, require_manual_4_signoffs=req_manual, config=cfg),
    ]
    for _, errs in gate_checks:
        all_errors.extend(errs)

    # E11 Authoritative customer filename lock: CLI flags (--customer-filename / --export-filename) CANNOT overwrite lock!
    locked_cust_name = (
        _authoritative_locked_customer_filename(ws, args.shot, st=st, locked_brief=locked_brief)
        or manifest.get("customer_filename")
        or st.get("customer_filename")
    )
    if args.export_filename:
        chosen_png_name = str(args.export_filename)
    elif args.customer_filename:
        chosen_png_name = str(args.customer_filename)
    elif locked_cust_name:
        chosen_png_name = str(locked_cust_name)
    else:
        chosen_png_name = Path(manifest["output_png_path"]).name
    if not chosen_png_name.lower().endswith(".png"):
        chosen_png_name = f"{chosen_png_name}.png"
    chosen_psd_name = f"{Path(chosen_png_name).stem}.psd"

    all_errors.extend(validate_customer_export_filename(chosen_png_name, str(locked_cust_name) if locked_cust_name else None))

    raw_dest = Path(args.dest)
    if not raw_dest.is_absolute():
        raw_dest = ws / raw_dest

    psd_subdir_raw = str(getattr(args, "psd_subdir", "") or "").strip()
    if psd_subdir_raw:
        psd_sub_rel = Path(psd_subdir_raw)
        if psd_sub_rel.is_absolute() or ".." in psd_sub_rel.parts:
            return _emit({"status": "BAD_INPUT", "error": f"--psd-subdir must be a safe relative subdirectory name: {psd_subdir_raw}"}, EXIT_BAD_INPUT)

    if args.flat_dest:
        sub_png_dir = raw_dest
        sub_psd_dir = raw_dest / (psd_subdir_raw or "psd")
    else:
        sub_psd_dir = raw_dest / (psd_subdir_raw or "01_psd")
        sub_png_dir = raw_dest / "02_png"

    dst_png = sub_png_dir / chosen_png_name
    dst_psd = sub_psd_dir / chosen_psd_name

    # P0 Hard Guard: NEVER overwrite ANY existing unowned or externally modified PSD file (even inside ws)!
    dst_psd_res = dst_psd.resolve()
    if dst_psd_res.is_file():
        owned_psd_map = st.get("exported_psd_sha256s") or {}
        known_psd_sha = owned_psd_map.get(str(dst_psd_res))
        if known_psd_sha:
            if file_sha256(dst_psd_res) != str(known_psd_sha):
                all_errors.append(
                    f"G5 EXTERNAL USER PSD OVERWRITE FORBIDDEN: target PSD '{dst_psd_res}' was modified externally since last studio export; "
                    f"pass '--psd-subdir studio_psd' or export to an isolated directory to protect user PSD files"
                )
        else:
            all_errors.append(
                f"G5 EXTERNAL USER PSD OVERWRITE FORBIDDEN: target PSD '{dst_psd_res}' already exists and has no studio export ownership record; "
                f"pass '--psd-subdir studio_psd' or export to an isolated directory to protect original user PSD files"
            )

    include_cards = bool(args.include_proof_cards or req_manual)
    sub_cards_dir = raw_dest / "03_proof_cards"
    dst_proof_files = (
        [sub_cards_dir / f"{args.shot}_{k}.png" for k in manifest.get("proof_cards", {})]
        if include_cards
        else []
    )
    dst_manifest_file = (sub_cards_dir / f"{args.shot}_manifest.json") if include_cards else (sub_psd_dir / f"{Path(chosen_png_name).stem}.manifest.json")

    cs_arg_raw = str(getattr(args, "contact_sheet", "") or "")
    cs_targets: list[Path] = []
    if cs_arg_raw:
        cs_out_cand = Path(cs_arg_raw) if cs_arg_raw != "__AUTO__" else (ws / "outputs" / "联排审片板_ContactSheet.png")
        if not cs_out_cand.is_absolute():
            cs_out_cand = ws / cs_out_cand
        if cs_out_cand.suffix.lower() != ".png":
            cs_out_cand = cs_out_cand.with_name(f"{cs_out_cand.name}.png")
        cs_json_cand = cs_out_cand.with_suffix(".json")
        cs_targets = [cs_out_cand, cs_json_cand]
        deliverable_set = {
            dst_png.resolve(),
            dst_psd.resolve(),
            *(p.resolve() for p in dst_proof_files),
            dst_manifest_file.resolve(),
        }
        collided = [str(p) for p in cs_targets if p.resolve() in deliverable_set]
        if collided:
            all_errors.append(
                f"G5 CONTACT SHEET COLLISION: contact sheet target(s) {collided} collide with exported deliverable"
            )

    all_export_targets = [
        raw_dest,
        sub_psd_dir,
        sub_png_dir,
        *([sub_cards_dir] if include_cards else []),
        dst_png,
        dst_psd,
        *dst_proof_files,
        dst_manifest_file,
        *cs_targets,
    ]
    all_errors.extend(_validate_safe_output_targets(ws, all_export_targets, cfg))

    g5_l_code, g5_l_errs = check_g5_lock_only(ws, args.shot, [dst_png, dst_psd, *dst_proof_files, dst_manifest_file])
    all_errors.extend(g5_l_errs)
    if cs_targets:
        _, cs_l_errs = check_g5_lock_only(ws, "__contact_sheet__", [p.resolve() for p in cs_targets])
        all_errors.extend(cs_l_errs)

    if all_errors:
        append_ledger_event(ws, "export_blocked", {"shot_id": args.shot, "errors": all_errors})
        return _emit({"gate": "EXPORT", "status": "FAIL", "errors": all_errors}, EXIT_GATE_FAIL)

    if args.receipt_xlsx and not Path(args.receipt_xlsx).is_file():
        return _emit({"status": "BAD_INPUT", "error": f"receipt workbook not found: {args.receipt_xlsx}"}, EXIT_BAD_INPUT)

    dest = raw_dest.resolve()
    extra_export_targets = [*dst_proof_files, dst_manifest_file]
    export_plan: list[tuple[Path, str]] = [
        (dst_png.resolve(), "png_backup"),
        (dst_psd.resolve(), "psd_backup"),
        *((pf.resolve(), f"extra_backup_{idx}") for idx, pf in enumerate(extra_export_targets)),
    ]
    pre_existed = {p: p.is_file() for p, _ in export_plan}
    g5_b_code, g5_b_errs, backups = archive_existing_targets_g5(
        ws,
        dst_png,
        dst_psd,
        extra_paths=extra_export_targets,
        config=cfg,
    )
    if g5_b_code != EXIT_OK:
        return _emit({"gate": "G5", "status": "FAIL", "errors": g5_b_errs}, g5_b_code)

    sub_psd_dir.mkdir(parents=True, exist_ok=True)
    sub_png_dir.mkdir(parents=True, exist_ok=True)
    atomic_copy_file(manifest["output_png_path"], dst_png.resolve())
    atomic_copy_file(manifest["output_psd_path"], dst_psd.resolve())
    if include_cards:
        sub_cards_dir.mkdir(parents=True, exist_ok=True)
        for k, cmeta in manifest.get("proof_cards", {}).items():
            if cmeta.get("path") and Path(cmeta["path"]).is_file():
                atomic_copy_file(cmeta["path"], (sub_cards_dir / f"{args.shot}_{k}.png").resolve())
    atomic_copy_file(mpath, dst_manifest_file.resolve())

    # Snapshot optional sidecar targets (Contact Sheet & Excel receipt) so ANY failure/exception rolls back 100% atomically!
    sidecar_snapshots: dict[Path, bytes | None] = {}
    for sp in cs_targets:
        sp_res = sp.resolve()
        sidecar_snapshots[sp_res] = sp_res.read_bytes() if sp_res.is_file() else None
    receipt_target_p: Path | None = None
    if args.receipt_xlsx:
        receipt_target_p = Path(args.receipt_out).resolve() if args.receipt_out else Path(args.receipt_xlsx).resolve()
        sidecar_snapshots[receipt_target_p] = receipt_target_p.read_bytes() if receipt_target_p.is_file() else None

    def _rollback_export_tx() -> None:
        for target_f, bak_key in export_plan:
            if not pre_existed.get(target_f, False):
                target_f.unlink(missing_ok=True)
            elif bak_key in backups and Path(backups[bak_key]).is_file():
                atomic_copy_file(backups[bak_key], target_f)
        for sp_res, prev_bytes in sidecar_snapshots.items():
            if prev_bytes is None:
                sp_res.unlink(missing_ok=True)
            else:
                sp_res.parent.mkdir(parents=True, exist_ok=True)
                sp_res.write_bytes(prev_bytes)

    # 1) Generate Contact Sheet FIRST (before writing Excel completion receipt) inside unified rollback guard
    cs_meta = None
    if cs_arg_raw:
        try:
            cs_code, cs_payload = _generate_workspace_contact_sheet(
                ws=ws,
                cfg=cfg,
                gate_hash=gate_hash,
                locked_brief=locked_brief,
                out_arg=cs_arg_raw,
            )
        except Exception as exc:
            _rollback_export_tx()
            append_ledger_event(ws, "export_contact_sheet_failed", {"shot_id": args.shot, "error": str(exc)})
            return _emit({"gate": "CONTACT_SHEET", "status": "FAIL", "errors": [str(exc)]}, EXIT_GATE_FAIL)
        if cs_code != EXIT_OK:
            _rollback_export_tx()
            return _emit(cs_payload, cs_code)
        cs_meta = cs_payload.get("contact_sheet")

    # 2) Write Excel completion receipt BEFORE committing G5 final lock; rollback deliverables + Contact Sheet on failure!
    receipt_meta = None
    if args.receipt_xlsx:
        total_rounds = max([1, *[int(v) for v in (st.get("issue_rounds") or {}).values()]])
        channel_str = "PS精修定稿直通" if is_ps_override else "AI自动合成直出"
        rec_row = {
            "shot_id": args.shot,
            "issue_id": args.issue_id or "",
            "customer_filename": chosen_png_name,
            "channel": channel_str,
            "rounds": total_rounds,
            "dimensions": f"{manifest.get('expected_width')}x{manifest.get('expected_height')}",
            "gate_summary": "PASS（尺寸/纯白底/零越界/PSD读回全过）",
            "exported_png": str(dst_png.resolve()),
            "exported_psd": str(dst_psd.resolve()),
            "output_rgba_sha256": manifest["output_rgba_sha256"],
            "status_label": "已导出交付",
            "completed_at": utc_now_iso(),
        }
        try:
            receipt_meta = write_excel_completion_receipt(
                args.receipt_xlsx,
                [rec_row],
                out_xlsx_path=args.receipt_out or None,
            )
        except Exception as exc:
            _rollback_export_tx()
            append_ledger_event(ws, "export_receipt_failed", {"shot_id": args.shot, "error": str(exc)})
            return _emit({"gate": "XLSX_RECEIPT", "status": "FAIL", "errors": [str(exc)]}, EXIT_GATE_FAIL)

    locked_paths = [
        str(Path(manifest["output_png_path"]).resolve()),
        str(Path(manifest["output_psd_path"]).resolve()),
        str(dst_png.resolve()),
        str(dst_psd.resolve()),
        *(str(p.resolve()) for p in dst_proof_files),
        str(dst_manifest_file.resolve()),
    ]
    st["locked_approved"] = True
    st["locked_output_rgba_sha256"] = manifest["output_rgba_sha256"]
    st["locked_targets"] = sorted(set([*st.get("locked_targets", []), *locked_paths]))
    exported_psd_map = dict(st.get("exported_psd_sha256s") or {})
    exported_psd_map[str(dst_psd.resolve())] = file_sha256(dst_psd.resolve())
    st["exported_psd_sha256s"] = exported_psd_map
    save_shot_state(ws, args.shot, st)
    lock_approved_targets_g5(ws, args.shot, locked_paths)

    append_ledger_event(
        ws,
        "export_completed",
        {
            "shot_id": args.shot,
            "customer_filename": chosen_png_name,
            "dest": str(dest),
            "ps_override": is_ps_override,
            "output_rgba_sha256": manifest["output_rgba_sha256"],
            "receipt_xlsx": receipt_meta["receipt_xlsx_path"] if receipt_meta else None,
            "contact_sheet_path": cs_meta["path"] if cs_meta else None,
        },
    )
    return _emit(
        {
            "status": "PASS",
            "shot_id": args.shot,
            "customer_filename": chosen_png_name,
            "ps_override": is_ps_override,
            "exported_png": str(dst_png.resolve()),
            "exported_psd": str(dst_psd.resolve()),
            "backups_created": backups,
            "receipt": receipt_meta,
            "contact_sheet": cs_meta,
            "output_rgba_sha256": manifest["output_rgba_sha256"],
            "locked_approved": True,
            "retro_reminder": _build_retro_reminder(
                ws,
                trigger="export_completed",
                shot_id=args.shot,
                reason=chosen_png_name,
            ),
        },
        EXIT_OK,
    )


def _measure_shot_foreground_l(manifest: dict[str, Any]) -> float | None:
    psd_p = manifest.get("version_psd_path") or manifest.get("output_psd_path")
    if psd_p and Path(psd_p).is_file() and not bool(manifest.get("ps_override", False)):
        try:
            layers = read_layered_psd(psd_p)
            l2_rgb, l2_msk = layers[1][1], layers[1][2]
            fg = l2_msk > 32
            if np.any(fg) and int(np.sum(fg)) < l2_msk.size:
                return round(float(np.mean(srgb_to_lab(l2_rgb)[fg, 0])), 2)
        except Exception:
            pass
    png_p = manifest.get("output_png_path") or manifest.get("version_png_path")
    if not png_p or not Path(png_p).is_file():
        return None
    rgba = decode_rgba(png_p, apply_exif=False)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    if str(manifest.get("shot_type", "")) == "white_bg":
        fg = (alpha > 32) & np.any(rgb < 250, axis=-1)
    elif int(np.min(alpha)) < 255:
        fg = alpha > 32
    else:
        h, w = rgb.shape[:2]
        fg = np.zeros((h, w), dtype=bool)
        fg[h // 5 : h * 4 // 5, w // 5 : w * 4 // 5] = True
    if not np.any(fg):
        return None
    return round(float(np.mean(srgb_to_lab(rgb)[fg, 0])), 2)


def _generate_workspace_contact_sheet(
    ws: Path,
    cfg: dict[str, Any],
    gate_hash: str,
    locked_brief: dict[str, Any],
    out_arg: str = "",
    shots_csv: str = "",
    cols: int = 0,
    thumb_size: int = 0,
    title: str = "",
    strict_complete: bool = False,
) -> tuple[int, dict[str, Any]]:
    proc_errs = verify_clean_process_dir(ws, cfg)
    if proc_errs:
        return EXIT_GATE_FAIL, {"gate": "E08", "status": "FAIL", "errors": proc_errs}

    raw_out = (
        Path(out_arg)
        if (out_arg and out_arg != "__AUTO__")
        else (ws / "outputs" / "联排审片板_ContactSheet.png")
    )
    if not raw_out.is_absolute():
        raw_out = ws / raw_out
    if raw_out.suffix.lower() != ".png":
        raw_out = raw_out.with_name(f"{raw_out.name}.png")
    raw_json = raw_out.with_suffix(".json")

    safe_errs = _validate_safe_output_targets(ws, [raw_out, raw_json], cfg)
    if safe_errs:
        return EXIT_GATE_FAIL, {"gate": "G5", "status": "FAIL", "errors": safe_errs}

    out_png = raw_out.resolve()
    out_json = raw_json.resolve()
    lk_code, lk_errs = check_g5_lock_only(ws, "__contact_sheet__", [out_png, out_json])
    if lk_code != EXIT_OK:
        return lk_code, {"gate": "G5", "status": "FAIL", "errors": lk_errs}

    brief_shots = (locked_brief.get("brief") or {}).get("shots") or []
    brief_map: dict[str, dict[str, Any]] = {}
    brief_order: list[str] = []
    for sh in brief_shots:
        if isinstance(sh, dict) and sh.get("shot_id"):
            sid = str(sh["shot_id"])
            brief_map[sid] = sh
            if sid not in brief_order:
                brief_order.append(sid)

    shots_root = studio_dir(ws) / "shots"
    if shots_csv.strip():
        req_ids = [s.strip() for s in shots_csv.split(",") if s.strip()]
        if not req_ids:
            return EXIT_BAD_INPUT, {"error": "--shots provided an empty list"}
        for sid in req_ids:
            st_file = shots_root / sid / "state.json"
            if sid not in brief_map and not st_file.is_file():
                return EXIT_BAD_INPUT, {"error": f"shot_id '{sid}' not found in brief or workspace state"}
    else:
        req_ids = list(brief_order)
        if shots_root.is_dir():
            for child in sorted(shots_root.iterdir()):
                if child.is_dir() and (child / "state.json").is_file() and child.name not in req_ids:
                    st_d = read_json(child / "state.json") or {}
                    if int(st_d.get("current_version", 0)) >= 1:
                        req_ids.append(child.name)

    if not req_ids:
        return EXIT_BAD_INPUT, {"error": "no shots declared in brief or workspace"}

    cols_eff = int(cols) if int(cols) > 0 else int(cfg["gates"].get("contact_sheet_default_cols", 4))
    tsize_eff = int(thumb_size) if int(thumb_size) > 0 else int(cfg["gates"].get("contact_sheet_thumb_px", 360))
    if cols_eff < 1 or cols_eff > 16 or tsize_eff < 64 or tsize_eff > 1024:
        return EXIT_BAD_INPUT, {"error": f"invalid --cols ({cols_eff}, allowed 1..16) or --thumb-size ({tsize_eff}, allowed 64..1024)"}

    tiles: list[dict[str, Any]] = []
    cfg_silent = {**cfg, "gates": {**cfg["gates"], "require_manual_4_signoffs": False}}

    for sid in req_ids:
        b_sh = brief_map.get(sid) or {}
        st_file = shots_root / sid / "state.json"
        st_s = (read_json(st_file) or {}) if st_file.is_file() else {}
        mpath_s = st_s.get("latest_manifest_path")
        if int(st_s.get("current_version", 0)) < 1 or not mpath_s or not Path(mpath_s).is_file():
            tiles.append(
                {
                    "shot_id": sid,
                    "customer_filename": st_s.get("locked_customer_filename") or b_sh.get("customer_filename") or f"{sid}.png",
                    "shot_type": b_sh.get("shot_type", "white_bg"),
                    "angle": b_sh.get("angle", "back_fronto"),
                    "colorway": b_sh.get("colorway", ""),
                    "width": b_sh.get("width", cfg["spec"]["default_width"]),
                    "height": b_sh.get("height", cfg["spec"]["default_height"]),
                    "version": 0,
                    "ps_override": False,
                    "status": "PENDING",
                    "image_path": None,
                    "v2_laplacian_ratio": None,
                    "mean_product_l": None,
                    "note": "尚未合成",
                }
            )
            continue

        m = read_json(mpath_s) or {}
        img_p = m.get("output_png_path") or m.get("version_png_path")
        is_ps = bool(m.get("ps_override", False))
        parent_m = None
        if m.get("parent_version"):
            pm_f = shots_root / sid / f"v{m['parent_version']}" / "manifest.json"
            if pm_f.is_file():
                parent_m = read_json(pm_f)

        _, g3_e = (EXIT_OK, []) if is_ps else check_g3_copy_and_composite(m)
        _, g4_e = check_g4_spec_and_fidelity(ws, m, cfg_silent, gate_hash, require_signoff=False, use_staged=False)
        _, g6_e = check_g6_revision_mode(
            parent_m,
            m,
            max_feather_px=float(cfg["gates"].get("g6_max_feather_px", 12.0)),
            workspace=ws,
            current_gate_config_sha256=gate_hash,
            require_redline_before_nontext=bool(cfg["gates"].get("g6_require_redline_before_nontext", True)),
        )
        all_e = [*g3_e, *g4_e, *g6_e]
        non_v2_errs = [e for e in all_e if "V2 HARDWARE BLUR HOLD UNRESOLVED" not in e]
        has_v2_hold = any("V2 HARDWARE BLUR HOLD UNRESOLVED" in e for e in all_e)
        has_stop_loss = bool(st_s.get("stop_loss_handoff")) and not is_ps

        if non_v2_errs:
            st_lbl = "FAIL"
            note_s = non_v2_errs[0].split(":")[0][:16]
        elif has_stop_loss:
            st_lbl = "HOLD"
            note_s = "已止损转PS"
        elif has_v2_hold:
            st_lbl = "HOLD"
            note_s = "V2清晰度待判"
        else:
            st_lbl = "PASS"
            note_s = "PS精修直通" if is_ps else "机器门禁全过"

        tiles.append(
            {
                "shot_id": sid,
                "customer_filename": m.get("customer_filename") or st_s.get("locked_customer_filename") or f"{sid}.png",
                "shot_type": m.get("shot_type", "white_bg"),
                "angle": m.get("angle", "back_fronto"),
                "colorway": m.get("colorway", ""),
                "width": m.get("expected_width", cfg["spec"]["default_width"]),
                "height": m.get("expected_height", cfg["spec"]["default_height"]),
                "version": int(m.get("version", 1)),
                "ps_override": is_ps,
                "status": st_lbl,
                "image_path": str(img_p) if (img_p and Path(img_p).is_file()) else None,
                "v2_laplacian_ratio": m.get("v2_laplacian_ratio"),
                "mean_product_l": _measure_shot_foreground_l(m),
                "note": note_s,
                "errors": all_e,
            }
        )

    b_code, b_errs, backups = archive_existing_targets_g5(ws, out_png, extra_paths=[out_json], config=cfg)
    if b_code != EXIT_OK:
        return b_code, {"gate": "G5", "status": "FAIL", "errors": b_errs}

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cs_info = build_contact_sheet(
        tiles=tiles,
        out_path=out_png,
        title=title.strip() or "整套缩略图联排审片板（Full-Set Contact Sheet）",
        cols=cols_eff,
        thumb_size=tsize_eff,
        same_sku_l_warn=float(cfg["gates"].get("contact_sheet_same_sku_l_spread_warn", 6.0)),
        gate_config_sha256=gate_hash,
        cjk_font_path=_resolve_cjk_font_path(cfg),
    )
    report_doc = {
        **cs_info,
        "json_report_path": str(out_json),
        "gate_config_sha256": gate_hash,
        "backups_created": backups,
        "generated_at": utc_now_iso(),
        "tiles": tiles,
    }
    atomic_write_json(out_json, report_doc)
    append_ledger_event(
        ws,
        "contact_sheet_generated",
        {
            "path": str(out_png),
            "rgba_sha256": cs_info["rgba_sha256"],
            "total_shots": cs_info["total_shots"],
            "status_counts": cs_info["status_counts"],
        },
    )

    st_counts = cs_info["status_counts"]
    if strict_complete and st_counts.get("FAIL", 0) > 0:
        return EXIT_GATE_FAIL, {"status": "FAIL", "contact_sheet": report_doc}
    if strict_complete and (st_counts.get("PENDING", 0) > 0 or st_counts.get("HOLD", 0) > 0):
        return EXIT_HOLD, {"status": "HOLD_INCOMPLETE_SET", "contact_sheet": report_doc}
    return EXIT_OK, {"status": "PASS", "contact_sheet": report_doc}


def cmd_contact_sheet(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    _, locked_brief = _require_intake_lock(ws)
    if not locked_brief:
        return _emit({"error": "run 'studio intake' before 'studio contact-sheet'"}, EXIT_BAD_INPUT)
    cfg = load_studio_config(SKILL_ROOT, ws)
    gate_hash, _ = compute_gate_config_sha256(cfg, SKILL_ROOT)
    code, payload = _generate_workspace_contact_sheet(
        ws=ws,
        cfg=cfg,
        gate_hash=gate_hash,
        locked_brief=locked_brief,
        out_arg=args.out or "",
        shots_csv=args.shots or "",
        cols=int(args.cols or 0),
        thumb_size=int(args.thumb_size or 0),
        title=args.title or "",
        strict_complete=bool(args.strict_complete),
    )
    return _emit(payload, code)


def cmd_resume(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    cfg = load_studio_config(SKILL_ROOT, ws)
    proc_errs = verify_clean_process_dir(ws, cfg)
    if proc_errs:
        return _emit({"gate": "E08", "status": "FAIL", "errors": proc_errs}, EXIT_GATE_FAIL)
    cp_file = checkpoint_path(ws)
    cp = read_json(cp_file)
    if not cp:
        return _emit({"error": "no checkpoint.json found to resume"}, EXIT_BAD_INPUT)

    if cp.get("status") == "completed":
        return _emit({"status": "ALREADY_COMPLETED", "idempotent_noop": True, "checkpoint": cp}, EXIT_OK)

    shot_id = str(cp.get("shot_id", "unknown"))
    op = str(cp.get("operation", "register"))
    if op != "register":
        return _emit({"error": f"unsupported checkpoint operation '{op}'; only 'register' is resumable"}, EXIT_BAD_INPUT)

    attempt_id = str(
        cp.get("attempt_id")
        or sha256_bytes(canonical_json_bytes({"shot_id": shot_id, "op": op, "updated_at": cp.get("updated_at", "")}))
    )
    max_retries = int(cfg.get("gates", {}).get("g7_max_retries", 1))
    max_pre = int(cfg.get("gates", {}).get("g1_pre_master_max_gen", 1))

    st_pre = load_shot_state(ws, shot_id)
    already_committed = st_pre.get("committed_resume_attempts", {}).get(attempt_id)

    if not args.simulate_error and not already_committed:
        if not args.file:
            return _emit({"error": "resuming a 'register' checkpoint requires --file <plate.png>"}, EXIT_BAD_INPUT)
        if not Path(args.file).is_file():
            return _emit({"error": f"resume file not found: {args.file}"}, EXIT_BAD_INPUT)
        g1_code, g1_errs = check_pre_master_quota(ws, max_pre_master_gen=max_pre, attempting_new_register=True)
        if g1_code != EXIT_OK:
            append_ledger_event(ws, "g1_quota_rejected_on_resume", {"shot_id": shot_id, "errors": g1_errs})
            return _emit({"gate": "G1", "status": "FAIL", "errors": g1_errs}, g1_code)

    def _recovered_step() -> dict[str, Any]:
        if args.simulate_error:
            if str(args.simulate_error) in TRANSIENT_CODES:
                raise TransientApiError(str(args.simulate_error))
            raise RuntimeError(str(args.simulate_error))
        st = load_shot_state(ws, shot_id)
        prior_res = st.get("committed_resume_attempts", {}).get(attempt_id)
        if prior_res is not None:
            return {**prior_res, "image_produced": False, "deduplicated_attempt": True}
        fp = Path(args.file).resolve()
        sdir = shot_dir(ws, shot_id)
        slot_idx = int(st.get("gen_count", 0)) + 1
        proc_plate_p = archive_process_plate(ws, shot_id, slot_idx, fp, cfg)
        raw_copy_p = sdir / f"registered_raw_{slot_idx}{fp.suffix or '.png'}"
        atomic_copy_file(fp, raw_copy_p)
        reg_p = sdir / f"registered_plate_{slot_idx}.png"
        p_hash = save_rgba_png(reg_p, decode_rgba(fp, apply_exif=True))
        res_obj = {
            "image_produced": True,
            "shot_id": shot_id,
            "gen_count": slot_idx,
            "rgba_sha256": p_hash,
            "process_plate_path": str(proc_plate_p),
            "attempt_id": attempt_id,
        }
        st["gen_count"] = slot_idx
        st["latest_registered_raw"] = str(raw_copy_p)
        st["latest_registered_plate"] = str(reg_p)
        st["latest_registered_plate_rgba_sha256"] = p_hash
        st.setdefault("committed_resume_attempts", {})[attempt_id] = res_obj
        save_shot_state(ws, shot_id, st)
        append_ledger_event(
            ws,
            "register_plate",
            {"shot_id": shot_id, "gen_count": slot_idx, "rgba_sha256": p_hash, "via_resume": True, "attempt_id": attempt_id},
        )
        return res_obj

    cp["attempt_id"] = attempt_id
    cp["status"] = "retrying"
    cp["consecutive_failures"] = 0
    atomic_write_json(cp_file, cp)

    code, new_cp = run_with_g7_circuit_breaker(
        workspace=ws,
        operation=op,
        shot_id=shot_id,
        payload=cp.get("payload", {}),
        fn=_recovered_step,
        max_retries=max_retries,
        attempt_id=attempt_id,
    )
    return _emit({"gate": "G7", "status": new_cp.get("status", "ERROR").upper(), "checkpoint": new_cp}, code)


def _build_retro_reminder(ws: Path, trigger: str, shot_id: str, reason: str = "") -> dict[str, Any]:
    finding_val = reason.strip() or trigger
    script_path = Path(__file__).resolve()
    suggested_cmd = (
        f"python3 {shlex.quote(str(script_path))} retro "
        f"--workspace {shlex.quote(str(ws))} "
        f"--subject-scene {shlex.quote(str(shot_id))} "
        f"--finding {shlex.quote(finding_val)}"
    )
    return {
        "should_prompt_user": True,
        "trigger": trigger,
        "shot_id": shot_id,
        "prompt_for_user": "这单有新发现的问题或好做法，要不要我出份草稿记进经验账本？（你回「要」才写，不回就跳过）",
        "suggested_command": suggested_cmd,
        "requires_user_confirmation": True,
    }


def cmd_retro(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    draft = {
        "status_tag": args.status_tag or "局部认可/错题反例",
        "fields_11": {
            "原文件与版本": args.file_version or "v1.0.3",
            "用户原话": args.user_quote or "",
            "观察者": args.observer or "用户确认",
            "对象与角度/场景": args.subject_scene or "",
            "可见范围": args.visible_scope or "",
            "实际附件与方法": args.method or "",
            "成功或错误部位": args.finding or "",
            "保留项": args.keep_items or "",
            "未知项": args.unknown_items or "未暴露视角待实测",
            "下次优先复用动作": args.next_action or "",
            "失效条件": args.invalid_when or "禁止跨品类直接继承旧外观尺寸或色值",
        },
        "requires_user_confirmation_before_ledger_write": True,
    }
    out_p = studio_dir(ws) / "retro_draft_11col.json"
    atomic_write_json(out_p, draft)
    append_ledger_event(ws, "retro_draft_created", {"draft_path": str(out_p)})
    return _emit({"status": "DRAFT_READY_FOR_USER_CONFIRMATION", "draft_path": str(out_p), "draft": draft}, EXIT_OK)


def cmd_quick_init(args: argparse.Namespace) -> int:
    """
    Single-image fast-fix entry: runs init (if needed) + intake + import-baseline
    for one existing baseline PNG + 1..5 real reference photos while preserving
    every downstream gate (E09 redline proof, G6 zero-drift, E10 2-round stop-loss, E11 filename lock).
    """
    import contextlib
    import io
    from PIL import Image as PILImage

    ws = Path(args.workspace).resolve()
    png_p = Path(args.png).resolve()
    if not png_p.is_file():
        return _emit({"error": f"baseline PNG not found: {args.png}"}, EXIT_BAD_INPUT)

    # P1 Continuation baseline hash guard: prevent starting a continuation fix from a stale original PNG
    baseline_rgba_sha = rgba_sha256(decode_rgba(png_p, apply_exif=False))
    baseline_file_sha = file_sha256(png_p)
    cont_from_qi = str(getattr(args, "continue_from", "") or "").strip()
    exp_sha_qi = str(getattr(args, "expected_baseline_sha256", "") or "").strip()
    if cont_from_qi or exp_sha_qi:
        base_errs = _verify_expected_baseline(
            actual_rgba_sha=baseline_rgba_sha,
            actual_file_sha=baseline_file_sha,
            continue_from=cont_from_qi,
            expected_sha=exp_sha_qi,
        )
        if base_errs:
            return _emit({"gate": "G5", "status": "FAIL", "errors": base_errs}, EXIT_GATE_FAIL)

    psd_p: Path | None = Path(args.psd).resolve() if args.psd else None
    if psd_p is not None and not psd_p.is_file():
        return _emit({"error": f"baseline PSD not found: {args.psd}"}, EXIT_BAD_INPUT)

    raw_refs = [Path(r).resolve() for r in (args.refs or [])]
    if not raw_refs or len(raw_refs) > 5:
        return _emit({"error": "pass 1 to 5 real product reference photos via --refs"}, EXIT_BAD_INPUT)
    for rp in raw_refs:
        if not rp.is_file():
            return _emit({"error": f"reference photo not found: {rp}"}, EXIT_BAD_INPUT)

    shot_id = str(args.shot or "shot01").strip()
    colorway = str(args.colorway or "MASTER").strip()
    category = str(args.category or "single_image_fix").strip()
    cust_fname = str(args.customer_filename or png_p.name).strip()
    if not cust_fname.lower().endswith(".png"):
        cust_fname = f"{cust_fname}.png"

    def _run_step(fn, ns: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = int(fn(ns))
        raw_out = buf.getvalue().strip()
        parsed: dict[str, Any] = {}
        if raw_out:
            try:
                parsed = json.loads(raw_out)
            except Exception:
                parsed = {"raw_output": raw_out}
        return rc, parsed

    if not (studio_dir(ws) / "config.snapshot.json").is_file():
        rc_init, pay_init = _run_step(
            cmd_init,
            argparse.Namespace(workspace=str(ws), mode=args.mode or "", lang=args.lang or ""),
        )
        if rc_init != EXIT_OK:
            return _emit(pay_init or {"error": "quick-init failed during init"}, rc_init)

    with PILImage.open(png_p) as im_base:
        bw, bh = im_base.size
    with PILImage.open(raw_refs[0]) as im_ref0:
        rw, rh = im_ref0.size

    roles = ("back", "side_left", "bottom", "oblique_left", "side_right")
    src_entries: list[dict[str, Any]] = []
    src_ids: list[str] = []
    for idx, rp in enumerate(raw_refs):
        sid = f"{shot_id}_ref{idx + 1}"
        src_ids.append(sid)
        src_entries.append(
            {
                "source_id": sid,
                "path": str(rp),
                "colorway": colorway,
                "role": roles[idx % len(roles)],
            }
        )

    shot_entry = {
        "shot_id": shot_id,
        "shot_type": "scene",
        "angle": "existing_plate",
        "colorway": colorway,
        "customer_filename": cust_fname,
        "similarity_plan": {
            "keep": "原图未标注区域、整体色彩饱和度、版式文案与硬件孔位",
            "replace": "仅替换用户确认红线蒙版内的指定局部缺陷",
            "adapt": "局部边缘光影与纹理过渡自然贴合原图",
            "immutable": "红线外零像素漂移；严禁代码手绘假光影；锁定客户原文件名",
        },
        "reference_policy": {
            "borrow": ["以登记的商品实拍图作为真实结构与边缘比例参照"],
            "forbid": ["严禁改动红线外区域、严禁改动文案或混传超微距/无关图"],
        },
    }

    existing_lock_path = studio_dir(ws) / "brief.locked.json"
    existing_brief = ((read_json(existing_lock_path) or {}).get("brief") or {}) if existing_lock_path.is_file() else {}
    existing_shots = [s for s in (existing_brief.get("shots") or []) if isinstance(s, dict) and s.get("shot_id") != shot_id]
    if existing_shots:
        return _emit(
            {
                "gate": "G5",
                "status": "FAIL",
                "error": (
                    "quick-init is restricted to single-image workspaces; this workspace already has other locked shots "
                    "in brief.locked.json (use a separate workspace or standard 'studio intake' + 'studio import-baseline')"
                ),
            },
            EXIT_GATE_FAIL,
        )
    existing_sources = [s for s in (existing_brief.get("sources") or []) if isinstance(s, dict) and s.get("source_id") not in set(src_ids)]

    brief_doc = {
        "product_facts": existing_brief.get("product_facts") or {
            "product_category": category,
            "colorways": [colorway],
            "structural_invariants": ["严格忠于登记实拍图的真实结构、孔位与边缘比例"],
            "opaque_or_material_rules": ["仅在红线确认区域内按实拍材质做局部修补，保持原图整体色调"],
        },
        "shots": [*existing_shots, shot_entry],
        "sources": [*existing_sources, *src_entries],
    }

    sdir_root = studio_dir(ws)
    quick_brief_p = sdir_root / f"quick_brief_{shot_id}.json"
    atomic_write_json(quick_brief_p, brief_doc)

    rc_in, pay_in = _run_step(
        cmd_intake,
        argparse.Namespace(
            workspace=str(ws),
            brief=str(quick_brief_p),
            brief_xlsx="",
            sources_root="",
            out_brief_xlsx="",
        ),
    )
    if rc_in != EXIT_OK:
        return _emit(pay_in or {"error": "quick-init failed during intake"}, rc_in)

    card_doc = {
        "shot_id": shot_id,
        "shot_type": "scene",
        "angle": "existing_plate",
        "colorway": colorway,
        "width": bw,
        "height": bh,
        "customer_filename": cust_fname,
        "source_ids": src_ids,
        "hardware_raw_source_id": src_ids[0],
        "hardware_raw_bbox": [rw // 4, rh // 4, (rw * 3) // 4, (rh * 3) // 4],
        "hardware_bbox": [bw // 4, bh // 4, (bw * 3) // 4, (bh * 3) // 4],
    }
    quick_card_p = sdir_root / f"quick_card_{shot_id}.json"
    atomic_write_json(quick_card_p, card_doc)

    rc_ib, pay_ib = _run_step(
        cmd_import_baseline,
        argparse.Namespace(
            workspace=str(ws),
            card=str(quick_card_p),
            png=str(png_p),
            psd=str(psd_p) if psd_p is not None else "",
        ),
    )
    if rc_ib != EXIT_OK:
        return _emit(pay_ib or {"error": "quick-init failed during import-baseline"}, rc_ib)

    return _emit(
        {
            "status": "PASS",
            "mode": "quick_single_fix",
            "workspace": str(ws),
            "shot_id": shot_id,
            "customer_filename": cust_fname,
            "baseline_version": pay_ib.get("version", 1),
            "baseline_rgba_sha256": baseline_rgba_sha,
            "refs_registered": len(src_ids),
            "hardware_raw_source_id": src_ids[0],
            "next_step": f"run 'studio redline-proof --workspace \"{ws}\" --shot {shot_id} --edit-mask <mask.png> --summary \"<怎么改>\"' then 'studio confirm-redline' and 'studio revise --workspace \"{ws}\" --shot {shot_id} --mode B --edit-mask <mask.png> --patch <aligned_patch.png>'",
        },
        EXIT_OK,
    )


def cmd_zoom_compare(args: argparse.Namespace) -> int:
    """
    P2 Macro QA helper: renders a 200%/400% nearest-neighbor side-by-side comparison strip
    [Before | After | Abs Diff 4x | Optional Real Ref] for a target bbox and reports pixel/ΔE00 metrics.
    """
    from PIL import Image as PILImage, ImageDraw, ImageFont

    before_p: Path | None = Path(args.before).resolve() if args.before else None
    after_p: Path | None = Path(args.after).resolve() if args.after else None
    ref_p: Path | None = Path(args.ref).resolve() if args.ref else None
    ws: Path | None = Path(args.workspace).resolve() if args.workspace else None

    if ws is not None and args.shot and (before_p is None or after_p is None):
        st = load_shot_state(ws, args.shot)
        versions = st.get("versions") or []
        if after_p is None:
            mp = st.get("latest_manifest_path")
            if mp and Path(mp).is_file():
                m = read_json(mp)
                cand = Path(m.get("version_png_path") or m.get("output_png_path") or "")
                if cand.is_file():
                    after_p = cand.resolve()
        if before_p is None and len(versions) >= 2:
            prev_mp = versions[-2].get("manifest_path")
            if prev_mp and Path(prev_mp).is_file():
                pm = read_json(prev_mp)
                cand = Path(pm.get("version_png_path") or pm.get("output_png_path") or "")
                if cand.is_file():
                    before_p = cand.resolve()

    if before_p is None or not before_p.is_file():
        return _emit({"error": "pass valid --before <orig.png> (or --workspace + --shot with >=2 versions)"}, EXIT_BAD_INPUT)
    if after_p is None or not after_p.is_file():
        return _emit({"error": "pass valid --after <edited.png> (or --workspace + --shot)"}, EXIT_BAD_INPUT)
    if ref_p is not None and not ref_p.is_file():
        return _emit({"error": f"reference image not found: {args.ref}"}, EXIT_BAD_INPUT)

    zoom = int(args.zoom or 2)
    if zoom < 1 or zoom > 8:
        return _emit({"error": "--zoom must be between 1 and 8"}, EXIT_BAD_INPUT)

    b_rgba = decode_rgba(before_p, apply_exif=False)
    a_rgba = decode_rgba(after_p, apply_exif=False)
    if b_rgba.shape[:2] != a_rgba.shape[:2]:
        return _emit(
            {"error": f"before ({b_rgba.shape[1]}x{b_rgba.shape[0]}) and after ({a_rgba.shape[1]}x{a_rgba.shape[0]}) dimensions differ"},
            EXIT_BAD_INPUT,
        )
    h, w = b_rgba.shape[:2]

    raw_bbox = str(args.bbox or "").strip()
    if raw_bbox.startswith("["):
        coords = json.loads(raw_bbox)
    else:
        coords = [int(x.strip()) for x in raw_bbox.split(",") if x.strip()]
    if len(coords) != 4:
        return _emit({"error": "--bbox must have 4 integers: x0,y0,x1,y1 or '[x0,y0,x1,y1]'"}, EXIT_BAD_INPUT)
    x0, y0, x1, y1 = [int(v) for v in coords]
    x0 = max(0, min(w - 1, x0))
    y0 = max(0, min(h - 1, y0))
    x1 = max(x0 + 1, min(w, x1))
    y1 = max(y0 + 1, min(h, y1))

    crop_b = b_rgba[y0:y1, x0:x1, :3]
    crop_a = a_rgba[y0:y1, x0:x1, :3]
    diff_abs = np.abs(crop_a.astype(np.int16) - crop_b.astype(np.int16))
    max_per_px = np.max(diff_abs, axis=2)
    changed_px = int(np.count_nonzero(max_per_px > 0))
    total_px = int(max_per_px.size)
    max_abs_diff = int(np.max(diff_abs)) if diff_abs.size else 0
    mean_abs_diff = round(float(np.mean(diff_abs)), 3) if diff_abs.size else 0.0
    de_arr = ciede2000(srgb_to_lab(crop_b), srgb_to_lab(crop_a))
    mean_de00 = round(float(np.mean(de_arr)), 3) if de_arr.size else 0.0
    p95_de00 = round(float(np.percentile(de_arr, 95)), 3) if de_arr.size else 0.0
    diff_vis = np.clip(diff_abs * 4, 0, 255).astype(np.uint8)

    pw = (x1 - x0) * zoom
    ph = (y1 - y0) * zoom
    panels: list[tuple[str, PILImage.Image]] = [
        (f"Before 原图 ({zoom * 100}%)", PILImage.fromarray(crop_b, mode="RGB").resize((pw, ph), PILImage.Resampling.NEAREST)),
        (f"After 修改后 ({zoom * 100}%)", PILImage.fromarray(crop_a, mode="RGB").resize((pw, ph), PILImage.Resampling.NEAREST)),
        (f"Abs Diff 4x (ΔE={mean_de00:.2f})", PILImage.fromarray(diff_vis, mode="RGB").resize((pw, ph), PILImage.Resampling.NEAREST)),
    ]
    if ref_p is not None:
        r_rgb = decode_rgba(ref_p, apply_exif=False)[:, :, :3]
        rh, rw = r_rgb.shape[:2]
        scale = min(pw / max(rw, 1), ph / max(rh, 1))
        nrw = max(1, int(round(rw * scale)))
        nrh = max(1, int(round(rh * scale)))
        r_fit = PILImage.fromarray(r_rgb, mode="RGB").resize((nrw, nrh), PILImage.Resampling.LANCZOS)
        r_canvas = PILImage.new("RGB", (pw, ph), (28, 30, 36))
        r_canvas.paste(r_fit, ((pw - nrw) // 2, (ph - nrh) // 2))
        panels.append(("Real Ref 实拍参考", r_canvas))

    header_h = 34
    gap = 10
    pad = 12
    total_w = pad * 2 + len(panels) * pw + (len(panels) - 1) * gap
    total_h = pad * 2 + header_h + ph
    canvas = PILImage.new("RGB", (total_w, total_h), (20, 22, 27))
    draw = ImageDraw.Draw(canvas)

    cfg = load_studio_config(SKILL_ROOT, ws)
    cjk_fp = _resolve_cjk_font_path(cfg)
    try:
        font = ImageFont.truetype(cjk_fp, 15) if cjk_fp and Path(cjk_fp).is_file() else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    for idx, (label, img_p) in enumerate(panels):
        px = pad + idx * (pw + gap)
        draw.text((px + 4, pad + 6), label, fill=(235, 240, 248), font=font)
        canvas.paste(img_p, (px, pad + header_h))

    out_p = Path(args.out).resolve()
    input_paths = {p.resolve() for p in (before_p, after_p, ref_p) if p is not None}
    if out_p in input_paths:
        return _emit(
            {"gate": "G5", "status": "FAIL", "errors": [f"G5 ZOOM_COMPARE OVERWRITE FORBIDDEN: --out '{out_p}' collides with an input image"]},
            EXIT_GATE_FAIL,
        )
    if ws is not None:
        safe_errs = _validate_safe_output_targets(ws, [out_p], cfg)
        _, lock_errs = check_g5_lock_only(ws, "__zoom_compare__", [out_p])
        zc_errs = [*safe_errs, *lock_errs]
        if zc_errs:
            return _emit({"gate": "G5", "status": "FAIL", "errors": zc_errs}, EXIT_GATE_FAIL)
    elif out_p.exists():
        return _emit(
            {"gate": "G5", "status": "FAIL", "errors": [f"G5 ZOOM_COMPARE OVERWRITE FORBIDDEN: --out '{out_p}' already exists (pass a fresh output path)"]},
            EXIT_GATE_FAIL,
        )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)
    return _emit(
        {
            "status": "PASS",
            "compare_png": str(out_p),
            "bbox": [x0, y0, x1, y1],
            "zoom": zoom,
            "panels": [p[0] for p in panels],
            "changed_pixels": changed_px,
            "total_pixels": total_px,
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "mean_delta_e00": mean_de00,
            "p95_delta_e00": p95_de00,
        },
        EXIT_OK,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="studio", description="Product E-Commerce Image Studio CLI (v1.0.3)")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor")
    d.add_argument("--workspace", default="")
    d.set_defaults(func=cmd_doctor)

    i = sub.add_parser("init")
    i.add_argument("--workspace", required=True)
    i.add_argument("--mode", choices=["author", "client"], default="")
    i.add_argument("--lang", default="")
    i.set_defaults(func=cmd_init)

    qi = sub.add_parser("quick-init")
    qi.add_argument("--workspace", required=True)
    qi.add_argument("--png", required=True)
    qi.add_argument("--refs", nargs="+", required=True)
    qi.add_argument("--psd", default="")
    qi.add_argument("--shot", default="shot01")
    qi.add_argument("--colorway", default="MASTER")
    qi.add_argument("--category", default="single_image_fix")
    qi.add_argument("--customer-filename", default="")
    qi.add_argument("--mode", choices=["author", "client"], default="")
    qi.add_argument("--lang", default="")
    qi.add_argument("--continue-from", default="")
    qi.add_argument("--expected-baseline-sha256", default="")
    qi.set_defaults(func=cmd_quick_init)

    it = sub.add_parser("intake")
    it.add_argument("--workspace", required=True)
    it.add_argument("--brief", default="")
    it.add_argument("--brief-xlsx", default="")
    it.add_argument("--sources-root", default="")
    it.add_argument("--out-brief-xlsx", default="")
    it.set_defaults(func=cmd_intake)

    tx = sub.add_parser("triage-xlsx")
    tx.add_argument("--workspace", required=True)
    tx.add_argument("--xlsx", required=True)
    tx.add_argument("--out-xlsx", default="")
    tx.add_argument("--template-xlsx", default="")
    tx.set_defaults(func=cmd_triage_xlsx)

    ip = sub.add_parser("inspect-psd")
    ip.add_argument("--psd", required=True)
    ip.add_argument("--out", default="")
    ip.set_defaults(func=cmd_inspect_psd)

    pl = sub.add_parser("plan")
    pl.add_argument("--workspace", required=True)
    pl.set_defaults(func=cmd_plan)

    rg = sub.add_parser("register")
    rg.add_argument("--workspace", required=True)
    rg.add_argument("--file", default="")
    rg.add_argument("--psd", default="")
    rg.add_argument("--shot", default="")
    rg.add_argument("--master", action="store_true")
    rg.add_argument("--master-spec", default="")
    rg.add_argument("--approve", action="store_true")
    rg.add_argument("--force-reapprove", action="store_true")
    rg.add_argument("--ps", action="store_true")
    rg.add_argument("--reason", default="")
    rg.add_argument("--source-id", default="")
    rg.add_argument("--colorway", default="")
    rg.add_argument("--role", default="")
    rg.add_argument("--transient-error", default="")
    rg.add_argument("--model", default="host-default")
    rg.set_defaults(func=cmd_register)

    ib = sub.add_parser("import-baseline")
    ib.add_argument("--workspace", required=True)
    ib.add_argument("--card", required=True)
    ib.add_argument("--png", required=True)
    ib.add_argument("--psd", default="")
    ib.set_defaults(func=cmd_import_baseline)

    rp = sub.add_parser("redline-proof")
    rp.add_argument("--workspace", required=True)
    rp.add_argument("--shot", required=True)
    rp.add_argument("--edit-mask", default="")
    rp.add_argument("--protect-mask", default="")
    rp.add_argument("--feather-px", type=float, default=None)
    rp.add_argument("--bbox", default="")
    rp.add_argument("--full-canvas", action="store_true")
    rp.add_argument("--summary", required=True)
    rp.add_argument("--keep", default="青线外全部区域锁死不动（0像素漂移）")
    rp.add_argument("--issue-id", default="")
    rp.add_argument("--raw-source", default="")
    rp.add_argument("--raw-bbox", default="")
    rp.add_argument("--out", default="")
    rp.set_defaults(func=cmd_redline_proof)

    cr = sub.add_parser("confirm-redline")
    cr.add_argument("--workspace", required=True)
    cr.add_argument("--shot", required=True)
    cr.add_argument("--redline", required=True)
    cr.add_argument("--issue-id", default="")
    cr.add_argument("--by", default="human_operator")
    cr.add_argument("--note", default="")
    cr.set_defaults(func=cmd_confirm_redline)

    cp = sub.add_parser("compose")
    cp.add_argument("--workspace", required=True)
    cp.add_argument("--card", required=True)
    cp.set_defaults(func=cmd_compose)

    rv = sub.add_parser("revise")
    rv.add_argument("--workspace", required=True)
    rv.add_argument("--request", default="")
    rv.add_argument("--shot", default="")
    rv.add_argument("--mode", default="")
    rv.add_argument("--edit-mask", default="")
    rv.add_argument("--protect-mask", default="")
    rv.add_argument("--continue-from", default="")
    rv.add_argument("--expected-baseline-sha256", default="")
    rv.add_argument("--patch", default="")
    rv.add_argument("--auto-color-match", action="store_true")
    rv.add_argument("--max-seam-de", type=float, default=0.0)
    rv.add_argument("--issue-id", default="")
    rv.add_argument("--reason", default="")
    rv.add_argument("--unresolved", action="store_true")
    rv.set_defaults(func=cmd_revise)

    so = sub.add_parser("signoff")
    so.add_argument("--workspace", required=True)
    so.add_argument("--shot", required=True)
    so.add_argument("--type", required=True, choices=list(SIGN_TYPES))
    so.add_argument("--by", default="human_operator")
    so.add_argument("--note", default="")
    so.add_argument("--mask", default="")
    so.add_argument("--erase-bboxes", default="")
    so.set_defaults(func=cmd_signoff)

    ul = sub.add_parser("unlock")
    ul.add_argument("--workspace", required=True)
    ul.add_argument("--shot", required=True)
    ul.add_argument("--reason", required=True)
    ul.set_defaults(func=cmd_unlock)

    vf = sub.add_parser("verify")
    vf.add_argument("--workspace", required=True)
    vf.add_argument("--shot", required=True)
    vf.add_argument("--manifest", default="")
    vf.add_argument("--gates", default="")
    vf.add_argument("--skip-signoff", action="store_true")
    vf.add_argument("--require-manual-signoffs", action="store_true")
    vf.set_defaults(func=cmd_verify)

    ex = sub.add_parser("export")
    ex.add_argument("--workspace", required=True)
    ex.add_argument("--shot", required=True)
    ex.add_argument("--dest", required=True)
    ex.add_argument("--customer-filename", default="")
    ex.add_argument("--export-filename", default="")
    ex.add_argument("--flat-dest", action="store_true")
    ex.add_argument("--psd-subdir", default="")
    ex.add_argument("--include-proof-cards", action="store_true")
    ex.add_argument("--require-manual-signoffs", action="store_true")
    ex.add_argument("--receipt-xlsx", default="")
    ex.add_argument("--receipt-out", default="")
    ex.add_argument("--issue-id", default="")
    ex.add_argument("--contact-sheet", nargs="?", const="__AUTO__", default="")
    ex.set_defaults(func=cmd_export)

    cs = sub.add_parser("contact-sheet")
    cs.add_argument("--workspace", required=True)
    cs.add_argument("--out", default="")
    cs.add_argument("--shots", default="")
    cs.add_argument("--cols", type=int, default=0)
    cs.add_argument("--thumb-size", type=int, default=0)
    cs.add_argument("--title", default="")
    cs.add_argument("--strict-complete", action="store_true")
    cs.set_defaults(func=cmd_contact_sheet)

    zc = sub.add_parser("zoom-compare")
    zc.add_argument("--workspace", default="")
    zc.add_argument("--shot", default="")
    zc.add_argument("--before", default="")
    zc.add_argument("--after", default="")
    zc.add_argument("--ref", default="")
    zc.add_argument("--bbox", required=True)
    zc.add_argument("--zoom", type=int, default=2)
    zc.add_argument("--out", required=True)
    zc.set_defaults(func=cmd_zoom_compare)

    rs = sub.add_parser("resume")
    rs.add_argument("--workspace", required=True)
    rs.add_argument("--file", default="")
    rs.add_argument("--simulate-error", default="")
    rs.set_defaults(func=cmd_resume)

    rt = sub.add_parser("retro")
    rt.add_argument("--workspace", required=True)
    rt.add_argument("--status-tag", default="")
    rt.add_argument("--file-version", default="v1.0.3")
    rt.add_argument("--user-quote", default="")
    rt.add_argument("--observer", default="用户确认")
    rt.add_argument("--subject-scene", default="")
    rt.add_argument("--visible-scope", default="")
    rt.add_argument("--method", default="")
    rt.add_argument("--finding", default="")
    rt.add_argument("--keep-items", default="")
    rt.add_argument("--unknown-items", default="")
    rt.add_argument("--next-action", default="")
    rt.add_argument("--invalid-when", default="")
    rt.set_defaults(func=cmd_retro)

    return p


def main() -> int:
    parser = build_parser()
    try:
        args = parser.parse_args()
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else EXIT_BAD_INPUT
        return EXIT_OK if code == 0 else EXIT_BAD_INPUT
    try:
        return int(args.func(args))
    except (KeyError, ValueError, FileNotFoundError, yaml.YAMLError, json.JSONDecodeError) as exc:
        return _emit({"status": "BAD_INPUT", "error": str(exc)}, EXIT_BAD_INPUT)
    except Exception as exc:
        return _emit({"status": "INTERNAL_OR_GATE_ERROR", "error": str(exc)}, EXIT_GATE_FAIL)


if __name__ == "__main__":
    raise SystemExit(main())
