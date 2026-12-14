#!/usr/bin/env python3
"""
G6 — Revision Modes (A / B / C / ps_override), Pre-Staging Redline Proof Gate,
Forbidden Code-Lighting Guard (E10), & Silent Machine Export Verification (v0.2):
- Mode A (copy/callout only): Independently reads parent & current immutable PSDs to verify
  L1..L3 decoded RGBA and mask hashes match 100% (or, when erase_text_bboxes is used on a flat
  imported baseline, verifies 0 pixel change outside erase_text_bboxes automatically).
- Mode B / C (non-text edits):
  * Rejects procedural code-painted 3D lighting and synthetic mask-AO (E10).
  * Requires confirmed Redline Proof (批注清样) bound strictly to shot_id + issue_id + parent_rgba_sha256
    + exact edit_mask_sha256 (Mode B mask or Mode C full-canvas/explicit scope mask); legacy signoffs
    cannot substitute for Redline Proof.
  * Mode B verifies L4_Vector unchanged and 0 pixel bleed outside dilate(edit_mask, ceil(3 * feather_px)).
- Mode 'ps_override': Human Photoshop-finished master registered via 'studio register --ps --reason ...',
  passes directly to export with full hash & ledger integrity.
- Export gate (v0.2): Default silent machine verification (4-hash match, ledger integrity, PSD/PNG
  consistency, clean 过程图/ provenance, and authoritative case-insensitive customer filename lock).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from layers.l2_product import build_bboxes_mask
from layers.psd_io import composite_normal_layers, read_layered_psd, rgb_and_mask_to_rgba
from state import (
    EXIT_GATE_FAIL,
    EXIT_OK,
    SIGN_TYPES,
    decode_rgba,
    file_sha256,
    load_shot_state,
    mask_sha256,
    rgba_sha256,
    verify_clean_process_dir,
    verify_ledger_chain,
    verify_signoffs_in_ledger,
)

INTERNAL_TAG_POLLUTION = ("样张", "剖视版", "测试版", "_candidate", "_draft", "ps交接分层")


def dilate_mask_support(mask_u8: np.ndarray, feather_px: float) -> np.ndarray:
    """Binary allowed-change support covering mask > 0 plus ceil(3 * feather_px) halo."""
    binary = (np.asarray(mask_u8, dtype=np.uint8) > 0).astype(np.uint8) * 255
    pad_px = max(0, int(math.ceil(float(feather_px) * 3.0)))
    if pad_px == 0:
        return binary > 0
    size = pad_px * 2 + 1
    dilated = np.asarray(Image.fromarray(binary, mode="L").filter(ImageFilter.MaxFilter(size)), dtype=np.uint8)
    return dilated > 0


def check_confirmed_redline(
    workspace: Path | None,
    shot_id: str,
    issue_id: str | None,
    parent_manifest: dict[str, Any],
    edit_mask_sha: str | None = None,
    scope_mask_sha: str | None = None,
) -> tuple[bool, str]:
    """
    Enforce E09 strictly:
    - Only a genuine confirmed Redline Proof (from 'studio redline-proof' + 'studio confirm-redline')
      is accepted; legacy v1_contour signoffs CANNOT substitute for Redline Proof.
    - Must match shot_id, exact issue_id (preventing cross-issue reuse on the same parent version),
      exact parent_rgba_sha256, and exact edit_mask_sha256 (Mode B required; Mode C when scoped).
    - Verified against tamper-evident .studio/ledger.jsonl hash chain.
    """
    if workspace is None:
        return False, "missing_workspace_for_redline_check"
    eff_issue = str(issue_id or "").strip()
    if not eff_issue:
        return False, "missing_issue_id_for_redline_binding"

    parent_out_sha = str(parent_manifest.get("output_rgba_sha256") or "")
    if not parent_out_sha:
        return False, "missing_parent_rgba_sha256"

    chain_ok, chain_msg = verify_ledger_chain(workspace)
    if not chain_ok:
        return False, f"G6 REDLINE LEDGER TAMPERED: {chain_msg}"

    ledger_path = workspace / ".studio" / "ledger.jsonl"
    ledger_redlines: set[tuple[str, str, str, str, str]] = set()
    if ledger_path.is_file():
        import json

        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec_l = json.loads(ln)
            if rec_l.get("event_type") == "confirm_redline":
                pl = rec_l.get("payload") or {}
                ledger_redlines.add(
                    (
                        str(pl.get("shot_id") or ""),
                        str(pl.get("issue_id") or ""),
                        str(pl.get("parent_rgba_sha256") or ""),
                        str(pl.get("edit_mask_sha256") or ""),
                        str(pl.get("redline_rgba_sha256") or ""),
                    )
                )

    st = load_shot_state(workspace, shot_id)
    req_mask_sha = edit_mask_sha or scope_mask_sha
    if not req_mask_sha:
        return False, "missing_scope_mask_sha256_for_redline_binding"
    saw_tampered = False
    for rl in reversed(st.get("confirmed_redlines", [])):
        if str(rl.get("issue_id") or "").strip() != eff_issue:
            continue
        if str(rl.get("parent_rgba_sha256") or "") != parent_out_sha:
            continue
        rl_m_sha = str(rl.get("edit_mask_sha256") or "")
        if not rl_m_sha or rl_m_sha != req_mask_sha:
            continue
        rl_img_sha = str(rl.get("redline_rgba_sha256") or "")
        rl_p = rl.get("redline_path")
        if not rl_p or not Path(rl_p).is_file() or rgba_sha256(rl_p, apply_exif=False) != rl_img_sha:
            saw_tampered = True
            continue
        key = (shot_id, eff_issue, parent_out_sha, rl_m_sha, rl_img_sha)
        if key not in ledger_redlines:
            return False, "forged_confirmed_redline_not_in_ledger"
        return True, "confirmed_redline"

    if saw_tampered:
        return False, "redline_proof_image_missing_or_tampered"
    return False, f"missing_confirmed_redline_for_issue_{eff_issue}"


def check_g6_revision_mode(
    parent_manifest: dict[str, Any] | None,
    current_manifest: dict[str, Any],
    max_feather_px: float = 12.0,
    workspace: Path | None = None,
    current_gate_config_sha256: str | None = None,
    require_redline_before_nontext: bool = True,
) -> tuple[int, list[str]]:
    mode = str(current_manifest.get("mode", "init"))
    ver_num = int(current_manifest.get("version", 1))
    shot_id = str(current_manifest.get("shot_id", ""))

    if mode in {"init", "import_baseline"}:
        if (
            parent_manifest is not None
            or current_manifest.get("parent_version") is not None
            or (ver_num > 1 and not bool(current_manifest.get("recomposed_after_unlock", False)))
        ):
            return EXIT_GATE_FAIL, [
                f"G6 REVISION BYPASS FORBIDDEN: mode '{mode}' cannot be used when parent_manifest exists or version={ver_num} > 1 without unlock"
            ]
        return EXIT_OK, []

    if mode == "ps_override":
        if not str(current_manifest.get("ps_refinement_reason") or "").strip():
            return EXIT_GATE_FAIL, ["G6 PS OVERRIDE MISSING REASON: register --ps requires non-empty --reason"]
        return EXIT_OK, []

    errors: list[str] = []
    if parent_manifest is None:
        return EXIT_GATE_FAIL, [f"G6 MISSING PARENT MANIFEST for revision mode '{mode}'"]

    if current_manifest.get("parent_rgba_sha256") != parent_manifest.get("output_rgba_sha256"):
        errors.append("G6 PARENT HASH MISMATCH: current.parent_rgba_sha256 != parent.output_rgba_sha256")

    if bool(current_manifest.get("code_painted_lighting", False)):
        errors.append(
            "G6 FORBIDDEN CODE LIGHTING (E10): procedural/NumPy gradient 3D lighting synthesis is strictly prohibited"
        )

    p_psd = parent_manifest.get("version_psd_path") or parent_manifest.get("output_psd_path")
    c_psd = current_manifest.get("version_psd_path") or current_manifest.get("output_psd_path")

    if mode == "A":
        erase_bboxes = current_manifest.get("erase_text_bboxes") or []
        if not p_psd or not Path(p_psd).is_file() or not c_psd or not Path(c_psd).is_file():
            errors.append("G6 MODE A MISSING IMMUTABLE PSD FOR LAYER LOCK CHECK")
            return EXIT_GATE_FAIL, errors
        if str(Path(p_psd).resolve()) == str(Path(c_psd).resolve()):
            errors.append("G6 MODE A SELF-COMPARISON ERROR: parent PSD and current PSD resolve to identical path")
            return EXIT_GATE_FAIL, errors

        p_layers = read_layered_psd(p_psd)
        c_layers = read_layered_psd(c_psd)
        p_map = {nm: (rgb, msk) for nm, rgb, msk in p_layers}
        c_map = {nm: (rgb, msk) for nm, rgb, msk in c_layers}

        if not erase_bboxes:
            for lname in ("L1_Scene", "L2_Product", "L3_Material"):
                if lname not in p_map or lname not in c_map:
                    errors.append(f"G6 MODE A MISSING LAYER '{lname}' IN PSD")
                    continue
                p_real_h = rgba_sha256(rgb_and_mask_to_rgba(*p_map[lname]), apply_exif=False)
                c_real_h = rgba_sha256(rgb_and_mask_to_rgba(*c_map[lname]), apply_exif=False)
                c_decl_h = current_manifest.get("layer_rgba_sha256", {}).get(lname)
                if p_real_h != c_real_h or (c_decl_h and c_decl_h != c_real_h):
                    errors.append(
                        f"G6 MODE A VIOLATION: non-text layer '{lname}' changed "
                        f"(parent={p_real_h[:12]} != current={c_real_h[:12]})"
                    )
                pm_real = mask_sha256(p_map[lname][1])
                cm_real = mask_sha256(c_map[lname][1])
                if pm_real != cm_real:
                    errors.append(f"G6 MODE A VIOLATION: mask of '{lname}' changed")
        else:
            if not bool(parent_manifest.get("imported_flat_baseline", False)):
                errors.append(
                    "G6 MODE A ERASE FORBIDDEN ON NATIVE LAYERED SHOT: erase_text_bboxes is only permitted on imported flat legacy baselines"
                )
            for lname in ("L1_Scene", "L3_Material"):
                p_real_h = rgba_sha256(rgb_and_mask_to_rgba(*p_map[lname]), apply_exif=False)
                c_real_h = rgba_sha256(rgb_and_mask_to_rgba(*c_map[lname]), apply_exif=False)
                if p_real_h != c_real_h:
                    errors.append(f"G6 MODE A VIOLATION: non-text layer '{lname}' changed during text erase")
                if mask_sha256(p_map[lname][1]) != mask_sha256(c_map[lname][1]):
                    errors.append(f"G6 MODE A VIOLATION: mask of '{lname}' changed during text erase")

            if mask_sha256(p_map["L2_Product"][1]) != mask_sha256(c_map["L2_Product"][1]):
                errors.append("G6 MODE A VIOLATION: mask of 'L2_Product' changed during text erase")

            erase_mask_path = current_manifest.get("erase_text_mask_path")
            if not erase_mask_path or not Path(erase_mask_path).is_file():
                errors.append("G6 MODE A MISSING ERASE MASK: erase_text_mask_path required when erase_text_bboxes is set")
            else:
                erase_mask_u8 = decode_rgba(erase_mask_path, apply_exif=False)[:, :, 0]
                p_base = composite_normal_layers(p_layers[:3])
                c_base = composite_normal_layers(c_layers[:3])
                if p_base.shape != c_base.shape or erase_mask_u8.shape != p_base.shape[:2]:
                    errors.append("G6 MODE A SHAPE MISMATCH between parent, current, and erase_mask")
                else:
                    try:
                        exp_mask = build_bboxes_mask(p_base.shape[1], p_base.shape[0], erase_bboxes)
                        if not np.array_equal(erase_mask_u8, exp_mask):
                            errors.append("G6 MODE A ERASE MASK MISMATCH: erase_text_mask_path != erase_text_bboxes")
                    except ValueError as exc:
                        errors.append(f"G6 MODE A INVALID ERASE BBOXES: {exc}")
                    outside = ~(erase_mask_u8 > 0)
                    diff_px = int(np.sum(np.any(p_base[outside] != c_base[outside], axis=-1)))
                    if diff_px != 0:
                        errors.append(
                            f"G6 MODE A OUT-OF-ERASE-BOX PIXEL BLEED: {diff_px} pixels changed outside erase_text_bboxes (must be 0)"
                        )

    elif mode == "B":
        edit_mask_path = current_manifest.get("edit_mask_path")
        if not edit_mask_path or not Path(edit_mask_path).is_file():
            errors.append("G6 MODE B MISSING EDIT MASK: edit_mask_path required for Mode B")
            return EXIT_GATE_FAIL, errors

        feather = float(current_manifest.get("feather_px", 0.0))
        if math.isnan(feather) or math.isinf(feather) or feather < 0.0 or feather > float(max_feather_px):
            errors.append(f"G6 MODE B FEATHER OUT OF BOUNDS: feather_px={feather} not in [0, {max_feather_px}]")
            return EXIT_GATE_FAIL, errors

        edit_mask_u8 = decode_rgba(edit_mask_path, apply_exif=False)[:, :, 0]
        edit_m_hash = mask_sha256(edit_mask_u8)

        if require_redline_before_nontext:
            rl_ok, rl_reason = check_confirmed_redline(
                workspace=workspace,
                shot_id=shot_id,
                issue_id=current_manifest.get("issue_id"),
                parent_manifest=parent_manifest,
                edit_mask_sha=edit_m_hash,
            )
            if not rl_ok:
                errors.append(
                    f"G6 MODE B REDLINE PROOF REQUIRED ({rl_reason}): "
                    f"generate Redline Proof via 'studio redline-proof' and confirm via 'studio confirm-redline' "
                    f"bound to issue_id + parent + mask {edit_m_hash[:16]} before Mode B edit"
                )

        if not p_psd or not Path(p_psd).is_file() or not c_psd or not Path(c_psd).is_file():
            errors.append("G6 MODE B MISSING IMMUTABLE PSD FOR PIXEL DIFF CHECK")
        elif str(Path(p_psd).resolve()) == str(Path(c_psd).resolve()):
            errors.append("G6 MODE B SELF-COMPARISON ERROR: parent PSD and current PSD resolve to identical file path")
        else:
            p_layers = read_layered_psd(p_psd)
            c_layers = read_layered_psd(c_psd)
            p_l4_h = rgba_sha256(rgb_and_mask_to_rgba(*p_layers[3][1:]), apply_exif=False)
            c_l4_h = rgba_sha256(rgb_and_mask_to_rgba(*c_layers[3][1:]), apply_exif=False)
            if p_l4_h != c_l4_h:
                errors.append("G6 MODE B L4 DRIFT: Mode B local material edit must not alter L4_Vector")

            p_base = composite_normal_layers(p_layers[:3])
            c_base = composite_normal_layers(c_layers[:3])
            if p_base.shape != c_base.shape or edit_mask_u8.shape != p_base.shape[:2]:
                errors.append("G6 MODE B SHAPE MISMATCH between parent, current, and edit_mask")
            else:
                allowed = dilate_mask_support(edit_mask_u8, min(feather, float(max_feather_px)))
                outside = ~allowed
                diff_px = int(np.sum(np.any(p_base[outside] != c_base[outside], axis=-1)))
                if diff_px != 0:
                    errors.append(
                        f"G6 MODE B OUT-OF-MASK PIXEL BLEED: {diff_px} pixels changed outside mask+feather zone (must be 0)"
                    )

    elif mode == "C":
        if int(current_manifest.get("version", 0)) <= int(parent_manifest.get("version", 0)):
            errors.append("G6 MODE C VERSION ERROR: Mode C must allocate a strictly newer version")
        if current_manifest.get("output_rgba_sha256") == parent_manifest.get("output_rgba_sha256"):
            errors.append("G6 MODE C NO-OP: Mode C re-shoot cannot reuse identical parent output without new base")
        if require_redline_before_nontext:
            c_em_p = current_manifest.get("edit_mask_path")
            if c_em_p and Path(c_em_p).is_file():
                scope_sha = mask_sha256(decode_rgba(c_em_p, apply_exif=False)[:, :, 0])
            else:
                pw = int(parent_manifest.get("expected_width") or current_manifest.get("expected_width") or 2048)
                ph = int(parent_manifest.get("expected_height") or current_manifest.get("expected_height") or 2048)
                scope_sha = mask_sha256(np.full((ph, pw), 255, dtype=np.uint8))
            rl_ok, rl_reason = check_confirmed_redline(
                workspace=workspace,
                shot_id=shot_id,
                issue_id=current_manifest.get("issue_id"),
                parent_manifest=parent_manifest,
                edit_mask_sha=None,
                scope_mask_sha=scope_sha,
            )
            if not rl_ok:
                errors.append(
                    f"G6 MODE C REDLINE PROOF REQUIRED ({rl_reason}): confirm full-canvas or explicit-scope Redline Proof bound to this issue_id before Mode C re-layout/re-shoot"
                )
    else:
        errors.append(f"G6 UNKNOWN REVISION MODE: '{mode}'")

    return (EXIT_GATE_FAIL if errors else EXIT_OK), errors


def validate_customer_export_filename(export_filename: str, locked_customer_filename: str | None) -> list[str]:
    """
    Enforce E11 unconditionally (case-insensitive):
    1) Never allow internal working tags (样张/剖视版/测试版/_candidate/_draft/PS交接分层) in ANY exported or locked filename.
    2) When locked_customer_filename exists (from intake or baseline import), export_filename MUST equal it.
    """
    errs: list[str] = []
    for label, candidate in (("export_filename", export_filename), ("locked_customer_filename", locked_customer_filename or "")):
        if not candidate:
            continue
        cand_low = candidate.lower()
        for tag in INTERNAL_TAG_POLLUTION:
            if tag.lower() in cand_low:
                errs.append(
                    f"E11 INTERNAL TAG LEAK IN {label.upper()}: '{candidate}' contains forbidden internal tag '{tag}'"
                )

    if locked_customer_filename and export_filename != locked_customer_filename:
        errs.append(
            f"E11 FILENAME MISMATCH: export filename '{export_filename}' != locked customer filename '{locked_customer_filename}'"
        )
    return errs


def check_g6_export_ready(
    workspace: Path,
    manifest: dict[str, Any],
    current_gate_config_sha256: str,
    require_manual_4_signoffs: bool = False,
    config: dict[str, Any] | None = None,
) -> tuple[int, list[str]]:
    errors: list[str] = []

    errors.extend(verify_clean_process_dir(workspace, config))

    chain_ok, chain_msg = verify_ledger_chain(workspace)
    if not chain_ok:
        errors.append(f"G6 LEDGER TAMPERED: {chain_msg}")

    signoffs = manifest.get("signoffs", [])
    led_sig_ok, led_sig_msg = verify_signoffs_in_ledger(workspace, str(manifest.get("shot_id", "")), signoffs)
    if not led_sig_ok:
        errors.append(f"G6 SIGNOFF LEDGER MISMATCH: {led_sig_msg}")

    png_path = manifest.get("output_png_path")
    if not png_path or not Path(png_path).is_file():
        errors.append(f"G6 EXPORT MISSING PNG: {png_path}")
        return EXIT_GATE_FAIL, errors

    actual_out_hash = rgba_sha256(png_path, apply_exif=False)
    if actual_out_hash != manifest.get("output_rgba_sha256"):
        errors.append(
            f"G6 OUTPUT HASH MISMATCH: disk PNG {actual_out_hash[:16]} != manifest {str(manifest.get('output_rgba_sha256'))[:16]}"
        )

    card_path = manifest.get("card_path")
    if not card_path or not Path(card_path).is_file() or not manifest.get("card_sha256"):
        errors.append(f"G6 MISSING CONSTRAINT CARD OR HASH: {card_path}")
    elif file_sha256(card_path) != manifest.get("card_sha256"):
        errors.append("G6 CARD HASH DRIFT: card file modified after composition without re-compose")

    req_path = manifest.get("request_path")
    req_hash = manifest.get("request_sha256")
    if not req_path or not req_hash or not Path(req_path).is_file():
        errors.append(f"G6 MISSING REQUEST FILE OR HASH: request_path={req_path} (required on all modes)")
    elif file_sha256(req_path) != req_hash:
        errors.append("G6 REQUEST HASH DRIFT: request/brief file modified after execution")

    if not manifest.get("gate_config_sha256") or manifest.get("gate_config_sha256") != current_gate_config_sha256:
        errors.append(
            "G6 GATE CONFIG THRESHOLD DRIFT: gate_config_sha256 changed since composition (re-verification required)"
        )

    # Only require V1-V3 proof card files + 4 manual CLI signoffs when explicitly enabled (abolished by default in v0.2!)
    if require_manual_4_signoffs:
        p_cards = manifest.get("proof_cards", {})
        for card_key in ("v1_contour", "v2_hardware", "v3_slices"):
            cmeta = p_cards.get(card_key)
            if not isinstance(cmeta, dict) or not cmeta.get("path") or not Path(cmeta["path"]).is_file():
                errors.append(f"G6 MISSING PROOF CARD FILE: {card_key}")
            elif rgba_sha256(cmeta["path"], apply_exif=False) != cmeta.get("rgba_sha256"):
                errors.append(f"G6 TAMPERED PROOF CARD FILE: {card_key}")

        for req_type in SIGN_TYPES:
            matched = any(
                s.get("type") == req_type
                and s.get("output_rgba_sha256") == actual_out_hash
                and s.get("gate_config_sha256") == current_gate_config_sha256
                for s in signoffs
            )
            if not matched:
                errors.append(
                    f"G6 MISSING BOUND SIGNOFF: '{req_type}' not signed for output {actual_out_hash[:16]} & current gate_config"
                )

    return (EXIT_GATE_FAIL if errors else EXIT_OK), errors
