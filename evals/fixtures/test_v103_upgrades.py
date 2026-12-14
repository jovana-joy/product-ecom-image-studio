#!/usr/bin/env python3
"""
v1.0.3 upgrade regression suite:
  P0: External / user-edited PSD overwrite hard block + --psd-subdir isolated pass
  P1: Continuation baseline lock (--continue-from / --expected-baseline-sha256) in quick-init & revise
  P2: --protect-mask interior 0-pixel drift enforcement + studio zoom-compare 200%/400% macro QA strip
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SKILL_ROOT = Path(__file__).resolve().parents[2]
STUDIO_PY = SKILL_ROOT / "scripts" / "studio.py"
sys.path.insert(0, str(SKILL_ROOT / "scripts"))

from state import compute_gate_config_sha256, decode_rgba, load_studio_config, rgba_sha256, utc_now_iso  # noqa: E402


def run_studio(argv: list[str]) -> tuple[int, dict, str]:
    proc = subprocess.run(
        [sys.executable, str(STUDIO_PY), *argv],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout.strip()
    try:
        payload = json.loads(out) if out else {}
    except Exception:
        payload = {"raw": out, "stderr": proc.stderr}
    return proc.returncode, payload, proc.stderr


def _make_base_image(w: int = 256, h: int = 256, color: tuple[int, int, int] = (140, 95, 78)) -> np.ndarray:
    arr = np.full((h, w, 4), 255, dtype=np.uint8)
    arr[40:216, 40:216, :3] = color
    # Fine woven interior pattern in [80:176, 80:176]
    yy, xx = np.mgrid[80:176, 80:176]
    arr[80:176, 80:176, 0] = np.clip(color[0] + ((xx + yy) % 4) * 8, 0, 255)
    arr[80:176, 80:176, 1] = np.clip(color[1] + ((xx % 3) * 5), 0, 255)
    arr[80:176, 80:176, 2] = np.clip(color[2] + ((yy % 3) * 4), 0, 255)
    return arr


def run_all_checks(out_report: Path | None = None) -> dict:
    checks: list[dict] = []

    def record(gate: str, kind: str, name: str, passed: bool, detail: str) -> None:
        checks.append({"gate": gate, "kind": kind, "name": name, "passed": bool(passed), "detail": detail})

    with tempfile.TemporaryDirectory(prefix="studio_v103_") as td:
        tmp = Path(td)
        ws = tmp / "ws_v103"
        ref_p = tmp / "real_ref.png"
        base_v1_p = tmp / "shot_v1.png"
        stale_v0_p = tmp / "shot_stale_v0.png"

        base_v1 = _make_base_image(256, 256, (140, 95, 78))
        stale_v0 = _make_base_image(256, 256, (110, 80, 70))
        Image.fromarray(base_v1, mode="RGBA").save(ref_p)
        Image.fromarray(base_v1, mode="RGBA").save(base_v1_p)
        Image.fromarray(stale_v0, mode="RGBA").save(stale_v0_p)
        base_v1_sha = rgba_sha256(base_v1)

        # P1 Neg: quick-init blocks stale PNG when --continue-from points to latest PNG
        c_p1_neg, p_p1_neg, _ = run_studio([
            "quick-init", "--workspace", str(tmp / "ws_stale"),
            "--png", str(stale_v0_p), "--refs", str(ref_p),
            "--continue-from", str(base_v1_p),
        ])
        record(
            "P1_BASELINE_LOCK",
            "neg",
            "quick_init_blocks_stale_png_mismatching_continue_from",
            c_p1_neg == 1 and any("BASELINE REGRESSION BLOCKED" in e for e in p_p1_neg.get("errors", [])),
            f"exit={c_p1_neg}, errs={p_p1_neg.get('errors')}",
        )

        # P1 Pos: quick-init succeeds when --continue-from & --expected-baseline-sha256 match
        c_p1_pos, p_p1_pos, _ = run_studio([
            "quick-init", "--workspace", str(ws), "--shot", "s01",
            "--png", str(base_v1_p), "--refs", str(ref_p),
            "--continue-from", str(base_v1_p),
            "--expected-baseline-sha256", base_v1_sha,
        ])
        record(
            "P1_BASELINE_LOCK",
            "pos",
            "quick_init_passes_with_matching_continue_from_and_sha256",
            c_p1_pos == 0 and p_p1_pos.get("baseline_rgba_sha256") == base_v1_sha,
            f"exit={c_p1_pos}, sha_match={p_p1_pos.get('baseline_rgba_sha256') == base_v1_sha}",
        )

        # P2 Protect-Mask: outer contour mask covers [40:216, 40:216], protect mask locks woven interior [80:176, 80:176]
        edit_m = np.zeros((256, 256), dtype=np.uint8)
        edit_m[40:216, 40:216] = 255
        prot_m = np.zeros((256, 256), dtype=np.uint8)
        prot_m[80:176, 80:176] = 255
        edit_m_p = tmp / "outer_mask.png"
        prot_m_p = tmp / "woven_protect_mask.png"
        Image.fromarray(edit_m, mode="L").save(edit_m_p)
        Image.fromarray(prot_m, mode="L").save(prot_m_p)

        # Patch intentionally alters BOTH edges AND interior (simulating AI ruining woven interior!)
        patch_arr = base_v1.copy()
        patch_arr[40:216, 40:216, :3] = [180, 120, 95]
        patch_p = tmp / "ai_patch.png"
        Image.fromarray(patch_arr, mode="RGBA").save(patch_p)

        # P2 Neg: protect-mask covering 100% of edit-mask rejected cleanly (exit 2)
        c_pm_empty, p_pm_empty, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "s01",
            "--edit-mask", str(prot_m_p), "--protect-mask", str(prot_m_p),
            "--summary", "empty after protect", "--issue-id", "ISS_EMPTY",
        ])
        record(
            "P2_PROTECT_MASK",
            "neg",
            "protect_mask_removing_all_editable_pixels_rejected_exit_2",
            c_pm_empty == 2 and "100%" in str(p_pm_empty.get("error", "")),
            f"exit={c_pm_empty}, err={p_pm_empty.get('error')}",
        )

        # P2 Pos: redline-proof + confirm-redline + revise with --protect-mask preserves 100% of woven interior (0 drift!)
        c_rl, p_rl, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "s01",
            "--edit-mask", str(edit_m_p), "--protect-mask", str(prot_m_p),
            "--summary", "fix outer bezel while locking woven backplate", "--issue-id", "ISS_BEZEL",
        ])
        c_cf, _, _ = run_studio([
            "confirm-redline", "--workspace", str(ws), "--shot", "s01",
            "--redline", str(p_rl.get("path", "")), "--issue-id", "ISS_BEZEL",
        ])
        # P1 Neg on revise: mismatched --expected-baseline-sha256 blocked BEFORE revise runs!
        c_rv_stale, p_rv_stale, _ = run_studio([
            "revise", "--workspace", str(ws), "--shot", "s01", "--mode", "B",
            "--edit-mask", str(edit_m_p), "--protect-mask", str(prot_m_p),
            "--patch", str(patch_p), "--issue-id", "ISS_BEZEL",
            "--expected-baseline-sha256", "0" * 64,
        ])
        record(
            "P1_BASELINE_LOCK",
            "neg",
            "revise_blocks_mismatched_expected_baseline_sha256",
            c_rv_stale == 1 and any("BASELINE REGRESSION BLOCKED" in e for e in p_rv_stale.get("errors", [])),
            f"exit={c_rv_stale}, errs={p_rv_stale.get('errors')}",
        )

        c_rv, p_rv, _ = run_studio([
            "revise", "--workspace", str(ws), "--shot", "s01", "--mode", "B",
            "--edit-mask", str(edit_m_p), "--protect-mask", str(prot_m_p),
            "--patch", str(patch_p), "--issue-id", "ISS_BEZEL",
            "--continue-from", str(base_v1_p),
        ])
        out_after_rgba = decode_rgba(ws / "outputs" / "s01.png", apply_exif=False)
        interior_diff = int(np.count_nonzero(np.any(out_after_rgba[80:176, 80:176] != base_v1[80:176, 80:176], axis=2)))
        edge_diff = int(np.count_nonzero(np.any(out_after_rgba[45:70, 45:70] != base_v1[45:70, 45:70], axis=2)))
        record(
            "P2_PROTECT_MASK",
            "pos",
            "protect_mask_locks_woven_interior_zero_drift_while_editing_bezel",
            c_rl == 0 and c_cf == 0 and c_rv == 0 and interior_diff == 0 and edge_diff > 0 and p_rl.get("protected_pixels_excluded", 0) == 96 * 96,
            f"rl={c_rl}, cf={c_cf}, rv={c_rv}, interior_diff={interior_diff}, edge_diff={edge_diff}",
        )

        # P2 Pos: studio zoom-compare auto-resolving workspace versions + optional ref at 400%
        zc_out = tmp / "zoom_400_qa.png"
        c_zc, p_zc, _ = run_studio([
            "zoom-compare", "--workspace", str(ws), "--shot", "s01",
            "--ref", str(ref_p), "--bbox", "40,40,120,120", "--zoom", "4",
            "--out", str(zc_out),
        ])
        record(
            "P2_ZOOM_COMPARE",
            "pos",
            "zoom_compare_renders_400pct_4panel_strip_with_metrics",
            c_zc == 0 and zc_out.is_file() and len(p_zc.get("panels", [])) == 4 and p_zc.get("changed_pixels", 0) > 0 and p_zc.get("mean_delta_e00", 0) > 0,
            f"exit={c_zc}, panels={len(p_zc.get('panels', []))}, changed={p_zc.get('changed_pixels')}, de00={p_zc.get('mean_delta_e00')}",
        )

        # P0 Neg: export refuses to overwrite pre-existing external designer PSD!
        user_dest = tmp / "designer_delivery"
        (user_dest / "01_psd").mkdir(parents=True, exist_ok=True)
        existing_user_psd = user_dest / "01_psd" / "shot_v1.psd"
        orig_user_bytes = b"8BPS_ORIGINAL_DESIGNER_PSD_DO_NOT_OVERWRITE"
        existing_user_psd.write_bytes(orig_user_bytes)
        c_p0_blk, p_p0_blk, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "s01", "--dest", str(user_dest),
        ])
        record(
            "P0_PSD_GUARD",
            "neg",
            "export_blocks_overwriting_existing_external_user_psd",
            c_p0_blk == 1
            and existing_user_psd.read_bytes() == orig_user_bytes
            and any("EXTERNAL USER PSD OVERWRITE FORBIDDEN" in e for e in p_p0_blk.get("errors", [])),
            f"exit={c_p0_blk}, intact={existing_user_psd.read_bytes() == orig_user_bytes}",
        )

        # P0 Pos: export succeeds cleanly with --psd-subdir studio_psd without touching original user PSD
        c_p0_ok, p_p0_ok, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "s01",
            "--dest", str(user_dest), "--psd-subdir", "studio_psd",
        ])
        studio_psd_p = user_dest / "studio_psd" / "shot_v1.psd"
        record(
            "P0_PSD_GUARD",
            "pos",
            "export_with_psd_subdir_preserves_user_psd_and_writes_isolated_psd",
            c_p0_ok == 0 and studio_psd_p.is_file() and existing_user_psd.read_bytes() == orig_user_bytes,
            f"exit={c_p0_ok}, isolated_exists={studio_psd_p.is_file()}, user_intact={existing_user_psd.read_bytes() == orig_user_bytes}",
        )

        # P0 Neg 2: if user hand-edits studio's exported PSD in PS, subsequent export after unlock ALSO blocks overwrite!
        run_studio(["unlock", "--workspace", str(ws), "--shot", "s01", "--reason", "test hand-edited psd protection"])
        hand_edited_bytes = studio_psd_p.read_bytes() + b"HAND_EDIT_IN_PHOTOSHOP"
        studio_psd_p.write_bytes(hand_edited_bytes)
        c_p0_hand, p_p0_hand, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "s01",
            "--dest", str(user_dest), "--psd-subdir", "studio_psd",
        ])
        record(
            "P0_PSD_GUARD",
            "neg",
            "export_blocks_overwriting_user_hand_edited_studio_psd",
            c_p0_hand == 1
            and studio_psd_p.read_bytes() == hand_edited_bytes
            and any("EXTERNAL USER PSD OVERWRITE FORBIDDEN" in e for e in p_p0_hand.get("errors", [])),
            f"exit={c_p0_hand}, hand_edit_intact={studio_psd_p.read_bytes() == hand_edited_bytes}",
        )

        # P0 Neg 3: unowned pre-existing PSD INSIDE workspace is ALSO blocked (no workspace exemption!)
        in_ws_dest = ws / "legacy_export"
        (in_ws_dest / "01_psd").mkdir(parents=True, exist_ok=True)
        in_ws_psd = in_ws_dest / "01_psd" / "shot_v1.psd"
        in_ws_bytes = b"8BPS_UNOWNED_PSD_INSIDE_WORKSPACE"
        in_ws_psd.write_bytes(in_ws_bytes)
        c_p0_ws, p_p0_ws, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "s01", "--dest", str(in_ws_dest),
        ])
        record(
            "P0_PSD_GUARD",
            "neg",
            "export_blocks_unowned_psd_even_inside_workspace",
            c_p0_ws == 1
            and in_ws_psd.read_bytes() == in_ws_bytes
            and any("EXTERNAL USER PSD OVERWRITE FORBIDDEN" in e for e in p_p0_ws.get("errors", [])),
            f"exit={c_p0_ws}, intact={in_ws_psd.read_bytes() == in_ws_bytes}",
        )

        # P2 Neg 2: revise --protect-mask without --edit-mask is rejected (never silently ignored)
        c_pm_no_em, p_pm_no_em, _ = run_studio([
            "revise", "--workspace", str(ws), "--shot", "s01", "--mode", "C",
            "--protect-mask", str(prot_m_p), "--issue-id", "ISS_NO_EM",
        ])
        record(
            "P2_PROTECT_MASK",
            "neg",
            "revise_protect_mask_without_edit_mask_rejected_exit_2",
            c_pm_no_em == 2 and "requires a valid --edit-mask" in str(p_pm_no_em.get("error", "")),
            f"exit={c_pm_no_em}, err={p_pm_no_em.get('error')}",
        )

        # P2 Pos 2: larger actual feather_px=6.0 still preserves exact 0-pixel drift inside protect-mask!
        ws_f6 = tmp / "ws_f6"
        assert run_studio(["quick-init", "--workspace", str(ws_f6), "--shot", "sf6", "--png", str(base_v1_p), "--refs", str(ref_p)])[0] == 0
        c_rl6, p_rl6, _ = run_studio([
            "redline-proof", "--workspace", str(ws_f6), "--shot", "sf6",
            "--edit-mask", str(edit_m_p), "--protect-mask", str(prot_m_p), "--feather-px", "6.0",
            "--summary", "large feather protect test", "--issue-id", "ISS_F6",
        ])
        assert c_rl6 == 0
        assert run_studio(["confirm-redline", "--workspace", str(ws_f6), "--shot", "sf6", "--redline", str(p_rl6["path"]), "--issue-id", "ISS_F6"])[0] == 0
        req_f6 = {
            "shot_id": "sf6", "mode": "B", "issue_id": "ISS_F6",
            "feather_px": 0.0,  # unused top-level field MUST NOT shrink guard below card_overrides.feather_px=6.0!
            "edit_mask_path": str(edit_m_p), "protect_mask_path": str(prot_m_p),
            "card_overrides": {"local_l2_patch_path": str(patch_p), "feather_px": 6.0},
        }
        req_f6_p = tmp / "req_f6.json"
        req_f6_p.write_text(json.dumps(req_f6), encoding="utf-8")
        c_rv6, _, _ = run_studio(["revise", "--workspace", str(ws_f6), "--request", str(req_f6_p)])
        out_f6_rgba = decode_rgba(ws_f6 / "outputs" / "sf6.png", apply_exif=False)
        f6_interior_diff = int(np.count_nonzero(np.any(out_f6_rgba[80:176, 80:176] != base_v1[80:176, 80:176], axis=2)))
        record(
            "P2_PROTECT_MASK",
            "pos",
            "protect_mask_guards_actual_large_feather_6px_ignoring_top_level_conflict",
            c_rv6 == 0 and f6_interior_diff == 0,
            f"rv6={c_rv6}, f6_interior_diff={f6_interior_diff}",
        )

        # P2 Neg 3: zoom-compare --out cannot pollute 过程图/ inside workspace
        c_zc_blk, p_zc_blk, _ = run_studio([
            "zoom-compare", "--workspace", str(ws), "--shot", "s01",
            "--bbox", "40,40,120,120", "--out", str(ws / "过程图" / "bad_zoom.png"),
        ])
        record(
            "P2_ZOOM_COMPARE",
            "neg",
            "zoom_compare_blocks_writing_into_protected_process_dir",
            c_zc_blk == 1 and not (ws / "过程图" / "bad_zoom.png").exists(),
            f"exit={c_zc_blk}, errs={p_zc_blk.get('errors')}",
        )

        # P2 Neg 4: zoom-compare without --workspace blocks overwriting input or existing file
        c_zc_ow, p_zc_ow, _ = run_studio([
            "zoom-compare", "--before", str(base_v1_p), "--after", str(ws / "outputs" / "s01.png"),
            "--bbox", "40,40,120,120", "--out", str(base_v1_p),
        ])
        existing_other = tmp / "existing_keep.png"
        existing_other.write_bytes(b"KEEP_EXISTING_FILE")
        c_zc_ex, p_zc_ex, _ = run_studio([
            "zoom-compare", "--before", str(base_v1_p), "--after", str(ws / "outputs" / "s01.png"),
            "--bbox", "40,40,120,120", "--out", str(existing_other),
        ])
        record(
            "P2_ZOOM_COMPARE",
            "neg",
            "zoom_compare_without_workspace_blocks_overwriting_input_or_existing_file",
            c_zc_ow == 1 and c_zc_ex == 1 and existing_other.read_bytes() == b"KEEP_EXISTING_FILE",
            f"ow={c_zc_ow}, ex={c_zc_ex}, intact={existing_other.read_bytes() == b'KEEP_EXISTING_FILE'}",
        )

    studio_cfg = load_studio_config(SKILL_ROOT)
    gate_hash, locked_mat = compute_gate_config_sha256(studio_cfg, SKILL_ROOT)
    summary = {
        "suite": "v1.0.3_p0_p1_p2_upgrades",
        "version": str(studio_cfg.get("version", "1.0.3")),
        "generated_at": utc_now_iso(),
        "gate_config_sha256": gate_hash,
        "scripts_hashed_count": len(locked_mat["script_sha256s"]),
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
    }
    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    out_p = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    rep = run_all_checks(out_p)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    sys.exit(0 if rep["failed_checks"] == 0 else 1)
