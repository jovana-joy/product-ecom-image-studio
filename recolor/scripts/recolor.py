#!/usr/bin/env python3
"""
recolor.py — Unified CLI for Product Precision Recolor (v2.0.0)

Core 8 commands:
  init | triage | render | verify | approve | batch | export | handoff-psd
Utility commands:
  doctor | status

Exit codes:
  0 = PASS / completed
  1 = Hard gate block (banned pattern, draft signoff/export, unapproved batch, PSD overwrite)
  2 = Invalid input / missing required file or argument
  3 = HOLD (unsupported material like specular metal, draft without --experimental,
            2-round cross-engine stop-loss -> PS handoff, or transient network circuit-breaker)
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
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
        return True
    except OSError:
        return False


def _ensure_recolor_python() -> None:
    if os.environ.get("_RECOLOR_REEXEC") == "1":
        return
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        import psd_tools  # noqa: F401
        import yaml  # noqa: F401
        return
    except ImportError:
        pass

    candidates: list[str] = []
    for env_key in ("RECOLOR_PYTHON", "STUDIO_PYTHON"):
        if os.environ.get(env_key):
            candidates.append(os.environ[env_key])
    candidates.append(str(Path.home() / ".local" / "share" / "product-ecom-image-studio" / "venv" / "bin" / "python3"))
    candidates.extend(sorted(glob.glob("/tmp/*-build/venv/bin/python3")))

    for cand in candidates:
        if _is_safe_executable(cand):
            env = dict(os.environ)
            env["_RECOLOR_REEXEC"] = "1"
            os.execve(cand, [cand, *sys.argv], env)


_ensure_recolor_python()

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core.mask_ops import (  # noqa: E402
    build_color_guided_soft_mask,
    load_or_empty_mask,
    parse_boxes_spec,
    parse_polygon_spec,
    rasterize_exclude_ellipses,
    rasterize_polygons,
    render_mask_proof,
)
from core.psd_handoff import write_5layer_handoff_psd  # noqa: E402
from core.quality import evaluate_recolor, make_contact_sheet, make_zoom_compare  # noqa: E402
from core.router import triage_route  # noqa: E402
from core.state import (  # noqa: E402
    EXIT_GATE_BLOCK,
    EXIT_HOLD,
    EXIT_INVALID_INPUT,
    EXIT_OK,
    VENDOR_LOCK_PATH,
    RecolorWorkspace,
    decode_rgb,
    file_sha256,
    load_config,
    save_png,
)
from core.text_recolor import recolor_same_color_text  # noqa: E402
from vendor.color_lab import verify_sharma_2005_vectors  # noqa: E402


def _print_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config()
    checks: dict[str, Any] = {
        "python": sys.executable,
        "version": cfg.get("version"),
        "sips": shutil.which("sips"),
        "swift_vision_ocr": shutil.which("swift"),
    }
    ok = True

    # 1. Verify vendor SHA-256 lock
    vendor_status: dict[str, Any] = {}
    if VENDOR_LOCK_PATH.exists():
        lock = json.loads(VENDOR_LOCK_PATH.read_text(encoding="utf-8"))
        for fname, meta in lock.get("files", {}).items():
            fp = SCRIPT_DIR / "vendor" / fname
            actual = file_sha256(fp) if fp.exists() else None
            match = actual == meta.get("sha256")
            vendor_status[fname] = {"match": match, "source": meta.get("source_skill")}
            if not match:
                ok = False
    else:
        ok = False
        vendor_status["error"] = "VENDOR_LOCK.json missing"
    checks["vendor_lock"] = vendor_status

    # 2. Verify Sharma 2005 34 Delta E 2000 vectors
    sharma_ok, max_err = verify_sharma_2005_vectors()
    checks["sharma_2005_de00"] = {"passed": sharma_ok, "max_abs_err": round(float(max_err), 6)}
    if not sharma_ok:
        ok = False

    _print_json({"status": "PASS" if ok else "FAIL", "checks": checks})
    return EXIT_OK if ok else EXIT_GATE_BLOCK


def cmd_init(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    try:
        job = ws.register_shot(
            shot_id=args.shot,
            orig_path=Path(args.orig),
            ref_path=Path(args.ref),
            target_color=args.target_color,
            material=args.material,
            occlusion=args.occlusion,
            view=args.view,
            continue_from=Path(args.continue_from) if args.continue_from else None,
            customer_filename=args.customer_filename,
        )
    except (FileNotFoundError, ValueError) as exc:
        _print_json({"status": "ERROR", "error": str(exc)})
        return EXIT_INVALID_INPUT

    _print_json({"status": "OK", "job_path": str(ws.job_path(args.shot)), "job": job})
    return EXIT_OK


def cmd_triage(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    try:
        job = ws.load_job(args.shot)
    except (FileNotFoundError, ValueError) as exc:
        _print_json({"status": "ERROR", "error": str(exc)})
        return EXIT_INVALID_INPUT

    scene = job["scene"]
    plan_flags = {
        "inner_shell_patch_stitching": bool(args.ban_test_inner_stitch),
        "ai_full_image_direct_delivery": bool(args.ban_test_ai_direct),
        "register_patch_on_product_mask": bool(args.ban_test_register_on_product),
        "lens_circle_punch_exclude": bool(args.ban_test_lens_punch),
    }
    decision = triage_route(
        material=scene["material"],
        occlusion=scene["occlusion"],
        view=scene["view"],
        experimental=bool(args.experimental),
        force_engine=args.engine,
        plan_flags=plan_flags,
    )
    job["route"] = decision.to_dict()

    # Build or import persistent soft-alpha masks
    w, h = job["size"]
    size = (w, h)
    masks_cfg = job["masks"]
    orig_rgb = decode_rgb(Path(job["base_path"]))

    if args.product_mask:
        pm = load_or_empty_mask(Path(args.product_mask), size)
        save_png(pm, Path(masks_cfg["product"]))
    elif args.hull:
        polys = parse_polygon_spec(args.hull)
        job["instances"][0]["hull_polys"] = polys
        pm = rasterize_polygons(size, polys, feather=float(args.feather))
        if args.seed_rgb:
            seed = tuple(float(v) for v in args.seed_rgb.split(","))
            pm = build_color_guided_soft_mask(orig_rgb, pm, seed_rgb=seed)
        save_png(pm, Path(masks_cfg["product"]))
    elif not Path(masks_cfg["product"]).exists():
        # Default full-frame soft mask if none given yet (e.g. for pure macro E2 or E4 guided filter)
        save_png(np.full((h, w), 255, dtype=np.uint8), Path(masks_cfg["product"]))

    if args.interior:
        ipolys = parse_polygon_spec(args.interior)
        job["instances"][0]["interior_polys"] = ipolys
        save_png(rasterize_polygons(size, ipolys, feather=float(args.feather)), Path(masks_cfg["backplate"]))

    if args.text_mask:
        save_png(load_or_empty_mask(Path(args.text_mask), size), Path(masks_cfg["text"]))
    elif args.text_hull:
        tpolys = parse_polygon_spec(args.text_hull)
        job["instances"][0]["text_polys"] = tpolys
        save_png(rasterize_polygons(size, tpolys, feather=1.0), Path(masks_cfg["text"]))

    if args.avoid_mask:
        save_png(load_or_empty_mask(Path(args.avoid_mask), size), Path(masks_cfg["avoid"]))
    elif args.exclude:
        eboxes = parse_boxes_spec(args.exclude)
        job["instances"][0]["exclude_boxes"] = eboxes
        save_png(rasterize_exclude_ellipses(size, eboxes, feather=1.5), Path(masks_cfg["avoid"]))

    ws.save_job(args.shot, job)

    # Render lightweight mask proof overlay
    pm = load_or_empty_mask(Path(masks_cfg["product"]), size)
    tm = load_or_empty_mask(Path(masks_cfg["text"]), size)
    am = load_or_empty_mask(Path(masks_cfg["avoid"]), size)
    proof_path = ws.proof_dir / f"{args.shot}_mask_proof.png"
    render_mask_proof(Path(job["base_path"]), pm, tm, am, proof_path)

    _print_json(
        {
            "status": "OK" if decision.exit_code == EXIT_OK else ("HOLD" if decision.exit_code == EXIT_HOLD else "BLOCKED"),
            "shot_id": args.shot,
            "route": decision.to_dict(),
            "mask_proof": str(proof_path),
            "masks": masks_cfg,
        }
    )
    return decision.exit_code


def _load_engine_module(module_name: str):
    return importlib.import_module(module_name)


def _run_single_shot(
    ws: RecolorWorkspace,
    shot_id: str,
    issue_key: str,
    experimental: bool,
    force_engine: str | None,
    ai_candidate: str | None,
    real_texture: str | None,
    params_json: str | None,
    transient_error: bool,
    force_fail_test: bool = False,
) -> tuple[int, dict[str, Any]]:
    job = ws.load_job(shot_id)
    scene = job["scene"]
    decision = triage_route(
        material=scene["material"],
        occlusion=scene["occlusion"],
        view=scene["view"],
        experimental=experimental,
        force_engine=force_engine or (job.get("route") or {}).get("engine_id"),
    )
    if decision.exit_code != EXIT_OK:
        return decision.exit_code, {"status": "BLOCKED" if decision.exit_code == EXIT_GATE_BLOCK else "HOLD", "route": decision.to_dict()}

    # Cross-engine 2-round stop-loss check BEFORE running
    blocked, cur_rounds, max_rounds = ws.check_stop_loss_before_run(shot_id, issue_key)
    if blocked and not transient_error:
        psd_out = ws.handoff_dir / f"{shot_id}_{issue_key}_handoff.psd"
        ws.guard_external_psd_overwrite(psd_out)
        w, h = job["size"]
        pm = load_or_empty_mask(Path(job["masks"]["product"]), (w, h))
        tm = load_or_empty_mask(Path(job["masks"]["text"]), (w, h))
        state = ws.load_state()
        latest_cand = state["shots"][shot_id].get("latest_candidate")
        psd_info = write_5layer_handoff_psd(
            orig_path=Path(job["orig_path"]),
            cand_path=Path(latest_cand) if latest_cand else None,
            product_mask=pm,
            text_mask=tm,
            out_psd=psd_out,
            sips_max_diff=float(ws.cfg.get("gates", {}).get("psd", {}).get("sips_readback_max_diff", 2.0)),
        )
        ws.record_exported_psd(psd_out)
        return EXIT_HOLD, {
            "status": "HOLD_STOP_LOSS",
            "reason": f"Cross-engine round limit reached ({cur_rounds}/{max_rounds}) for issue '{issue_key}'. Exported 5-layer RLE PSD for Photoshop handoff.",
            "psd_handoff": psd_info,
        }

    if transient_error:
        rec = ws.record_round(
            shot_id=shot_id,
            issue_key=issue_key,
            engine_id=decision.engine_id or "UNKNOWN",
            out_path=Path(job["base_path"]),
            is_draft=(decision.status == "draft"),
            passed=False,
            transient_error=True,
            note="Transient AI/network error; round counter not incremented.",
        )
        return EXIT_HOLD, {"status": "HOLD_TRANSIENT", "round_info": rec}

    is_draft = decision.status == "draft"
    sd = ws.shot_dir(shot_id)
    out_dir = ws.draft_dir if is_draft else (sd / "rounds")
    out_dir.mkdir(parents=True, exist_ok=True)
    round_idx = cur_rounds + 1
    out_path = out_dir / f"{shot_id}_r{round_idx}_{decision.engine_id}.png"
    ws.backup_if_exists(out_path, tag=f"pre_r{round_idx}")

    w, h = job["size"]
    size = (w, h)
    pm = load_or_empty_mask(Path(job["masks"]["product"]), size)
    bm = load_or_empty_mask(Path(job["masks"]["backplate"]), size)
    tm = load_or_empty_mask(Path(job["masks"]["text"]), size)
    am = load_or_empty_mask(Path(job["masks"]["avoid"]), size)

    params: dict[str, Any] = dict(job.get("engine_params") or {})
    assets = dict(job.get("assets") or {})
    if params_json:
        params.update(json.loads(params_json))
    if ai_candidate:
        assets["ai_candidate_path"] = str(Path(ai_candidate).resolve())
    if real_texture:
        assets["real_texture_path"] = str(Path(real_texture).resolve())

    # Persist shot assets and engine params into job.yaml so batch can reuse them cleanly
    job["assets"] = assets
    job["engine_params"] = params
    ws.save_job(shot_id, job)

    if assets.get("ai_candidate_path"):
        params["ai_candidate_path"] = assets["ai_candidate_path"]
    if assets.get("real_texture_path"):
        params["real_texture_path"] = assets["real_texture_path"]

    # Upfront required-asset validation (never silently fall back to wrong source)
    if decision.requires_ai_candidate and not (params.get("ai_candidate_path") and Path(params["ai_candidate_path"]).exists()):
        raise FileNotFoundError(
            f"Engine {decision.engine_id} requires --ai-candidate <path> (missing or not found in job.yaml assets)."
        )
    if decision.requires_real_texture and not (params.get("real_texture_path") and Path(params["real_texture_path"]).exists()):
        raise FileNotFoundError(
            f"Engine {decision.engine_id} requires --real-texture <path> (missing or not found in job.yaml assets)."
        )

    mod = _load_engine_module(decision.module)  # type: ignore[arg-type]
    engine_meta = mod.run_engine(
        orig_path=Path(job["base_path"]),
        ref_path=Path(job["ref_path"]),
        out_path=out_path,
        product_mask=pm,
        backplate_mask=bm if np.any(bm > 0) else None,
        avoid_mask=am if np.any(am > 0) else None,
        params=params,
        experimental=experimental,
    )

    # Deterministic same-color text contrast loop if text_mask is non-empty
    text_report: dict[str, Any] = {"applied": False}
    if np.any(tm > 8):
        orig_rgb = decode_rgb(Path(job["base_path"]))
        cur_rgb = decode_rgb(out_path)
        ref_rgb = decode_rgb(Path(job["ref_path"]))
        roi_p = pm > 128
        src_col = tuple(int(v) for v in orig_rgb[roi_p].mean(axis=0)) if np.any(roi_p) else (200, 100, 40)
        tgt_col = tuple(int(v) for v in ref_rgb.reshape(-1, 3).mean(axis=0))
        updated_rgb, text_report = recolor_same_color_text(
            orig_rgb=orig_rgb,
            current_rgb=cur_rgb,
            text_mask=tm,
            src_color_rgb=src_col,
            target_color_rgb=tgt_col,
            cfg_text=ws.cfg.get("gates", {}).get("text_contrast", {}),
        )
        save_png(updated_rgb, out_path)

    # Run immediate quality verification
    ver = evaluate_recolor(
        orig_path=Path(job["orig_path"]),
        out_path=out_path,
        ref_path=Path(job["ref_path"]),
        product_mask=pm,
        text_mask=tm if np.any(tm > 8) else None,
        calibrated_gates=decision.calibrated_gates,
        cfg=ws.cfg,
        material=scene["material"],
    )
    if force_fail_test:
        ver["passed"] = False
        ver["blocking_failures"].append("simulated_quality_failure")

    rec = ws.record_round(
        shot_id=shot_id,
        issue_key=issue_key,
        engine_id=decision.engine_id or "UNKNOWN",
        out_path=out_path,
        is_draft=is_draft,
        passed=bool(ver["passed"]),
        note=f"engine={decision.engine_id}",
    )

    result: dict[str, Any] = {
        "status": "DRAFT_ONLY" if is_draft else ("PASS" if ver["passed"] else ("HOLD_STOP_LOSS" if rec["stop_loss"] else "NEEDS_FIX")),
        "shot_id": shot_id,
        "out_path": str(out_path),
        "route": decision.to_dict(),
        "engine_meta": engine_meta,
        "text_recolor": text_report,
        "verification": ver,
        "round_info": rec,
    }

    if rec["stop_loss"] and not is_draft:
        psd_out = ws.handoff_dir / f"{shot_id}_{issue_key}_handoff.psd"
        ws.guard_external_psd_overwrite(psd_out)
        psd_info = write_5layer_handoff_psd(
            orig_path=Path(job["orig_path"]),
            cand_path=out_path,
            product_mask=pm,
            text_mask=tm,
            out_psd=psd_out,
            sips_max_diff=float(ws.cfg.get("gates", {}).get("psd", {}).get("sips_readback_max_diff", 2.0)),
        )
        ws.record_exported_psd(psd_out)
        result["psd_handoff"] = psd_info
        return EXIT_HOLD, result

    return (EXIT_OK if ver["passed"] or is_draft else EXIT_GATE_BLOCK), result


def cmd_render(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    try:
        code, res = _run_single_shot(
            ws=ws,
            shot_id=args.shot,
            issue_key=args.issue_key,
            experimental=bool(args.experimental),
            force_engine=args.engine,
            ai_candidate=args.ai_candidate,
            real_texture=args.real_texture,
            params_json=args.params_json,
            transient_error=bool(args.transient_error),
            force_fail_test=bool(args.simulate_fail),
        )
    except (FileNotFoundError, PermissionError, RuntimeError) as exc:
        _print_json({"status": "ERROR", "error": str(exc)})
        return EXIT_GATE_BLOCK if isinstance(exc, PermissionError) else EXIT_INVALID_INPUT

    _print_json(res)
    return code


def cmd_verify(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    job = ws.load_job(args.shot)
    state = ws.load_state()
    rec = state["shots"][args.shot]
    out_p = Path(args.image) if args.image else Path(rec.get("latest_candidate") or "")
    if not out_p.exists():
        _print_json({"status": "ERROR", "error": "No candidate image found to verify."})
        return EXIT_INVALID_INPUT

    w, h = job["size"]
    pm = load_or_empty_mask(Path(job["masks"]["product"]), (w, h))
    tm = load_or_empty_mask(Path(job["masks"]["text"]), (w, h))
    route = job.get("route") or {}
    ver = evaluate_recolor(
        orig_path=Path(job["orig_path"]),
        out_path=out_p,
        ref_path=Path(job["ref_path"]),
        product_mask=pm,
        text_mask=tm if np.any(tm > 8) else None,
        calibrated_gates=route.get("calibrated_gates", ["outside_mean"]),
        cfg=ws.cfg,
        material=job["scene"]["material"],
    )
    ws.record_verify_result(args.shot, out_p, bool(ver["passed"]))

    zoom_out = None
    if args.zoom_box:
        bx = tuple(int(v) for v in args.zoom_box.split(","))
        z_path = ws.proof_dir / f"{args.shot}_zoom_{args.zoom}x.png"
        make_zoom_compare(
            orig_path=Path(job["orig_path"]),
            out_path=out_p,
            bbox=bx,  # type: ignore[arg-type]
            save_path=z_path,
            ref_path=Path(job["ref_path"]),
            zoom=int(args.zoom),
        )
        zoom_out = str(z_path)

    _print_json({"status": "PASS" if ver["passed"] else "FAIL", "shot_id": args.shot, "verification": ver, "zoom_compare": zoom_out})
    return EXIT_OK if ver["passed"] else EXIT_GATE_BLOCK


def cmd_approve(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    state = ws.load_state()
    rec = state["shots"].get(args.shot)
    if not rec:
        _print_json({"status": "ERROR", "error": f"Shot '{args.shot}' not found."})
        return EXIT_INVALID_INPUT
    try:
        entry = ws.approve_pilot(
            shot_id=args.shot,
            engine_id=rec.get("latest_engine") or "E1",
            note=args.note or "",
        )
    except PermissionError as exc:
        _print_json({"status": "BLOCKED", "error": str(exc)})
        return EXIT_GATE_BLOCK
    except (FileNotFoundError, ValueError) as exc:
        _print_json({"status": "ERROR", "error": str(exc)})
        return EXIT_INVALID_INPUT

    _print_json({"status": "APPROVED", "lock_entry": entry})
    return EXIT_OK


def cmd_batch(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    shots = [s.strip() for s in args.shots.split(",") if s.strip()]
    if not shots:
        _print_json({"status": "ERROR", "error": "No shots specified for batch."})
        return EXIT_INVALID_INPUT

    results: list[dict[str, Any]] = []
    sheet_items: list[dict[str, Any]] = []
    overall_code = EXIT_OK

    for sid in shots:
        job = ws.load_job(sid)
        scene = job["scene"]
        decision = triage_route(scene["material"], scene["occlusion"], scene["view"], experimental=False)
        if decision.exit_code != EXIT_OK:
            results.append({"shot_id": sid, "status": "BLOCKED_OR_HOLD", "reason": decision.reason})
            overall_code = max(overall_code, decision.exit_code)
            continue

        # Enforce scene-bound pilot approval BEFORE batch execution
        ap = ws.find_matching_approval(job["target_color"], decision.engine_id or "", scene)
        if not ap:
            results.append(
                {
                    "shot_id": sid,
                    "status": "BLOCKED_NO_SCENE_APPROVAL",
                    "reason": (
                        f"No approved pilot matching (target_color={job['target_color']}, "
                        f"engine={decision.engine_id}, scene={ws.scene_signature(scene)}). "
                        "Approval of a planar shot never unlocks handheld/other scenes."
                    ),
                }
            )
            overall_code = EXIT_GATE_BLOCK
            continue

        try:
            code, res = _run_single_shot(
                ws=ws,
                shot_id=sid,
                issue_key="batch",
                experimental=False,
                force_engine=decision.engine_id,
                ai_candidate=None,
                real_texture=None,
                params_json=None,
                transient_error=False,
            )
        except FileNotFoundError as exc:
            results.append({"shot_id": sid, "status": "MISSING_REQUIRED_ASSET", "error": str(exc)})
            overall_code = EXIT_INVALID_INPUT
            continue
        results.append(res)
        if code != EXIT_OK:
            overall_code = max(overall_code, code)
        if res.get("out_path") and Path(res["out_path"]).exists():
            sheet_items.append(
                {
                    "shot_id": sid,
                    "image_path": res["out_path"],
                    "status": res["status"],
                    "target_color": job["target_color"],
                    "mean_l": res.get("verification", {}).get("metrics", {}).get("out_mean_l"),
                }
            )

    cs_info = None
    if sheet_items:
        cs_path = ws.proof_dir / "batch_contact_sheet.png"
        cs_info = make_contact_sheet(
            sheet_items,
            save_path=cs_path,
            cols=int(ws.cfg.get("proof", {}).get("contact_sheet_cols", 4)),
            thumb_px=int(ws.cfg.get("proof", {}).get("contact_sheet_thumb_px", 360)),
            l_spread_warn=float(ws.cfg.get("gates", {}).get("report_only", {}).get("same_sku_l_spread_warn", 6.0)),
        )

    _print_json({"status": "OK" if overall_code == EXIT_OK else "BLOCKED", "results": results, "contact_sheet": cs_info})
    return overall_code


def cmd_export(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    state = ws.load_state()
    shots = [s.strip() for s in args.shots.split(",") if s.strip()] if args.shots else list(state["shots"].keys())
    dest_dir = Path(args.dest).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    exported: list[dict[str, Any]] = []
    sheet_items: list[dict[str, Any]] = []

    for sid in shots:
        try:
            rec, cand_p, _ = ws.validate_candidate_for_release(sid, action="export")
        except PermissionError as exc:
            _print_json({"status": "BLOCKED", "error": str(exc)})
            return EXIT_GATE_BLOCK
        except (KeyError, FileNotFoundError) as exc:
            _print_json({"status": "ERROR", "error": str(exc)})
            return EXIT_INVALID_INPUT

        out_name = rec["customer_filename"]
        if Path(out_name).name != out_name or out_name in {".", ".."}:
            _print_json({"status": "BLOCKED", "error": f"GATE_BLOCK: Invalid customer_filename '{out_name}'."})
            return EXIT_GATE_BLOCK

        dest_file = (dest_dir / out_name).resolve()
        if dest_file.parent != dest_dir:
            _print_json({"status": "BLOCKED", "error": f"GATE_BLOCK: Export path escapes dest_dir: {dest_file}"})
            return EXIT_GATE_BLOCK
        if dest_file.suffix.lower() == ".psd":
            _print_json(
                {
                    "status": "BLOCKED",
                    "error": (
                        f"GATE_BLOCK: export only writes flat raster deliverables, never .psd ({dest_file}). "
                        "Use handoff-psd with external PSD overwrite protection."
                    ),
                }
            )
            return EXIT_GATE_BLOCK

        ws.backup_if_exists(dest_file, tag="pre_export")
        shutil.copy2(cand_p, dest_file)
        exported.append({"shot_id": sid, "dest": str(dest_file), "sha256": file_sha256(dest_file)})
        sheet_items.append(
            {
                "shot_id": sid,
                "image_path": str(dest_file),
                "status": rec.get("status", "CANDIDATE_READY"),
                "target_color": rec.get("target_color", ""),
            }
        )

    cs_info = None
    if sheet_items and args.contact_sheet:
        cs_info = make_contact_sheet(sheet_items, save_path=ws.proof_dir / "export_contact_sheet.png")

    _print_json({"status": "EXPORTED", "exported": exported, "contact_sheet": cs_info})
    return EXIT_OK


def cmd_handoff_psd(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    job = ws.load_job(args.shot)
    state = ws.load_state()
    rec = state["shots"][args.shot]

    if args.out:
        out_psd = Path(args.out).resolve()
    else:
        sub = ws.handoff_dir / args.psd_subdir if args.psd_subdir else ws.handoff_dir
        out_psd = sub / f"{Path(job['customer_filename']).stem}_handoff.psd"

    try:
        ws.guard_external_psd_overwrite(out_psd)
    except PermissionError as exc:
        _print_json({"status": "BLOCKED", "error": str(exc)})
        return EXIT_GATE_BLOCK

    ws.backup_if_exists(out_psd, tag="pre_psd")
    w, h = job["size"]
    pm = load_or_empty_mask(Path(job["masks"]["product"]), (w, h))
    tm = load_or_empty_mask(Path(job["masks"]["text"]), (w, h))
    cand = args.candidate or rec.get("latest_candidate")

    info = write_5layer_handoff_psd(
        orig_path=Path(job["orig_path"]),
        cand_path=Path(cand) if cand else None,
        product_mask=pm,
        text_mask=tm,
        out_psd=out_psd,
        sips_max_diff=float(ws.cfg.get("gates", {}).get("psd", {}).get("sips_readback_max_diff", 2.0)),
    )
    ws.record_exported_psd(out_psd)
    _print_json({"status": "HANDOFF_READY", "psd": info})
    return EXIT_OK


def cmd_status(args: argparse.Namespace) -> int:
    ws = RecolorWorkspace(Path(args.workspace))
    _print_json({"state": ws.load_state(), "locks": ws.load_locks()})
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="recolor.py", description="Product Precision Recolor v2.0.0 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Check runtime deps, vendor SHA-256 lock, Sharma 2005 ΔE00 vectors, sips & swift OCR")

    p_init = sub.add_parser("init", help="Register shot, original, reference, scene attributes, and lock customer filename")
    p_init.add_argument("--workspace", required=True)
    p_init.add_argument("--shot", required=True)
    p_init.add_argument("--orig", required=True)
    p_init.add_argument("--ref", required=True)
    p_init.add_argument("--target-color", required=True)
    p_init.add_argument("--material", default="solid_tpu")
    p_init.add_argument("--occlusion", default="none")
    p_init.add_argument("--view", default="front_back")
    p_init.add_argument("--continue-from")
    p_init.add_argument("--customer-filename")

    p_tr = sub.add_parser("triage", help="Route material/occlusion/view to engine, build/import soft masks & proof")
    p_tr.add_argument("--workspace", required=True)
    p_tr.add_argument("--shot", required=True)
    p_tr.add_argument("--engine")
    p_tr.add_argument("--experimental", action="store_true")
    p_tr.add_argument("--hull", default="")
    p_tr.add_argument("--interior", default="")
    p_tr.add_argument("--text-hull", default="")
    p_tr.add_argument("--exclude", default="")
    p_tr.add_argument("--seed-rgb", default="")
    p_tr.add_argument("--feather", type=float, default=2.0)
    p_tr.add_argument("--product-mask")
    p_tr.add_argument("--text-mask")
    p_tr.add_argument("--avoid-mask")
    p_tr.add_argument("--ban-test-inner-stitch", action="store_true")
    p_tr.add_argument("--ban-test-ai-direct", action="store_true")
    p_tr.add_argument("--ban-test-register-on-product", action="store_true")
    p_tr.add_argument("--ban-test-lens-punch", action="store_true")

    p_rd = sub.add_parser("render", help="Run routed engine with cross-engine 2-round stop-loss & text contrast loop")
    p_rd.add_argument("--workspace", required=True)
    p_rd.add_argument("--shot", required=True)
    p_rd.add_argument("--issue-key", default="main")
    p_rd.add_argument("--engine")
    p_rd.add_argument("--experimental", action="store_true")
    p_rd.add_argument("--ai-candidate")
    p_rd.add_argument("--real-texture")
    p_rd.add_argument("--params-json")
    p_rd.add_argument("--transient-error", action="store_true")
    p_rd.add_argument("--simulate-fail", action="store_true")

    p_vf = sub.add_parser("verify", help="Run material-aware verification and optional 200%/400% zoom compare")
    p_vf.add_argument("--workspace", required=True)
    p_vf.add_argument("--shot", required=True)
    p_vf.add_argument("--image")
    p_vf.add_argument("--zoom-box", help="x0,y0,x1,y1")
    p_vf.add_argument("--zoom", type=int, default=2)

    p_ap = sub.add_parser("approve", help="Approve pilot bound to hash + target_color + engine + scene (blocks draft)")
    p_ap.add_argument("--workspace", required=True)
    p_ap.add_argument("--shot", required=True)
    p_ap.add_argument("--note", default="")

    p_bt = sub.add_parser("batch", help="Run batch shots gated by matching scene-bound approval + contact sheet")
    p_bt.add_argument("--workspace", required=True)
    p_bt.add_argument("--shots", required=True, help="Comma-separated shot IDs")

    p_ex = sub.add_parser("export", help="Export verified non-draft outputs with locked customer filenames & backup")
    p_ex.add_argument("--workspace", required=True)
    p_ex.add_argument("--dest", required=True)
    p_ex.add_argument("--shots", default="")
    p_ex.add_argument("--contact-sheet", action="store_true")

    p_ps = sub.add_parser("handoff-psd", help="Export 5-layer Photoshop 2026 RLE PSD with sips readback & overwrite guard")
    p_ps.add_argument("--workspace", required=True)
    p_ps.add_argument("--shot", required=True)
    p_ps.add_argument("--candidate")
    p_ps.add_argument("--out")
    p_ps.add_argument("--psd-subdir")

    p_st = sub.add_parser("status", help="Show workspace state and approval locks")
    p_st.add_argument("--workspace", required=True)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "init": cmd_init,
        "triage": cmd_triage,
        "render": cmd_render,
        "verify": cmd_verify,
        "approve": cmd_approve,
        "batch": cmd_batch,
        "export": cmd_export,
        "handoff-psd": cmd_handoff_psd,
        "status": cmd_status,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
