#!/usr/bin/env python3
"""
End-to-end regression & gate verification suite for product-precision-recolor v2.0.0.
Runs completely inside a temporary directory (never touches user project files).
Covers:
  1. doctor (vendor SHA-256 lock + Sharma 2005 34 ΔE00 vectors + sips/swift)
  2. E1 solid/translucent + same-color dark-bg text contrast loop + legacy recolor_fine wrapper
  3. E2 multitone fabric macro continuous Lab + OCR lock (including real-image smoke test if available)
  4. E3 planar fabric whole-sheet texture inlay (marked texture_replacement)
  5. E4 pure-numpy guided filter frequency separation (complex occlusion edge snapping)
  6. E5 draft isolation: default HOLD (exit 3), --experimental -> 草稿/, approve & export BLOCKED (exit 1)
  7. Unsupported specular metal -> immediate HOLD (exit 3)
  8. Banned pattern (inner-shell stitching) -> immediate BLOCK (exit 1)
  9. Scene-bound approval isolation: planar approval MUST NOT unlock handheld batch (exit 1)
 10. Cross-engine 2-round stop-loss: failing R1 (E1) + failing R2 (E2) -> HOLD (exit 3) + 5-layer RLE PSD + sips readback
 11. External PSD overwrite hard-block (exit 1)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import os
from PIL import Image, ImageDraw

SKILL_ROOT = Path(__file__).resolve().parents[1]
CLI = SKILL_ROOT / "scripts" / "recolor.py"
REAL_BLUE_DIR = Path(os.environ.get("RECOLOR_REAL_FIXTURE_DIR", "__nonexistent_optional_fixture__"))


def run_cli(*args: str) -> tuple[int, dict]:
    proc = subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True, check=False)
    out = proc.stdout.strip()
    try:
        data = json.loads(out) if out else {}
    except json.JSONDecodeError:
        data = {"raw_stdout": out, "raw_stderr": proc.stderr.strip()}
    return proc.returncode, data


def make_synthetic_assets(td: Path) -> dict[str, Path]:
    # 1. Orange product on dark background with same-color orange title text
    orig = Image.new("RGB", (320, 320), (30, 32, 38))
    d = ImageDraw.Draw(orig)
    d.rectangle([80, 90, 240, 270], fill=(225, 115, 45))  # orange product
    d.ellipse([110, 110, 140, 140], fill=(20, 20, 22))    # dark lens (protected)
    d.rectangle([80, 25, 240, 60], fill=(225, 115, 45))   # same-color title text bar
    orig_p = td / "orig_orange.png"
    orig.save(orig_p)

    # 2. Dark navy reference color (tests text contrast auto-lift on dark bg!)
    ref_dark = Image.new("RGB", (128, 128), (28, 44, 78))
    ref_dark_p = td / "ref_dark_blue.png"
    ref_dark.save(ref_dark_p)

    # 3. Ice blue reference color (high contrast)
    ref_ice = Image.new("RGB", (128, 128), (110, 165, 215))
    ref_ice_p = td / "ref_ice_blue.png"
    ref_ice.save(ref_ice_p)

    # 4. Synthetic woven texture (3-tone stripes, pure PIL)
    tex = Image.new("RGB", (160, 160), (45, 90, 150))
    dt = ImageDraw.Draw(tex)
    for x in range(1, 160, 2):
        dt.line([(x, 0), (x, 159)], fill=(75, 125, 185))
    for y in range(0, 160, 4):
        dt.line([(0, y), (159, y)], fill=(28, 52, 95))
    tex_p = td / "real_blue_weave.png"
    tex.save(tex_p)

    # 5. Synthetic AI recolored candidate for E4 guided filter
    ai_cand = Image.new("RGB", (320, 320), (30, 32, 38))
    d2 = ImageDraw.Draw(ai_cand)
    d2.rectangle([76, 86, 244, 274], fill=(95, 155, 210))  # slightly sloppy edge to test guided snapping
    ai_p = td / "ai_cand_blue.png"
    ai_cand.save(ai_p)

    return {
        "orig": orig_p,
        "ref_dark": ref_dark_p,
        "ref_ice": ref_ice_p,
        "tex": tex_p,
        "ai_cand": ai_p,
    }


def main() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
        if not cond:
            failures.append(f"{name}: {detail}")

    with tempfile.TemporaryDirectory(prefix="recolor_v2_eval_") as tmp:
        td = Path(tmp)
        ws = td / "ws"
        assets = make_synthetic_assets(td)

        # 1. doctor
        code, data = run_cli("doctor")
        check("1. doctor (vendor SHA-256 + Sharma 34 ΔE00)", code == 0 and data.get("status") == "PASS", str(data.get("checks", {}).get("sharma_2005_de00")))

        # 2. E1 + dark-bg text contrast loop
        code, _ = run_cli(
            "init", "--workspace", str(ws), "--shot", "s_e1",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_dark"]),
            "--target-color", "dark_blue", "--material", "solid_tpu", "--occlusion", "none", "--view", "front_back",
        )
        check("2a. init E1 shot", code == 0)

        code, tdata = run_cli(
            "triage", "--workspace", str(ws), "--shot", "s_e1",
            "--hull", "75,85;245,85;245,275;75,275",
            "--text-hull", "75,20;245,20;245,65;75,65",
        )
        check("2b. triage E1 + mask proof", code == 0 and tdata["route"]["engine_id"] == "E1" and Path(tdata["mask_proof"]).exists())

        code, rdata = run_cli("render", "--workspace", str(ws), "--shot", "s_e1")
        tr = rdata.get("text_recolor", {})
        check(
            "2c. render E1 + deterministic dark-bg text contrast auto-lift",
            code == 0 and tr.get("applied") and tr.get("contrast_adjusted") is True and tr.get("final_contrast_dl", 0) >= 28.0,
            f"raw_dl={tr.get('raw_contrast_dl')} -> final_dl={tr.get('final_contrast_dl')}",
        )

        # Verify + zoom-compare
        code, vdata = run_cli("verify", "--workspace", str(ws), "--shot", "s_e1", "--zoom-box", "70,80,170,180", "--zoom", "2")
        check("2d. verify + 200% zoom compare", code == 0 and vdata.get("zoom_compare") and Path(vdata["zoom_compare"]).exists())

        # Approve pilot
        code, _ = run_cli("approve", "--workspace", str(ws), "--shot", "s_e1", "--note", "pilot ok")
        check("2e. approve E1 pilot", code == 0)

        # 3. E2 macro fabric
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_e2",
            "--orig", str(assets["orig"]), "--ref", str(assets["tex"]),
            "--target-color", "blue", "--material", "woven_fabric", "--occlusion", "none", "--view", "macro",
        )
        code, t2 = run_cli("triage", "--workspace", str(ws), "--shot", "s_e2", "--hull", "75,85;245,85;245,275;75,275")
        code_r2, r2 = run_cli("render", "--workspace", str(ws), "--shot", "s_e2")
        check("3. E2 multitone fabric macro", code == 0 and t2["route"]["engine_id"] == "E2" and code_r2 == 0)

        # 4. E3 planar single unit texture replacement
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_e3",
            "--orig", str(assets["orig"]), "--ref", str(assets["tex"]),
            "--target-color", "blue", "--material", "woven_fabric", "--occlusion", "none", "--view", "planar_single_unit",
        )
        code, t3 = run_cli("triage", "--workspace", str(ws), "--shot", "s_e3", "--hull", "75,85;245,85;245,275;75,275")
        code_r3, r3 = run_cli("render", "--workspace", str(ws), "--shot", "s_e3", "--real-texture", str(assets["tex"]))
        check("4. E3 planar texture replacement", code == 0 and t3["route"]["engine_id"] == "E3" and code_r3 == 0 and r3["engine_meta"].get("texture_replacement") is True)

        # 5. E4 guided filter complex hand occlusion
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_e4",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_ice"]),
            "--target-color", "ice_blue", "--material", "solid_matte", "--occlusion", "complex_hand", "--view", "handheld",
        )
        code, t4 = run_cli("triage", "--workspace", str(ws), "--shot", "s_e4", "--hull", "75,85;245,85;245,275;75,275")
        code_r4, r4 = run_cli("render", "--workspace", str(ws), "--shot", "s_e4", "--ai-candidate", str(assets["ai_cand"]))
        check("5. E4 pure-numpy guided filter frequency separation", code == 0 and t4["route"]["engine_id"] == "E4" and code_r4 == 0)

        # 6. E5 draft isolation
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_e5",
            "--orig", str(assets["orig"]), "--ref", str(assets["tex"]),
            "--target-color", "blue", "--material", "woven_fabric", "--occlusion", "complex_hand", "--view", "handheld",
        )
        code_default, _ = run_cli("triage", "--workspace", str(ws), "--shot", "s_e5")
        check("6a. E5 draft blocked by default (exit 3 HOLD)", code_default == 3, f"exit={code_default}")

        code_exp, r5 = run_cli(
            "render", "--workspace", str(ws), "--shot", "s_e5",
            "--experimental", "--ai-candidate", str(assets["ai_cand"]),
        )
        check("6b. E5 --experimental outputs strictly to 草稿/", code_exp == 0 and "草稿" in r5.get("out_path", ""), r5.get("out_path", ""))

        code_ap5, _ = run_cli("approve", "--workspace", str(ws), "--shot", "s_e5")
        code_ex5, _ = run_cli("export", "--workspace", str(ws), "--dest", str(td / "out_draft"), "--shots", "s_e5")
        check("6c. E5 draft BLOCKED on approve & export (exit 1)", code_ap5 == 1 and code_ex5 == 1, f"approve={code_ap5}, export={code_ex5}")

        # 7. Unsupported specular metal -> exit 3 HOLD
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_metal",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_ice"]),
            "--target-color", "silver", "--material", "specular_metal", "--occlusion", "none", "--view", "front_back",
        )
        code_m, _ = run_cli("triage", "--workspace", str(ws), "--shot", "s_metal")
        check("7. Specular metal immediately HOLD (exit 3)", code_m == 3, f"exit={code_m}")

        # 8. Banned inner-shell stitching -> exit 1 BLOCK
        code_ban, _ = run_cli("triage", "--workspace", str(ws), "--shot", "s_e1", "--ban-test-inner-stitch")
        check("8. Banned inner-shell stitching hard-blocked (exit 1)", code_ban == 1, f"exit={code_ban}")

        # 9. Scene-bound approval isolation (s_e1 is front_back; s_e1_handheld must be blocked in batch)
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_e1_diff_scene",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_dark"]),
            "--target-color", "dark_blue", "--material", "solid_tpu", "--occlusion", "simple", "--view", "scene",
        )
        code_b, bdata = run_cli("batch", "--workspace", str(ws), "--shots", "s_e1_diff_scene")
        check("9. Scene-bound approval prevents cross-scene batch (exit 1)", code_b == 1 and bdata["results"][0]["status"] == "BLOCKED_NO_SCENE_APPROVAL")

        # 10. 2-round stop-loss + transient error immunity + 5-layer RLE PSD + sips readback
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_stop",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_ice"]),
            "--target-color", "ice_blue", "--material", "solid_tpu", "--occlusion", "none", "--view", "front_back",
        )
        run_cli("triage", "--workspace", str(ws), "--shot", "s_stop", "--hull", "75,85;245,85;245,275;75,275")
        c1, _ = run_cli("render", "--workspace", str(ws), "--shot", "s_stop", "--issue-key", "edge_bug", "--simulate-fail")
        ct, rt = run_cli("render", "--workspace", str(ws), "--shot", "s_stop", "--issue-key", "edge_bug", "--transient-error")
        c2, r2_stop = run_cli("render", "--workspace", str(ws), "--shot", "s_stop", "--issue-key", "edge_bug", "--simulate-fail")
        psd_info = r2_stop.get("psd_handoff", {})
        check(
            "10. 2-round stop-loss + transient immunity + 5-layer RLE PSD + sips readback",
            c1 == 1 and ct == 3 and rt["round_info"]["count"] == 1 and c2 == 3
            and len(psd_info.get("layers", [])) == 5 and psd_info.get("sips_checked") is True,
            f"c1={c1}, ct={ct}(cnt={rt['round_info']['count']}), c2={c2}, layers={psd_info.get('layers')}, sips_diff={psd_info.get('sips_mean_diff')}",
        )

        # 11. External PSD overwrite hard-block (both handoff-psd AND export .psd bypass)
        ext_psd = td / "designer_original.psd"
        ext_psd.write_bytes(b"fake-designer-psd")
        code_ow, _ = run_cli("handoff-psd", "--workspace", str(ws), "--shot", "s_e1", "--out", str(ext_psd))
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_psd_bypass",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_ice"]),
            "--target-color", "ice_blue", "--material", "solid_tpu", "--occlusion", "none", "--view", "front_back",
            "--customer-filename", "designer_original.psd",
        )
        run_cli("triage", "--workspace", str(ws), "--shot", "s_psd_bypass", "--hull", "75,85;245,85;245,275;75,275")
        run_cli("render", "--workspace", str(ws), "--shot", "s_psd_bypass")
        code_ex_psd, _ = run_cli("export", "--workspace", str(ws), "--dest", str(td), "--shots", "s_psd_bypass")
        check(
            "11. External PSD overwrite blocked on BOTH handoff-psd and export .psd",
            code_ow == 1 and code_ex_psd == 1 and ext_psd.read_bytes() == b"fake-designer-psd",
            f"handoff={code_ow}, export_psd={code_ex_psd}",
        )

        # 12. Forced --engine MUST NOT bypass unsupported or scene admission boundaries
        code_fm, _ = run_cli("triage", "--workspace", str(ws), "--shot", "s_metal", "--engine", "E1")
        code_fw, _ = run_cli("triage", "--workspace", str(ws), "--shot", "s_e5", "--engine", "E2")
        check(
            "12. Forced --engine cannot bypass specular metal (exit 3) or fabric+hand (exit 1)",
            code_fm == 3 and code_fw == 1,
            f"metal_force_E1={code_fm}, fabric_hand_force_E2={code_fw}",
        )

        # 13. Failed / stop-loss candidate MUST be blocked from approve and export
        code_ap_fail, _ = run_cli("approve", "--workspace", str(ws), "--shot", "s_stop")
        code_ex_fail, _ = run_cli("export", "--workspace", str(ws), "--dest", str(td / "out_fail"), "--shots", "s_stop")
        check(
            "13. Failed/stop-loss candidate blocked from approve & export (exit 1)",
            code_ap_fail == 1 and code_ex_fail == 1,
            f"approve={code_ap_fail}, export={code_ex_fail}",
        )

        # 14. Re-init same shot with new target color: reuses persistent mask, resets failed rounds & stale candidate
        code_reinit, _ = run_cli(
            "init", "--workspace", str(ws), "--shot", "s_stop",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_dark"]),
            "--target-color", "dark_blue", "--material", "solid_tpu", "--occlusion", "none", "--view", "front_back",
        )
        code_st, st_data = run_cli("status", "--workspace", str(ws))
        stop_rec = st_data["state"]["shots"]["s_stop"]
        check(
            "14. New target color on same shot resets rounds/candidate while keeping persistent mask",
            code_reinit == 0 and stop_rec["effective_rounds"] == {} and stop_rec["latest_candidate"] is None
            and (ws / ".recolor" / "shots" / "s_stop" / "masks" / "mask_product.png").exists(),
        )

        # 15. Tight stroke-only text mask still samples true outer background & verifies actual blended contrast
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_tight_txt",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_dark"]),
            "--target-color", "dark_blue", "--material", "solid_tpu", "--occlusion", "none", "--view", "front_back",
        )
        run_cli(
            "triage", "--workspace", str(ws), "--shot", "s_tight_txt",
            "--hull", "75,85;245,85;245,275;75,275",
            "--text-hull", "80,25;240,25;240,60;80,60",  # exact tight stroke bbox (no bg inside mask!)
        )
        c_tt, r_tt = run_cli("render", "--workspace", str(ws), "--shot", "s_tight_txt")
        tr_tt = r_tt.get("text_recolor", {})
        check(
            "15. Tight text mask measures outer bg & verifies actual blended contrast >= 28",
            c_tt == 0 and tr_tt.get("local_bg_l", 99) < 25.0 and tr_tt.get("contrast_met") is True and tr_tt.get("final_contrast_dl", 0) >= 28.0,
            f"bg_l={tr_tt.get('local_bg_l')}, actual_dl={tr_tt.get('final_contrast_dl')}, met={tr_tt.get('contrast_met')}",
        )

        # 16. Batch reuses persisted real_texture_path for E3 (and errors cleanly if missing)
        run_cli("approve", "--workspace", str(ws), "--shot", "s_e3", "--note", "planar fabric ok")
        code_b3, b3 = run_cli("batch", "--workspace", str(ws), "--shots", "s_e3")
        check(
            "16. Batch reuses persisted E3 real_texture_path from job.yaml",
            code_b3 == 0 and b3["results"][0]["engine_meta"].get("texture_replacement") is True,
        )

        # 17. Real-image non-destructive smoke test on optional_real_fixture (read-only input, output strictly in /tmp)
        real_orig = REAL_BLUE_DIR / "input" / "macro_fixture.png"
        real_ref = REAL_BLUE_DIR / "reference" / "macro_fixture.png"
        if real_orig.exists() and real_ref.exists():
            ws_real = td / "ws_real"
            run_cli(
                "init", "--workspace", str(ws_real), "--shot", "real_macro",
                "--orig", str(real_orig), "--ref", str(real_ref),
                "--target-color", "blue", "--material", "woven_fabric", "--occlusion", "none", "--view", "macro",
            )
            run_cli("triage", "--workspace", str(ws_real), "--shot", "real_macro")
            code_rr, r_real = run_cli("render", "--workspace", str(ws_real), "--shot", "real_macro")
            code_exr, ex_real = run_cli("export", "--workspace", str(ws_real), "--dest", str(td / "real_export"), "--shots", "real_macro", "--contact-sheet")
            check(
                "17. Real optional_real_fixture macro smoke test (E2 + OCR lock + export + contact-sheet)",
                code_rr == 0 and code_exr == 0 and Path(ex_real["exported"][0]["dest"]).name == "macro_fixture.png",
                f"ocr_boxes={r_real.get('engine_meta', {}).get('ocr_locked_boxes')}, de00={r_real.get('verification', {}).get('metrics', {}).get('report_only_delta_e00')}",
            )
        else:
            print("[SKIP] 17. Real optional_real_fixture assets not found at expected path")

        # 18. Re-init same shot with same color but scene changed to specular_metal invalidates old E1 candidate
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_e1",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_dark"]),
            "--target-color", "dark_blue", "--material", "specular_metal", "--occlusion", "none", "--view", "front_back",
        )
        code_ex_stale, _ = run_cli("export", "--workspace", str(ws), "--dest", str(td / "out_stale"), "--shots", "s_e1")
        check("18. Re-init same shot to specular_metal invalidates old E1 candidate (export blocked)", code_ex_stale != 0, f"exit={code_ex_stale}")

        # 19. Text recolor with no matching strokes OR empty mask reports applied=False & contrast_met=False
        run_cli(
            "init", "--workspace", str(ws), "--shot", "s_empty_stroke",
            "--orig", str(assets["orig"]), "--ref", str(assets["ref_dark"]),
            "--target-color", "dark_blue", "--material", "solid_tpu", "--occlusion", "none", "--view", "front_back",
        )
        run_cli(
            "triage", "--workspace", str(ws), "--shot", "s_empty_stroke",
            "--hull", "75,85;245,85;245,275;75,275",
            "--text-hull", "5,5;40,5;40,40;5,40",  # pure dark bg, zero orange strokes
        )
        c_es, r_es = run_cli("render", "--workspace", str(ws), "--shot", "s_empty_stroke")
        tr_es = r_es.get("text_recolor", {})
        venv_py = Path.home() / ".local" / "share" / "product-ecom-image-studio" / "venv" / "bin" / "python3"
        py_bin = str(venv_py) if venv_py.exists() else sys.executable
        empty_probe = subprocess.run(
            [
                py_bin, "-c",
                f"import sys, json; sys.path.insert(0, '{SKILL_ROOT / 'scripts'}'); "
                "import numpy as np; from core.text_recolor import recolor_same_color_text; "
                "z = np.zeros((16,16,3), dtype=np.uint8); m = np.zeros((16,16), dtype=np.uint8); "
                "_, rep = recolor_same_color_text(z, z, m, (200,100,40), (30,50,90)); print(json.dumps(rep))"
            ],
            capture_output=True, text=True, check=False,
        )
        rep_empty = json.loads(empty_probe.stdout.strip()) if empty_probe.returncode == 0 and empty_probe.stdout.strip() else {}
        check(
            "19. Text mask with zero strokes OR empty mask reports applied=False & contrast_met=False",
            c_es == 0 and tr_es.get("applied") is False and tr_es.get("contrast_met") is False and tr_es.get("final_contrast_dl") is None
            and rep_empty.get("applied") is False and rep_empty.get("contrast_met") is False,
            f"zero_stroke={tr_es}, empty_mask={rep_empty}",
        )

    print(f"\nSummary: {len(failures)} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
