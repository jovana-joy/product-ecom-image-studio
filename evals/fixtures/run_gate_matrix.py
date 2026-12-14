#!/usr/bin/env python3
"""
In-package abstract bidirectional offline verification suite for v0.2.0 (zero case-specific nouns).
Tests every gate G1..G7 (>= 1 positive + >= 2 defect-injected negative cases each), plus all v0.2
capabilities:
- Cloud backup into 备份/ & strictly 2-folder 过程图/ (01_AI生图底板 & 02_轮次过程稿), blocking 03/04 pollution (E08)
- Excel (.xlsx) brief intake, 4-category revision triage, formula-error (#VALUE!) rejection, and completion receipt
- Recursive PSD Layer Tree Inspection & 2-layer RLE stop-loss handoff PSD (E07)
- Pre-edit Redline Proof confirmation gate (E09), code-painted lighting ban & 2-round stop-loss (E10)
- Silent machine export without 4-signoff CLI deadlock, PS direct pass-through, and locked customer filename (E11)
- Pinned font SHA-256 tamper check, raw-path symlink block, CJK SVG rendering, L3 <3px moire, V2 HOLD, and dual-dir reproducibility.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _find_studio_py() -> Path:
    direct = Path(__file__).resolve().parents[2] / "scripts" / "studio.py"
    if direct.is_file():
        return direct
    cwd = Path.cwd().resolve()
    for rel in (
        ".claude/skills/product-ecom-image-studio/scripts/studio.py",
        ".agents/skills/product-ecom-image-studio/scripts/studio.py",
        ".codex/skills/product-ecom-image-studio/scripts/studio.py",
    ):
        cand = cwd / rel
        if cand.is_file():
            return cand
    for hit in cwd.rglob("studio.py"):
        if hit.parent.name == "scripts":
            return hit
    raise FileNotFoundError("Could not locate product-ecom-image-studio/scripts/studio.py")


STUDIO_PY = _find_studio_py()
SKILL_ROOT = STUDIO_PY.parents[1]


def _bootstrap_helper_python() -> None:
    try:
        import numpy  # noqa: F401
        import openpyxl  # noqa: F401
        import PIL  # noqa: F401
        import psd_tools  # noqa: F401
        return
    except ImportError:
        import glob
        cands = []
        if os.environ.get("STUDIO_PYTHON"):
            cands.append(os.environ["STUDIO_PYTHON"])
        cands.extend(sorted(glob.glob("/tmp/*-build/venv/bin/python3")))
        for cand in cands:
            if os.path.isfile(cand) and os.access(cand, os.X_OK) and os.stat(cand).st_uid == os.getuid():
                os.execve(cand, [cand, __file__, *sys.argv[1:]], dict(os.environ))


_bootstrap_helper_python()

import numpy as np  # noqa: E402
import openpyxl  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from psd_tools import PSDImage  # noqa: E402
from psd_tools.api import layers as api_layers  # noqa: E402
from psd_tools.constants import Compression  # noqa: E402

if str(SKILL_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT / "scripts"))
from layers.l3_material import build_l3_material_layer  # noqa: E402
from layers.psd_io import composite_normal_layers, read_layered_psd, write_layered_psd  # noqa: E402
from state import (  # noqa: E402
    compute_gate_config_sha256,
    file_sha256,
    load_studio_config,
    save_rgba_png,
    utc_now_iso,
    verify_clean_process_dir,
)


def run_studio(args: list[str]) -> tuple[int, dict[str, Any], str]:
    proc = subprocess.run(
        [sys.executable, str(STUDIO_PY), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    stdout = proc.stdout.strip()
    try:
        payload = json.loads(stdout) if stdout else {}
    except json.JSONDecodeError:
        payload = {"raw_stdout": stdout, "raw_stderr": proc.stderr.strip()}
    return proc.returncode, payload, proc.stderr.strip()


def make_periodic_weave_rgb(width: int, height: int, columns: int, base_rgb: tuple[int, int, int]) -> np.ndarray:
    x = np.arange(width, dtype=np.float64)[None, :]
    y = np.arange(height, dtype=np.float64)[:, None]
    pitch = float(width) / float(columns)
    wave_x = np.cos(2.0 * np.pi * x / pitch) * 14.0
    wave_y = np.cos(2.0 * np.pi * y / pitch) * 6.0
    arr = np.zeros((height, width, 3), dtype=np.float64)
    for c in range(3):
        arr[:, :, c] = base_rgb[c] + wave_x + wave_y
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def create_synthetic_raw_assets(raw_dir: Path) -> dict[str, Any]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    H, W = 512, 512

    warm_back = np.full((H, W, 4), 255, dtype=np.uint8)
    warm_back[64:448, 128:384, :3] = [132, 78, 62]
    for y in range(84, 184, 4):
        warm_back[y : y + 2, 150:270, :3] = [32, 32, 36]
    for x in range(150, 270, 4):
        warm_back[84:184, x : x + 2, :3] = [210, 210, 215]
    warm_back[200:428, 148:364, :3] = make_periodic_weave_rgb(216, 228, columns=36, base_rgb=(132, 78, 62))
    p_warm_back = raw_dir / "raw_warm_back.png"
    Image.fromarray(warm_back, mode="RGBA").save(p_warm_back)

    warm_macro = make_periodic_weave_rgb(384, 384, columns=32, base_rgb=(132, 78, 62))
    p_warm_macro = raw_dir / "raw_warm_macro_5x.png"
    Image.fromarray(warm_macro, mode="RGB").save(p_warm_macro)

    cool_back = warm_back.copy()
    cool_back[64:448, 128:384, :3] = [62, 82, 116]
    for y in range(84, 184, 4):
        cool_back[y : y + 2, 150:270, :3] = [28, 30, 38]
    for x in range(150, 270, 4):
        cool_back[84:184, x : x + 2, :3] = [205, 210, 220]
    cool_back[200:428, 148:364, :3] = make_periodic_weave_rgb(216, 228, columns=36, base_rgb=(62, 82, 116))
    p_cool_back = raw_dir / "raw_cool_back.png"
    Image.fromarray(cool_back, mode="RGBA").save(p_cool_back)

    cool_macro = make_periodic_weave_rgb(384, 384, columns=32, base_rgb=(62, 82, 116))
    p_cool_macro = raw_dir / "raw_cool_macro_5x.png"
    Image.fromarray(cool_macro, mode="RGB").save(p_cool_macro)

    p_liner = raw_dir / "raw_warm_liner.png"
    Image.fromarray(np.full((256, 256, 3), [70, 70, 74], dtype=np.uint8), mode="RGB").save(p_liner)

    extras = []
    for idx in range(6):
        ep = raw_dir / f"shared_ref_{idx}.png"
        Image.fromarray(np.full((64, 64, 3), 200 + idx, dtype=np.uint8), mode="RGB").save(ep)
        extras.append(ep)

    blurred_im = Image.fromarray(warm_back, mode="RGBA").filter(ImageFilter.GaussianBlur(radius=5.0))
    p_blurred = raw_dir / "raw_warm_blurred_plate.png"
    blurred_im.save(p_blurred)

    em = np.zeros((H, W), dtype=np.uint8)
    em[230:380, 180:320] = 255
    p_edit_mask = raw_dir / "edit_mask_center.png"
    Image.fromarray(em, mode="L").save(p_edit_mask)

    return {
        "warm_back": p_warm_back,
        "warm_macro": p_warm_macro,
        "cool_back": p_cool_back,
        "cool_macro": p_cool_macro,
        "liner": p_liner,
        "extras": extras,
        "blurred": p_blurred,
        "edit_mask": p_edit_mask,
    }


def make_valid_brief(assets: dict[str, Any]) -> dict[str, Any]:
    sources = [
        {"source_id": "warm_back", "path": str(assets["warm_back"]), "colorway": "SKU_WARM", "role": "back"},
        {"source_id": "warm_macro", "path": str(assets["warm_macro"]), "colorway": "SKU_WARM", "role": "macro_5x"},
        {"source_id": "cool_back", "path": str(assets["cool_back"]), "colorway": "SKU_COOL", "role": "back"},
        {"source_id": "cool_macro", "path": str(assets["cool_macro"]), "colorway": "SKU_COOL", "role": "macro_5x"},
        {"source_id": "warm_liner", "path": str(assets["liner"]), "colorway": "SKU_WARM", "role": "liner"},
    ]
    for i, ep in enumerate(assets["extras"]):
        sources.append({"source_id": f"ref_{i}", "path": str(ep), "colorway": "SHARED", "role": "layout_ref"})

    return {
        "product_facts": {
            "product_category": "protective_accessory",
            "colorways": ["SKU_WARM", "SKU_COOL"],
            "structural_invariants": ["top_left_optical_cutout", "recessed_right_control_slot"],
            "opaque_or_material_rules": ["100_percent_opaque_backplate_no_interior_ring_bleed"],
        },
        "sources": sources,
        "shots": [
            {
                "shot_id": "shot_01",
                "customer_filename": "主图A_暖棕主视图.png",
                "shot_type": "white_bg",
                "angle": "back_fronto",
                "colorway": "SKU_WARM",
                "width": 512,
                "height": 512,
                "similarity_plan": {
                    "keep": "vertical_centering_and_margin_ratio",
                    "replace": "reference_shell_with_real_cutout",
                    "adapt": "soft_contact_shadow",
                    "immutable": "exact_cutout_geometry_and_36_weave_columns",
                },
                "reference_policy": {
                    "borrow": ["clean_studio_key_light"],
                    "forbid": ["diagonal_twill_or_third_party_mark"],
                },
                "locked_copy": ["PRECISION FIT 精密贴合"],
            }
        ],
    }


def run_all_checks(out_report_path: Path | None = None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(gate: str, case_kind: str, name: str, passed: bool, detail: str) -> None:
        checks.append({"gate": gate, "kind": case_kind, "name": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise AssertionError(f"[{gate} {case_kind}] {name} FAILED: {detail}")

    with tempfile.TemporaryDirectory(prefix="studio-eval-v02-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        assets = create_synthetic_raw_assets(tmp_root / "raw")
        ws = tmp_root / "ws_main"

        c, p, _ = run_studio(["doctor"])
        record(
            "DOCTOR",
            "pos",
            "doctor_environment_and_sharma34",
            c == 0 and p.get("sharma_2005_ciede2000_ok") is True and p.get("sharma_pairs_count") == 34 and len(p.get("font_sha256s", {})) == 3,
            f"exit={c}, version={p.get('version')}",
        )

        # Pinned font SHA-256 tamper check -> exit 2
        ws_bad_font = tmp_root / "ws_bad_font"
        ws_bad_font.mkdir(parents=True)
        (ws_bad_font / "config.override.yaml").write_text(
            'renderer:\n  fonts:\n    regular:\n      path: "assets/fonts/NotoSans-Regular.ttf"\n      sha256: "0000000000000000000000000000000000000000000000000000000000000000"\n',
            encoding="utf-8",
        )
        c_bf, p_bf, _ = run_studio(["doctor", "--workspace", str(ws_bad_font)])
        record("DOCTOR", "neg", "pinned_font_sha256_tamper_rejected_exit_2", c_bf == 2, f"exit={c_bf}, err={p_bf.get('error')}")

        c, p, _ = run_studio(["init", "--workspace", str(ws)])
        record(
            "INIT",
            "pos",
            "workspace_init_creates_backup_and_2folder_process_dir",
            c == 0 and (ws / "备份").is_dir() and sorted(x.name for x in (ws / "过程图").iterdir()) == ["01_AI生图底板", "02_轮次过程稿"],
            f"exit={c}",
        )

        # ================= G1 =================
        dummy_c = tmp_root / "dummy.json"; dummy_c.write_text('{"shot_id":"s0"}', encoding="utf-8")
        c_pre, _, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(dummy_c)])
        record("G1", "neg", "compose_before_intake_blocked_exit_2", c_pre == 2, f"exit={c_pre}")

        bad_brief_1 = make_valid_brief(assets)
        del bad_brief_1["shots"][0]["similarity_plan"]["immutable"]
        b1_path = tmp_root / "bad_brief_1.json"; b1_path.write_text(json.dumps(bad_brief_1), encoding="utf-8")
        c, _, _ = run_studio(["intake", "--workspace", str(ws), "--brief", str(b1_path)])
        record("G1", "neg", "missing_similarity_column_returns_exit_2", c == 2, f"exit={c}")

        bad_brief_2 = make_valid_brief(assets)
        bad_brief_2["shots"][0]["reference_policy"]["forbid"] = []
        b2_path = tmp_root / "bad_brief_2.json"; b2_path.write_text(json.dumps(bad_brief_2), encoding="utf-8")
        c, _, _ = run_studio(["intake", "--workspace", str(ws), "--brief", str(b2_path)])
        record("G1", "neg", "empty_forbid_list_returns_exit_2", c == 2, f"exit={c}")

        good_brief = make_valid_brief(assets)
        gb_path = tmp_root / "good_brief.json"; gb_path.write_text(json.dumps(good_brief, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["intake", "--workspace", str(ws), "--brief", str(gb_path)])
        record("G1", "pos", "valid_brief_intake_passes", c == 0 and p.get("registered_sources") == 11, f"exit={c}")
        c_pl, _, _ = run_studio(["plan", "--workspace", str(ws)])
        assert c_pl == 0

        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_01", "--transient-error", "503"])[0] == 0
        c_reg1, p_reg1, _ = run_studio(["register", "--workspace", str(ws), "--shot", "shot_01", "--file", str(assets["warm_back"])])
        record("G1", "pos", "first_pre_master_register_passes_after_503", c_reg1 == 0 and p_reg1.get("gen_count") == 1, f"exit={c_reg1}")

        c_reg2, _, _ = run_studio(["register", "--workspace", str(ws), "--shot", "shot_01", "--file", str(assets["warm_back"])])
        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_01", "--transient-error", "503"])[0] == 0
        c_res_bypass, _, _ = run_studio(["resume", "--workspace", str(ws), "--file", str(assets["warm_back"])])
        record("G1", "neg", "second_pre_master_register_and_resume_bypass_both_blocked_exit_1", c_reg2 == 1 and c_res_bypass == 1, f"reg2={c_reg2}, res={c_res_bypass}")

        base_card = {
            "shot_id": "shot_01",
            "customer_filename": "主图A_暖棕主视图.png",
            "shot_type": "white_bg",
            "angle": "back_fronto",
            "colorway": "SKU_WARM",
            "exterior_shot": True,
            "is_fronto_parallel_derived": False,
            "width": 512,
            "height": 512,
            "source_ids": ["warm_back", "warm_macro"],
            "prompt_source_ids": ["warm_back"],
            "product_source_id": "warm_back",
            "macro_source_id": "warm_macro",
            "hardware_raw_source_id": "warm_back",
            "white_bg_threshold": 250,
            "material_polygon": [[148, 200], [364, 200], [364, 428], [148, 428]],
            "target_columns": 36,
            "feather_px": 0.0,
            "hardware_bbox": [150, 84, 270, 184],
            "slice_bbox": [160, 220, 240, 300],
            "locked_copy": ["PRECISION FIT 精密贴合"],
            "l4_elements": [
                {"kind": "badge", "x": 250, "y": 24, "w": 236, "h": 44, "rx": 8, "text_y": 53, "font_size": 16, "text": "PRECISION FIT 精密贴合"}
            ],
            "reference_policy": {"borrow": ["clean_studio_key_light"], "forbid": ["diagonal_twill"]},
        }
        card01_path = tmp_root / "card_shot_01.json"
        card01_path.write_text(json.dumps(base_card, ensure_ascii=False), encoding="utf-8")
        c_comp, p_comp, stderr_comp = run_studio(["compose", "--workspace", str(ws), "--card", str(card01_path)])
        record("G3", "pos", "compose_bilingual_cjk_svg_and_psd_pixel_exact", c_comp == 0, f"exit={c_comp}, err={p_comp.get('errors')} {stderr_comp}")

        # E08 Pos & Neg: 过程图/ auto-archived 01_AI生图底板 + 02_轮次过程稿, and rejects 03_局部蒙版与补丁 pollution!
        plates_01 = list((ws / "过程图" / "01_AI生图底板").glob("*"))
        rounds_02 = list((ws / "过程图" / "02_轮次过程稿").glob("*.png"))
        record(
            "E08",
            "pos",
            "process_dir_auto_archives_01_plates_and_02_rounds",
            len(plates_01) >= 1 and len(rounds_02) >= 1,
            f"plates={len(plates_01)}, rounds={len(rounds_02)}",
        )
        polluted_sub_03 = ws / "过程图" / "03_局部蒙版与补丁"
        polluted_sub_04 = ws / "过程图" / "04_放大质检对比图"
        polluted_sub_03.mkdir(parents=True)
        polluted_sub_04.mkdir(parents=True)
        c_pol, p_pol, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01"])
        shutil.rmtree(polluted_sub_03)
        shutil.rmtree(polluted_sub_04)

        nested_junk = ws / "过程图" / "01_AI生图底板" / "nested_subdir"
        nested_junk.mkdir(parents=True)
        c_pol_nest, p_pol_nest, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01"])
        shutil.rmtree(nested_junk)

        bad_mask_dump = ws / "过程图" / "02_轮次过程稿" / "shot_01_mask.png"
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8), mode="L").save(bad_mask_dump)
        c_pol_mask, p_pol_mask, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01"])
        bad_mask_dump.unlink(missing_ok=True)
        record(
            "E08",
            "neg",
            "process_dir_03_04_nested_and_mask_pollution_all_blocked_exit_1",
            c_pol == 1
            and c_pol_nest == 1
            and c_pol_mask == 1
            and any("PROCESS DIR POLLUTION" in e for e in p_pol.get("errors", []))
            and any("SUBDIR POLLUTION" in e for e in p_pol_nest.get("errors", []))
            and any("MASK/SLICE POLLUTION" in e for e in p_pol_mask.get("errors", [])),
            f"c0304={c_pol}, nest={c_pol_nest}, mask={c_pol_mask}",
        )

        # E08 Deep Edge Cases: fake/corrupt image, disguised {0,255} binary mask, unregistered provenance, and pre-overwrite compose guard!
        shot01_pre_sha = file_sha256(ws / "outputs" / "shot_01.png")
        fake_img_f = ws / "过程图" / "02_轮次过程稿" / "ordinary.png"
        fake_img_f.write_text("NOT_A_REAL_PNG_BINARY", encoding="utf-8")
        c_fake_img, p_fake_img, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01"])
        c_comp_blocked_e08, p_comp_blocked_e08, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(card01_path)])
        shot01_post_sha = file_sha256(ws / "outputs" / "shot_01.png")
        fake_img_f.unlink(missing_ok=True)

        disguised_bin_f = ws / "过程图" / "02_轮次过程稿" / "clean_looking.png"
        bin_arr = np.zeros((64, 64, 3), dtype=np.uint8); bin_arr[16:48, 16:48] = 255
        Image.fromarray(bin_arr, mode="RGB").save(disguised_bin_f)
        c_disg_bin, p_disg_bin, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01"])
        disguised_bin_f.unlink(missing_ok=True)

        unreg_img_f = ws / "过程图" / "01_AI生图底板" / "stranger_plate.png"
        shutil.copy2(assets["warm_back"], unreg_img_f)
        c_unreg_img, p_unreg_img, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01"])
        unreg_img_f.unlink(missing_ok=True)

        # Also verify config.override.yaml attempting to redirect backup_dir_name / process_dir_name is blocked!
        (ws / "config.override.yaml").write_text("archive:\n  backup_dir_name: /tmp/escape_backup\n", encoding="utf-8")
        c_bak_ov, p_bak_ov, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01"])
        (ws / "config.override.yaml").unlink()
        record(
            "E08",
            "neg",
            "process_dir_fake_image_binary_mask_disguise_and_unregistered_provenance_blocked",
            c_fake_img == 1
            and c_comp_blocked_e08 == 1
            and shot01_pre_sha == shot01_post_sha
            and c_disg_bin == 1
            and c_unreg_img == 1
            and c_bak_ov == 1
            and any("CORRUPT OR FAKE IMAGE" in e for e in p_fake_img.get("errors", []))
            and any("DISGUISED BINARY MASK" in e for e in p_disg_bin.get("errors", []))
            and any("UNREGISTERED PROCESS FILE" in e for e in p_unreg_img.get("errors", []))
            and any("ARCHIVE DIR OVERRIDE FORBIDDEN" in e for e in p_bak_ov.get("errors", [])),
            f"fake={c_fake_img}, comp_guard={shot01_pre_sha == shot01_post_sha}, bin={c_disg_bin}, unreg={c_unreg_img}, bak_ov={c_bak_ov}",
        )

        # Missing glyph check -> exit 2
        missing_glyph_card = {
            **base_card,
            "shot_id": "shot_missing_glyph",
            "locked_copy": ["TEST \U00013000"],
            "l4_elements": [{"kind": "badge", "x": 250, "y": 24, "w": 236, "h": 44, "rx": 8, "text_y": 53, "font_size": 16, "text": "TEST \U00013000"}],
        }
        mg_p = tmp_root / "card_mg.json"; mg_p.write_text(json.dumps(missing_glyph_card, ensure_ascii=False), encoding="utf-8")
        c_mg, _, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(mg_p)])
        record("L4_CMAP", "neg", "uncovered_unicode_glyph_rejected_exit_2", c_mg == 2, f"exit={c_mg}")

        master_spec = {
            "colorway": "SKU_WARM",
            "roi_bboxes": {"backplate": [160, 220, 350, 410], "frame": [132, 430, 370, 444]},
            "backplate_fft_bbox": [148, 200, 364, 428],
            "colorway_raw_refs": {
                "SKU_COOL": {
                    "path": str(assets["cool_back"]),
                    "roi_bboxes": {"backplate": [160, 220, 350, 410], "frame": [132, 430, 370, 444]},
                }
            },
        }
        ms_path = tmp_root / "master_spec.json"; ms_path.write_text(json.dumps(master_spec), encoding="utf-8")
        c_ml, p_ml, _ = run_studio([
            "register", "--workspace", str(ws), "--master",
            "--file", p_comp["output_png_path"], "--master-spec", str(ms_path), "--approve"
        ])
        assert c_ml == 0 and p_ml["locks"]["columns"] == 36

        # ================= G2 =================
        cool_card = {
            **base_card,
            "shot_id": "shot_02_cool",
            "customer_filename": "主图B_冷蓝主视图.png",
            "colorway": "SKU_COOL",
            "source_ids": ["cool_back", "cool_macro"],
            "prompt_source_ids": ["cool_back", "ref_0", "ref_1"],
            "product_source_id": "cool_back",
            "macro_source_id": "cool_macro",
            "hardware_raw_source_id": "cool_back",
            "roi_bboxes": {"backplate": [160, 220, 350, 410], "frame": [132, 430, 370, 444]},
            "backplate_fft_bbox": [148, 200, 364, 428],
        }
        cc_path = tmp_root / "card_cool.json"; cc_path.write_text(json.dumps(cool_card, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(cc_path)])
        record("G2", "pos", "valid_same_colorway_sources_pass", c == 0, f"exit={c}, err={p.get('errors')}")

        bad_g2_1 = {**cool_card, "shot_id": "g2_neg_over5", "prompt_source_ids": ["cool_back", "ref_0", "ref_1", "ref_2", "ref_3", "ref_4"]}
        p1 = tmp_root / "g2_neg1.json"; p1.write_text(json.dumps(bad_g2_1, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p1)])
        record("G2", "neg", "over_5_prompt_sources_blocked", c == 1 and any("LIMIT EXCEEDED" in e for e in p.get("errors", [])), f"exit={c}")

        bad_g2_2 = {**base_card, "shot_id": "g2_neg_liner_sneak", "source_ids": [], "product_source_id": "warm_liner", "macro_source_id": ""}
        p2 = tmp_root / "g2_neg2.json"; p2.write_text(json.dumps(bad_g2_2, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p2)])
        record("G2", "neg", "sneaked_liner_via_product_source_id_blocked", c == 1 and any("LINER" in e for e in p.get("errors", [])), f"exit={c}")

        bad_g2_3 = {**base_card, "shot_id": "g2_neg_macro_prompt", "prompt_source_ids": ["warm_back", "warm_macro"]}
        p3 = tmp_root / "g2_neg3.json"; p3.write_text(json.dumps(bad_g2_3, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p3)])
        record("G2", "neg", "macro_5x_in_non_macro_prompt_blocked", c == 1 and any("MACRO IN IMAGE-GEN" in e for e in p.get("errors", [])), f"exit={c}")

        # ================= G3 =================
        leaked_hb = tmp_root / "leaked_hb.json"
        leaked_hb.write_text(json.dumps({"prompt_text_free": "Studio background with PRECISION FIT 精密贴合 headline"}, ensure_ascii=False), encoding="utf-8")
        bad_g3_1 = {**base_card, "shot_id": "g3_neg_leak", "handoff_brief_override": str(leaked_hb)}
        pg3_1 = tmp_root / "g3_neg1.json"; pg3_1.write_text(json.dumps(bad_g3_1, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(pg3_1)])
        record("G3", "neg", "locked_copy_in_handoff_brief_blocked", c == 1 and any("COPY LEAK" in e for e in p.get("errors", [])), f"exit={c}")

        bad_g3_2 = {
            **base_card,
            "shot_id": "g3_neg_text_drift",
            "locked_copy": ["PRECISION FIT 精密贴合"],
            "l4_elements": [{"kind": "badge", "x": 250, "y": 24, "w": 236, "h": 44, "rx": 8, "text_y": 53, "font_size": 16, "text": "PRECISION FIT!"}],
        }
        pg3_2 = tmp_root / "g3_neg2.json"; pg3_2.write_text(json.dumps(bad_g3_2, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(pg3_2)])
        record("G3", "neg", "l4_svg_extracted_text_mismatch_blocked", c == 1 and any("L4 COPY MISMATCH" in e for e in p.get("errors", [])), f"exit={c}")

        # ================= G4 (v0.2 silent machine verification without manual 4-signoff ceremony!) =================
        c, p, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_02_cool", "--gates", "G4"])
        record("G4", "pos", "pure_white_delta_e00_fft_silent_pass", c == 0, f"exit={c}, err={p.get('errors')}")

        bad_g4_1 = {
            **base_card,
            "shot_id": "g4_neg_border",
            "l4_elements": [{"kind": "badge", "x": 2, "y": 2, "w": 236, "h": 44, "rx": 4, "text_y": 30, "font_size": 16, "text": "PRECISION FIT 精密贴合"}],
        }
        pg4_1 = tmp_root / "g4_neg1.json"; pg4_1.write_text(json.dumps(bad_g4_1, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(pg4_1)])
        record("G4", "neg", "impure_white_outer_border_blocked", c == 1 and any("IMPURE WHITE BORDER" in e for e in p.get("errors", [])), f"exit={c}")

        bad_g4_2 = {**cool_card, "shot_id": "g4_neg_fft", "target_columns": 18}
        pg4_2 = tmp_root / "g4_neg2.json"; pg4_2.write_text(json.dumps(bad_g4_2, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(pg4_2)])
        record("G4", "neg", "fft_weave_column_mismatch_blocked", c == 1 and any("FFT COLUMN MISMATCH" in e for e in p.get("errors", [])), f"exit={c}")

        # Optional --require-manual-signoffs flag still blocks unsigned shot when explicitly requested
        c, p, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01", "--gates", "G4", "--require-manual-signoffs"])
        record("G4", "neg", "explicit_manual_signoff_mode_still_blocks_unsigned", c == 1 and any("NO_WATERMARK" in e for e in p.get("errors", [])), f"exit={c}")

        # ================= G5 & E11 (Silent export + locked customer filename + 备份/ backup + symlink block!) =================
        c_exp_cool, p_exp_cool, _ = run_studio(["export", "--workspace", str(ws), "--shot", "shot_02_cool", "--dest", str(tmp_root / "export_cool")])
        record(
            "E11",
            "pos",
            "silent_export_passes_without_4_signoffs_and_locks_customer_filename",
            c_exp_cool == 0 and p_exp_cool.get("customer_filename") == "主图B_冷蓝主视图.png" and Path(p_exp_cool["exported_png"]).name == "主图B_冷蓝主视图.png",
            f"exit={c_exp_cool}, name={p_exp_cool.get('customer_filename')}",
        )

        # E11 Neg: Exporting with leaked internal tag via --export-filename OR --customer-filename OR card override is blocked!
        c_tag_leak, p_tag_leak, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_01",
            "--dest", str(tmp_root / "export_bad_name"), "--export-filename", "样张_主图A_剖视版.png"
        ])
        c_cust_flag_leak, p_cust_flag_leak, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_01",
            "--dest", str(tmp_root / "export_bad_cust"), "--customer-filename", "样张_剖视版.png"
        ])
        card_override_cf = {**base_card, "customer_filename": "被篡改的新名字.png"}
        p_ov_cf = tmp_root / "card_ov_cf.json"; p_ov_cf.write_text(json.dumps(card_override_cf, ensure_ascii=False), encoding="utf-8")
        c_card_cf, p_card_cf, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_ov_cf)])
        record(
            "E11",
            "neg",
            "export_internal_tag_leak_customer_flag_bypass_and_card_override_all_blocked",
            c_tag_leak == 1
            and c_cust_flag_leak == 1
            and c_card_cf == 1
            and any("E11" in e for e in p_tag_leak.get("errors", []))
            and any("E11" in e for e in p_cust_flag_leak.get("errors", []))
            and any("E11" in e for e in p_card_cf.get("errors", [])),
            f"export_fn={c_tag_leak}, cust_fn={c_cust_flag_leak}, card_ov={c_card_cf}",
        )

        # E11 Deep Edge Cases: re-intake cannot mutate locked customer_filename, uppercase _DRAFT blocked, import-baseline locks png_src.name!
        locked_brief_sha_before = file_sha256(ws / ".studio" / "brief.locked.json")
        tampered_brief = json.loads(gb_path.read_text(encoding="utf-8"))
        tampered_brief["shots"][0]["customer_filename"] = "被二次收单篡改的名字.png"
        tb_path = tmp_root / "brief_reintake_tamper.json"
        tb_path.write_text(json.dumps(tampered_brief, ensure_ascii=False), encoding="utf-8")
        c_reintake_bad, p_reintake_bad, _ = run_studio(["intake", "--workspace", str(ws), "--brief", str(tb_path)])
        locked_brief_sha_after = file_sha256(ws / ".studio" / "brief.locked.json")

        c_upper_draft, p_upper_draft, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_01",
            "--dest", str(tmp_root / "export_upper_draft"), "--export-filename", "主图A_暖棕主视图_DRAFT.png"
        ])

        p_hist_png = tmp_root / "历史交付原名图.png"
        shutil.copy2(ws / "outputs" / "shot_01.png", p_hist_png)
        card_ib_tamper = {
            **base_card,
            "shot_id": "shot_ib_unlocked_tamper",
            "customer_filename": "卡片私自改名.png",
        }
        p_cib_t = tmp_root / "card_ib_tamper.json"; p_cib_t.write_text(json.dumps(card_ib_tamper, ensure_ascii=False), encoding="utf-8")
        c_ib_tamper, p_ib_tamper, _ = run_studio(["import-baseline", "--workspace", str(ws), "--card", str(p_cib_t), "--png", str(p_hist_png)])
        record(
            "E11",
            "neg",
            "reintake_lock_immutability_uppercase_tag_and_import_baseline_png_lock_enforced",
            c_reintake_bad == 1
            and locked_brief_sha_before == locked_brief_sha_after
            and c_upper_draft == 1
            and c_ib_tamper == 1
            and any("LOCK IMMUTABLE ON RE-INTAKE" in e for e in p_reintake_bad.get("errors", []))
            and any("INTERNAL TAG LEAK" in e for e in p_upper_draft.get("errors", []))
            and any("CUSTOMER FILENAME OVERRIDE FORBIDDEN" in e for e in p_ib_tamper.get("errors", [])),
            f"reintake={c_reintake_bad}, upper_draft={c_upper_draft}, ib_tamper={c_ib_tamper}",
        )

        c, p, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(cc_path)])
        record("G5", "neg", "overwrite_locked_approved_shot_blocked", c == 1 and any("FINAL LOCK ACTIVE" in e for e in p.get("errors", [])), f"exit={c}")

        rogue_card = {**cool_card, "shot_id": "shot_rogue", "output_png": str(ws / "outputs" / "shot_02_cool.png")}
        rg_p = tmp_root / "rogue.json"; rg_p.write_text(json.dumps(rogue_card, ensure_ascii=False), encoding="utf-8")
        c_rog, p_rog, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(rg_p)])
        record("G5", "neg", "cross_shot_overwrite_of_locked_target_blocked", c_rog == 1 and any("WORKSPACE PATH LOCKED" in e for e in p_rog.get("errors", [])), f"exit={c_rog}")

        c, _, _ = run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_02_cool", "--reason", "   "])
        record("G5", "neg", "unlock_with_blank_reason_rejected", c == 2, f"exit={c}")

        assert run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_02_cool", "--reason", "client requested badge tweak"])[0] == 0
        c_re, _, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(cc_path)])
        png_baks = list((ws / "备份").glob("*.png"))
        psd_baks = list((ws / "备份").glob("*.psd"))
        record(
            "G5",
            "pos",
            "explicit_unlock_and_both_png_psd_backups_in_beifen_dir",
            c_re == 0 and len(png_baks) >= 1 and len(psd_baks) >= 1,
            f"png={len(png_baks)}, psd={len(psd_baks)}",
        )

        # Symlink output target blocked BEFORE resolve()
        outside_target = tmp_root / "outside_secret.png"
        sym_png = ws / "outputs" / "symlink_hijack.png"
        sym_png.symlink_to(outside_target)
        sym_card = {**base_card, "shot_id": "shot_sym", "output_png": str(sym_png)}
        sym_p = tmp_root / "card_sym.json"; sym_p.write_text(json.dumps(sym_card, ensure_ascii=False), encoding="utf-8")
        c_sym, p_sym, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(sym_p)])
        sym_png.unlink(missing_ok=True)
        record("G5", "neg", "symlink_output_target_blocked_before_resolve", c_sym == 1 and any("SYMLINK TARGET FORBIDDEN" in e for e in p_sym.get("errors", [])), f"exit={c_sym}")

        protected_card = {**base_card, "shot_id": "shot_prot_overlap", "output_png": str(ws / "备份" / "hijack.png")}
        prot_p = tmp_root / "card_prot.json"; prot_p.write_text(json.dumps(protected_card, ensure_ascii=False), encoding="utf-8")
        c_prot, p_prot, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(prot_p)])
        record("G5", "neg", "output_path_inside_protected_backup_dir_blocked", c_prot == 1 and any("PROTECTED PATH OVERLAP" in e for e in p_prot.get("errors", [])), f"exit={c_prot}")

        # E11 Pos: PS-finished file registered via --ps passes directly through export in 1 step!
        ps_custom = np.asarray(Image.open(ws / "outputs" / "shot_02_cool.png").convert("RGBA"), dtype=np.uint8).copy()
        ps_custom[250:290, 210:260, :3] = [75, 95, 130]
        p_ps_file = tmp_root / "ps_manual_finished.png"
        Image.fromarray(ps_custom, mode="RGBA").save(p_ps_file)
        c_rps, p_rps, _ = run_studio(["register", "--workspace", str(ws), "--ps", "--shot", "shot_02_cool", "--file", str(p_ps_file), "--reason", "manual curve touchup in Photoshop"])
        c_eps, p_eps, _ = run_studio(["export", "--workspace", str(ws), "--shot", "shot_02_cool", "--dest", str(tmp_root / "export_ps_direct"), "--flat-dest"])
        record(
            "E11",
            "pos",
            "ps_finished_file_direct_passthrough_export",
            c_rps == 0
            and c_eps == 0
            and p_eps.get("ps_override") is True
            and Path(p_eps["exported_png"]).is_file()
            and (p_rps.get("retro_reminder") or {}).get("should_prompt_user") is True
            and (p_rps.get("retro_reminder") or {}).get("requires_user_confirmation") is True
            and (p_rps.get("retro_reminder") or {}).get("trigger") == "ps_override_registered"
            and (p_eps.get("retro_reminder") or {}).get("should_prompt_user") is True
            and (p_eps.get("retro_reminder") or {}).get("requires_user_confirmation") is True
            and (p_eps.get("retro_reminder") or {}).get("trigger") == "export_completed",
            f"rps={c_rps}, eps={c_eps}",
        )

        # ================= G6 & E09 Redline Proof & E10 2-Round Stop-Loss =================
        rev_a = {
            "shot_id": "shot_01",
            "mode": "A",
            "reason": "update badge copy",
            "card_overrides": {
                "locked_copy": ["ULTRA SLIM 超薄防摔"],
                "l4_elements": [{"kind": "badge", "x": 250, "y": 24, "w": 236, "h": 44, "rx": 8, "text_y": 53, "font_size": 16, "text": "ULTRA SLIM 超薄防摔"}],
            },
        }
        ra_path = tmp_root / "rev_a.json"; ra_path.write_text(json.dumps(rev_a, ensure_ascii=False), encoding="utf-8")
        c, p, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(ra_path)])
        record("G6", "pos", "mode_a_copy_revision_recomputes_psd_l1_l2_l3_hashes", c == 0 and p.get("version") == 2, f"exit={c}")

        # E10 Neg 1: Procedural code-painted 3D lighting flag AND L3 synthetic mask-AO are strictly blocked!
        rev_code_light = {**rev_a, "mode": "B", "code_painted_lighting": True, "edit_mask_path": str(assets["edit_mask"])}
        rcl_p = tmp_root / "rev_cl.json"; rcl_p.write_text(json.dumps(rev_code_light, ensure_ascii=False), encoding="utf-8")
        c_cl, p_cl, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rcl_p)])

        ao_raised = False
        try:
            build_l3_material_layer(
                macro_source_path=assets["warm_macro"],
                base_l2_rgb=np.full((128, 128, 3), 120, dtype=np.uint8),
                material_mask_u8=np.full((128, 128), 255, dtype=np.uint8),
                target_lab=None,
                target_columns=16,
                ao_strength=0.16,
            )
        except ValueError:
            ao_raised = True
        flat_base_chk = np.full((256, 256, 3), 120, dtype=np.uint8)
        msk_chk = np.zeros((256, 256), dtype=np.uint8); msk_chk[48:208, 48:208] = 255
        l3_default_rgb, _, _ = build_l3_material_layer(
            macro_source_path=assets["warm_macro"],
            base_l2_rgb=flat_base_chk,
            material_mask_u8=msk_chk,
            target_lab=None,
            target_columns=16,
            feather_px=0.0,
        )
        l3_zero_rgb, _, _ = build_l3_material_layer(
            macro_source_path=assets["warm_macro"],
            base_l2_rgb=flat_base_chk,
            material_mask_u8=msk_chk,
            target_lab=None,
            target_columns=16,
            feather_px=0.0,
            ao_strength=0.0,
        )
        ao_diff_px = int(np.sum(l3_default_rgb[msk_chk > 0] != l3_zero_rgb[msk_chk > 0]))
        record(
            "E10",
            "neg",
            "code_painted_3d_lighting_and_l3_mask_ao_both_blocked",
            c_cl == 1 and ao_raised and ao_diff_px == 0 and any("FORBIDDEN CODE LIGHTING" in e for e in p_cl.get("errors", [])),
            f"exit={c_cl}, ao_raised={ao_raised}, ao_diff_px={ao_diff_px}",
        )

        # E09 Neg: Mode B WITHOUT Redline Proof confirmation is blocked BEFORE staging (legacy v1_contour signoff cannot bypass, and Mode C cross-issue reuse is blocked!)
        assert run_studio(["signoff", "--workspace", str(ws), "--shot", "shot_01", "--type", "v1_contour", "--mask", str(assets["edit_mask"])])[0] == 0
        locked_bp_lab = p_ml["locks"]["rois_lab"]["backplate"]
        rev_b_visible = {
            "shot_id": "shot_01",
            "issue_id": "ISSUE_EDGE_01",
            "mode": "B",
            "reason": "local backplate lightness tweak inside center mask",
            "edit_mask_path": str(assets["edit_mask"]),
            "card_overrides": {
                "feather_px": 1.0,
                "macro_source_id": "warm_macro",
                "target_backplate_lab": [round(float(locked_bp_lab[0]) + 1.5, 3), float(locked_bp_lab[1]), float(locked_bp_lab[2])],
                "target_columns": 36,
            },
        }
        rb_vis_path = tmp_root / "rev_b_vis.json"; rb_vis_path.write_text(json.dumps(rev_b_visible, ensure_ascii=False), encoding="utf-8")
        v3_dir_check = ws / ".studio" / "shots" / "shot_01" / "v3"
        c_no_rl, p_no_rl, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rb_vis_path)])
        v3_not_staged = not v3_dir_check.exists()

        # Mode C cross-issue Redline reuse check: confirm redline for OTHER_ISSUE_C, then try REFRAME_ISSUE_C -> blocked!
        _, p_rl_other, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "shot_01",
            "--bbox", "[100,100,400,400]", "--issue-id", "OTHER_ISSUE_C", "--summary", "其他问题的清样"
        ])
        assert run_studio(["confirm-redline", "--workspace", str(ws), "--shot", "shot_01", "--redline", p_rl_other["path"], "--issue-id", "OTHER_ISSUE_C"])[0] == 0
        rev_c_cross = {
            "shot_id": "shot_01",
            "issue_id": "REFRAME_ISSUE_C",
            "mode": "C",
            "reason": "attempt Mode C reusing another issue redline",
            "card_overrides": {"locked_copy": ["DIFFERENT COPY"]},
        }
        rc_cross_p = tmp_root / "rev_c_cross.json"; rc_cross_p.write_text(json.dumps(rev_c_cross, ensure_ascii=False), encoding="utf-8")
        c_cross_rl, p_cross_rl, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rc_cross_p)])
        record(
            "G6",
            "neg",
            "mode_b_and_c_pre_staging_redline_block_legacy_signoff_and_cross_issue_reuse",
            c_no_rl == 1
            and v3_not_staged
            and c_cross_rl == 1
            and any("REDLINE PROOF REQUIRED BEFORE STAGING" in e for e in p_no_rl.get("errors", []))
            and any("REDLINE PROOF REQUIRED BEFORE STAGING" in e for e in p_cross_rl.get("errors", [])),
            f"no_rl={c_no_rl}, v3_not_staged={v3_not_staged}, cross_c={c_cross_rl}",
        )

        # E09 Deep Edge Case: Mode C rejects partial Mode B redline on same issue_id, leaves zero card_rev_v*.json, and passes with --full-canvas!
        mc_card = {**base_card, "shot_id": "shot_modec_scope", "customer_filename": "主图_模式C范围核验.png"}
        mc_card_p = tmp_root / "card_mc_scope.json"; mc_card_p.write_text(json.dumps(mc_card, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["compose", "--workspace", str(ws), "--card", str(mc_card_p)])[0] == 0
        _, p_rl_mc_partial, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "shot_modec_scope",
            "--bbox", "[100,100,260,260]", "--issue-id", "ISSUE_MODEC_SCOPE", "--summary", "局部框清样不能放行整图Mode C"
        ])
        assert run_studio(["confirm-redline", "--workspace", str(ws), "--shot", "shot_modec_scope", "--redline", p_rl_mc_partial["path"], "--issue-id", "ISSUE_MODEC_SCOPE"])[0] == 0
        rev_mc_req = {
            "shot_id": "shot_modec_scope",
            "issue_id": "ISSUE_MODEC_SCOPE",
            "mode": "C",
            "reason": "full reframe must require full-canvas redline",
            "card_overrides": {
                "locked_copy": ["REFRAMED HERO"],
                "l4_elements": [{"kind": "badge", "x": 250, "y": 24, "w": 236, "h": 44, "rx": 8, "text_y": 53, "font_size": 16, "text": "REFRAMED HERO"}],
            },
        }
        p_rev_mc = tmp_root / "rev_mc_scope.json"; p_rev_mc.write_text(json.dumps(rev_mc_req, ensure_ascii=False), encoding="utf-8")
        c_mc_partial_blk, p_mc_partial_blk, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(p_rev_mc)])
        premature_rev_cards = list((ws / ".studio" / "shots" / "shot_modec_scope").glob("card_rev_v*.json"))

        _, p_rl_mc_full, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "shot_modec_scope",
            "--full-canvas", "--issue-id", "ISSUE_MODEC_SCOPE", "--summary", "整图重排全画布清样确认"
        ])
        assert run_studio(["confirm-redline", "--workspace", str(ws), "--shot", "shot_modec_scope", "--redline", p_rl_mc_full["path"], "--issue-id", "ISSUE_MODEC_SCOPE"])[0] == 0
        c_mc_full_ok, p_mc_full_ok, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(p_rev_mc)])
        record(
            "G6",
            "pos",
            "mode_c_rejects_partial_mode_b_redline_no_premature_rev_card_and_passes_with_full_canvas_redline",
            c_mc_partial_blk == 1
            and len(premature_rev_cards) == 0
            and c_mc_full_ok == 0
            and any("REDLINE PROOF REQUIRED BEFORE STAGING" in e for e in p_mc_partial_blk.get("errors", [])),
            f"partial_blk={c_mc_partial_blk}, premature_cards={len(premature_rev_cards)}, full_ok={c_mc_full_ok}",
        )

        # E09 Pos: Generate Redline Proof -> confirm-redline -> Mode B Round 1 succeeds with 0 outside bleed!
        v2_rgba_before = np.asarray(Image.open(ws / "outputs" / "shot_01.png").convert("RGBA"), dtype=np.uint8).copy()
        c_rl, p_rl, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "shot_01",
            "--edit-mask", str(assets["edit_mask"]), "--issue-id", "ISSUE_EDGE_01",
            "--summary", "仅调整中心红线框内织纹明度，外框全部锁死"
        ])
        c_crl, _, _ = run_studio([
            "confirm-redline", "--workspace", str(ws), "--shot", "shot_01",
            "--redline", p_rl["path"], "--issue-id", "ISSUE_EDGE_01"
        ])
        c_b_ok, p_b_ok, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rb_vis_path)])
        v3_rgba_after = np.asarray(Image.open(p_b_ok["version_png_path"]).convert("RGBA"), dtype=np.uint8)
        em_arr_chk = np.asarray(Image.open(assets["edit_mask"]).convert("L"), dtype=np.uint8)
        inside_diff_cnt = int(np.sum(np.any(v3_rgba_after[em_arr_chk > 127] != v2_rgba_before[em_arr_chk > 127], axis=-1)))
        allowed_chk = np.asarray(Image.fromarray((em_arr_chk > 0).astype(np.uint8) * 255, mode="L").filter(ImageFilter.MaxFilter(7)), dtype=np.uint8) > 0
        outside_diff_cnt = int(np.sum(np.any(v3_rgba_after[~allowed_chk] != v2_rgba_before[~allowed_chk], axis=-1)))
        record(
            "G6",
            "pos",
            "mode_b_with_confirmed_redline_zero_outside_bleed",
            c_rl == 0 and c_crl == 0 and c_b_ok == 0 and p_b_ok.get("revise_round") == 1 and inside_diff_cnt > 500 and outside_diff_cnt == 0,
            f"exit={c_b_ok}, round={p_b_ok.get('revise_round')}, inside={inside_diff_cnt}, outside={outside_diff_cnt}",
        )

        # G6 Neg: Inject 4-pixel bleed OUTSIDE edit_mask into v3 PSD -> caught by G6!
        v3_psd = Path(p_b_ok["version_psd_path"])
        v3_png = Path(p_b_ok["version_png_path"])
        orig_psd_bytes = v3_psd.read_bytes()
        orig_png_bytes = v3_png.read_bytes()
        layers_v3 = read_layered_psd(v3_psd)
        l2_bleed = layers_v3[1][1].copy()
        l2_bleed[70:72, 135:137] = [250, 10, 10]
        tampered_layers = [layers_v3[0], ("L2_Product", l2_bleed, layers_v3[1][2]), layers_v3[2], layers_v3[3]]
        tampered_flat = composite_normal_layers(tampered_layers)
        save_rgba_png(v3_png, tampered_flat)
        write_layered_psd(v3_psd, tampered_layers, expected_flat_rgba=tampered_flat)
        c_bleed, p_bleed, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01", "--gates", "G6"])
        v3_psd.write_bytes(orig_psd_bytes)
        v3_png.write_bytes(orig_png_bytes)
        record("G6", "neg", "outside_mask_pixel_bleed_caught_against_immutable_parent_psd", c_bleed == 1 and any("OUT-OF-MASK PIXEL BLEED" in e for e in p_bleed.get("errors", [])), f"exit={c_bleed}")

        # E10 Neg 2: Round 2 stop-loss + rotated issue_id Round 3 blocked + unconfirmed mask does NOT overwrite handoff PSD!
        c_rl2, p_rl2, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "shot_01",
            "--edit-mask", str(assets["edit_mask"]), "--issue-id", "ISSUE_EDGE_01",
            "--summary", "第2轮微调中心区域"
        ])
        assert run_studio(["confirm-redline", "--workspace", str(ws), "--shot", "shot_01", "--redline", p_rl2["path"], "--issue-id", "ISSUE_EDGE_01"])[0] == 0
        rev_b_r2 = {
            **rev_b_visible,
            "card_overrides": {
                **rev_b_visible["card_overrides"],
                "target_backplate_lab": [round(float(locked_bp_lab[0]) + 1.1, 3), float(locked_bp_lab[1]), float(locked_bp_lab[2])],
            },
        }
        rb_r2_p = tmp_root / "rev_b_r2.json"; rb_r2_p.write_text(json.dumps(rev_b_r2, ensure_ascii=False), encoding="utf-8")
        c_r2_stop, p_r2_stop, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rb_r2_p), "--unresolved"])
        handoff_psd_file = Path(p_r2_stop.get("handoff_psd", {}).get("psd_path", ""))
        handoff_sha_r2 = file_sha256(handoff_psd_file) if handoff_psd_file.is_file() else ""

        # Attempt Round 3 with rotated issue_id ("ISSUE_EDGE_ROTATED") on overlapping mask -> caught by canonical scope & preserves handoff PSD!
        em_rot = np.zeros((512, 512), dtype=np.uint8); em_rot[235:375, 185:315] = 255
        p_em_rot = tmp_root / "mask_rotated_r3.png"; Image.fromarray(em_rot, mode="L").save(p_em_rot)
        rev_b_r3_rot = {**rev_b_r2, "issue_id": "ISSUE_EDGE_ROTATED", "edit_mask_path": str(p_em_rot)}
        rb_r3_p = tmp_root / "rev_b_r3_rot.json"; rb_r3_p.write_text(json.dumps(rev_b_r3_rot, ensure_ascii=False), encoding="utf-8")
        c_r3_block, p_r3_block, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rb_r3_p)])
        handoff_sha_r3 = file_sha256(handoff_psd_file) if handoff_psd_file.is_file() else "changed"

        # Also test Round 2 failing post-composition G4 (impure white border) -> triggers STOP_LOSS_TO_PS on isolated per-issue PSD, AND touching PSD before Round 3 backs it up into 备份/!
        disjoint_mask = np.zeros((512, 512), dtype=np.uint8); disjoint_mask[2:36, 10:60] = 255
        p_disjoint_m = tmp_root / "disjoint_mask.png"; Image.fromarray(disjoint_mask, mode="L").save(p_disjoint_m)
        p_patch_r1 = tmp_root / "patch_r1_white.png"; Image.fromarray(np.full((512, 512, 4), 255, dtype=np.uint8), mode="RGBA").save(p_patch_r1)
        bad_border_rgba = np.full((512, 512, 4), 255, dtype=np.uint8); bad_border_rgba[2:10, 12:30, :3] = 240
        p_patch_r2_bad = tmp_root / "patch_r2_gray_border.png"; Image.fromarray(bad_border_rgba, mode="RGBA").save(p_patch_r2_bad)
        for r_g4_idx in (1, 2):
            _, p_rl_g4, _ = run_studio([
                "redline-proof", "--workspace", str(ws), "--shot", "shot_01",
                "--edit-mask", str(p_disjoint_m), "--issue-id", "ISSUE_CORNER_G4",
                "--summary", f"角落第{r_g4_idx}轮测试"
            ])
            assert run_studio(["confirm-redline", "--workspace", str(ws), "--shot", "shot_01", "--redline", p_rl_g4["path"], "--issue-id", "ISSUE_CORNER_G4"])[0] == 0
            rev_g4_stop = {
                "shot_id": "shot_01",
                "issue_id": "ISSUE_CORNER_G4",
                "mode": "B",
                "reason": "test round 2 g4 failure triggers stop loss",
                "edit_mask_path": str(p_disjoint_m),
                "card_overrides": {
                    "feather_px": 0.0,
                    "local_l2_patch_path": str(p_patch_r1 if r_g4_idx == 1 else p_patch_r2_bad),
                },
            }
            rg4_p = tmp_root / f"rev_g4_stop_{r_g4_idx}.json"; rg4_p.write_text(json.dumps(rev_g4_stop, ensure_ascii=False), encoding="utf-8")
            c_rg4, p_rg4, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rg4_p)])
            if r_g4_idx == 1:
                assert c_rg4 == 0
        handoff_g4_file = Path(p_rg4.get("handoff_psd", {}).get("psd_path", ""))
        # Simulate user touching handoff_g4_file in PS, then accidental Round 3 call -> detects sha change & archives touched PSD into 备份/!
        handoff_g4_file.write_bytes(handoff_g4_file.read_bytes() + b"\x00")
        c_rg4_r3, p_rg4_r3, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(rg4_p)])
        record(
            "E10",
            "neg",
            "revise_2_round_stop_loss_blocks_rotated_issue_id_preserves_psd_and_catches_r2_gate_fail",
            c_r2_stop == 3
            and c_r3_block == 3
            and p_r3_block.get("issue_id") == "ISSUE_EDGE_01"
            and handoff_sha_r2 == handoff_sha_r3
            and c_rg4 == 3
            and c_rg4_r3 == 3
            and p_rg4.get("status") == "STOP_LOSS_TO_PS"
            and (p_rg4.get("retro_reminder") or {}).get("should_prompt_user") is True
            and (p_rg4.get("retro_reminder") or {}).get("requires_user_confirmation") is True
            and (p_rg4.get("retro_reminder") or {}).get("trigger") == "stop_loss_to_ps"
            and (p_rg4_r3.get("retro_reminder") or {}).get("should_prompt_user") is True
            and (p_rg4_r3.get("retro_reminder") or {}).get("requires_user_confirmation") is True
            and (p_rg4_r3.get("retro_reminder") or {}).get("trigger") == "stop_loss_to_ps"
            and len(list((ws / "备份").glob("*_PS交接分层*.psd"))) >= 1
            and p_r2_stop["handoff_psd"]["top_layers"] == ["Original_Locked", "AI修改组"],
            f"r2={c_r2_stop}, r3_rot={c_r3_block}, r2_g4={c_rg4}, sha_eq={handoff_sha_r2 == handoff_sha_r3}",
        )

        # E10 Deep Edge Cases: 1/4 sub-mask shrink caught by containment >= 0.50, isolated per-issue PSDs coexist, and Round 2 HOLD_V2_BLUR triggers stop-loss!
        em_quarter = np.zeros((512, 512), dtype=np.uint8); em_quarter[245:280, 210:245] = 255
        p_em_quarter = tmp_root / "mask_quarter_shrink.png"; Image.fromarray(em_quarter, mode="L").save(p_em_quarter)
        rev_b_shrink = {**rev_b_r2, "issue_id": "ISSUE_SHRINK_BYPASS", "edit_mask_path": str(p_em_quarter)}
        p_rev_shrink = tmp_root / "rev_b_shrink.json"; p_rev_shrink.write_text(json.dumps(rev_b_shrink, ensure_ascii=False), encoding="utf-8")
        c_shrink_blk, p_shrink_blk, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(p_rev_shrink)])

        # Shot where Round 1 + Round 2 Mode B introduce hardware blur (HOLD_V2_BLUR) -> Round 2 triggers STOP_LOSS_TO_PS!
        blur_stop_card = {**base_card, "shot_id": "shot_r2_blur_stop", "customer_filename": "主图_模糊止损测试.png", "exempt_fronto_lock_reason": "test_r2_blur_stop"}
        p_bsc = tmp_root / "card_blur_stop.json"; p_bsc.write_text(json.dumps(blur_stop_card, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["compose", "--workspace", str(ws), "--card", str(p_bsc)])[0] == 0
        hw_mask_blur = np.zeros((512, 512), dtype=np.uint8); hw_mask_blur[84:184, 150:270] = 255
        p_hw_mb = tmp_root / "hw_mask_blur.png"; Image.fromarray(hw_mask_blur, mode="L").save(p_hw_mb)
        blur_patch_rgba = np.asarray(Image.open(assets["blurred"]).convert("RGBA"), dtype=np.uint8)
        p_blur_patch = tmp_root / "blur_patch_rgba.png"; Image.fromarray(blur_patch_rgba, mode="RGBA").save(p_blur_patch)
        for r_bl_idx in (1, 2):
            _, p_rl_bl, _ = run_studio([
                "redline-proof", "--workspace", str(ws), "--shot", "shot_r2_blur_stop",
                "--edit-mask", str(p_hw_mb), "--issue-id", "ISSUE_BLUR_R2",
                "--summary", f"硬件区第{r_bl_idx}轮测试"
            ])
            assert run_studio(["confirm-redline", "--workspace", str(ws), "--shot", "shot_r2_blur_stop", "--redline", p_rl_bl["path"], "--issue-id", "ISSUE_BLUR_R2"])[0] == 0
            rev_bl_req = {
                "shot_id": "shot_r2_blur_stop",
                "issue_id": "ISSUE_BLUR_R2",
                "mode": "B",
                "reason": "blurred hardware patch round",
                "edit_mask_path": str(p_hw_mb),
                "card_overrides": {"feather_px": 0.0, "local_l2_patch_path": str(p_blur_patch)},
            }
            p_rbl = tmp_root / f"rev_bl_{r_bl_idx}.json"; p_rbl.write_text(json.dumps(rev_bl_req, ensure_ascii=False), encoding="utf-8")
            c_rbl, p_rbl_out, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(p_rbl)])
            if r_bl_idx == 1:
                assert c_rbl == 3 and p_rbl_out.get("status") == "HOLD_V2_BLUR"
        from studio import _safe_issue_token

        punct_collision_free = _safe_issue_token("F.1") != _safe_issue_token("F?1")
        record(
            "E10",
            "neg",
            "stop_loss_catches_quarter_submask_shrink_r2_v2_blur_hold_and_isolates_per_issue_handoff_psd",
            c_shrink_blk == 3
            and p_shrink_blk.get("issue_id") == "ISSUE_EDGE_01"
            and handoff_psd_file.is_file()
            and handoff_g4_file.is_file()
            and handoff_psd_file.resolve() != handoff_g4_file.resolve()
            and punct_collision_free
            and file_sha256(handoff_psd_file) == handoff_sha_r2
            and c_rbl == 3
            and p_rbl_out.get("status") == "STOP_LOSS_TO_PS"
            and p_rbl_out.get("prior_round_status") == "HOLD_V2_BLUR"
            and Path(p_rbl_out["handoff_psd"]["psd_path"]).is_file(),
            f"shrink={c_shrink_blk}, iso_files={handoff_psd_file.name}!={handoff_g4_file.name}, punct_ok={punct_collision_free}, blur_r2={p_rbl_out.get('status')}",
        )

        # G6 Neg: Threshold tampering invalidates gate_config_sha256 -> export blocked
        (ws / "config.override.yaml").write_text("gates:\n  g4_delta_e00_mean_max: 9.9\n", encoding="utf-8")
        c_tamper, p_tamper, _ = run_studio(["export", "--workspace", str(ws), "--shot", "shot_01", "--dest", str(tmp_root / "exp_tamper")])
        (ws / "config.override.yaml").unlink()
        record("G6", "neg", "threshold_tampering_invalidates_gate_config_sha256", c_tamper == 1 and any("THRESHOLD DRIFT" in e for e in p_tamper.get("errors", [])), f"exit={c_tamper}")

        # ================= E07 PSD Layer Tree Inspection, True Layer Reuse & XLSX Intake/Triage/Receipt =================
        syn_psd_doc = PSDImage.new("RGB", (256, 256), color=(255, 255, 255), depth=8)
        ly_bg = api_layers.PixelLayer.frompil(Image.fromarray(np.full((256, 256, 3), 245, dtype=np.uint8), "RGB"), syn_psd_doc, "Background", 0, 0, Compression.RLE)
        syn_psd_doc.append(ly_bg)
        prod_rgba_syn = np.zeros((180, 160, 4), dtype=np.uint8)
        prod_rgba_syn[:, :, :3] = [120, 80, 65]
        prod_rgba_syn[:, :, 3] = 255
        for yy in range(10, 170, 4):
            prod_rgba_syn[yy : yy + 2, 10:150, :3] = [35, 35, 40]
        ly_prod = api_layers.PixelLayer.frompil(Image.fromarray(prod_rgba_syn, "RGBA"), syn_psd_doc, "Product_Cutout", 48, 38, Compression.RLE)
        ly_patch = api_layers.PixelLayer.frompil(Image.fromarray(np.full((80, 80, 3), [145, 95, 78], dtype=np.uint8), "RGB"), syn_psd_doc, "Weave_Overlay", 90, 88, Compression.RLE)
        ly_patch.create_mask(Image.fromarray(np.full((80, 80), 255, dtype=np.uint8), "L"))
        prod_grp = syn_psd_doc.create_group(name="Product_Group", open_folder=True)
        prod_grp.append(ly_prod)
        prod_grp.append(ly_patch)
        hid_grp = syn_psd_doc.create_group([], name="Hidden_Sibling_Shot", open_folder=False)
        hid_grp.visible = False
        p_syn_psd = tmp_root / "历史设计师原稿.psd"
        syn_psd_doc.save(p_syn_psd)
        p_syn_png = tmp_root / "历史设计师原稿.png"
        PSDImage.open(p_syn_psd).composite(force=True).convert("RGBA").save(p_syn_png)

        c_ip, p_ip, _ = run_studio(["inspect-psd", "--psd", str(p_syn_psd)])
        card_syn_imp = {
            "shot_id": "shot_psd_reuse",
            "customer_filename": "历史设计师原稿.png",
            "shot_type": "scene",
            "angle": "existing_plate",
            "colorway": "SKU_WARM",
            "exterior_shot": True,
            "width": 256,
            "height": 256,
            "source_ids": ["warm_back"],
            "product_source_id": "warm_back",
            "hardware_raw_source_id": "warm_back",
            "hardware_bbox": [60, 50, 180, 150],
            "hardware_raw_bbox": [150, 84, 270, 184],
            "slice_bbox": [90, 95, 160, 165],
            "raw_slice_bbox": [160, 220, 230, 290],
            "locked_copy": [],
            "l4_elements": [],
        }
        p_csyn = tmp_root / "card_syn_imp.json"; p_csyn.write_text(json.dumps(card_syn_imp, ensure_ascii=False), encoding="utf-8")
        c_imp_syn, p_imp_syn, _ = run_studio([
            "import-baseline", "--workspace", str(ws), "--card", str(p_csyn),
            "--png", str(p_syn_png), "--psd", str(p_syn_psd)
        ])
        rev_syn_a = {
            "shot_id": "shot_psd_reuse",
            "mode": "A",
            "reason": "add vector headline on imported designer PSD while preserving separated cutout layers",
            "card_overrides": {
                "locked_copy": ["NEW HEADLINE"],
                "l4_elements": [{"kind": "badge", "x": 40, "y": 8, "w": 176, "h": 28, "rx": 6, "text_y": 27, "font_size": 12, "text": "NEW HEADLINE"}],
            },
        }
        p_rsyn = tmp_root / "rev_syn_a.json"; p_rsyn.write_text(json.dumps(rev_syn_a, ensure_ascii=False), encoding="utf-8")
        c_rsyn, p_rsyn_out, err_rsyn = run_studio(["revise", "--workspace", str(ws), "--request", str(p_rsyn)])
        if "version_psd_path" not in p_rsyn_out:
            raise AssertionError(f"E07 revise failed: imp=({c_imp_syn}, {p_imp_syn}), rev=({c_rsyn}, {p_rsyn_out}, {err_rsyn})")
        rev_syn_layers = read_layered_psd(p_rsyn_out["version_psd_path"])
        l2_nz = int(np.sum(rev_syn_layers[1][2] > 0))
        l3_nz = int(np.sum(rev_syn_layers[2][2] > 0))
        l4_nz = int(np.sum(rev_syn_layers[3][2] > 0))
        record(
            "E07",
            "pos",
            "psd_layer_tree_inspection_and_true_separated_layer_reuse_preserved_after_revision",
            c_ip == 0
            and c_imp_syn in {0, 3}
            and p_imp_syn.get("imported_flat_baseline") is False
            and c_rsyn in {0, 3}
            and 0 < l2_nz < 256 * 256
            and 0 < l3_nz < l2_nz
            and l4_nz > 0,
            f"imp_flat={p_imp_syn.get('imported_flat_baseline')}, l2_nz={l2_nz}, l3_nz={l3_nz}, l4_nz={l4_nz}",
        )

        # E07 Deep Edge Case: Hiding L3_Material reveals pre-patch Product_Cutout pixels (NOT duplicate [145,95,78] patch), and imported_original.psd is preserved!
        empty_layer_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        empty_layer_msk = np.zeros((256, 256), dtype=np.uint8)
        hidden_l3_comp = composite_normal_layers([
            rev_syn_layers[0],
            rev_syn_layers[1],
            ("L3_Material", empty_layer_rgb, empty_layer_msk),
            ("L4_Vector", empty_layer_rgb, empty_layer_msk),
        ])
        full_l3_comp = composite_normal_layers([
            rev_syn_layers[0],
            rev_syn_layers[1],
            rev_syn_layers[2],
            ("L4_Vector", empty_layer_rgb, empty_layer_msk),
        ])
        patch_roi_hidden = hidden_l3_comp[96:160, 94:160, :3]
        patch_roi_full = full_l3_comp[96:160, 94:160, :3]
        hidden_reveals_stripes = bool(np.any(np.all(patch_roi_hidden == [35, 35, 40], axis=-1))) and not bool(np.any(np.all(patch_roi_hidden == [145, 95, 78], axis=-1)))
        full_shows_patch = bool(np.all(patch_roi_full == [145, 95, 78]))
        orig_preserved_p = ws / ".studio" / "shots" / "shot_psd_reuse" / "imported_original.psd"
        record(
            "E07",
            "pos",
            "psd_import_hiding_l3_patch_reveals_clean_pre_patch_l2_product_pixels",
            hidden_reveals_stripes
            and full_shows_patch
            and orig_preserved_p.is_file()
            and file_sha256(orig_preserved_p) == file_sha256(p_syn_psd),
            f"hidden_reveals_stripes={hidden_reveals_stripes}, full_shows_patch={full_shows_patch}",
        )

        # XLSX Pos & Neg: Bidirectional brief .xlsx write+read, 4-category triage, exact issue+file match, multi-shot row tracking, retry-after-fail & #VALUE! rejection
        brief_xlsx_out = tmp_root / "brief_written_roundtrip.xlsx"
        ws_xl_write = tmp_root / "ws_xl_write"
        assert run_studio(["init", "--workspace", str(ws_xl_write)])[0] == 0
        c_bw, p_bw, _ = run_studio(["intake", "--workspace", str(ws_xl_write), "--brief", str(gb_path), "--out-brief-xlsx", str(brief_xlsx_out)])

        ws_xl = tmp_root / "ws_xlsx"
        assert run_studio(["init", "--workspace", str(ws_xl)])[0] == 0
        c_bxl, p_bxl, _ = run_studio(["intake", "--workspace", str(ws_xl), "--brief-xlsx", str(brief_xlsx_out)])

        raw_fb_xlsx = tmp_root / "client_raw_feedback.xlsx"
        wb_fb = openpyxl.Workbook()
        ws_fb = wb_fb.active; ws_fb.title = "Sheet1"
        ws_fb.append([None, "水印图", "修改意见"])
        ws_fb.append([None, None, "设计", "光效，视觉", "构图", "文案"])
        ws_fb.append(["01", None, "左长边包边过度", "暗部过暗，让打光一致", "中间屏重新设计展示方式", "Subtle Sheen Built to Last"])
        wb_fb.save(raw_fb_xlsx)
        conf_xlsx = tmp_root / "revision_confirm.xlsx"
        c_tx, p_tx, _ = run_studio(["triage-xlsx", "--workspace", str(ws_xl), "--xlsx", str(raw_fb_xlsx), "--out-xlsx", str(conf_xlsx)])

        # Set F01 in conf_xlsx to target TWO deliverables (主图A_暖棕主视图.png + 主图B_冷蓝主视图.png) to verify multi-shot tracking!
        wb_multi = openpyxl.load_workbook(conf_xlsx)
        wb_multi["修改单确认表"].cell(4, 2, value="主图A_暖棕主视图.png\n主图B_冷蓝主视图.png")
        wb_multi.save(conf_xlsx)

        # Neg: Exporting shot_01 with nonexistent/mismatched --issue-id F99 fails AND does NOT lock shot_01 in G5!
        c_bad_rec, p_bad_rec, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_01",
            "--dest", str(tmp_root / "exp_with_receipt"), "--receipt-xlsx", str(conf_xlsx), "--issue-id", "F99"
        ])
        # Retry immediately with matching --issue-id F01 -> succeeds (no stale lock!) and marks F01 as '修改中' (1/2)!
        c_ex_rec1, p_ex_rec1, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_01",
            "--dest", str(tmp_root / "exp_with_receipt"), "--receipt-xlsx", str(conf_xlsx), "--issue-id", "F01"
        ])
        wb_mid = openpyxl.load_workbook(conf_xlsx, data_only=True)
        status_after_1 = wb_mid["修改单确认表"].cell(4, 12).value
        note_after_1 = str(wb_mid["修改单确认表"].cell(4, 4).value or "")

        # Unlock shot_02_cool and export as 2nd image of F01 -> flips F01 status to '已导出交付' (2/2)!
        assert run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_02_cool", "--reason", "export with multi-shot receipt"])[0] == 0
        c_ex_rec2, _, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_02_cool",
            "--dest", str(tmp_root / "exp_with_receipt_2"), "--receipt-xlsx", str(conf_xlsx), "--issue-id", "F01"
        ])
        wb_rec_chk = openpyxl.load_workbook(conf_xlsx, data_only=True)
        status_after_2 = wb_rec_chk["修改单确认表"].cell(4, 12).value
        record(
            "XLSX",
            "pos",
            "excel_bidirectional_brief_triage_exact_match_retry_and_multishot_receipt_pass",
            c_bw == 0
            and c_bxl == 0
            and c_tx == 0
            and set(p_tx.get("triage_counts", {}).keys()) == {"copy_only", "part_swap", "relight", "reframe"}
            and c_bad_rec == 1
            and c_ex_rec1 == 0
            and status_after_1 == "修改中"
            and "1/2" in note_after_1
            and c_ex_rec2 == 0
            and status_after_2 == "已导出交付"
            and "修改完成回执" in wb_rec_chk.sheetnames,
            f"bw={c_bw}, bxl={c_bxl}, bad_rec={c_bad_rec}, st1={status_after_1}, st2={status_after_2}",
        )

        # XLSX Deep Edge Cases: lossless brief round-trip (full deep equality!), mixed unbound reject, ambiguous-issue reject, cross-issue isolation, & full backup rollback!
        orig_brief_doc = json.loads(gb_path.read_text(encoding="utf-8"))
        rt_brief_doc = json.loads((ws_xl / ".studio" / "compiled_brief_from_xlsx.json").read_text(encoding="utf-8"))
        lossless_rt_ok = (rt_brief_doc == orig_brief_doc)

        conf_iso_xlsx = tmp_root / "revision_confirm_isolated.xlsx"
        shutil.copy2(conf_xlsx, conf_iso_xlsx)
        wb_iso = openpyxl.load_workbook(conf_iso_xlsx)
        ws_iso = wb_iso["修改单确认表"]
        # Reset statuses: F01 -> 主图A + 主图B, F02 -> 主图B, F03 -> mixed bound + unbound placeholder
        ws_iso.cell(4, 2, value="主图A_暖棕主视图.png\n主图B_冷蓝主视图.png")
        ws_iso.cell(4, 4, value="局部修改")
        ws_iso.cell(4, 12, value="待你确认")
        ws_iso.cell(5, 2, value="主图B_冷蓝主视图.png")
        ws_iso.cell(5, 12, value="待你确认")
        ws_iso.cell(6, 2, value="主图A_暖棕主视图.png\n待人工绑定文件名")
        ws_iso.cell(6, 12, value="待你确认")
        if "修改完成回执" in wb_iso.sheetnames:
            del wb_iso["修改完成回执"]
        wb_iso.save(conf_iso_xlsx)

        assert run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_01", "--reason", "test receipt rollback & unbound"])[0] == 0
        # Reject mixed bound + unbound placeholder row F03
        c_unbound_blk, p_unbound_blk, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_01",
            "--dest", str(tmp_root / "exp_unbound"), "--receipt-xlsx", str(conf_iso_xlsx), "--issue-id", "F03"
        ])
        # Reject omitted --issue-id when 主图B_冷蓝主视图.png matches BOTH F01 and F02!
        assert run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_02_cool", "--reason", "test ambiguous issue reject"])[0] == 0
        c_ambig_blk, p_ambig_blk, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_02_cool",
            "--dest", str(tmp_root / "exp_ambig"), "--receipt-xlsx", str(conf_iso_xlsx)
        ])

        # Pre-populate exp_rollback_dest with a valid export (without proof cards), then unlock & revise copy on shot_01,
        # then run failed --receipt-xlsx (--issue-id F99) WITH --include-proof-cards -> restores prior dst_png/dst_psd & cleans 03_proof_cards!
        exp_rb_dest = tmp_root / "exp_rollback_dest"
        assert run_studio(["export", "--workspace", str(ws), "--shot", "shot_01", "--dest", str(exp_rb_dest)])[0] == 0
        pre_rb_png = exp_rb_dest / "02_png" / "主图A_暖棕主视图.png"
        pre_rb_psd = exp_rb_dest / "01_psd" / "主图A_暖棕主视图.psd"
        pre_rb_png_sha = file_sha256(pre_rb_png)
        pre_rb_psd_sha = file_sha256(pre_rb_psd)
        assert run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_01", "--reason", "update copy before rollback test"])[0] == 0
        rev_rb_a = {
            "shot_id": "shot_01",
            "mode": "A",
            "reason": "new copy to verify failed receipt rollback restores old bytes",
            "card_overrides": {
                "locked_copy": ["ROLLBACK CHECK"],
                "l4_elements": [{"kind": "badge", "x": 250, "y": 24, "w": 236, "h": 44, "rx": 8, "text_y": 53, "font_size": 16, "text": "ROLLBACK CHECK"}],
            },
        }
        p_rev_rb = tmp_root / "rev_rb_a.json"; p_rev_rb.write_text(json.dumps(rev_rb_a, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["revise", "--workspace", str(ws), "--request", str(p_rev_rb)])[0] == 0
        c_rb_fail, _, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_01",
            "--dest", str(exp_rb_dest), "--include-proof-cards", "--receipt-xlsx", str(conf_iso_xlsx), "--issue-id", "F99"
        ])
        post_rb_png_sha = file_sha256(pre_rb_png)
        post_rb_psd_sha = file_sha256(pre_rb_psd)
        leftover_proof_cards = list((exp_rb_dest / "03_proof_cards").glob("*.png")) if (exp_rb_dest / "03_proof_cards").exists() else []

        # Cross-issue isolation: export shot_01 under F01 (1/2) AND shot_02_cool under F02 -> F02 becomes 已导出交付 while F01 stays 修改中 (1/2)!
        assert run_studio(["export", "--workspace", str(ws), "--shot", "shot_01", "--dest", str(tmp_root / "exp_iso_1"), "--receipt-xlsx", str(conf_iso_xlsx), "--issue-id", "F01"])[0] == 0
        assert run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_02_cool", "--reason", "test cross-issue receipt isolation"])[0] == 0
        c_f02_iso, _, _ = run_studio([
            "export", "--workspace", str(ws), "--shot", "shot_02_cool",
            "--dest", str(tmp_root / "exp_iso_2"), "--receipt-xlsx", str(conf_iso_xlsx), "--issue-id", "F02"
        ])
        wb_iso_after = openpyxl.load_workbook(conf_iso_xlsx, data_only=True)
        f01_iso_status = wb_iso_after["修改单确认表"].cell(4, 12).value
        f02_iso_status = wb_iso_after["修改单确认表"].cell(5, 12).value
        record(
            "XLSX",
            "pos",
            "excel_lossless_brief_roundtrip_cross_issue_isolation_unbound_reject_and_full_backup_rollback",
            lossless_rt_ok
            and c_unbound_blk == 1
            and any("UNBOUND TARGET ROW" in e for e in p_unbound_blk.get("errors", []))
            and c_ambig_blk == 1
            and any("AMBIGUOUS ISSUE BINDING" in e for e in p_ambig_blk.get("errors", []))
            and c_rb_fail == 1
            and pre_rb_png_sha == post_rb_png_sha
            and pre_rb_psd_sha == post_rb_psd_sha
            and len(leftover_proof_cards) == 0
            and c_f02_iso == 0
            and f02_iso_status == "已导出交付"
            and f01_iso_status == "修改中",
            f"rt={lossless_rt_ok}, unbound={c_unbound_blk}, ambig={c_ambig_blk}, rb_png={pre_rb_png_sha == post_rb_png_sha}, f01={f01_iso_status}, f02={f02_iso_status}",
        )

        bad_xlsx = tmp_root / "bad_formula.xlsx"
        wb_err = openpyxl.load_workbook(brief_xlsx_out)
        wb_err["主图需求表"].cell(15, 4, value="#VALUE!")
        wb_err.save(bad_xlsx)
        c_bade, _, _ = run_studio(["intake", "--workspace", str(tmp_root / "ws_bad_xl"), "--brief-xlsx", str(bad_xlsx)])
        record("XLSX", "neg", "excel_formula_error_value_rejected_exit_2", c_bade == 2, f"exit={c_bade}")

        # ================= G7 (+ E08 resume pollution check) =================
        ws_g7 = tmp_root / "ws_g7"
        assert run_studio(["init", "--workspace", str(ws_g7)])[0] == 0
        assert run_studio(["intake", "--workspace", str(ws_g7), "--brief", str(gb_path)])[0] == 0
        c1, _, _ = run_studio(["register", "--workspace", str(ws_g7), "--shot", "shot_01", "--transient-error", "429"])
        c2, p2_g7, _ = run_studio(["register", "--workspace", str(ws_g7), "--shot", "shot_01", "--transient-error", "503"])
        record("G7", "neg", "second_consecutive_503_suspends_exit_3_zero_quota_burn", c1 == 0 and c2 == 3 and p2_g7["checkpoint"]["gen_count_incremented"] is False, f"c1={c1}, c2={c2}")

        # E08 on resume: polluting 过程图/04_放大质检对比图 blocks studio resume!
        pol_04_g7 = ws_g7 / "过程图" / "04_放大质检对比图"
        pol_04_g7.mkdir(parents=True)
        c_res_pol, p_res_pol, _ = run_studio(["resume", "--workspace", str(ws_g7), "--file", str(assets["warm_back"])])
        shutil.rmtree(pol_04_g7)
        record("E08", "neg", "resume_blocked_when_process_dir_has_04_pollution", c_res_pol == 1 and p_res_pol.get("gate") == "E08", f"exit={c_res_pol}")

        c_nof, _, _ = run_studio(["resume", "--workspace", str(ws_g7)])
        record("G7", "neg", "resume_register_without_file_rejected_exit_2", c_nof == 2, f"exit={c_nof}")

        ws_empty = tmp_root / "ws_empty"
        assert run_studio(["init", "--workspace", str(ws_empty)])[0] == 0
        c_no_cp, _, _ = run_studio(["resume", "--workspace", str(ws_empty)])
        record("G7", "neg", "resume_without_checkpoint_rejected_exit_2", c_no_cp == 2, f"exit={c_no_cp}")

        c_res1, _, _ = run_studio(["resume", "--workspace", str(ws_g7), "--file", str(assets["warm_back"])])
        c_res2, p_res2, _ = run_studio(["resume", "--workspace", str(ws_g7), "--file", str(assets["warm_back"])])
        record("G7", "pos", "idempotent_resume_recovers_and_prevents_double_count", c_res1 == 0 and c_res2 == 0 and p_res2.get("idempotent_noop") is True, f"res1={c_res1}, res2={c_res2}")

        cp_g7_path = ws_g7 / ".studio" / "checkpoint.json"
        cp_g7_doc = json.loads(cp_g7_path.read_text(encoding="utf-8"))
        cp_g7_doc["status"] = "suspended"
        cp_g7_path.write_text(json.dumps(cp_g7_doc), encoding="utf-8")
        c_res_crash, _, _ = run_studio(["resume", "--workspace", str(ws_g7), "--file", str(assets["warm_back"])])
        st_g7_after = json.loads((ws_g7 / ".studio" / "shots" / "shot_01" / "state.json").read_text(encoding="utf-8"))
        record("G7", "pos", "interrupted_checkpoint_resume_attempt_id_prevents_double_count", c_res_crash == 0 and st_g7_after.get("gen_count") == 1, f"gen_count={st_g7_after.get('gen_count')}")

        # ================= L3 Moire + Jacobian + Scene Plate Bypass + Verify Invalid Gate + Ledger + V2 + Repro =================
        tiny_pitch_card = {**base_card, "shot_id": "shot_moire_guard", "target_columns": 100, "exempt_fronto_lock_reason": "test_moire_cutoff"}
        tp_path = tmp_root / "card_moire.json"; tp_path.write_text(json.dumps(tiny_pitch_card, ensure_ascii=False), encoding="utf-8")
        c_mp, p_mp, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(tp_path)])
        record("L3_MOIRE", "pos", "pitch_below_3px_auto_disables_l3", c_mp == 0 and p_mp.get("l3_auto_disabled") is True, f"pitch_disabled={p_mp.get('l3_auto_disabled')}")

        pinched_quad_card = {
            **base_card,
            "shot_id": "shot_pinched_quad",
            "target_columns": 20,
            "dst_quad": [[150, 200], [235, 200], [360, 210], [275, 210]],
            "exempt_fronto_lock_reason": "test_projective_corner_pitch",
        }
        pq_path = tmp_root / "card_pq.json"; pq_path.write_text(json.dumps(pinched_quad_card, ensure_ascii=False), encoding="utf-8")
        c_pq, p_pq, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(pq_path)])
        record("L3_JACOBIAN", "pos", "projective_pinched_quad_below_3px_auto_disables_l3", c_pq == 0 and p_pq.get("l3_auto_disabled") is True, f"disabled={p_pq.get('l3_auto_disabled')}, pitch={p_pq.get('pitch_px_measured')}")

        c_sp_bypass, _, _ = run_studio(["register", "--workspace", str(ws), "--source-id", "sneak_plate", "--colorway", "SHARED", "--role", "scene_plate", "--file", str(assets["warm_back"])])
        record("G1", "neg", "scene_plate_role_via_raw_source_register_blocked", c_sp_bypass == 2, f"exit={c_sp_bypass}")

        c_bad_gate, _, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_01", "--gates", "G99"])
        record("VERIFY", "neg", "unknown_verify_gate_name_rejected_exit_2", c_bad_gate == 2, f"exit={c_bad_gate}")

        ws_trunc = tmp_root / "ws_trunc"
        assert run_studio(["init", "--workspace", str(ws_trunc)])[0] == 0
        assert run_studio(["intake", "--workspace", str(ws_trunc), "--brief", str(gb_path)])[0] == 0
        led_f = ws_trunc / ".studio" / "ledger.jsonl"
        led_lines = led_f.read_text(encoding="utf-8").splitlines()
        led_f.write_text(led_lines[0] + "\n", encoding="utf-8")
        c_trunc_append, _, _ = run_studio(["plan", "--workspace", str(ws_trunc)])
        record("LEDGER", "neg", "truncated_ledger_blocks_subsequent_append", c_trunc_append != 0, f"exit={c_trunc_append}")

        assert run_studio(["register", "--workspace", str(ws), "--source-id", "warm_blur", "--colorway", "SKU_WARM", "--role", "back", "--file", str(assets["blurred"])])[0] == 0
        blur_card = {**base_card, "shot_id": "shot_v2_blur", "source_ids": ["warm_blur", "warm_back"], "product_source_id": "warm_blur", "hardware_raw_source_id": "warm_back", "target_columns": 100, "exempt_fronto_lock_reason": "test_v2_blur_hold"}
        bc_path = tmp_root / "card_blur.json"; bc_path.write_text(json.dumps(blur_card, ensure_ascii=False), encoding="utf-8")
        c_bl, p_bl, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(bc_path)])
        record("V2_HOLD", "neg", "blurred_hardware_triggers_exit_3_hold", c_bl == 3 and p_bl.get("v2_laplacian_ratio", 1.0) < 0.60, f"exit={c_bl}, ratio={p_bl.get('v2_laplacian_ratio')}")

        hashes_repro = []
        for tag in ("repro_A", "repro_B"):
            w_rep = tmp_root / tag
            assert run_studio(["init", "--workspace", str(w_rep)])[0] == 0
            assert run_studio(["intake", "--workspace", str(w_rep), "--brief", str(gb_path)])[0] == 0
            rc_card = {**base_card, "output_png": str(w_rep / "outputs" / "shot_01.png")}
            rc_p = w_rep / "card.json"; rc_p.write_text(json.dumps(rc_card, ensure_ascii=False), encoding="utf-8")
            cr, pr, _ = run_studio(["compose", "--workspace", str(w_rep), "--card", str(rc_p)])
            assert cr == 0
            hashes_repro.append(pr["output_rgba_sha256"])
        record("REPRO", "pos", "dual_clean_dir_identical_rgba_sha256", hashes_repro[0] == hashes_repro[1], f"hA={hashes_repro[0][:16]}, hB={hashes_repro[1][:16]}")

        # ================= v0.3 Clean-Plate Synthesized Angles, 1:1 V2 Export Gate & Contact Sheet =================
        # 1) Neg: Synthesized angle without explicit hardware_bbox (exit 2), without registered clean plate (exit 1), or unknown angle (exit 1)
        synth_no_hw = {
            **base_card,
            "shot_id": "shot_synth_no_hw",
            "shot_type": "scene",
            "angle": "handheld",
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
        }
        del synth_no_hw["hardware_bbox"]
        p_snh = tmp_root / "card_synth_no_hw.json"; p_snh.write_text(json.dumps(synth_no_hw, ensure_ascii=False), encoding="utf-8")
        c_snh, _, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_snh)])

        synth_no_plate = {
            **base_card,
            "shot_id": "shot_synth_no_plate",
            "shot_type": "scene",
            "angle": "handheld",
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
        }
        p_snp = tmp_root / "card_synth_no_plate.json"; p_snp.write_text(json.dumps(synth_no_plate, ensure_ascii=False), encoding="utf-8")
        c_snp, p_snp_out, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_snp)])

        bad_angle_card = {**base_card, "shot_id": "shot_bad_ang", "angle": "flying_drone_360"}
        p_ba = tmp_root / "card_bad_ang.json"; p_ba.write_text(json.dumps(bad_angle_card, ensure_ascii=False), encoding="utf-8")
        c_ba, p_ba_out, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_ba)])
        record(
            "G1",
            "neg",
            "v03_synth_angle_without_registered_clean_plate_or_explicit_hw_bbox_blocked",
            c_snh == 2
            and c_snp == 1
            and c_ba == 1
            and any("MISSING REGISTERED CLEAN PLATE" in e for e in p_snp_out.get("errors", []))
            and p_ba_out.get("gate") == "L2_ANGLE_BOUNDARY",
            f"no_hw={c_snh}, no_plate={c_snp}, bad_ang={c_ba}",
        )

        # Build clean plates (one with soft AI hardware, one crisp cutaway)
        plate_soft_arr = np.full((512, 512, 3), [228, 224, 218], dtype=np.uint8)
        blur_src_rgb = np.asarray(Image.open(assets["blurred"]).convert("RGB"), dtype=np.uint8)
        plate_soft_arr[70:450, 120:390] = blur_src_rgb[70:450, 120:390]
        p_plate_soft = tmp_root / "clean_plate_soft_hw.png"
        Image.fromarray(plate_soft_arr, mode="RGB").save(p_plate_soft)

        plate_crisp_arr = np.full((512, 512, 3), [232, 230, 226], dtype=np.uint8)
        crisp_src_rgb = np.asarray(Image.open(assets["warm_back"]).convert("RGB"), dtype=np.uint8)
        plate_crisp_arr[70:450, 120:390] = crisp_src_rgb[70:450, 120:390]
        p_plate_crisp = tmp_root / "clean_plate_crisp.png"
        Image.fromarray(plate_crisp_arr, mode="RGB").save(p_plate_crisp)

        # 2) Neg & Pos G2/L1: handheld & existing_plate block interior liner even if exterior_shot=False; cutaway with explicit exterior_shot=False allows liner; smuggled copy in borrow_only blocked!
        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_hh_liner", "--file", str(p_plate_crisp)])[0] == 0
        hh_liner_card = {
            **base_card,
            "shot_id": "shot_hh_liner",
            "shot_type": "scene",
            "angle": "handheld",
            "exterior_shot": False,
            "source_ids": ["warm_back", "warm_liner"],
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
        }
        p_hhl = tmp_root / "card_hh_liner.json"; p_hhl.write_text(json.dumps(hh_liner_card, ensure_ascii=False), encoding="utf-8")
        c_hhl, p_hhl_out, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_hhl)])

        ep_liner_card = {
            **base_card,
            "shot_id": "shot_ep_liner",
            "angle": "existing_plate",
            "exterior_shot": False,
            "source_ids": ["warm_back", "warm_liner"],
        }
        p_epl = tmp_root / "card_ep_liner.json"; p_epl.write_text(json.dumps(ep_liner_card, ensure_ascii=False), encoding="utf-8")
        c_epl, p_epl_out, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_epl)])

        smuggle_borrow_card = {
            **base_card,
            "shot_id": "shot_smuggle_borrow",
            "reference_policy": {"borrow": ["warm lighting with PRECISION FIT 精密贴合 text"], "forbid": []},
        }
        p_smb = tmp_root / "card_smuggle_borrow.json"; p_smb.write_text(json.dumps(smuggle_borrow_card, ensure_ascii=False), encoding="utf-8")
        c_smb, _, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_smb)])

        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_cutaway_ok", "--file", str(p_plate_crisp)])[0] == 0
        cutaway_card = {
            **base_card,
            "shot_id": "shot_cutaway_ok",
            "customer_filename": "详情A_多层结构剖视图.png",
            "shot_type": "aplus",
            "angle": "cutaway",
            "exterior_shot": False,
            "source_ids": ["warm_back", "warm_liner"],
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
            "exempt_fronto_lock_reason": "cutaway_perspective_angle",
        }
        p_cut = tmp_root / "card_cutaway_ok.json"; p_cut.write_text(json.dumps(cutaway_card, ensure_ascii=False), encoding="utf-8")
        c_cut, p_cut_out, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_cut)])
        record(
            "G2",
            "neg",
            "v03_synth_handheld_liner_blocked_but_cutaway_interior_liner_allowed",
            c_hhl == 1
            and c_epl == 1
            and c_smb != 0
            and any("LINER CONTAMINATION" in e for e in p_hhl_out.get("errors", []))
            and any("LINER CONTAMINATION" in e for e in p_epl_out.get("errors", []))
            and c_cut == 0,
            f"hh_liner={c_hhl}, ep_liner={c_epl}, smuggle_borrow={c_smb}, cutaway={c_cut}",
        )

        # 3) Neg G4: hardware_bbox pointing at background outside L2 product mask is blocked!
        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_spoof_hw", "--file", str(p_plate_crisp)])[0] == 0
        spoof_hw_card = {
            **base_card,
            "shot_id": "shot_spoof_hw",
            "shot_type": "scene",
            "angle": "drop_action",
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
            "hardware_bbox": [8, 8, 96, 96],
            "hardware_raw_bbox": [150, 84, 238, 172],
            "exempt_fronto_lock_reason": "drop_action_angle",
        }
        p_sphw = tmp_root / "card_spoof_hw.json"; p_sphw.write_text(json.dumps(spoof_hw_card, ensure_ascii=False), encoding="utf-8")
        c_sphw, p_sphw_out, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_sphw)])

        # Also verify tampered registered_plate_rgba_sha256 or NaN/missing v2_laplacian_ratio in manifest is rejected by G4!
        cut_mpath = Path(p_cut_out["manifest_path"])
        cut_orig_doc = json.loads(cut_mpath.read_text(encoding="utf-8"))
        tampered_plate_doc = {**cut_orig_doc, "registered_plate_rgba_sha256": "f" * 64}
        p_tp_m = tmp_root / "tampered_plate_manifest.json"; p_tp_m.write_text(json.dumps(tampered_plate_doc), encoding="utf-8")
        c_tp_ver, p_tp_ver, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_cutaway_ok", "--manifest", str(p_tp_m), "--gates", "G4"])

        tampered_v2_doc = {**cut_orig_doc, "v2_laplacian_ratio": None}
        p_tv2_m = tmp_root / "tampered_v2_manifest.json"; p_tv2_m.write_text(json.dumps(tampered_v2_doc), encoding="utf-8")
        c_tv2_ver, p_tv2_ver, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_cutaway_ok", "--manifest", str(p_tv2_m), "--gates", "G4"])

        record(
            "G4",
            "neg",
            "v03_synth_angle_hw_bbox_outside_product_mask_spoofing_blocked",
            c_sphw == 1
            and c_tp_ver == 1
            and c_tv2_ver == 1
            and any("HARDWARE BBOX OUTSIDE PRODUCT MASK" in e for e in p_sphw_out.get("errors", []))
            and any("UNVERIFIED CLEAN PLATE HASH" in e for e in p_tp_ver.get("errors", []))
            and any("MISSING OR INVALID V2 HARDWARE RATIO" in e for e in p_tv2_ver.get("errors", [])),
            f"exit={c_sphw}, tp={c_tp_ver}, tv2={c_tv2_ver}",
        )

        # 4) Neg G4: Synthesized drop_action with blurry AI hardware triggers exit 3 HOLD on compose AND blocks direct export (exit 1) until v2_hardware signoff or hardware_inlay!
        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_drop_blur", "--file", str(p_plate_soft)])[0] == 0
        drop_blur_card = {
            **base_card,
            "shot_id": "shot_drop_blur",
            "customer_filename": "场景图B_防摔动态测试.png",
            "shot_type": "scene",
            "angle": "drop_action",
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
            "hardware_bbox": [150, 84, 270, 184],
            "exempt_fronto_lock_reason": "drop_action_angle",
        }
        p_drb = tmp_root / "card_drop_blur.json"; p_drb.write_text(json.dumps(drop_blur_card, ensure_ascii=False), encoding="utf-8")
        c_drb_comp, p_drb_comp, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_drb)])
        c_drb_exp_blk, p_drb_exp_blk, _ = run_studio(["export", "--workspace", str(ws), "--shot", "shot_drop_blur", "--dest", str(tmp_root / "exp_drop_blur_blk")])
        assert run_studio(["signoff", "--workspace", str(ws), "--shot", "shot_v2_blur", "--type", "v2_hardware", "--note", "motion blur approved"])[0] == 0
        c_v2_signed_ver, _, _ = run_studio(["verify", "--workspace", str(ws), "--shot", "shot_v2_blur", "--gates", "G4"])
        record(
            "G4",
            "neg",
            "v03_v2_blur_hold_blocks_direct_export_until_hardware_inlay_or_v2_signoff",
            c_drb_comp == 3
            and c_drb_exp_blk == 1
            and any("V2 HARDWARE BLUR HOLD UNRESOLVED" in e for e in p_drb_exp_blk.get("errors", []))
            and c_v2_signed_ver == 0,
            f"comp={c_drb_comp}, exp_blk={c_drb_exp_blk}, signed_verify={c_v2_signed_ver}",
        )

        # 5) Pos G4: Synthesized handheld with soft AI clean plate + real DSLR hardware_inlay + perspective L3 quad passes compose & export, and Mode C enforces fresh clean plate!
        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_handheld_v03", "--file", str(p_plate_soft)])[0] == 0
        hh_inlay_card = {
            **base_card,
            "shot_id": "shot_handheld_v03",
            "customer_filename": "场景图A_手持握感实拍嵌回.png",
            "shot_type": "scene",
            "angle": "handheld",
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
            "hardware_bbox": [150, 84, 270, 184],
            "hardware_inlay": {
                "source_id": "warm_back",
                "src_bbox": [150, 84, 270, 184],
                "dst_bbox": [150, 84, 270, 184],
                "feather_px": 1.5,
            },
            "dst_quad": [[152, 204], [358, 208], [362, 424], [148, 420]],
            "exempt_fronto_lock_reason": "handheld_perspective_angle",
        }
        p_hhi = tmp_root / "card_hh_inlay.json"; p_hhi.write_text(json.dumps(hh_inlay_card, ensure_ascii=False), encoding="utf-8")
        c_hhi, p_hhi_out, _ = run_studio(["compose", "--workspace", str(ws), "--card", str(p_hhi)])
        hh_layers = read_layered_psd(p_hhi_out["version_psd_path"])
        hh_l2_nz = int(np.sum(hh_layers[1][2] > 0))
        hh_core = hh_layers[1][2] == 255
        hh_l1_scrubbed = bool(np.any(hh_core) and not np.array_equal(hh_layers[0][1][hh_core], hh_layers[1][1][hh_core]))
        hh_m_doc = json.loads(Path(p_hhi_out["manifest_path"]).read_text(encoding="utf-8"))
        hh_inlay_logged = isinstance(hh_m_doc.get("hardware_inlay"), dict) and bool(hh_m_doc["hardware_inlay"].get("source_file_sha256"))
        c_hhi_exp, p_hhi_exp, _ = run_studio(["export", "--workspace", str(ws), "--shot", "shot_handheld_v03", "--dest", str(tmp_root / "exp_hh_v03")])

        # Unlock & test Mode C requiring a fresh registered clean plate!
        assert run_studio(["unlock", "--workspace", str(ws), "--shot", "shot_handheld_v03", "--reason", "test v0.3 mode C fresh plate"])[0] == 0
        _, p_rl_hh_c, _ = run_studio([
            "redline-proof", "--workspace", str(ws), "--shot", "shot_handheld_v03",
            "--full-canvas", "--issue-id", "ISSUE_HH_MODEC", "--summary", "重拍手持新底板"
        ])
        assert run_studio(["confirm-redline", "--workspace", str(ws), "--shot", "shot_handheld_v03", "--redline", p_rl_hh_c["path"], "--issue-id", "ISSUE_HH_MODEC"])[0] == 0
        rev_hh_c = {"shot_id": "shot_handheld_v03", "issue_id": "ISSUE_HH_MODEC", "mode": "C", "reason": "re-shoot handheld"}
        p_rhh_c = tmp_root / "rev_hh_c.json"; p_rhh_c.write_text(json.dumps(rev_hh_c, ensure_ascii=False), encoding="utf-8")
        c_hh_stale_plate, p_hh_stale_out, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(p_rhh_c)])
        p_plate_soft_2 = tmp_root / "clean_plate_soft_hw_v2.png"
        plate_soft_arr2 = plate_soft_arr.copy(); plate_soft_arr2[10:20, 10:20] = [220, 216, 210]
        Image.fromarray(plate_soft_arr2, mode="RGB").save(p_plate_soft_2)
        assert run_studio(["register", "--workspace", str(ws), "--shot", "shot_handheld_v03", "--file", str(p_plate_soft_2)])[0] == 0
        c_hh_fresh_ok, p_hh_fresh_out, _ = run_studio(["revise", "--workspace", str(ws), "--request", str(p_rhh_c)])
        record(
            "G4",
            "pos",
            "v03_synth_handheld_clean_plate_with_real_hardware_inlay_and_l3_perspective_patch_passes_export",
            c_hhi == 0
            and p_hhi_out.get("v2_laplacian_ratio", 0.0) >= 0.60
            and 0 < hh_l2_nz < 512 * 512
            and hh_l1_scrubbed
            and hh_inlay_logged
            and c_hhi_exp == 0
            and c_hh_stale_plate == 1
            and any("FRESH CLEAN PLATE REQUIRED" in e for e in p_hh_stale_out.get("errors", []))
            and c_hh_fresh_ok == 0,
            f"comp={c_hhi}, v2={p_hhi_out.get('v2_laplacian_ratio')}, exp={c_hhi_exp}, stale={c_hh_stale_plate}, fresh={c_hh_fresh_ok}",
        )

        # 6) Pos CONTACT_SHEET: Full-set Contact Sheet renders all shots, flags PENDING + HOLD + ΔL* spread warning, and backs up prior sheet into 备份/!
        ws_cs = tmp_root / "ws_cs"
        assert run_studio(["init", "--workspace", str(ws_cs)])[0] == 0
        cs_brief = json.loads(gb_path.read_text(encoding="utf-8"))
        cs_brief["shots"].append(
            {
                **cs_brief["shots"][0],
                "shot_id": "shot_02_dark_warm",
                "customer_filename": "主图B_同色偏暗预警图.png",
            }
        )
        cs_brief["shots"].append(
            {
                **cs_brief["shots"][0],
                "shot_id": "shot_03_pending",
                "customer_filename": "主图_尚未生成占位图.png",
            }
        )
        cs_brief["shots"].append(
            {
                **cs_brief["shots"][0],
                "shot_id": "shot_04_transparent",
                "shot_type": "transparent_bg",
                "customer_filename": "透明底_立体抠图预览.png",
            }
        )
        p_cs_brief = tmp_root / "brief_cs.json"; p_cs_brief.write_text(json.dumps(cs_brief, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["intake", "--workspace", str(ws_cs), "--brief", str(p_cs_brief)])[0] == 0
        c1_cs_card = {**base_card, "output_png": str(ws_cs / "outputs" / "shot_01.png")}
        p_c1_cs = tmp_root / "c1_cs.json"; p_c1_cs.write_text(json.dumps(c1_cs_card, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["compose", "--workspace", str(ws_cs), "--card", str(p_c1_cs)])[0] == 0
        c4_alpha_card = {
            **base_card,
            "shot_id": "shot_04_transparent",
            "shot_type": "transparent_bg",
            "customer_filename": "透明底_立体抠图预览.png",
            "output_png": str(ws_cs / "outputs" / "shot_04_transparent.png"),
            "product_polygon": [[120, 70], [390, 70], [390, 450], [120, 450]],
            "exempt_fronto_lock_reason": "transparent_cutout_shot",
        }
        p_c4_cs = tmp_root / "c4_cs.json"; p_c4_cs.write_text(json.dumps(c4_alpha_card, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["compose", "--workspace", str(ws_cs), "--card", str(p_c4_cs)])[0] == 0
        c2_dark_card = {
            **base_card,
            "shot_id": "shot_02_dark_warm",
            "customer_filename": "主图B_同色偏暗预警图.png",
            "output_png": str(ws_cs / "outputs" / "shot_02_dark_warm.png"),
            "recolor_frame_to_lab": [20.0, 8.0, 10.0],
            "target_backplate_lab": [20.0, 8.0, 10.0],
            "exempt_fronto_lock_reason": "test_same_sku_dark_shift",
        }
        p_c2_cs = tmp_root / "c2_cs.json"; p_c2_cs.write_text(json.dumps(c2_dark_card, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["compose", "--workspace", str(ws_cs), "--card", str(p_c2_cs)])[0] in {0, 3}

        c_cs1, p_cs1, _ = run_studio(["contact-sheet", "--workspace", str(ws_cs), "--strict-complete"])
        c_cs2, p_cs2, _ = run_studio(["contact-sheet", "--workspace", str(ws_cs)])
        cs_rep = p_cs2.get("contact_sheet") or {}
        cs_png_p = Path(cs_rep.get("path", ""))
        cs_bak_cnt = len(list((ws_cs / "备份").glob("*ContactSheet*")))
        record(
            "CONTACT_SHEET",
            "pos",
            "v03_contact_sheet_renders_full_set_flags_pending_hold_and_same_sku_l_spread",
            c_cs1 == 3
            and c_cs2 == 0
            and cs_png_p.is_file()
            and cs_rep.get("status_counts", {}).get("PASS") == 2
            and cs_rep.get("status_counts", {}).get("HOLD") == 1
            and cs_rep.get("status_counts", {}).get("PENDING") == 1
            and len(cs_rep.get("consistency_warnings", [])) >= 1
            and cs_bak_cnt >= 1
            and len(verify_clean_process_dir(ws_cs)) == 0,
            f"strict={c_cs1}, norm={c_cs2}, counts={cs_rep.get('status_counts')}, warns={cs_rep.get('consistency_warnings')}, baks={cs_bak_cnt}",
        )

        # 7) Neg G5: Contact sheet writing into 过程图/ or colliding with exported deliverable is blocked!
        c_cs_prot, p_cs_prot, _ = run_studio([
            "contact-sheet", "--workspace", str(ws_cs), "--out", str(ws_cs / "过程图" / "01_AI生图底板" / "hijack_cs.png")
        ])
        exp_col_dir = tmp_root / "exp_cs_col"
        c_cs_col, p_cs_col, _ = run_studio([
            "export", "--workspace", str(ws_cs), "--shot", "shot_01",
            "--dest", str(exp_col_dir), "--flat-dest",
            "--contact-sheet", str(exp_col_dir / "主图A_暖棕主视图.png")
        ])
        c_cs_jcol, p_cs_jcol, _ = run_studio([
            "export", "--workspace", str(ws_cs), "--shot", "shot_01",
            "--dest", str(exp_col_dir), "--include-proof-cards",
            "--contact-sheet", str(exp_col_dir / "03_proof_cards" / "shot_01_manifest.png")
        ])
        record(
            "G5",
            "neg",
            "v03_contact_sheet_protected_path_overlap_and_export_collision_blocked",
            c_cs_prot == 1
            and c_cs_col == 1
            and c_cs_jcol == 1
            and any("PROTECTED PATH OVERLAP" in e for e in p_cs_prot.get("errors", []))
            and any("CONTACT SHEET COLLISION" in e for e in p_cs_col.get("errors", []))
            and any("CONTACT SHEET COLLISION" in e for e in p_cs_jcol.get("errors", [])),
            f"prot={c_cs_prot}, col={c_cs_col}, jcol={c_cs_jcol}",
        )

        # ================= v1.0 HETEROGENEOUS NON-PERIODIC METAL & TRANSPARENT =================
        ws_het = tmp_root / "ws_het_v10"
        assert run_studio(["init", "--workspace", str(ws_het)])[0] == 0
        # Build synthetic high-reflectance anodized aluminum + clear transparent window raw studio image over pure white
        het_arr = np.full((512, 512, 3), 255, dtype=np.uint8)
        yy_h, xx_h = np.indices((512, 512))
        body_box = (xx_h >= 120) & (xx_h < 392) & (yy_h >= 80) & (yy_h < 432)
        # Smooth metallic shading + horizontal brushed micro-grain (non-periodic fine noise)
        shade = 156.0 + 26.0 * np.cos((xx_h - 120) / 272.0 * np.pi)
        rng_h = np.random.default_rng(1001)
        brush = np.repeat(rng_h.normal(0.0, 3.2, size=(512, 1)), 512, axis=1)
        metal_l = np.clip(np.rint(shade + brush), 80, 225).astype(np.uint8)
        het_arr[body_box, 0] = metal_l[body_box]
        het_arr[body_box, 1] = np.clip(metal_l[body_box].astype(int) + 2, 0, 255).astype(np.uint8)
        het_arr[body_box, 2] = np.clip(metal_l[body_box].astype(int) + 6, 0, 255).astype(np.uint8)
        # Mirror-bright pure white specular chamfer streak (RGB=255) AND clear transparent interior window (RGB=253)
        het_arr[92:102, 136:376] = [255, 255, 255]
        het_arr[250:340, 176:336] = [253, 253, 254]
        # Crisp machined USB-C port bay for 1:1 V2 hardware check
        for px_c in (176, 236, 296):
            het_arr[132:162, px_c : px_c + 40] = [28, 30, 35]
            het_arr[143:151, px_c + 8 : px_c + 32] = [196, 198, 204]
        p_metal_raw = tmp_root / "raw_titanium_hub.png"
        Image.fromarray(het_arr, mode="RGB").save(p_metal_raw)
        het_ch_arr = het_arr.copy()
        het_ch_arr[145, 188] = [194, 196, 202]
        p_champagne_raw = tmp_root / "raw_champagne_hub.png"
        Image.fromarray(het_ch_arr, mode="RGB").save(p_champagne_raw)

        het_brief = {
            "brief_id": "brief_het_metal_v10",
            "product_facts": {
                "product_category": "cnc_anodized_hub",
                "structural_invariants": ["three_top_ports", "clear_pc_window"],
                "colorways": ["SKU_TITANIUM", "SKU_CHAMPAGNE"],
                "opaque_or_material_rules": ["anodized_aluminum_and_clear_pc"],
            },
            "sources": [
                {"source_id": "ti_front", "path": str(p_metal_raw), "colorway": "SKU_TITANIUM", "role": "back"},
                {"source_id": "ch_front", "path": str(p_champagne_raw), "colorway": "SKU_CHAMPAGNE", "role": "back"},
            ],
            "shots": [
                {
                    "shot_id": "hub_master_ti",
                    "customer_filename": "金属主图A_钛银透视快充坞.png",
                    "shot_type": "white_bg",
                    "angle": "back_fronto",
                    "colorway": "SKU_TITANIUM",
                    "width": 512,
                    "height": 512,
                    "locked_copy": [],
                    "similarity_plan": {"keep": ["ports"], "replace": ["none"], "adapt": ["light"], "immutable": ["ports"]},
                    "reference_policy": {"borrow": ["specular_studio_light"], "forbid": ["fabric_weave"]},
                },
                {
                    "shot_id": "hub_sku_champagne",
                    "customer_filename": "金属主图B_香槟金透视快充坞.png",
                    "shot_type": "white_bg",
                    "angle": "back_fronto",
                    "colorway": "SKU_CHAMPAGNE",
                    "width": 512,
                    "height": 512,
                    "locked_copy": [],
                    "similarity_plan": {"keep": ["ports"], "replace": ["anodized_hue"], "adapt": ["glints"], "immutable": ["ports"]},
                    "reference_policy": {"borrow": ["specular_studio_light"], "forbid": ["fabric_weave"]},
                },
            ],
        }
        p_hb = tmp_root / "brief_het.json"; p_hb.write_text(json.dumps(het_brief, ensure_ascii=False), encoding="utf-8")
        assert run_studio(["intake", "--workspace", str(ws_het), "--brief", str(p_hb)])[0] == 0

        ti_card = {
            "shot_id": "hub_master_ti",
            "customer_filename": "金属主图A_钛银透视快充坞.png",
            "shot_type": "white_bg",
            "angle": "back_fronto",
            "colorway": "SKU_TITANIUM",
            "exterior_shot": True,
            "is_fronto_parallel_derived": False,
            "width": 512,
            "height": 512,
            "source_ids": ["ti_front"],
            "prompt_source_ids": ["ti_front"],
            "product_source_id": "ti_front",
            "hardware_raw_source_id": "ti_front",
            "white_bg_threshold": 250,
            "preserve_interior_highlights": True,
            "hardware_bbox": [164, 122, 348, 174],
            "slice_bbox": [160, 180, 240, 240],
            "locked_copy": [],
            "l4_elements": [],
            "reference_policy": {"borrow": ["specular_studio_light"], "forbid": ["fabric_weave"]},
        }
        p_tic = tmp_root / "card_ti.json"; p_tic.write_text(json.dumps(ti_card, ensure_ascii=False), encoding="utf-8")
        c_ti, p_ti_out, _ = run_studio(["compose", "--workspace", str(ws_het), "--card", str(p_tic)])
        ti_psd_layers = read_layered_psd(p_ti_out["version_psd_path"])
        # Verify clear window [250:340, 176:336] and specular chamfer [92:102, 136:376] were NOT hole-punched!
        win_min_alpha = int(np.min(ti_psd_layers[1][2][255:335, 185:325]))
        chamfer_min_alpha = int(np.min(ti_psd_layers[1][2][94:100, 145:365]))

        # Lock master with periodic_texture: false and target Champagne Gold ROI Lab
        champagne_lab = [68.0, 3.5, 16.0]
        het_master_spec = {
            "colorway": "SKU_TITANIUM",
            "surface_type": "anodized_metal",
            "periodic_texture": False,
            "roi_bboxes": {"anodized_shell": [150, 185, 360, 238]},
            "colorway_rois_lab": {"SKU_CHAMPAGNE": {"anodized_shell": champagne_lab}},
        }
        p_hms = tmp_root / "het_master_spec.json"; p_hms.write_text(json.dumps(het_master_spec), encoding="utf-8")
        c_hm_lock, p_hm_lock, _ = run_studio([
            "register", "--workspace", str(ws_het), "--master",
            "--file", p_ti_out["output_png_path"], "--master-spec", str(p_hms), "--approve"
        ])

        ch_card = {
            **ti_card,
            "shot_id": "hub_sku_champagne",
            "customer_filename": "金属主图B_香槟金透视快充坞.png",
            "colorway": "SKU_CHAMPAGNE",
            "is_fronto_parallel_derived": True,
            "source_ids": ["ch_front"],
            "prompt_source_ids": ["ch_front"],
            "product_source_id": "ch_front",
            "hardware_raw_source_id": "ch_front",
            "roi_bboxes": {"anodized_shell": [150, 185, 360, 238]},
            "recolor_frame_to_lab": champagne_lab,
            "recolor_polygon": [[120, 80], [392, 80], [392, 432], [120, 432]],
            "recolor_exclude_polygons": [
                [[176, 250], [336, 250], [336, 340], [176, 340]],
                [[170, 128], [342, 128], [342, 166], [170, 166]],
            ],
            "preserve_specular_highlights": True,
        }
        p_chc = tmp_root / "card_ch.json"; p_chc.write_text(json.dumps(ch_card, ensure_ascii=False), encoding="utf-8")
        c_ch, p_ch_out, _ = run_studio(["compose", "--workspace", str(ws_het), "--card", str(p_chc)])
        ch_rgba = np.asarray(Image.open(p_ch_out["version_png_path"]).convert("RGBA"), dtype=np.uint8)
        # Verify mirror chamfer [94:100, 150:360] stayed crisp neutral white (max channel spread <= 6) instead of dyed yellow!
        glint_patch = ch_rgba[94:100, 150:360, :3].astype(int)
        glint_neutral = bool(np.mean(np.max(glint_patch, axis=-1) - np.min(glint_patch, axis=-1)) <= 6.0)
        record(
            "G4",
            "pos",
            "v10_non_periodic_metal_transparent_master_lock_and_interior_highlight_preservation",
            c_ti == 0
            and win_min_alpha == 255
            and chamfer_min_alpha == 255
            and c_hm_lock == 0
            and p_hm_lock.get("locks", {}).get("periodic_texture") is False
            and p_hm_lock.get("locks", {}).get("columns") is None
            and c_ch == 0
            and glint_neutral,
            f"ti={c_ti}, win_a={win_min_alpha}, cham_a={chamfer_min_alpha}, lock={c_hm_lock}, ch={c_ch}, glint_neutral={glint_neutral}",
        )

        # Neg G4: Non-periodic master lock STILL blocks off-color SKU Delta E 2000 drift!
        ch_drift_card = {
            **ch_card,
            "shot_id": "hub_sku_champagne_drift",
            "recolor_frame_to_lab": [48.0, 18.0, 28.0],
        }
        p_chd = tmp_root / "card_ch_drift.json"; p_chd.write_text(json.dumps(ch_drift_card, ensure_ascii=False), encoding="utf-8")
        c_chd, p_chd_out, _ = run_studio(["compose", "--workspace", str(ws_het), "--card", str(p_chd)])
        record(
            "G4",
            "neg",
            "v10_non_periodic_master_lock_still_blocks_sku_delta_e00_color_drift",
            c_chd == 1 and any("DELTA_E00 EXCEEDED" in e for e in p_chd_out.get("errors", [])),
            f"exit={c_chd}, errs={p_chd_out.get('errors')}",
        )

    studio_cfg_rt = load_studio_config(SKILL_ROOT)
    gate_hash_rt, locked_mat_rt = compute_gate_config_sha256(studio_cfg_rt, SKILL_ROOT)
    summary = {
        "suite": "in_package_abstract_matrix_v1.0",
        "version": str(studio_cfg_rt.get("version", "1.0.1")),
        "generated_at": utc_now_iso(),
        "gate_config_sha256": gate_hash_rt,
        "test_script_sha256": file_sha256(Path(__file__)),
        "scripts_hashed_count": len(locked_mat_rt["script_sha256s"]),
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "gate_breakdown": {
            g: {
                "pos": sum(1 for c in checks if c["gate"] == g and c["kind"] == "pos" and c["passed"]),
                "neg": sum(1 for c in checks if c["gate"] == g and c["kind"] == "neg" and c["passed"]),
            }
            for g in ("G1", "G2", "G3", "G4", "G5", "G6", "G7")
        },
        "checks": checks,
    }
    if out_report_path is not None:
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        out_report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    out_p = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    rep = run_all_checks(out_p)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
