#!/usr/bin/env python3
"""
Excel (.xlsx) Bidirectional I/O & Completion Receipt Writer (v0.2):
1) parse_brief_xlsx: Reads product brief workbooks (电商套图需求表_模板.xlsx) into studio brief JSON,
   preserving exact customer filenames and rejecting Excel formula errors (#REF!, #VALUE!, etc.).
2) parse_revision_xlsx & triage_feedback_item: Reads either raw client feedback sheets (e.g. 初稿意见.xlsx
   with merged/carried-forward shot numbers) or structured 修改单确认表.xlsx, performing deterministic
   4-category triage (copy_only / part_swap / relight / reframe) and Redline Proof gating.
3) write_revision_confirmation_xlsx: Compiles structured 修改单确认表.xlsx from template with readback check.
4) write_excel_completion_receipt: Auto-fills completion status + '修改完成回执' worksheet upon export.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from state import utc_now_iso

EXCEL_ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
ALLOWED_CATEGORIES = ("设计/边缘", "光效/视觉", "构图", "产品结构", "入画文案", "需求变更")
ALLOWED_SYNC = ("仅本张", "全色款主图同步", "指定多款同步", "待确认")
ALLOWED_MODES = ("A 仅改字", "B 局部修材质边缘", "C 重拍换场景")
ALLOWED_STATUS = ("待你确认", "已批准执行", "修改中", "已导出交付", "已转PS收口")

TRIAGE_LABELS = {
    "copy_only": "改字/引线",
    "part_swap": "换件/修局部材质边缘",
    "relight": "重打光/调明暗",
    "reframe": "重构图/重排布局",
}


def _scan_workbook_formula_errors(wb: openpyxl.Workbook) -> list[str]:
    err_set = {t.upper() for t in (*EXCEL_ERROR_TOKENS, "#NULL!")}
    hits: list[str] = []
    for sname in wb.sheetnames:
        ws = wb[sname]
        for r in range(1, ws.max_row + 1):
            for c in range(1, ws.max_column + 1):
                cell = ws.cell(r, c)
                val = cell.value
                if val is None:
                    continue
                sval = str(val).strip().upper()
                if cell.data_type == "e" or sval in err_set:
                    hits.append(f"{sname}!R{r}C{c}={val}")
    return hits


def _parse_dimensions(text: str | None, default_w: int = 2048, default_h: int = 2048) -> tuple[int, int]:
    if not text:
        return default_w, default_h
    m = re.search(r"(\d{3,5})\s*[xX×*]\s*(\d{3,5})", str(text))
    if m:
        return int(m.group(1)), int(m.group(2))
    m_sq = re.search(r"(\d{3,5})", str(text))
    if m_sq:
        v = int(m_sq.group(1))
        return v, v
    return default_w, default_h


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def triage_feedback_item(category: str, summary: str) -> dict[str, Any]:
    """
    Deterministic 4-category revision triage (v0.2):
    - copy_only: Pure text/slogan/callout leader line -> Mode A, Redline Proof NOT required.
    - part_swap: Local material/edge/cutout/hardware/zoom window -> Mode B, Redline Proof REQUIRED.
    - relight: Brightness/lighting/shadow/curve -> Mode B, Redline Proof REQUIRED, code-painted lighting FORBIDDEN.
    - reframe: Layout/composition/multi-unit arrangement/cutaway scene -> Mode C, Redline Proof REQUIRED.
    """
    cat = _clean_cell(category)
    text = f"{cat} {_clean_cell(summary)}".lower()

    relight_kw = ("打光", "亮暗", "暗部", "过暗", "高光", "过曝", "光效", "光影", "曲线", "提亮", "明暗")
    reframe_kw = ("构图", "重排", "重新设计展示", "上下断裂", "整版", "剖视图", "更换场景", "重拍")
    part_kw = ("包边", "边缘", "越界", "织纹", "纹理", "糊掉", "黑块", "拼接", "断层", "结构变异", "脱色", "进灰", "特写镜头", "开孔")
    copy_kw = ("文案", "标题", "副标题", "改字", "引线", "标语")

    if (cat in {"入画文案"} or any(k in text for k in copy_kw)) and not any(k in text for k in (*relight_kw, *reframe_kw, *part_kw)):
        return {
            "triage_category": "copy_only",
            "triage_label": TRIAGE_LABELS["copy_only"],
            "mode": "A",
            "sheet_mode": "A 仅改字",
            "requires_redline_proof": False,
            "forbid_code_lighting": False,
            "max_rounds": 2,
        }
    if cat in {"光效/视觉", "光效，视觉"} and any(k in text for k in relight_kw):
        return {
            "triage_category": "relight",
            "triage_label": TRIAGE_LABELS["relight"],
            "mode": "B",
            "sheet_mode": "B 局部修材质边缘",
            "requires_redline_proof": True,
            "forbid_code_lighting": True,
            "max_rounds": 2,
        }
    if cat in {"构图"} or any(k in text for k in reframe_kw):
        return {
            "triage_category": "reframe",
            "triage_label": TRIAGE_LABELS["reframe"],
            "mode": "C",
            "sheet_mode": "C 重拍换场景",
            "requires_redline_proof": True,
            "forbid_code_lighting": True,
            "max_rounds": 2,
        }
    return {
        "triage_category": "part_swap",
        "triage_label": TRIAGE_LABELS["part_swap"],
        "mode": "B",
        "sheet_mode": "B 局部修材质边缘",
        "requires_redline_proof": True,
        "forbid_code_lighting": True,
        "max_rounds": 2,
    }


def parse_brief_xlsx(xlsx_path: Path | str, sources_root: Path | str | None = None) -> dict[str, Any]:
    """
    Parse 电商套图需求表 (.xlsx) into a structured studio brief dict while locking customer filenames.
    """
    p = Path(xlsx_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Brief workbook not found: {p}")
    wb = openpyxl.load_workbook(p, data_only=True)
    err_cells = _scan_workbook_formula_errors(wb)
    if err_cells:
        raise ValueError(f"Excel formula error cells found in '{p.name}': {err_cells}")

    if "主图需求表" not in wb.sheetnames:
        raise ValueError(f"Workbook '{p.name}' missing required sheet '主图需求表'")

    ws_main = wb["主图需求表"]
    # Locate key header values in rows 3..4 (supporting adjacent merged value cells)
    def _row_right_val(ws: Any, row_idx: int, start_col: int, end_col: int) -> str:
        for col in range(start_col, end_col + 1):
            v = _clean_cell(ws.cell(row_idx, col).value)
            if v and not v.endswith("）") and "必填" not in v and "选填" not in v:
                return v
        return ""

    product_name = _row_right_val(ws_main, 3, 2, 3) or _clean_cell(ws_main.cell(3, 2).value)
    target_lang = _row_right_val(ws_main, 3, 5, 5) or _clean_cell(ws_main.cell(3, 5).value)
    size_str = _row_right_val(ws_main, 3, 7, 8) or _clean_cell(ws_main.cell(3, 7).value)
    style_str = _row_right_val(ws_main, 4, 2, 5) or _clean_cell(ws_main.cell(4, 2).value)

    if not product_name or not size_str:
        raise ValueError("主图需求表 missing required 产品名称 (R3) or 最终交付尺寸 (R3)")

    def_w, def_h = _parse_dimensions(size_str, 2048, 2048)

    # Parse colorway rows (between R7 and '主图明细区' header)
    colorways: list[str] = []
    invariants: list[str] = []
    sources: list[dict[str, Any]] = []
    src_base = Path(sources_root).resolve() if sources_root else p.parent

    main_section_row = 14
    for r in range(7, ws_main.max_row + 1):
        c1 = _clean_cell(ws_main.cell(r, 1).value)
        if "主图明细区" in c1 or c1 == "图号":
            main_section_row = r if c1 == "图号" else r + 1
            break
        cw_name = _clean_cell(ws_main.cell(r, 2).value)
        if not cw_name:
            continue
        colorways.append(cw_name)
        note_struct = _clean_cell(ws_main.cell(r, 6).value)
        if note_struct:
            invariants.append(note_struct)
        folder_name = _clean_cell(ws_main.cell(r, 4).value)
        if folder_name:
            cand_dir = src_base / folder_name
            if cand_dir.is_dir():
                imgs = sorted(
                    x for x in cand_dir.iterdir() if x.is_file() and x.suffix.lower() in {".jpg", ".jpeg", ".png"}
                )
                for idx, img_p in enumerate(imgs[:4]):
                    sources.append(
                        {
                            "source_id": f"{cw_name}_SRC_{idx + 1:02d}",
                            "path": str(img_p.resolve()),
                            "colorway": cw_name,
                            "role": "back" if idx == 0 else "oblique_right",
                        }
                    )

    if not colorways:
        colorways = ["DEFAULT_SKU"]
    if not invariants:
        invariants = ["exact_product_geometry_and_cutouts"]

    shots: list[dict[str, Any]] = []
    for r in range(main_section_row + 1, ws_main.max_row + 1):
        shot_no = _clean_cell(ws_main.cell(r, 1).value)
        ref_file = _clean_cell(ws_main.cell(r, 3).value)
        if not shot_no and not ref_file:
            continue
        cw = _clean_cell(ws_main.cell(r, 2).value) or colorways[0]
        goal = _clean_cell(ws_main.cell(r, 5).value) or "studio_hero_presentation"
        copy_raw = _clean_cell(ws_main.cell(r, 6).value)
        borrow_forbid = _clean_cell(ws_main.cell(r, 7).value)
        notes = _clean_cell(ws_main.cell(r, 8).value)

        locked_copy = [] if copy_raw in {"", "无", "不加字", "none", "None"} else [ln.strip() for ln in copy_raw.splitlines() if ln.strip()]
        parts_bf = re.split(r"[/｜|；;\n]", borrow_forbid)
        borrow_list = [parts_bf[0].strip()] if parts_bf and parts_bf[0].strip() else ["reference_composition_and_lighting"]
        forbid_list = [x.strip() for x in parts_bf[1:] if x.strip()] or ["competitor_logos_and_unverified_details"]

        shot_type = "transparent_bg" if "透明底" in notes else ("white_bg" if ("白底" in goal or "白底" in notes or not locked_copy) else "scene")
        clean_id = re.sub(r"[^\w\-]+", "_", shot_no).strip("_") or f"MAIN_{len(shots) + 1:02d}"
        cust_fname = f"{shot_no}.png" if not shot_no.lower().endswith(".png") else shot_no
        sw, sh_h = _parse_dimensions(notes, def_w, def_h) if ("尺寸:" in notes or re.search(r"\d{3,5}\s*[xX×*]\s*\d{3,5}", notes)) else (def_w, def_h)

        shots.append(
            {
                "shot_id": clean_id,
                "customer_filename": cust_fname,
                "shot_type": shot_type,
                "angle": "back_fronto" if shot_type == "white_bg" else "existing_plate",
                "colorway": cw,
                "width": sw,
                "height": sh_h,
                "reference_filename": ref_file,
                "similarity_plan": {
                    "keep": borrow_list[0],
                    "replace": f"replace_with_{product_name}",
                    "adapt": style_str or "commercial_lighting",
                    "immutable": "; ".join(invariants),
                },
                "reference_policy": {"borrow": borrow_list, "forbid": forbid_list},
                "locked_copy": locked_copy,
            }
        )

    if "A+需求表" in wb.sheetnames:
        ws_ap = wb["A+需求表"]
        for r in range(4, ws_ap.max_row + 1):
            mod_no = _clean_cell(ws_ap.cell(r, 1).value)
            ref_file = _clean_cell(ws_ap.cell(r, 4).value)
            if not mod_no and not ref_file:
                continue
            ap_size = _clean_cell(ws_ap.cell(r, 2).value)
            aw, ah = _parse_dimensions(ap_size, 2196, 900)
            cw = _clean_cell(ws_ap.cell(r, 3).value) or colorways[0]
            goal = _clean_cell(ws_ap.cell(r, 6).value) or "aplus_feature_panel"
            copy_raw = _clean_cell(ws_ap.cell(r, 7).value)
            borrow_forbid = _clean_cell(ws_ap.cell(r, 8).value)
            locked_copy = [] if copy_raw in {"", "无", "不加字", "none", "None"} else [ln.strip() for ln in copy_raw.splitlines() if ln.strip()]
            parts_bf = re.split(r"[/｜|；;\n]", borrow_forbid)
            borrow_list = [parts_bf[0].strip()] if parts_bf and parts_bf[0].strip() else ["editorial_grid_and_hierarchy"]
            forbid_list = [x.strip() for x in parts_bf[1:] if x.strip()] or ["competitor_branding"]
            clean_id = re.sub(r"[^\w\-]+", "_", mod_no).strip("_") or f"APLUS_{len(shots) + 1:02d}"
            cust_fname = f"{mod_no}.png" if not mod_no.lower().endswith(".png") else mod_no
            shots.append(
                {
                    "shot_id": clean_id,
                    "customer_filename": cust_fname,
                    "shot_type": "aplus",
                    "angle": "existing_plate",
                    "colorway": cw,
                    "width": aw,
                    "height": ah,
                    "reference_filename": ref_file,
                    "similarity_plan": {
                        "keep": borrow_list[0],
                        "replace": goal,
                        "adapt": style_str or "clean_aplus_layout",
                        "immutable": "; ".join(invariants),
                    },
                    "reference_policy": {"borrow": borrow_list, "forbid": forbid_list},
                    "locked_copy": locked_copy,
                }
            )

    opaque_rules = ["preserve_real_surface_opacity_and_color_fidelity"]
    exact_pf: dict[str, Any] | None = None
    if "源图与规格明细" in wb.sheetnames:
        import json as _json

        ws_meta = wb["源图与规格明细"]
        exact_sources: list[dict[str, Any]] = []
        exact_shots_by_cf: dict[str, dict[str, Any]] = {}
        exact_shots_by_sid: dict[str, dict[str, Any]] = {}
        for r in range(2, ws_meta.max_row + 1):
            rec_kind = _clean_cell(ws_meta.cell(r, 1).value)
            payload_str = _clean_cell(ws_meta.cell(r, 2).value)
            if not rec_kind or not payload_str:
                continue
            obj = _json.loads(payload_str)
            if rec_kind == "PRODUCT_FACTS" and isinstance(obj, dict):
                exact_pf = dict(obj)
                if obj.get("colorways"):
                    colorways = [str(x) for x in obj["colorways"]]
                if obj.get("structural_invariants"):
                    invariants = [str(x) for x in obj["structural_invariants"]]
                if obj.get("opaque_or_material_rules"):
                    opaque_rules = [str(x) for x in obj["opaque_or_material_rules"]]
            elif rec_kind == "SOURCE" and isinstance(obj, dict):
                exact_sources.append(obj)
            elif rec_kind == "SHOT" and isinstance(obj, dict):
                if obj.get("customer_filename"):
                    exact_shots_by_cf[str(obj["customer_filename"])] = obj
                if obj.get("shot_id"):
                    exact_shots_by_sid[str(obj["shot_id"])] = obj
        if exact_sources:
            sources = exact_sources
        if exact_shots_by_cf or exact_shots_by_sid:
            # Merge human edits by customer_filename or shot_id (never positional fallback, so inserted/renamed rows stay clean!)
            merged_shots: list[dict[str, Any]] = []
            for parsed_sh in shots:
                cf_k = str(parsed_sh.get("customer_filename") or "")
                sid_k = str(parsed_sh.get("shot_id") or "")
                ex_sh = exact_shots_by_cf.get(cf_k) or exact_shots_by_sid.get(sid_k)
                if ex_sh:
                    merged_shots.append(
                        {
                            **ex_sh,
                            "customer_filename": cf_k or ex_sh.get("customer_filename"),
                            "colorway": parsed_sh.get("colorway") or ex_sh.get("colorway"),
                            "width": parsed_sh.get("width", ex_sh.get("width")),
                            "height": parsed_sh.get("height", ex_sh.get("height")),
                            "locked_copy": parsed_sh.get("locked_copy") if "locked_copy" in parsed_sh else ex_sh.get("locked_copy", []),
                        }
                    )
                else:
                    merged_shots.append(parsed_sh)
            shots = merged_shots

    out_pf: dict[str, Any] = dict(exact_pf) if exact_pf is not None else {}
    out_pf["product_category"] = product_name
    if exact_pf is None or "target_lang_platform" in exact_pf:
        out_pf["target_lang_platform"] = target_lang
    out_pf["colorways"] = colorways
    out_pf["structural_invariants"] = invariants
    out_pf["opaque_or_material_rules"] = opaque_rules

    return {
        "product_facts": out_pf,
        "sources": sources,
        "shots": shots,
    }


def write_brief_xlsx(
    brief: dict[str, Any],
    out_xlsx_path: Path | str,
    template_xlsx_path: Path | str,
) -> dict[str, Any]:
    """
    Write a structured studio brief dict into 电商套图需求表 (.xlsx) from canonical template,
    preserving lossless sources, per-shot dimensions, shot_ids, and similarity_plan,
    and verifying zero formula errors on readback.
    """
    import json as _json

    tpl = Path(template_xlsx_path).resolve()
    out_p = Path(out_xlsx_path).resolve()
    if not tpl.is_file():
        raise FileNotFoundError(f"Brief workbook template missing: {tpl}")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".xlsx", dir=str(out_p.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        shutil.copy2(tpl, tmp_p)
        wb = openpyxl.load_workbook(tmp_p)
        ws_main = wb["主图需求表"]
        pf = brief.get("product_facts") or {}
        sources_list = [s for s in (brief.get("sources") or []) if isinstance(s, dict)]
        shots = [s for s in (brief.get("shots") or []) if isinstance(s, dict)]
        main_shots = [s for s in shots if str(s.get("shot_type", "white_bg")) != "aplus"]
        aplus_shots = [s for s in shots if str(s.get("shot_type", "")) == "aplus"]

        def_w = int(main_shots[0].get("width", 2048)) if main_shots else 2048
        def_h = int(main_shots[0].get("height", 2048)) if main_shots else 2048
        ws_main.cell(3, 2, value=str(pf.get("product_category") or "商品套图"))
        ws_main.cell(3, 5, value=str(pf.get("target_lang_platform") or "EN / US"))
        ws_main.cell(3, 7, value=f"{def_w}x{def_h}")

        cws = list(pf.get("colorways") or ["DEFAULT_SKU"])
        invs = list(pf.get("structural_invariants") or ["exact_product_geometry"])
        cw_folder_map: dict[str, str] = {}
        for src in sources_list:
            cw_k = str(src.get("colorway") or "")
            sp = str(src.get("path") or "")
            if cw_k and sp and cw_k not in cw_folder_map:
                cw_folder_map[cw_k] = str(Path(sp).parent)

        for idx_c, cw in enumerate(cws[:6]):
            r_cw = 7 + idx_c
            ws_main.cell(r_cw, 1, value=f"C{idx_c + 1:02d}")
            ws_main.cell(r_cw, 2, value=str(cw))
            if cw in cw_folder_map:
                ws_main.cell(r_cw, 4, value=cw_folder_map[cw])
            ws_main.cell(r_cw, 6, value=str(invs[min(idx_c, len(invs) - 1)]))

        for idx_s, sh in enumerate(main_shots):
            r_sh = 15 + idx_s
            cf = str(sh.get("customer_filename") or sh.get("shot_id") or f"MAIN_{idx_s + 1:02d}.png")
            stem_no_ext = cf[:-4] if cf.lower().endswith(".png") else cf
            sw_i = int(sh.get("width", def_w))
            sh_i = int(sh.get("height", def_h))
            ws_main.cell(r_sh, 1, value=stem_no_ext)
            ws_main.cell(r_sh, 2, value=str(sh.get("colorway") or cws[0]))
            ws_main.cell(r_sh, 3, value=str(sh.get("reference_filename") or "ref.png"))
            ws_main.cell(r_sh, 5, value=str((sh.get("similarity_plan") or {}).get("replace") or "白底主视图"))
            copy_lines = [str(x) for x in (sh.get("locked_copy") or []) if str(x).strip()]
            ws_main.cell(r_sh, 6, value="\n".join(copy_lines) if copy_lines else "无")
            rp = sh.get("reference_policy") or {}
            b_str = "、".join(str(x) for x in (rp.get("borrow") or ["借构图"]))
            f_str = "、".join(str(x) for x in (rp.get("forbid") or ["禁第三方标"]))
            ws_main.cell(r_sh, 7, value=f"{b_str} / {f_str}")
            st_tag = "透明底" if sh.get("shot_type") == "transparent_bg" else ("白底" if sh.get("shot_type") == "white_bg" else "场景图")
            ws_main.cell(r_sh, 8, value=f"尺寸:{sw_i}x{sh_i} | {st_tag}")

        if "A+需求表" in wb.sheetnames and aplus_shots:
            ws_ap = wb["A+需求表"]
            for idx_a, sh in enumerate(aplus_shots):
                r_ap = 4 + idx_a
                cf = str(sh.get("customer_filename") or sh.get("shot_id") or f"APLUS_{idx_a + 1:02d}.png")
                stem_no_ext = cf[:-4] if cf.lower().endswith(".png") else cf
                ws_ap.cell(r_ap, 1, value=stem_no_ext)
                ws_ap.cell(r_ap, 2, value=f"{int(sh.get('width', 2196))}x{int(sh.get('height', 900))}")
                ws_ap.cell(r_ap, 3, value=str(sh.get("colorway") or cws[0]))
                ws_ap.cell(r_ap, 4, value=str(sh.get("reference_filename") or "aplus_ref.png"))
                ws_ap.cell(r_ap, 6, value=str((sh.get("similarity_plan") or {}).get("replace") or "详情模块"))
                copy_lines = [str(x) for x in (sh.get("locked_copy") or []) if str(x).strip()]
                ws_ap.cell(r_ap, 7, value="\n".join(copy_lines) if copy_lines else "无")

        meta_title = "源图与规格明细"
        ws_meta = wb[meta_title] if meta_title in wb.sheetnames else wb.create_sheet(title=meta_title)
        ws_meta.cell(1, 1, value="记录类型")
        ws_meta.cell(1, 2, value="结构化JSON载荷")
        r_m = 2
        ws_meta.cell(r_m, 1, value="PRODUCT_FACTS")
        ws_meta.cell(r_m, 2, value=_json.dumps(pf, ensure_ascii=False))
        r_m += 1
        for src in sources_list:
            ws_meta.cell(r_m, 1, value="SOURCE")
            ws_meta.cell(r_m, 2, value=_json.dumps(src, ensure_ascii=False))
            r_m += 1
        for sh in shots:
            ws_meta.cell(r_m, 1, value="SHOT")
            ws_meta.cell(r_m, 2, value=_json.dumps(sh, ensure_ascii=False))
            r_m += 1

        wb.save(tmp_p)
        wb_chk = openpyxl.load_workbook(tmp_p, data_only=True)
        errs = _scan_workbook_formula_errors(wb_chk)
        if errs:
            raise RuntimeError(f"Generated brief workbook contains formula errors: {errs}")
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)

    return {"brief_xlsx_path": str(out_p), "shots_written": len(shots), "sources_written": len(sources_list), "formula_errors": 0}


def parse_revision_xlsx(xlsx_path: Path | str, workspace_shots: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """
    Parse EITHER:
    - Structured '修改单确认表' workbook (12 columns starting at R4), OR
    - Raw client feedback workbook (e.g. 'Sheet1' with headers 设计 / 光效，视觉 / 构图 / 产品结构 / 需求不明有误 / 文案).
    Returns normalized revision items with 4-category triage metadata attached.
    """
    p = Path(xlsx_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Revision workbook not found: {p}")
    wb = openpyxl.load_workbook(p, data_only=True)
    err_cells = _scan_workbook_formula_errors(wb)
    if err_cells:
        raise ValueError(f"Excel formula error cells found in '{p.name}': {err_cells}")

    shot_num_to_cf: dict[int, str] = {}
    for sh in workspace_shots or []:
        cf_s = str(sh.get("customer_filename") or "")
        m_n = re.match(r"主图0?(\d+)", cf_s)
        if m_n:
            num_k = int(m_n.group(1))
            shot_num_to_cf.setdefault(num_k, cf_s)

    items: list[dict[str, Any]] = []
    if "修改单确认表" in wb.sheetnames:
        ws = wb["修改单确认表"]
        for r in range(4, ws.max_row + 1):
            fid = _clean_cell(ws.cell(r, 1).value)
            target_f = _clean_cell(ws.cell(r, 2).value)
            summary = _clean_cell(ws.cell(r, 6).value)
            if not fid and not summary:
                continue
            cat = _clean_cell(ws.cell(r, 5).value) or "设计/边缘"
            triage = triage_feedback_item(cat, summary)
            sheet_mode = _clean_cell(ws.cell(r, 8).value) or triage["sheet_mode"]
            mode_letter = sheet_mode[0] if sheet_mode and sheet_mode[0] in {"A", "B", "C"} else triage["mode"]
            t_list = [x.strip() for x in target_f.splitlines() if x.strip()]
            first_target = t_list[0] if t_list else ""
            items.append(
                {
                    "issue_id": fid or f"F{len(items) + 1:02d}",
                    "row_index": r,
                    "target_files": t_list,
                    "customer_filename": first_target if (len(t_list) == 1 and first_target.lower().endswith(".png")) else None,
                    "markup_file": _clean_cell(ws.cell(r, 3).value),
                    "category": cat,
                    "summary": summary,
                    "sync_scope": _clean_cell(ws.cell(r, 7).value) or "仅本张",
                    "mode": mode_letter,
                    "sheet_mode": sheet_mode,
                    "edit_where": _clean_cell(ws.cell(r, 9).value),
                    "lock_where": _clean_cell(ws.cell(r, 10).value),
                    "question": _clean_cell(ws.cell(r, 11).value),
                    "status": _clean_cell(ws.cell(r, 12).value) or "待你确认",
                    **{k: v for k, v in triage.items() if k not in {"mode", "sheet_mode"}},
                }
            )
        return items

    # Raw client feedback sheet (e.g. Sheet1)
    ws = wb[wb.sheetnames[0]]
    col_headers: dict[int, str] = {}
    header_row = 2
    for r in range(1, min(6, ws.max_row + 1)):
        row_vals = [_clean_cell(ws.cell(r, c).value) for c in range(1, ws.max_column + 1)]
        if any(k in row_vals for k in ("设计", "构图", "文案", "产品结构")):
            header_row = r
            for c, hv in enumerate(row_vals, 1):
                if hv:
                    col_headers[c] = hv
            break

    cat_map = {
        "设计": "设计/边缘",
        "光效，视觉": "光效/视觉",
        "光效/视觉": "光效/视觉",
        "构图": "构图",
        "产品结构": "产品结构",
        "需求不明有误": "需求变更",
        "文案": "入画文案",
    }
    merged_col1_map: dict[int, str] = {}
    for mrange in ws.merged_cells.ranges:
        if mrange.min_col <= 1 <= mrange.max_col:
            top_val = _clean_cell(ws.cell(mrange.min_row, 1).value)
            if top_val:
                for rr in range(mrange.min_row, mrange.max_row + 1):
                    merged_col1_map[rr] = top_val

    seq = 0
    for r in range(header_row + 1, ws.max_row + 1):
        c1 = _clean_cell(ws.cell(r, 1).value) or merged_col1_map.get(r, "")
        for c, raw_cat in col_headers.items():
            if raw_cat in {"参阅", "水印图"}:
                continue
            cell_txt = _clean_cell(ws.cell(r, c).value)
            if not cell_txt:
                continue
            seq += 1
            mapped_cat = cat_map.get(raw_cat, "设计/边缘")
            triage = triage_feedback_item(mapped_cat, cell_txt)
            sync_scope = "全色款主图同步" if "同步" in cell_txt else "仅本张"
            ref_tok = c1.strip()
            m_ref_num = re.fullmatch(r"0?(\d+)", ref_tok) if ref_tok else None
            mapped_cf = shot_num_to_cf.get(int(m_ref_num.group(1))) if (m_ref_num and sync_scope == "仅本张") else None
            target_files = [mapped_cf] if mapped_cf else ([f"条目_{ref_tok}"] if ref_tok else [f"待绑定目标图_R{r}"])
            items.append(
                {
                    "issue_id": f"F{seq:02d}",
                    "row_index": r,
                    "target_files": target_files,
                    "customer_filename": mapped_cf,
                    "markup_file": "",
                    "category": mapped_cat,
                    "summary": re.sub(r"\n{2,}", "\n", cell_txt).strip(),
                    "sync_scope": sync_scope,
                    "edit_where": f"按【{triage['triage_label']}】局部区域处理" + ("（动工前先出批注清样确认）" if triage["requires_redline_proof"] else ""),
                    "lock_where": "未圈定区域像素 100% 锁死不动",
                    "question": "动工前请看一眼批注清样图，确认红线修改范围无误后再执行？" if triage["requires_redline_proof"] else "",
                    "status": "待你确认",
                    **triage,
                }
            )
    return items


def write_revision_confirmation_xlsx(
    items: list[dict[str, Any]],
    out_xlsx_path: Path | str,
    template_xlsx_path: Path | str,
) -> dict[str, Any]:
    tpl = Path(template_xlsx_path).resolve()
    out_p = Path(out_xlsx_path).resolve()
    if not tpl.is_file():
        raise FileNotFoundError(f"Revision template missing: {tpl}")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".xlsx", dir=str(out_p.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        shutil.copy2(tpl, tmp_p)
        wb = openpyxl.load_workbook(tmp_p)
        ws = wb["修改单确认表"]

        thin = Side(style="thin", color="D1D5DB")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)
        font_body = Font(name="PingFang SC", size=10, color="111827")
        font_id = Font(name="PingFang SC", size=10, bold=True, color="1E3A8A")
        font_q = Font(name="PingFang SC", size=10, bold=True, color="92400E")
        font_st = Font(name="PingFang SC", size=10, bold=True, color="9A3412")
        fill_even = PatternFill("solid", fgColor="F9FAFB")
        fill_odd = PatternFill("solid", fgColor="FFFFFF")
        fill_q = PatternFill("solid", fgColor="FFFBEB")
        fill_st = PatternFill("solid", fgColor="FFEDD5")

        for r in range(4, max(29, ws.max_row + 1)):
            for c in range(1, 13):
                ws.cell(r, c).value = None

        for idx, it in enumerate(items):
            r = 4 + idx
            cat = it.get("category", "设计/边缘")
            if cat not in ALLOWED_CATEGORIES:
                cat = "设计/边缘"
            sync_s = it.get("sync_scope", "仅本张")
            if sync_s not in ALLOWED_SYNC:
                sync_s = "仅本张"
            mode_s = it.get("sheet_mode") or "B 局部修材质边缘"
            if mode_s not in ALLOWED_MODES:
                mode_s = "B 局部修材质边缘"
            status_s = it.get("status", "待你确认")
            target_str = "\n".join(it.get("target_files") or []) or str(it.get("customer_filename") or "")
            row_vals = [
                it.get("issue_id", f"F{idx + 1:02d}"),
                target_str,
                it.get("markup_file", ""),
                it.get("preview_note", ""),
                cat,
                it.get("summary", ""),
                sync_s,
                mode_s,
                it.get("edit_where", ""),
                it.get("lock_where", "未改动区域像素零漂移"),
                it.get("question", ""),
                status_s,
            ]
            base_fill = fill_even if idx % 2 == 1 else fill_odd
            for c, val in enumerate(row_vals, 1):
                cell = ws.cell(r, c, value=val)
                cell.border = border
                cell.font = font_body
                cell.fill = base_fill
                cell.alignment = Alignment(
                    horizontal="center" if c in {1, 4, 5, 7, 8, 12} else "left",
                    vertical="center",
                    wrap_text=True,
                )
            ws.cell(r, 1).font = font_id
            if row_vals[10]:
                ws.cell(r, 11).fill = fill_q
                ws.cell(r, 11).font = font_q
            ws.cell(r, 12).fill = fill_st
            ws.cell(r, 12).font = font_st
            ws.row_dimensions[r].height = 60

        wb.save(tmp_p)
        wb_chk = openpyxl.load_workbook(tmp_p, data_only=True)
        errs = _scan_workbook_formula_errors(wb_chk)
        if errs:
            raise RuntimeError(f"Generated workbook contains formula errors: {errs}")
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)

    return {"xlsx_path": str(out_p), "items_written": len(items), "formula_errors": 0}


def write_excel_completion_receipt(
    xlsx_path: Path | str,
    receipts: list[dict[str, Any]],
    out_xlsx_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Auto-fill completion status into 修改单确认表 with strict (issue_id + target_file) matching
    and multi-shot progressive row tracking, AND upsert '修改完成回执' worksheet with audit columns.
    Raises ValueError if an explicit issue_id does not exist or targets incompatible files/modes.
    """
    src_p = Path(xlsx_path).resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"Target Excel workbook for receipt not found: {src_p}")
    wb_pre = openpyxl.load_workbook(src_p, data_only=True)
    pre_errs = _scan_workbook_formula_errors(wb_pre)
    if pre_errs:
        raise ValueError(f"Target Excel workbook contains formula errors: {pre_errs}")

    dst_p = Path(out_xlsx_path).resolve() if out_xlsx_path else src_p
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_p.name}.", suffix=".xlsx", dir=str(dst_p.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        shutil.copy2(src_p, tmp_p)
        wb = openpyxl.load_workbook(tmp_p)

        # 1. Pre-validate explicit issue_id & target_file compatibility against 修改单确认表 BEFORE mutating
        main_rows_index: list[dict[str, Any]] = []
        if "修改单确认表" in wb.sheetnames:
            ws_main = wb["修改单确认表"]
            for r in range(4, ws_main.max_row + 1):
                fid = _clean_cell(ws_main.cell(r, 1).value)
                tfiles_raw = _clean_cell(ws_main.cell(r, 2).value)
                if not fid and not tfiles_raw:
                    continue
                row_targets = [x.strip() for x in tfiles_raw.splitlines() if x.strip()]
                row_pngs = [x for x in row_targets if x.lower().endswith(".png")]
                png_stems_low = {Path(p_name).stem.lower() for p_name in row_pngs if Path(p_name).stem}

                def _is_companion_psd_note(line_s: str, allowed_stems: set[str] = png_stems_low) -> bool:
                    psd_toks = re.findall(r"[^\s()（）\[\]【】,，;；:：/\\]+\.psd", line_s, flags=re.IGNORECASE)
                    if not psd_toks or not all(Path(pt).stem.lower() in allowed_stems for pt in psd_toks):
                        return False
                    rem = re.sub(
                        r"[()（）\[\]【】含附带及与+、,，\s]+",
                        "",
                        re.sub(r"[^\s()（）\[\]【】,，;；:：/\\]+\.psd", "", line_s, flags=re.IGNORECASE),
                    )
                    return rem == ""

                unbound_items = [
                    x for x in row_targets if not x.lower().endswith(".png") and not _is_companion_psd_note(x)
                ]
                sheet_mode_s = _clean_cell(ws_main.cell(r, 8).value)
                main_rows_index.append(
                    {
                        "row": r,
                        "fid": fid,
                        "tfiles_raw": tfiles_raw,
                        "row_targets": row_targets,
                        "row_pngs": row_pngs,
                        "unbound_items": unbound_items,
                        "sheet_mode": sheet_mode_s,
                    }
                )

            for rec in receipts:
                cf = str(rec.get("customer_filename") or "").strip()
                explicit_iid = str(rec.get("issue_id") or "").strip()
                if explicit_iid:
                    matched_by_id = [mr for mr in main_rows_index if mr["fid"] == explicit_iid]
                    if not matched_by_id:
                        raise ValueError(
                            f"RECEIPT ISSUE MISMATCH: issue_id '{explicit_iid}' not found in 修改单确认表"
                        )
                    for mr in matched_by_id:
                        if not mr["row_pngs"] or mr["unbound_items"]:
                            raise ValueError(
                                f"RECEIPT UNBOUND TARGET ROW: issue_id '{explicit_iid}' has unbound placeholder target {mr['row_targets']}; bind exact customer .png filenames in 修改单确认表 first"
                            )
                        if cf not in mr["row_pngs"]:
                            raise ValueError(
                                f"RECEIPT TARGET MISMATCH: issue_id '{explicit_iid}' targets {mr['row_pngs']}, cannot back-fill '{cf}'"
                            )
                        if mr["sheet_mode"].startswith("A") and str(rec.get("channel") or "") == "PS精修定稿直通":
                            raise ValueError(
                                f"RECEIPT MODE MISMATCH: issue_id '{explicit_iid}' is Mode A copy-only ('{mr['sheet_mode']}'), cannot back-fill PS override '{cf}'"
                            )
                elif main_rows_index:
                    matched_by_cf = [mr for mr in main_rows_index if cf and cf in mr["row_pngs"]]
                    if not matched_by_cf:
                        raise ValueError(
                            f"RECEIPT TARGET MISMATCH: '{cf}' not bound in any row of 修改单确认表"
                        )
                    if len(matched_by_cf) > 1:
                        raise ValueError(
                            f"RECEIPT AMBIGUOUS ISSUE BINDING: '{cf}' matches multiple issues {[m['fid'] for m in matched_by_cf]}; pass explicit --issue-id"
                        )
                    mr0 = matched_by_cf[0]
                    if mr0["unbound_items"]:
                        raise ValueError(
                            f"RECEIPT UNBOUND TARGET ROW: issue_id '{mr0['fid']}' has unbound placeholder target {mr0['row_targets']}; bind all target .png filenames first"
                        )
                    if mr0["sheet_mode"].startswith("A") and str(rec.get("channel") or "") == "PS精修定稿直通":
                        raise ValueError(
                            f"RECEIPT MODE MISMATCH: issue_id '{mr0['fid']}' is Mode A copy-only ('{mr0['sheet_mode']}'), cannot back-fill PS override '{cf}'"
                        )

        # 2. Upsert 修改完成回执 worksheet strictly keyed by matched (fid_or_shot_id, customer_filename)
        sheet_title = "修改完成回执"
        if sheet_title in wb.sheetnames:
            ws_rec = wb[sheet_title]
        else:
            ws_rec = wb.create_sheet(title=sheet_title)
            headers = [
                "镜头ID / 修改单号",
                "客户原始交付文件名",
                "完成方式",
                "修改轮次",
                "实测尺寸",
                "机器硬指标自检",
                "交付 PNG 路径",
                "分层 PSD 路径",
                "输出 RGBA 指纹",
                "导出回执时间",
            ]
            head_fill = PatternFill("solid", fgColor="1E3A8A")
            head_font = Font(name="PingFang SC", size=10, bold=True, color="FFFFFF")
            for c, h_text in enumerate(headers, 1):
                cell = ws_rec.cell(1, c, value=h_text)
                cell.fill = head_fill
                cell.font = head_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
                ws_rec.column_dimensions[openpyxl.utils.get_column_letter(c)].width = 24

        existing_map: dict[tuple[str, str], int] = {}
        for r in range(2, ws_rec.max_row + 1):
            k_sid = _clean_cell(ws_rec.cell(r, 1).value)
            k_cf = _clean_cell(ws_rec.cell(r, 2).value)
            if k_sid or k_cf:
                existing_map[(k_sid, k_cf)] = r

        upserted_cnt = 0
        for rec in receipts:
            cf_key = str(rec.get("customer_filename") or "").strip()
            explicit_iid = str(rec.get("issue_id") or "").strip()
            if explicit_iid:
                target_keys = [explicit_iid]
            else:
                matched_fids = [mr["fid"] for mr in main_rows_index if cf_key and cf_key in mr["row_pngs"] and mr["fid"]]
                target_keys = matched_fids if matched_fids else [str(rec.get("shot_id") or "")]

            for sid_key in target_keys:
                target_r = existing_map.get((sid_key, cf_key))
                if target_r is None:
                    target_r = ws_rec.max_row + 1 if ws_rec.max_row >= 2 or _clean_cell(ws_rec.cell(1, 1).value) else 2
                    if target_r == 2 and _clean_cell(ws_rec.cell(2, 1).value):
                        target_r = ws_rec.max_row + 1
                    existing_map[(sid_key, cf_key)] = target_r

                vals = [
                    sid_key,
                    cf_key,
                    str(rec.get("channel", "AI自动合成直出")),
                    int(rec.get("rounds", 1)),
                    str(rec.get("dimensions", "")),
                    str(rec.get("gate_summary", "PASS")),
                    str(rec.get("exported_png", "")),
                    str(rec.get("exported_psd", "")),
                    str(rec.get("output_rgba_sha256", ""))[:16],
                    str(rec.get("completed_at") or utc_now_iso()),
                ]
                for c, v in enumerate(vals, 1):
                    ws_rec.cell(target_r, c, value=v)
                upserted_cnt += 1

        completed_by_fid: dict[str, set[str]] = {}
        for r in range(2, ws_rec.max_row + 1):
            k_sid = _clean_cell(ws_rec.cell(r, 1).value)
            k_cf = _clean_cell(ws_rec.cell(r, 2).value)
            if k_sid and k_cf:
                completed_by_fid.setdefault(k_sid, set()).add(k_cf)

        # 3. Update 修改单确认表 rows strictly isolated per issue_id (zero cross-issue progress leak!)
        updated_main_rows = 0
        if "修改单确认表" in wb.sheetnames and main_rows_index:
            ws_main = wb["修改单确认表"]
            touched_rows: set[int] = set()
            for rec in receipts:
                cf = str(rec.get("customer_filename") or "").strip()
                explicit_iid = str(rec.get("issue_id") or "").strip()
                for mr in main_rows_index:
                    r = mr["row"]
                    row_pngs = mr["row_pngs"]
                    if not row_pngs:
                        continue
                    if explicit_iid:
                        if mr["fid"] != explicit_iid:
                            continue
                    else:
                        if not cf or cf not in row_pngs:
                            continue

                    if len(row_pngs) > 1:
                        fid_done = completed_by_fid.get(mr["fid"], set())
                        done_in_row = [p for p in row_pngs if p in fid_done]
                        if len(done_in_row) >= len(row_pngs):
                            ws_main.cell(r, 12, value=rec.get("status_label", "已导出交付"))
                            ws_main.cell(r, 4, value=f"全部已完成 ({len(done_in_row)}/{len(row_pngs)})")
                        else:
                            ws_main.cell(r, 12, value="修改中")
                            ws_main.cell(r, 4, value=f"已完成 {len(done_in_row)}/{len(row_pngs)}: {', '.join(done_in_row)}")
                    else:
                        ws_main.cell(r, 12, value=rec.get("status_label", "已导出交付"))

                    if r not in touched_rows:
                        touched_rows.add(r)
                        updated_main_rows += 1

        wb.save(tmp_p)
        wb_chk = openpyxl.load_workbook(tmp_p, data_only=True)
        errs = _scan_workbook_formula_errors(wb_chk)
        if errs:
            raise RuntimeError(f"Receipt workbook contains formula errors: {errs}")
        os.replace(tmp_p, dst_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)

    return {
        "receipt_xlsx_path": str(dst_p),
        "receipt_rows_upserted": len(receipts),
        "confirmation_rows_updated": updated_main_rows,
        "formula_errors": 0,
    }
