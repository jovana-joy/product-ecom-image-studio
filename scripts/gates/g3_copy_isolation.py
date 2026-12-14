#!/usr/bin/env python3
"""
G3 — Typography Isolation & Layer Composite Consistency Gate:
1) Handoff brief file must exist and none of its prompt/borrow text fields may contain
   locked marketing copy lines or quoted ad slogans.
2) L4 SVG actual extracted <text> strings must match locked_copy_lines byte-for-byte.
3) Decoded RGBA buffer SHA-256 of flat PNG must equal the independent Normal 100%
   recomposition of L1..L4 read back from the PSD via psd-tools.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from layers.psd_io import composite_normal_layers, read_layered_psd, verify_psd_readback
from state import EXIT_GATE_FAIL, EXIT_OK, decode_rgba, read_json, rgba_sha256

_QUOTED_SLOGAN_RE = re.compile(r'["“”「」『』][^"“”「」『』]{6,}["“”「」『』]')


def _collect_prompt_strings(hb: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    if isinstance(hb.get("prompt_text_free"), str):
        texts.append(hb["prompt_text_free"])
    for item in hb.get("borrow_only", []):
        if isinstance(item, str):
            texts.append(item)
    return texts


def check_g3_copy_and_composite(manifest: dict[str, Any], use_staged: bool = False) -> tuple[int, list[str]]:
    errors: list[str] = []

    locked_copy = [str(s) for s in manifest.get("locked_copy_lines", [])]
    rendered_copy = [str(s) for s in manifest.get("l4_rendered_copy_lines", [])]

    # 1. Fail-closed check on handoff brief existence and text-free purity
    hb_path = manifest.get("handoff_brief_path")
    if not hb_path or not Path(hb_path).is_file():
        errors.append(f"G3 MISSING HANDOFF BRIEF: {hb_path}")
    else:
        hb = read_json(hb_path, default=None)
        if not isinstance(hb, dict) or "prompt_text_free" not in hb:
            errors.append("G3 INVALID HANDOFF BRIEF SCHEMA: missing 'prompt_text_free'")
        else:
            prompt_blobs = _collect_prompt_strings(hb)
            joined = "\n".join(prompt_blobs)
            for line in locked_copy:
                if line and line in joined:
                    errors.append(
                        f"G3 COPY LEAK INTO IMAGE-GEN PROMPT: locked copy '{line}' found in handoff brief"
                    )
            if _QUOTED_SLOGAN_RE.search(str(hb.get("prompt_text_free", ""))):
                errors.append("G3 QUOTED SLOGAN IN PROMPT: prompt_text_free must not embed quoted ad copy")

    # 2. Byte-for-byte equality between locked_copy_lines and SVG-extracted <text> lines
    if [s.encode("utf-8") for s in locked_copy] != [s.encode("utf-8") for s in rendered_copy]:
        errors.append(
            f"G3 L4 COPY MISMATCH: locked_copy_lines={locked_copy} != l4_rendered_copy_lines={rendered_copy}"
        )

    # 3. Flat PNG decoded RGBA SHA-256 == independent Normal 100% recomposite of L1..L4 from PSD
    png_key = "version_png_path" if (use_staged and manifest.get("version_png_path")) else "output_png_path"
    psd_key = "version_psd_path" if (use_staged and manifest.get("version_psd_path")) else "output_psd_path"
    png_path = manifest.get(png_key)
    psd_path = manifest.get(psd_key)

    if not png_path or not Path(png_path).is_file():
        errors.append(f"G3 MISSING OUTPUT PNG: {png_path}")
        return EXIT_GATE_FAIL, errors

    flat_rgba = decode_rgba(png_path, apply_exif=False)
    flat_hash = rgba_sha256(flat_rgba, apply_exif=False)
    if flat_hash != manifest.get("output_rgba_sha256"):
        errors.append(
            f"G3 OUTPUT HASH TAMPERED: PNG RGBA hash {flat_hash[:16]} != manifest {str(manifest.get('output_rgba_sha256'))[:16]}"
        )

    if not psd_path or not Path(psd_path).is_file():
        errors.append(f"G3 MISSING LAYERED PSD: {psd_path}")
    else:
        try:
            verify_psd_readback(psd_path, flat_rgba)
            layers = read_layered_psd(psd_path)
            recomp = composite_normal_layers(layers)
            if rgba_sha256(recomp, apply_exif=False) != flat_hash:
                errors.append("G3 COMPOSITE MISMATCH: Normal 100% composite of L1..L4 != flat PNG RGBA")
        except Exception as exc:
            errors.append(f"G3 PSD/COMPOSITE VERIFICATION FAILED: {exc}")

    return (EXIT_GATE_FAIL if errors else EXIT_OK), errors
