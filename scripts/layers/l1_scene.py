#!/usr/bin/env python3
"""
L1 Scene Layer:
- Programmatic pure white RGB(255,255,255) canvas for white-background hero shots
- Text-free scene handoff brief compiler (rejects smuggled marketing copy with ValueError)
- Aspect-preserving Lanczos resample when registering clean background plates
"""
from __future__ import annotations

import re
import shlex
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from state import decode_rgba


def _norm_copy_check(s: str) -> str:
    nfkc = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[\s\W_]+", "", nfkc)


def build_white_canvas(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    mask = np.full((height, width), 255, dtype=np.uint8)
    return rgb, mask


def build_transparent_canvas(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    return rgb, mask


def load_scene_plate(path: Path | str, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    rgba = decode_rgba(path, apply_exif=True)
    if (rgba.shape[1], rgba.shape[0]) != (width, height):
        im = ImageOps.fit(Image.fromarray(rgba, mode="RGBA"), (width, height), method=Image.Resampling.LANCZOS)
        rgba = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    return np.ascontiguousarray(rgba[:, :, :3]), np.ascontiguousarray(rgba[:, :, 3])


def compile_text_free_handoff_brief(
    card: dict[str, Any],
    workspace: Path | str | None = None,
    product_facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compile a clean, text-free scene/new-angle generation handoff brief for the host agent (v0.3).
    Raises ValueError (exit code 2) if scene_prompt attempts to include locked copy.
    """
    from layers.l2_product import is_synthesized_angle

    shot_id = str(card.get("shot_id", "unknown"))
    shot_type = str(card.get("shot_type", "scene"))
    angle = str(card.get("angle", "back_fronto"))
    synth_flag = is_synthesized_angle(angle)
    width = int(card.get("width", 2048))
    height = int(card.get("height", 2048))
    scene_desc = str(card.get("scene_prompt", "")).strip()
    locked_copy = [str(line).strip() for line in (card.get("locked_copy") or []) if str(line).strip()]
    ref_pol = card.get("reference_policy") or {}
    borrow_items = [str(x).strip() for x in (ref_pol.get("borrow") or []) if str(x).strip()]
    forbid_items = [str(x).strip() for x in (ref_pol.get("forbid") or []) if str(x).strip()]

    pf = product_facts or {}
    invariants = [str(x).strip() for x in (pf.get("structural_invariants") or []) if str(x).strip()]
    mat_rules = [str(x).strip() for x in (pf.get("opaque_or_material_rules") or []) if str(x).strip()]

    text_free_fields: list[tuple[str, str]] = [
        ("scene_prompt", scene_desc),
        *[("reference_policy.borrow", x) for x in borrow_items],
        *[("reference_policy.forbid", x) for x in forbid_items],
        *[("structural_invariants", x) for x in invariants],
        *[("opaque_or_material_rules", x) for x in mat_rules],
    ]
    for copy_line in locked_copy:
        if not copy_line:
            continue
        norm_line = _norm_copy_check(copy_line)
        for field_name, field_val in text_free_fields:
            norm_val = _norm_copy_check(field_val)
            if copy_line in field_val or (len(norm_line) >= 3 and norm_line in norm_val):
                raise ValueError(
                    f"{field_name} for shot '{shot_id}' must not contain locked marketing copy '{copy_line}'; "
                    "all typography belongs exclusively in L4."
                )

    ws_arg = f"--workspace {shlex.quote(str(workspace))} " if workspace else "--workspace <ws> "
    negative_rules = [
        "NO text, NO typography, NO callout badges, NO watermarks, NO brand logos.",
        *forbid_items,
    ]
    return {
        "shot_id": shot_id,
        "shot_type": shot_type,
        "angle": angle,
        "is_synthesized_angle": synth_flag,
        "target_size": [width, height],
        "prompt_text_free": scene_desc,
        "structural_invariants": invariants,
        "opaque_or_material_rules": mat_rules,
        "borrow_only": borrow_items,
        "strict_forbid": negative_rules,
        "prompt_source_ids": list(card.get("prompt_source_ids") or []),
        "requires_explicit_hardware_bbox": synth_flag,
        "copy_isolated_to_l4": True,
        "next_command": f"studio register {ws_arg}--shot {shlex.quote(shot_id)} --file <generated_clean_plate.png>",
    }
