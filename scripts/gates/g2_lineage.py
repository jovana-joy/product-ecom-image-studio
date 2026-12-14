#!/usr/bin/env python3
"""
G2 — Source Asset Lineage & Contamination Gate:
1) Every hash in manifest.source_sha256s and manifest.prompt_source_sha256s must exist in
   registered .studio/sources.json.
2) Product raw sources must belong to manifest.colorway (unless manifest.colorway == 'MULTI'
   or source role is in SHARED_ROLES and colorway == 'SHARED').
3) Single-shot prompt_source_sha256s count must be <= g2_max_prompt_sources (default 5).
4) Exterior back/whole-product shots forbid 'liner' sources anywhere in source_sha256s or prompt_source_sha256s.
5) Non-'macro' shots strictly forbid 'macro_5x' in prompt_source_sha256s (preventing image-gen burlap artifacts;
   deterministic Python L3 usage in source_sha256s remains allowed).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from state import EXIT_GATE_FAIL, EXIT_OK, file_sha256, load_sources

SHARED_ROLES = {"device_ref", "layout_ref", "prop_ref"}
EXTERIOR_ANGLES = {
    "back_fronto",
    "side_left",
    "side_right",
    "bottom",
    "top",
    "oblique_left",
    "oblique_right",
    "handheld",
    "drop_action",
    "lifestyle_scene",
    "multi_unit_scene",
}


def check_g2_lineage(
    workspace: Path,
    manifest: dict[str, Any],
    max_prompt_sources: int = 5,
) -> tuple[int, list[str]]:
    errors: list[str] = []
    reg = load_sources(workspace).get("sources", {})
    by_hash: dict[str, dict[str, Any]] = {}
    for src_id, meta in reg.items():
        by_hash[meta["file_sha256"]] = {"source_id": src_id, **meta}
        if meta.get("rgba_sha256"):
            by_hash[meta["rgba_sha256"]] = {"source_id": src_id, **meta}

    shot_colorway = str(manifest.get("colorway", "")).strip()
    shot_type = str(manifest.get("shot_type", "white_bg")).strip()
    angle = str(manifest.get("angle", "back_fronto")).strip()

    all_hashes = list(manifest.get("source_sha256s", []))
    prompt_hashes = list(manifest.get("prompt_source_sha256s", []))

    if len(prompt_hashes) > int(max_prompt_sources):
        errors.append(
            f"G2 PROMPT SOURCE LIMIT EXCEEDED: {len(prompt_hashes)} sources > max {max_prompt_sources}"
        )

    live_hash_cache: dict[str, str | None] = {}

    for label, h_list in (("source_sha256s", all_hashes), ("prompt_source_sha256s", prompt_hashes)):
        for h in h_list:
            if h not in by_hash:
                errors.append(f"G2 UNREGISTERED SOURCE: hash {h[:16]}... in {label} not in sources.json")
                continue
            src = by_hash[h]
            src_id = str(src["source_id"])
            src_path_str = str(src.get("path", ""))
            src_path = Path(src_path_str) if src_path_str else None

            if src_id not in live_hash_cache:
                if src_path is None or not src_path.is_file():
                    live_hash_cache[src_id] = None
                else:
                    live_hash_cache[src_id] = file_sha256(src_path)

            live_sha = live_hash_cache[src_id]
            if live_sha is None:
                errors.append(f"G2 MISSING SOURCE FILE ON DISK: registered source '{src_id}' missing at '{src_path_str}'")
                continue
            if live_sha != src.get("file_sha256"):
                errors.append(
                    f"G2 SOURCE FILE TAMPERED AFTER REGISTRATION: source '{src_id}' disk hash {live_sha[:16]} != registered {str(src.get('file_sha256'))[:16]}"
                )
                continue

            role = str(src.get("role", ""))
            src_cw = str(src.get("colorway", ""))

            if role == "scene_plate":
                errors.append(
                    f"G2 GENERATED SCENE PLATE BYPASS FORBIDDEN: '{src_id}' cannot be used via raw sources.json; register via 'studio register --shot <id> --file' under G1 quota"
                )

            # Colorway cross-contamination check
            if shot_colorway != "MULTI":
                if src_cw == "SHARED" and role in SHARED_ROLES:
                    pass
                elif src_cw != shot_colorway:
                    errors.append(
                        f"G2 COLORWAY MISMATCH: source '{src['source_id']}' ({src_cw}) != shot colorway '{shot_colorway}'"
                    )

            # Interior liner banned on all shots EXCEPT cutaway with explicit boolean exterior_shot is False
            allow_cutaway_liner = (angle == "cutaway" and manifest.get("exterior_shot") is False)
            if role == "liner" and not allow_cutaway_liner:
                errors.append(
                    f"G2 LINER CONTAMINATION: interior liner source '{src['source_id']}' forbidden unless angle=='cutaway' with explicit exterior_shot=false"
                )

            # 5x macro banned from image-gen prompt list on non-macro shots
            if label == "prompt_source_sha256s" and role == "macro_5x" and shot_type != "macro":
                errors.append(
                    f"G2 MACRO IN IMAGE-GEN PROMPT: 5x macro source '{src['source_id']}' forbidden in "
                    f"prompt_source_sha256s for non-macro shot_type='{shot_type}'"
                )

    return (EXIT_GATE_FAIL if errors else EXIT_OK), errors
