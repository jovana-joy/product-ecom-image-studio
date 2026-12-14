#!/usr/bin/env python3
"""
G1 — Generation Quota & Intake Completeness Gate:
1) Brief required product facts, per-shot 4 similarity columns (keep/replace/adapt/immutable),
   and non-empty reference_policy (borrow/forbid) -> missing any returns exit code 2.
2) Before master locks.json is approved, cumulative registered image generation count
   across the workspace must be <= g1_pre_master_max_gen (default 1). Transient 503/timeout
   without image output is NOT counted; registering a 2nd pre-master candidate returns exit code 1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from state import EXIT_BAD_INPUT, EXIT_GATE_FAIL, EXIT_OK, load_locks, studio_dir, read_json

REQUIRED_FACT_KEYS = ("product_category", "colorways", "structural_invariants", "opaque_or_material_rules")
SIMILARITY_FOUR_COLS = ("keep", "replace", "adapt", "immutable")


def check_brief_completeness(brief: dict[str, Any]) -> tuple[int, list[str]]:
    errors: list[str] = []
    if not isinstance(brief, dict):
        return EXIT_BAD_INPUT, ["brief root must be a mapping"]

    facts = brief.get("product_facts")
    if not isinstance(facts, dict):
        errors.append("missing 'product_facts' section")
    else:
        for k in REQUIRED_FACT_KEYS:
            val = facts.get(k)
            if val is None or (isinstance(val, (str, list, dict)) and len(val) == 0):
                errors.append(f"product_facts.{k} is required and cannot be empty")

    shots = brief.get("shots")
    if not isinstance(shots, list) or len(shots) == 0:
        errors.append("brief.shots must be a non-empty list")
    else:
        for idx, sh in enumerate(shots):
            sid = sh.get("shot_id", f"index_{idx}") if isinstance(sh, dict) else f"index_{idx}"
            if not isinstance(sh, dict):
                errors.append(f"shot[{sid}] must be a mapping")
                continue
            sim = sh.get("similarity_plan")
            if not isinstance(sim, dict):
                errors.append(f"shot[{sid}] missing 'similarity_plan' 4-column specification")
            else:
                for col in SIMILARITY_FOUR_COLS:
                    cval = sim.get(col)
                    if cval is None or (isinstance(cval, (str, list)) and len(str(cval).strip() if isinstance(cval, str) else cval) == 0):
                        errors.append(f"shot[{sid}].similarity_plan.{col} cannot be empty")

            ref_pol = sh.get("reference_policy")
            if not isinstance(ref_pol, dict):
                errors.append(f"shot[{sid}] missing 'reference_policy'")
            else:
                for rk in ("borrow", "forbid"):
                    rval = ref_pol.get(rk)
                    if not isinstance(rval, list) or len([x for x in rval if str(x).strip()]) == 0:
                        errors.append(f"shot[{sid}].reference_policy.{rk} must be a non-empty list")

    return (EXIT_BAD_INPUT if errors else EXIT_OK), errors


def total_workspace_gen_count(workspace: Path) -> int:
    shots_root = studio_dir(workspace) / "shots"
    if not shots_root.is_dir():
        return 0
    total = 0
    for st_file in sorted(shots_root.glob("*/state.json")):
        st = read_json(st_file, default={})
        total += int(st.get("gen_count", 0))
    return total


def check_pre_master_quota(
    workspace: Path,
    max_pre_master_gen: int = 1,
    attempting_new_register: bool = False,
) -> tuple[int, list[str]]:
    locks = load_locks(workspace)
    master_approved = bool(locks and locks.get("approved") is True and locks.get("master_rgba_sha256"))
    if master_approved:
        return EXIT_OK, []

    current_total = total_workspace_gen_count(workspace)
    projected = current_total + (1 if attempting_new_register else 0)
    if projected > int(max_pre_master_gen):
        return (
            EXIT_GATE_FAIL,
            [
                f"G1 QUOTA BLOCKED: master locks.json is not approved yet; "
                f"projected gen_count={projected} exceeds pre-master limit {max_pre_master_gen}."
            ],
        )
    return EXIT_OK, []
