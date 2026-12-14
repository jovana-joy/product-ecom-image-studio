#!/usr/bin/env python3
"""
Declarative triage router backed by references/route-matrix.yaml.
Enforces:
- Verified vs Draft vs Unsupported engine status
- Hard-block on banned actions (BAN-01..BAN-05)
- Explicit --experimental required for draft routes (never auto-selected)
- Immediate HOLD (exit 3) for unsupported materials such as specular/mirror metal
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.state import DEFAULT_ROUTE_MATRIX_PATH, EXIT_GATE_BLOCK, EXIT_HOLD, EXIT_OK


@dataclass
class RouteDecision:
    exit_code: int
    engine_id: str | None
    module: str | None
    status: str  # verified | draft | unsupported | blocked
    title: str
    evidence: str
    reason: str
    requires_ai_candidate: bool = False
    requires_real_texture: bool = False
    texture_replacement: bool = False
    calibrated_gates: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "engine_id": self.engine_id,
            "module": self.module,
            "status": self.status,
            "title": self.title,
            "evidence": self.evidence,
            "reason": self.reason,
            "requires_ai_candidate": self.requires_ai_candidate,
            "requires_real_texture": self.requires_real_texture,
            "texture_replacement": self.texture_replacement,
            "calibrated_gates": list(self.calibrated_gates),
            "constraints": list(self.constraints),
        }


def load_route_matrix(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_ROUTE_MATRIX_PATH
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def check_banned_plan(plan_flags: dict[str, Any], matrix: dict[str, Any] | None = None) -> list[str]:
    """
    Checks explicit plan flags against hard-banned patterns (BAN-01..BAN-05).
    Returns list of violation messages (empty = clean).
    """
    m = matrix or load_route_matrix()
    ban_map = {b["name"]: b for b in m.get("banned_actions", [])}
    violations: list[str] = []
    for key, ban in ban_map.items():
        if plan_flags.get(key):
            violations.append(f"[{ban['id']}] {ban['description']}")
    return violations


def triage_route(
    material: str,
    occlusion: str,
    view: str,
    experimental: bool = False,
    force_engine: str | None = None,
    plan_flags: dict[str, Any] | None = None,
    matrix_path: Path | None = None,
) -> RouteDecision:
    matrix = load_route_matrix(matrix_path)

    if plan_flags:
        violations = check_banned_plan(plan_flags, matrix)
        if violations:
            return RouteDecision(
                exit_code=EXIT_GATE_BLOCK,
                engine_id=None,
                module=None,
                status="blocked",
                title="触发已证伪禁区",
                evidence="route-matrix.yaml banned_actions",
                reason="; ".join(violations),
            )

    routes = matrix.get("routes", [])

    def _matches_scene(route_item: dict[str, Any]) -> bool:
        cond = route_item.get("match", {})
        return (
            material in cond.get("materials", [])
            and occlusion in cond.get("occlusions", [])
            and view in cond.get("views", [])
        )

    # 1. Always determine the natural scene match first so --engine can NEVER bypass unsupported/draft boundaries.
    natural_match = next((r for r in routes if _matches_scene(r)), None)
    if natural_match is not None and natural_match.get("status") == "unsupported":
        return RouteDecision(
            exit_code=EXIT_HOLD,
            engine_id=natural_match.get("id"),
            module=None,
            status="unsupported",
            title=natural_match.get("title", ""),
            evidence=natural_match.get("evidence", ""),
            reason=(
                f"当前组合属于不支持自动换色范围：{natural_match.get('evidence', '')}。"
                "严禁通过 --engine 强制绕过，请直接导出 RLE PSD 交 PS 收口。"
            ),
            constraints=tuple(natural_match.get("constraints", [])),
        )

    matched = natural_match
    if force_engine:
        forced = next((r for r in routes if r.get("id") == force_engine), None)
        if forced is None:
            return RouteDecision(
                exit_code=EXIT_GATE_BLOCK,
                engine_id=None,
                module=None,
                status="blocked",
                title="未知引擎编号",
                evidence="route-matrix.yaml",
                reason=f"Engine '{force_engine}' is not declared in route-matrix.yaml.",
            )
        if not _matches_scene(forced):
            return RouteDecision(
                exit_code=EXIT_GATE_BLOCK,
                engine_id=forced.get("id"),
                module=None,
                status="blocked",
                title="强制引擎违反准入条件",
                evidence="route-matrix.yaml",
                reason=(
                    f"GATE_BLOCK: 强制指定的引擎 {force_engine} 不适用于当前场景 "
                    f"(material={material}, occlusion={occlusion}, view={view})，严禁绕过准入边界。"
                ),
            )
        matched = forced

    if matched is None:
        return RouteDecision(
            exit_code=EXIT_HOLD,
            engine_id=None,
            module=None,
            status="unsupported",
            title="未覆盖材质/遮挡/视角组合",
            evidence="route-matrix.yaml",
            reason=(
                f"组合 (material={material}, occlusion={occlusion}, view={view}) "
                "不在已验证路线中，请导出 5 层 RLE PSD 交 Photoshop 人工收口。"
            ),
        )

    st = matched.get("status", "unsupported")
    if st == "unsupported":
        return RouteDecision(
            exit_code=EXIT_HOLD,
            engine_id=matched.get("id"),
            module=None,
            status="unsupported",
            title=matched.get("title", ""),
            evidence=matched.get("evidence", ""),
            reason=f"当前组合属于不支持自动换色范围：{matched.get('evidence', '')}。请直接导出 RLE PSD 交 PS 收口。",
            constraints=tuple(matched.get("constraints", [])),
        )

    if st == "draft" and not experimental:
        return RouteDecision(
            exit_code=EXIT_HOLD,
            engine_id=matched.get("id"),
            module=matched.get("module"),
            status="draft",
            title=matched.get("title", ""),
            evidence=matched.get("evidence", ""),
            reason=(
                f"匹配到待验证路线 {matched.get('id')}（draft），默认严禁自动启用或批量运行。"
                "如需单张试验请显式传入 --experimental（产物仅入 草稿/，禁止签核导出）；"
                "若赶交付请直接执行 handoff-psd 导出 5 层 RLE PSD 交 PS 收口。"
            ),
            requires_ai_candidate=bool(matched.get("requires_ai_candidate", False)),
            requires_real_texture=bool(matched.get("requires_real_texture", False)),
            texture_replacement=bool(matched.get("texture_replacement", False)),
            calibrated_gates=tuple(matched.get("calibrated_gates", [])),
            constraints=tuple(matched.get("constraints", [])),
        )

    return RouteDecision(
        exit_code=EXIT_OK,
        engine_id=matched.get("id"),
        module=matched.get("module"),
        status=st,
        title=matched.get("title", ""),
        evidence=matched.get("evidence", ""),
        reason="分诊通过" if st == "verified" else "已显式开启 --experimental 运行 draft 试验路线（产物仅入 草稿/）",
        requires_ai_candidate=bool(matched.get("requires_ai_candidate", False)),
        requires_real_texture=bool(matched.get("requires_real_texture", False)),
        texture_replacement=bool(matched.get("texture_replacement", False)),
        calibrated_gates=tuple(matched.get("calibrated_gates", [])),
        constraints=tuple(matched.get("constraints", [])),
    )
