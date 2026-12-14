#!/usr/bin/env python3
"""
G7 — Transient API Failure Circuit-Breaker & Idempotent Resume Gate:
- On transient 503, 429, or timeout, atomically writes .studio/checkpoint.json.
- Allows at most g7_max_retries (default 1) retry.
- On 2nd consecutive transient failure, sets status='suspended' and exits with code 3 (HOLD)
  WITHOUT incrementing gen_count and WITHOUT silently switching models.
- 'studio resume' continues idempotently from .studio/checkpoint.json once service recovers.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable

from state import EXIT_GATE_FAIL, EXIT_HOLD, EXIT_OK, append_ledger_event, atomic_write_json, read_json, studio_dir, utc_now_iso

TRANSIENT_CODES = {"503", "429", "timeout", "SERVICE_UNAVAILABLE", "RATE_LIMITED", "TIMEOUT"}


class TransientApiError(RuntimeError):
    def __init__(self, code: str, message: str = ""):
        super().__init__(message or f"Transient error: {code}")
        self.code = str(code)


def checkpoint_path(workspace: Path) -> Path:
    return studio_dir(workspace) / "checkpoint.json"


def record_transient_failure(
    workspace: Path,
    operation: str,
    shot_id: str,
    error_code: str,
    payload: dict[str, Any],
    max_retries: int = 1,
    attempt_id_override: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    Record a transient API/generation failure without incrementing gen_count.
    Returns (exit_code, checkpoint_dict). When consecutive_failures > max_retries,
    suspends with EXIT_HOLD (3).
    """
    cp_file = checkpoint_path(workspace)
    existing = read_json(cp_file, default=None)
    if (
        existing
        and existing.get("status") in {"retrying", "suspended"}
        and existing.get("shot_id") == shot_id
        and existing.get("operation") == operation
    ):
        failures = int(existing.get("consecutive_failures", 0)) + 1
        attempt_id = str(attempt_id_override or existing.get("attempt_id") or uuid.uuid4().hex)
    else:
        failures = 1
        attempt_id = str(attempt_id_override or uuid.uuid4().hex)

    suspended = failures > int(max_retries)
    status = "suspended" if suspended else "retrying"
    cp = {
        "attempt_id": attempt_id,
        "operation": operation,
        "shot_id": shot_id,
        "consecutive_failures": failures,
        "max_retries": int(max_retries),
        "last_error_code": str(error_code),
        "model_locked": payload.get("model", "host-default"),
        "model_switched": False,
        "gen_count_incremented": False,
        "status": status,
        "updated_at": utc_now_iso(),
        "payload": payload,
    }
    atomic_write_json(cp_file, cp)
    append_ledger_event(
        workspace,
        "g7_circuit_breaker",
        {
            "shot_id": shot_id,
            "operation": operation,
            "error_code": str(error_code),
            "consecutive_failures": failures,
            "status": status,
        },
    )
    return (EXIT_HOLD if suspended else EXIT_OK), cp


def run_with_g7_circuit_breaker(
    workspace: Path,
    operation: str,
    shot_id: str,
    payload: dict[str, Any],
    fn: Callable[[], dict[str, Any]],
    max_retries: int = 1,
    attempt_id: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """
    Execute fn() with at most max_retries automatic retries on TransientApiError.
    On 2nd consecutive failure (initial + 1 retry), writes suspended checkpoint and returns EXIT_HOLD (3).
    """
    total_allowed_attempts = int(max_retries) + 1
    cp_file = checkpoint_path(workspace)
    existing_cp = read_json(cp_file, default=None)
    reusable_id = (
        existing_cp.get("attempt_id")
        if (
            isinstance(existing_cp, dict)
            and existing_cp.get("shot_id") == shot_id
            and existing_cp.get("operation") == operation
            and existing_cp.get("status") in {"retrying", "suspended"}
        )
        else None
    )
    eff_attempt_id = str(attempt_id or reusable_id or uuid.uuid4().hex)

    for _ in range(total_allowed_attempts):
        try:
            result = fn()
            done_cp = {
                "attempt_id": eff_attempt_id,
                "operation": operation,
                "shot_id": shot_id,
                "consecutive_failures": 0,
                "max_retries": int(max_retries),
                "last_error_code": None,
                "model_locked": payload.get("model", "host-default"),
                "model_switched": False,
                "gen_count_incremented": bool(result.get("image_produced", False)),
                "status": "completed",
                "updated_at": utc_now_iso(),
                "payload": payload,
                "result": result,
            }
            atomic_write_json(cp_file, done_cp)
            append_ledger_event(
                workspace,
                "g7_completed",
                {"shot_id": shot_id, "operation": operation, "attempt_id": eff_attempt_id},
            )
            return EXIT_OK, done_cp
        except TransientApiError as exc:
            code, cp = record_transient_failure(
                workspace=workspace,
                operation=operation,
                shot_id=shot_id,
                error_code=exc.code,
                payload=payload,
                max_retries=max_retries,
                attempt_id_override=eff_attempt_id,
            )
            if code == EXIT_HOLD:
                return EXIT_HOLD, cp
        except Exception as exc:
            return EXIT_GATE_FAIL, {"error": str(exc)}

    return EXIT_HOLD, read_json(cp_file, default={})
