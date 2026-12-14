#!/usr/bin/env python3
"""
G5 — Workspace-Wide Overwrite Backup (into project 备份/) & Approved Final Lock Gate:
1) Checks BOTH per-shot locked_approved state AND workspace-wide locked_targets.json
   (using case-insensitive NFC-normalized path keys + inode matching on existing files)
   so no shot or export command can overwrite any locked final PNG or PSD path without
   explicit 'studio unlock --reason ...' or 'studio register --ps --reason ...'.
2) Archives existing target files byte-for-byte into <workspace>/备份/ and verifies
   SHA-256 integrity BEFORE modifying target paths.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from state import (
    EXIT_GATE_FAIL,
    EXIT_OK,
    atomic_copy_file,
    backup_dir,
    file_sha256,
    load_shot_state,
    load_workspace_locked_targets,
    normalize_path_key,
    save_workspace_locked_targets,
)


def _same_existing_inode(p1: Path, p2: Path) -> bool:
    try:
        if p1.exists() and p2.exists():
            s1, s2 = os.stat(p1), os.stat(p2)
            return s1.st_dev == s2.st_dev and s1.st_ino == s2.st_ino
    except OSError:
        pass
    return False


def check_g5_lock_only(
    workspace: Path,
    shot_id: str,
    target_paths: list[Path | str],
    allow_locked_override: bool = False,
) -> tuple[int, list[str]]:
    if allow_locked_override:
        return EXIT_OK, []

    st = load_shot_state(workspace, shot_id)
    if bool(st.get("locked_approved", False)):
        return (
            EXIT_GATE_FAIL,
            [
                f"G5 FINAL LOCK ACTIVE: shot '{shot_id}' is locked as approved final; "
                "run 'studio unlock --shot <id> --reason <why>' or 'studio register --ps' first."
            ],
        )

    ws_locks = load_workspace_locked_targets(workspace)
    norm_ws_locks: dict[str, tuple[str, Path]] = {
        normalize_path_key(k): (owner, Path(k)) for k, owner in ws_locks.items()
    }
    shot_lock_paths = [Path(p) for p in st.get("locked_targets", [])]
    shot_lock_keys = {normalize_path_key(p) for p in shot_lock_paths}

    for tp in target_paths:
        tp_path = Path(tp)
        tp_key = normalize_path_key(tp_path)
        if tp_key in shot_lock_keys or any(_same_existing_inode(tp_path, lp) for lp in shot_lock_paths):
            return EXIT_GATE_FAIL, [f"G5 TARGET PATH LOCKED: {tp_path.resolve()} is locked by shot '{shot_id}'"]
        if tp_key in norm_ws_locks:
            owner, _ = norm_ws_locks[tp_key]
            return EXIT_GATE_FAIL, [f"G5 WORKSPACE PATH LOCKED: {tp_path.resolve()} is locked as approved final by shot '{owner}'"]
        for _, (owner, locked_p) in norm_ws_locks.items():
            if _same_existing_inode(tp_path, locked_p):
                return EXIT_GATE_FAIL, [f"G5 WORKSPACE INODE LOCKED: {tp_path.resolve()} aliases locked final of shot '{owner}'"]

    return EXIT_OK, []


def archive_existing_targets_g5(
    workspace: Path,
    target_png_path: Path | str,
    target_psd_path: Path | str | None = None,
    extra_paths: list[Path | str] | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[int, list[str], dict[str, str]]:
    bdir = backup_dir(workspace, config)
    backups: dict[str, str] = {}

    def _backup_one(src_raw: Path | str, key_label: str) -> tuple[bool, str | None]:
        p = Path(src_raw).resolve()
        if not p.is_file():
            return True, None
        orig_h = file_sha256(p)
        ext = p.suffix or ".bin"
        stem = p.stem[:48]
        dst = bdir / f"{stem}_{orig_h[:12]}{ext}"
        if not dst.is_file():
            atomic_copy_file(p, dst)
        if not dst.is_file() or file_sha256(dst) != orig_h:
            return False, f"G5 BACKUP VERIFICATION FAILED for {p} -> {dst}"
        backups[key_label] = str(dst)
        return True, None

    ok_png, err_png = _backup_one(target_png_path, "png_backup")
    if not ok_png and err_png:
        return EXIT_GATE_FAIL, [err_png], backups

    if target_psd_path is not None:
        ok_psd, err_psd = _backup_one(target_psd_path, "psd_backup")
        if not ok_psd and err_psd:
            return EXIT_GATE_FAIL, [err_psd], backups

    for idx, ep in enumerate(extra_paths or []):
        ok_ex, err_ex = _backup_one(ep, f"extra_backup_{idx}")
        if not ok_ex and err_ex:
            return EXIT_GATE_FAIL, [err_ex], backups

    return EXIT_OK, [], backups


def lock_approved_targets_g5(workspace: Path, shot_id: str, paths: list[Path | str]) -> None:
    ws_locks = load_workspace_locked_targets(workspace)
    for p in paths:
        ws_locks[str(Path(p).resolve())] = shot_id
    save_workspace_locked_targets(workspace, ws_locks)


def unlock_approved_targets_g5(workspace: Path, shot_id: str) -> None:
    ws_locks = load_workspace_locked_targets(workspace)
    cleaned = {k: v for k, v in ws_locks.items() if v != shot_id}
    save_workspace_locked_targets(workspace, cleaned)
