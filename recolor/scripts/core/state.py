#!/usr/bin/env python3
"""
Workspace state machine, persistent job.yaml, scene-bound locks.json,
cross-engine 2-round stop-loss tracker, atomic backup, and PSD overwrite guard.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

EXIT_OK = 0
EXIT_GATE_BLOCK = 1
EXIT_INVALID_INPUT = 2
EXIT_HOLD = 3

SKILL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = SKILL_ROOT / "config.yaml"
DEFAULT_ROUTE_MATRIX_PATH = SKILL_ROOT / "references" / "route-matrix.yaml"
VENDOR_LOCK_PATH = SKILL_ROOT / "scripts" / "vendor" / "VENDOR_LOCK.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def decode_rgba(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


def decode_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode=mode).save(path, format="PNG")


class RecolorWorkspace:
    """Manages .recolor/ state, persistent job.yaml, masks/, locks.json, backups, drafts, and PS handoffs."""

    def __init__(self, root: Path, cfg: dict[str, Any] | None = None):
        self.root = Path(root).resolve()
        self.cfg = cfg or load_config()
        archive = self.cfg.get("archive", {})
        self.meta_dir = self.root / ".recolor"
        self.shots_dir = self.meta_dir / "shots"
        self.backup_dir = self.root / archive.get("backup_dir_name", "备份")
        self.draft_dir = self.root / archive.get("draft_dir_name", "草稿")
        self.proof_dir = self.root / archive.get("proof_dir_name", "清样与质检")
        self.handoff_dir = self.root / archive.get("handoff_dir_name", "PS交接")
        self.state_path = self.meta_dir / "state.json"
        self.locks_path = self.meta_dir / "locks.json"

    def ensure_dirs(self) -> None:
        for d in (
            self.meta_dir,
            self.shots_dir,
            self.backup_dir,
            self.draft_dir,
            self.proof_dir,
            self.handoff_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        if not self.state_path.exists():
            self._write_json(
                self.state_path,
                {
                    "version": self.cfg.get("version", "2.0.0"),
                    "created_at": utc_now(),
                    "shots": {},
                    "exported_psds": {},
                },
            )
        if not self.locks_path.exists():
            self._write_json(self.locks_path, {"version": self.cfg.get("version", "2.0.0"), "approvals": []})

    def _read_json(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_json(self, path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def load_state(self) -> dict[str, Any]:
        self.ensure_dirs()
        return self._read_json(self.state_path)

    def save_state(self, state: dict[str, Any]) -> None:
        self._write_json(self.state_path, state)

    def load_locks(self) -> dict[str, Any]:
        self.ensure_dirs()
        return self._read_json(self.locks_path)

    def save_locks(self, locks: dict[str, Any]) -> None:
        self._write_json(self.locks_path, locks)

    def shot_dir(self, shot_id: str) -> Path:
        d = self.shots_dir / shot_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "masks").mkdir(parents=True, exist_ok=True)
        (d / "rounds").mkdir(parents=True, exist_ok=True)
        return d

    def job_path(self, shot_id: str) -> Path:
        return self.shot_dir(shot_id) / "job.yaml"

    def save_job(self, shot_id: str, job: dict[str, Any]) -> Path:
        p = self.job_path(shot_id)
        p.write_text(yaml.safe_dump(job, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return p

    def load_job(self, shot_id: str) -> dict[str, Any]:
        p = self.job_path(shot_id)
        if not p.exists():
            raise FileNotFoundError(f"job.yaml not found for shot '{shot_id}': {p}")
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    def register_shot(
        self,
        shot_id: str,
        orig_path: Path,
        ref_path: Path,
        target_color: str,
        material: str = "solid_tpu",
        occlusion: str = "none",
        view: str = "front_back",
        continue_from: Path | None = None,
        customer_filename: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_dirs()
        orig_p = Path(orig_path).resolve()
        ref_p = Path(ref_path).resolve()
        if not orig_p.exists():
            raise FileNotFoundError(f"Original image not found: {orig_p}")
        if not ref_p.exists():
            raise FileNotFoundError(f"Reference image not found: {ref_p}")

        base_p = Path(continue_from).resolve() if continue_from else orig_p
        if not base_p.exists():
            raise FileNotFoundError(f"continue_from image not found: {base_p}")

        with Image.open(orig_p) as im:
            w, h = im.size

        state = self.load_state()
        existing = state["shots"].get(shot_id)
        if customer_filename:
            if Path(customer_filename).name != customer_filename or customer_filename in {".", ".."}:
                raise ValueError(f"Invalid customer_filename (must be a single filename without path): {customer_filename}")
        locked_name = (existing or {}).get("customer_filename") or customer_filename or orig_p.name

        sd = self.shot_dir(shot_id)
        prev_job = self.load_job(shot_id) if self.job_path(shot_id).exists() else {}
        orig_sha = file_sha256(orig_p)
        base_sha = file_sha256(base_p)
        ref_sha = file_sha256(ref_p)
        new_scene = {"material": material, "occlusion": occlusion, "view": view}
        context_changed = bool(
            existing
            and (
                existing.get("target_color") != target_color
                or existing.get("ref_sha256") != ref_sha
                or existing.get("orig_sha256") != orig_sha
                or existing.get("base_sha256") != base_sha
                or existing.get("scene") != new_scene
            )
        )

        job = {
            "shot_id": shot_id,
            "customer_filename": locked_name,
            "orig_path": str(orig_p),
            "orig_sha256": orig_sha,
            "base_path": str(base_p),
            "base_sha256": base_sha,
            "ref_path": str(ref_p),
            "ref_sha256": ref_sha,
            "size": [w, h],
            "target_color": target_color,
            "scene": new_scene,
            "assets": prev_job.get("assets", {}) if not context_changed else {},
            "engine_params": prev_job.get("engine_params", {}) if not context_changed else {},
            "instances": prev_job.get("instances")
            or [
                {
                    "id": "product_main",
                    "material": material,
                    "hull_polys": [],
                    "interior_polys": [],
                    "reflection_polys": [],
                    "exclude_boxes": [],
                    "text_polys": [],
                    "src_sample_pts": {},
                    "ref_sample_pts": {},
                }
            ],
            "masks": {
                "product": str(sd / "masks" / "mask_product.png"),
                "backplate": str(sd / "masks" / "mask_backplate.png"),
                "text": str(sd / "masks" / "mask_text.png"),
                "avoid": str(sd / "masks" / "mask_avoid.png"),
            },
            "route": None,
            "updated_at": utc_now(),
        }
        self.save_job(shot_id, job)

        if existing and not context_changed:
            shot_rec = existing
        else:
            # New shot OR changed color/scene/orig/base: reuse persistent masks, invalidate candidate/rounds/verify
            shot_rec = {
                "shot_id": shot_id,
                "customer_filename": locked_name,
                "orig_sha256": job["orig_sha256"],
                "effective_rounds": {},  # issue_key -> failed round count (cross-engine cumulative within same task)
                "transient_errors": 0,
                "history": (existing or {}).get("history", []),
                "latest_candidate": None,
                "latest_candidate_sha256": None,
                "latest_verify": None,
                "latest_is_draft": False,
                "status": "INIT",
            }
        shot_rec["target_color"] = target_color
        shot_rec["scene"] = job["scene"]
        shot_rec["base_path"] = str(base_p)
        shot_rec["base_sha256"] = job["base_sha256"]
        shot_rec["ref_path"] = str(ref_p)
        shot_rec["ref_sha256"] = ref_sha
        state["shots"][shot_id] = shot_rec
        self.save_state(state)
        return job

    def backup_if_exists(self, target_path: Path, tag: str = "") -> Path | None:
        if not target_path.exists():
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{tag}" if tag else ""
        dest = self.backup_dir / f"{target_path.stem}_{ts}{suffix}{target_path.suffix}"
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_path, dest)
        return dest

    def record_round(
        self,
        shot_id: str,
        issue_key: str,
        engine_id: str,
        out_path: Path,
        is_draft: bool,
        passed: bool,
        transient_error: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        """
        Records a render/fix round.
        CRITICAL RULE: effective_rounds is cumulative ACROSS engines for the same (shot_id, issue_key).
        Switching engines does NOT reset the failure counter. Transient network errors do NOT count.
        """
        state = self.load_state()
        rec = state["shots"].get(shot_id)
        if not rec:
            raise KeyError(f"Shot '{shot_id}' not registered in workspace.")

        max_rounds = int(self.cfg.get("gates", {}).get("max_effective_rounds_per_issue", 2))
        if transient_error:
            rec["transient_errors"] = int(rec.get("transient_errors", 0)) + 1
            rec["status"] = "HOLD_TRANSIENT"
            rec["history"].append(
                {
                    "at": utc_now(),
                    "issue_key": issue_key,
                    "engine_id": engine_id,
                    "transient_error": True,
                    "note": note,
                }
            )
            self.save_state(state)
            return {"count": rec["effective_rounds"].get(issue_key, 0), "stop_loss": False, "max_rounds": max_rounds}

        cand_sha = file_sha256(out_path) if out_path.exists() else None
        # Only failed rounds increment the cross-engine stop-loss failure counter
        cur = int(rec["effective_rounds"].get(issue_key, 0))
        if not passed and not is_draft:
            cur += 1
            rec["effective_rounds"][issue_key] = cur

        rec["latest_candidate"] = str(out_path.resolve()) if out_path.exists() else None
        rec["latest_candidate_sha256"] = cand_sha
        rec["latest_engine"] = engine_id
        rec["latest_is_draft"] = bool(is_draft)
        rec["latest_verify"] = {
            "candidate_sha256": cand_sha,
            "passed": bool(passed),
            "scene_signature": self.scene_signature(rec.get("scene", {})),
            "target_color": rec.get("target_color"),
            "engine_id": engine_id,
            "at": utc_now(),
        }

        stop_loss = (not passed) and (not is_draft) and (cur >= max_rounds)
        if is_draft:
            rec["status"] = "DRAFT_ONLY"
        elif passed:
            rec["status"] = "CANDIDATE_READY"
        elif stop_loss:
            rec["status"] = "HOLD_STOP_LOSS"
        else:
            rec["status"] = "NEEDS_FIX"

        rec["history"].append(
            {
                "at": utc_now(),
                "issue_key": issue_key,
                "failed_rounds": cur,
                "engine_id": engine_id,
                "is_draft": bool(is_draft),
                "passed": bool(passed),
                "out_path": str(out_path),
                "note": note,
            }
        )
        self.save_state(state)
        return {"count": cur, "stop_loss": stop_loss, "max_rounds": max_rounds}

    def record_verify_result(self, shot_id: str, candidate_path: Path, passed: bool) -> None:
        state = self.load_state()
        rec = state["shots"].get(shot_id)
        if not rec:
            return
        sha = file_sha256(candidate_path) if candidate_path.exists() else None
        rec["latest_verify"] = {
            "candidate_sha256": sha,
            "passed": bool(passed),
            "scene_signature": self.scene_signature(rec.get("scene", {})),
            "target_color": rec.get("target_color"),
            "engine_id": rec.get("latest_engine"),
            "at": utc_now(),
        }
        if not rec.get("latest_is_draft"):
            if passed and rec.get("status") not in {"APPROVED", "HOLD_STOP_LOSS"}:
                rec["status"] = "CANDIDATE_READY"
            elif not passed and rec.get("status") != "HOLD_STOP_LOSS":
                rec["status"] = "NEEDS_FIX"
        self.save_state(state)

    def validate_candidate_for_release(self, shot_id: str, action: str = "release") -> tuple[dict[str, Any], Path, str]:
        """
        Ensures candidate is non-draft, not in stop-loss/failed state, exists on disk,
        and its current SHA-256 matches a PASS verification record.
        """
        state = self.load_state()
        rec = state["shots"].get(shot_id)
        if not rec:
            raise KeyError(f"Shot '{shot_id}' not registered.")
        if rec.get("latest_is_draft"):
            raise PermissionError(f"GATE_BLOCK: Draft candidate for '{shot_id}' cannot be used for {action}.")
        if rec.get("status") in {"HOLD_STOP_LOSS", "NEEDS_FIX", "HOLD_TRANSIENT"}:
            raise PermissionError(
                f"GATE_BLOCK: Shot '{shot_id}' is in status '{rec.get('status')}' and cannot proceed to {action}."
            )
        cand = rec.get("latest_candidate")
        if not cand or not Path(cand).exists():
            raise FileNotFoundError(f"No rendered candidate found for '{shot_id}'.")
        cand_p = Path(cand)
        actual_sha = file_sha256(cand_p)
        ver = rec.get("latest_verify") or {}
        if not ver.get("passed"):
            raise PermissionError(f"GATE_BLOCK: Latest verification did not PASS for '{shot_id}'; refusing {action}.")
        if ver.get("candidate_sha256") != actual_sha or rec.get("latest_candidate_sha256") != actual_sha:
            raise PermissionError(
                f"GATE_BLOCK: Candidate file for '{shot_id}' was modified or replaced after verification; re-run verify."
            )

        # Re-check current job.yaml scene context & route admission so stale candidates cannot bypass updated scene
        if self.job_path(shot_id).exists():
            job = self.load_job(shot_id)
            cur_sig = self.scene_signature(job.get("scene", {}))
            if ver.get("scene_signature") and ver.get("scene_signature") != cur_sig:
                raise PermissionError(
                    f"GATE_BLOCK: Shot '{shot_id}' scene changed after verification ({ver.get('scene_signature')} != {cur_sig})."
                )
            if ver.get("target_color") and ver.get("target_color") != job.get("target_color"):
                raise PermissionError(
                    f"GATE_BLOCK: Shot '{shot_id}' target_color changed after verification."
                )
            from core.router import triage_route

            scene = job.get("scene", {})
            dec = triage_route(
                material=scene.get("material", ""),
                occlusion=scene.get("occlusion", ""),
                view=scene.get("view", ""),
                experimental=False,
                force_engine=ver.get("engine_id") or rec.get("latest_engine"),
            )
            if dec.exit_code != EXIT_OK or dec.status != "verified":
                raise PermissionError(
                    f"GATE_BLOCK: Current scene/engine for '{shot_id}' is not verified for {action}: {dec.reason}"
                )
        return rec, cand_p, actual_sha

    def check_stop_loss_before_run(self, shot_id: str, issue_key: str) -> tuple[bool, int, int]:
        state = self.load_state()
        rec = state["shots"].get(shot_id)
        if not rec:
            return False, 0, 2
        cur = int(rec.get("effective_rounds", {}).get(issue_key, 0))
        max_rounds = int(self.cfg.get("gates", {}).get("max_effective_rounds_per_issue", 2))
        return cur >= max_rounds, cur, max_rounds

    @staticmethod
    def scene_signature(scene: dict[str, Any]) -> str:
        return f"{scene.get('material', '')}|{scene.get('occlusion', '')}|{scene.get('view', '')}"

    def approve_pilot(
        self,
        shot_id: str,
        engine_id: str,
        engine_version: str = "2.0.0",
        note: str = "",
    ) -> dict[str, Any]:
        """
        Locks pilot approval bound to:
        pilot_sha256 + target_color + engine_id + engine_version + scene_signature.
        Hard-blocks draft candidates.
        """
        rec, cand_p, cand_sha = self.validate_candidate_for_release(shot_id, action="approve")
        state = self.load_state()
        rec = state["shots"][shot_id]
        sig = self.scene_signature(rec.get("scene", {}))
        entry = {
            "approved_at": utc_now(),
            "shot_id": shot_id,
            "pilot_path": str(cand_p),
            "pilot_sha256": cand_sha,
            "target_color": rec.get("target_color"),
            "engine_id": engine_id,
            "engine_version": engine_version,
            "scene_signature": sig,
            "note": note,
        }
        locks = self.load_locks()
        locks.setdefault("approvals", []).append(entry)
        self.save_locks(locks)

        rec["status"] = "APPROVED"
        rec["approved_sha256"] = cand_sha
        self.save_state(state)
        return entry

    def find_matching_approval(self, target_color: str, engine_id: str, scene: dict[str, Any]) -> dict[str, Any] | None:
        locks = self.load_locks()
        sig = self.scene_signature(scene)
        for ap in reversed(locks.get("approvals", [])):
            if (
                ap.get("target_color") == target_color
                and ap.get("engine_id") == engine_id
                and ap.get("scene_signature") == sig
            ):
                return ap
        return None

    def guard_external_psd_overwrite(self, dest_psd: Path) -> None:
        """
        Hard-blocks overwriting an existing PSD that was NOT generated by this workspace
        or has been modified by a human after export.
        """
        dest_p = Path(dest_psd).resolve()
        if not dest_p.exists():
            return
        state = self.load_state()
        tracked = state.get("exported_psds", {}).get(str(dest_p))
        if not tracked:
            raise PermissionError(
                f"GATE_BLOCK: Refusing to overwrite existing external/user PSD: {dest_p}. "
                "Use a separate subdirectory (e.g. --psd-subdir recolor_psd) or new filename."
            )
        cur_sha = file_sha256(dest_p)
        if cur_sha != tracked.get("sha256"):
            raise PermissionError(
                f"GATE_BLOCK: Target PSD was modified externally after last export: {dest_p}. "
                "Refusing to overwrite human edits."
            )

    def record_exported_psd(self, dest_psd: Path) -> None:
        dest_p = Path(dest_psd).resolve()
        state = self.load_state()
        state.setdefault("exported_psds", {})[str(dest_p)] = {
            "sha256": file_sha256(dest_p),
            "exported_at": utc_now(),
        }
        self.save_state(state)
