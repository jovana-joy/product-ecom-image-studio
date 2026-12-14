#!/usr/bin/env python3
"""
Atomic JSON state, anti-truncation hash-chained JSONL ledger, canonical sRGB-normalized
8-bit RGBA pixel hashing, and script+font+renderer gate_config_sha256 lock management.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
import shutil
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageCms, ImageOps

EXIT_OK = 0
EXIT_GATE_FAIL = 1
EXIT_BAD_INPUT = 2
EXIT_HOLD = 3

SIGN_TYPES = ("v1_contour", "v2_hardware", "v3_slices", "no_watermark")
ALLOWED_PROCESS_SUBDIRS = ("01_AI生图底板", "02_轮次过程稿")
FORBIDDEN_PROCESS_SUBDIRS = ("03_局部蒙版与补丁", "04_放大质检对比图")
_SRGB_PROFILE = ImageCms.createProfile("sRGB")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_path_key(path: Path | str) -> str:
    """Case-insensitive NFC path key safe for macOS APFS/HFS+ and CloudStorage paths."""
    resolved = Path(path).resolve()
    return unicodedata.normalize("NFC", str(resolved)).lower()


def _normalize_pil_to_srgb_rgba(im: Image.Image, apply_exif: bool = True) -> Image.Image:
    if apply_exif:
        im = ImageOps.exif_transpose(im)
    icc_bytes = im.info.get("icc_profile")
    if icc_bytes:
        try:
            src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            desc = (ImageCms.getProfileDescription(src_prof) or "").strip().lower()
            if "srgb" not in desc:
                alpha_ch = im.getchannel("A") if "A" in im.getbands() else None
                if im.mode in ("CMYK", "L", "RGB"):
                    im_src = im
                elif im.mode == "LA":
                    im_src = im.convert("L")
                elif im.mode == "RGBA":
                    im_src = im.convert("RGB")
                else:
                    im_src = im.convert("RGB")
                im_rgb = ImageCms.profileToProfile(im_src, src_prof, _SRGB_PROFILE, outputMode="RGB")
                if alpha_ch is not None:
                    r, g, b = im_rgb.split()
                    return Image.merge("RGBA", (r, g, b, alpha_ch))
                return im_rgb.convert("RGBA")
        except Exception as exc:
            raise ValueError(f"Failed to convert embedded ICC color profile to sRGB: {exc}") from exc
    return im.convert("RGBA")


def decode_rgba(path_or_img: Path | str | Image.Image | np.ndarray, apply_exif: bool = True) -> np.ndarray:
    """Decode an image into canonical EXIF-oriented, sRGB-normalized 8-bit straight RGBA (H, W, 4) uint8."""
    if isinstance(path_or_img, np.ndarray):
        if path_or_img.dtype != np.uint8:
            arr = np.clip(np.rint(path_or_img), 0, 255).astype(np.uint8)
        else:
            arr = path_or_img
        if arr.ndim == 3 and arr.shape[2] == 4:
            return np.ascontiguousarray(arr)
        if arr.ndim == 3 and arr.shape[2] == 3:
            alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
            return np.ascontiguousarray(np.concatenate([arr, alpha], axis=2))
        raise ValueError(f"Unsupported array shape for RGBA decode: {arr.shape}")
    if isinstance(path_or_img, Image.Image):
        rgba = _normalize_pil_to_srgb_rgba(path_or_img, apply_exif=apply_exif)
    else:
        with Image.open(path_or_img) as raw_im:
            rgba = _normalize_pil_to_srgb_rgba(raw_im, apply_exif=apply_exif)
    return np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8))


def rgba_sha256(path_or_img: Path | str | Image.Image | np.ndarray, apply_exif: bool = True) -> str:
    """Hash canonical 8-bit RGBA pixel buffer (shape + raw uint8 bytes)."""
    arr = decode_rgba(path_or_img, apply_exif=apply_exif)
    h = hashlib.sha256()
    h.update(f"{arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def mask_sha256(mask_u8: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(mask_u8, dtype=np.uint8))
    h = hashlib.sha256()
    h.update(f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def save_rgba_png(path: Path | str, rgba_u8: np.ndarray) -> str:
    """Atomically write an 8-bit RGBA PNG without lossy optimization drift."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = decode_rgba(rgba_u8, apply_exif=False)
    im = Image.fromarray(arr, mode="RGBA")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        im.save(tmp_path, format="PNG", compress_level=6)
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, p)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return rgba_sha256(arr, apply_exif=False)


def atomic_copy_file(src: Path | str, dst: Path | str) -> None:
    """Atomically copy src to dst via same-directory temp file + fsync + os.replace."""
    s = Path(src)
    d = Path(dst)
    d.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{d.name}.", suffix=".tmp", dir=str(d.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(s, tmp_path)
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, d)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path | str, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, p)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def read_json(path: Path | str, default: Any = None) -> Any:
    p = Path(path)
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def load_yaml_or_json(path: Path | str) -> Any:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def load_studio_config(skill_root: Path, workspace: Path | None = None) -> dict[str, Any]:
    base_cfg_path = skill_root / "config.yaml"
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    if workspace is not None:
        ws_cfg = workspace / "config.override.yaml"
        if ws_cfg.is_file():
            override = yaml.safe_load(ws_cfg.read_text(encoding="utf-8")) or {}
            for k, v in override.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k] = {**cfg[k], **v}
                else:
                    cfg[k] = v
    return cfg


def resolve_font_spec(entry: str | dict[str, Any], skill_root: Path) -> tuple[Path, str | None]:
    if isinstance(entry, dict):
        rel = str(entry.get("path", "")).strip()
        exp_sha = str(entry.get("sha256", "")).strip() or None
    else:
        rel = str(entry).strip()
        exp_sha = None
    return (skill_root / rel).resolve(), exp_sha


def compute_gate_config_sha256(config: dict[str, Any], skill_root: Path) -> tuple[str, dict[str, Any]]:
    import resvg_py

    try:
        observed_pkg_ver = importlib.metadata.version("resvg-py")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ValueError("resvg-py package metadata not found; deterministic L4 requires installed resvg-py") from exc

    pinned_ver = str(config.get("renderer", {}).get("pinned_version", "")).strip()
    if pinned_ver and observed_pkg_ver != pinned_ver:
        raise ValueError(f"Pinned resvg-py version mismatch: observed {observed_pkg_ver} != pinned {pinned_ver}")

    fonts_cfg = config.get("renderer", {}).get("fonts", {})
    if not fonts_cfg:
        raise FileNotFoundError("No bundled fonts configured under renderer.fonts")

    font_hashes: dict[str, str] = {}
    for slot_key, raw_spec in sorted(fonts_cfg.items()):
        fp, expected_sha = resolve_font_spec(raw_spec, skill_root)
        if not fp.is_file():
            raise FileNotFoundError(f"Required bundled font '{slot_key}' missing at {fp}")
        actual_sha = file_sha256(fp)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"Bundled font '{slot_key}' SHA-256 mismatch: observed {actual_sha} != pinned {expected_sha}"
            )
        font_hashes[slot_key] = actual_sha

    script_hashes: dict[str, str] = {}
    scripts_dir = skill_root / "scripts"
    for py_file in sorted(scripts_dir.rglob("*.py"), key=lambda x: x.as_posix()):
        rel_k = py_file.relative_to(skill_root).as_posix()
        script_hashes[rel_k] = file_sha256(py_file)

    locked_material = {
        "spec": config.get("spec", {}),
        "archive": config.get("archive", {}),
        "gates": config.get("gates", {}),
        "renderer_engine": config.get("renderer", {}).get("engine", "resvg-py"),
        "renderer_pinned_version": pinned_ver,
        "resvg_py_observed_version": observed_pkg_ver,
        "resvg_core_observed_version": str(getattr(resvg_py, "__resvg_version__", observed_pkg_ver)),
        "font_sha256s": font_hashes,
        "script_sha256s": script_hashes,
    }
    digest = sha256_bytes(canonical_json_bytes(locked_material))
    return digest, locked_material


def studio_dir(workspace: Path) -> Path:
    d = workspace / ".studio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def backup_dir(workspace: Path, config: dict[str, Any] | None = None) -> Path:
    cfg_name = str((config or {}).get("archive", {}).get("backup_dir_name", "备份")).strip()
    if cfg_name and cfg_name != "备份":
        raise ValueError(f"E08 ARCHIVE DIR OVERRIDE FORBIDDEN: backup_dir_name must be '备份', got '{cfg_name}'")
    d = workspace / "备份"
    d.mkdir(parents=True, exist_ok=True)
    return d


def process_dir(workspace: Path, config: dict[str, Any] | None = None) -> Path:
    cfg_name = str((config or {}).get("archive", {}).get("process_dir_name", "过程图")).strip()
    if cfg_name and cfg_name != "过程图":
        raise ValueError(f"E08 ARCHIVE DIR OVERRIDE FORBIDDEN: process_dir_name must be '过程图', got '{cfg_name}'")
    d = workspace / "过程图"
    d.mkdir(parents=True, exist_ok=True)
    for sub in ALLOWED_PROCESS_SUBDIRS:
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


ALLOWED_PROCESS_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
FORBIDDEN_PROCESS_FILENAME_TAGS = ("蒙版", "补丁", "切片", "对比图", "_mask", "_patch", "_slice", "proof_v")


def _process_manifest_path(workspace: Path) -> Path:
    return workspace / ".studio" / "process_manifest.json"


def _validate_real_process_image_file(img_path: Path) -> list[str]:
    """Decode actual image pixels and reject corrupt/fake files or disguised binary {0, 255} mask dumps."""
    errs: list[str] = []
    try:
        with Image.open(img_path) as im:
            im.load()
            w, h = im.size
            if w <= 0 or h <= 0:
                return [f"E08 INVALID IMAGE DIMENSIONS: '{img_path.name}' has size {w}x{h}"]
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    except Exception as exc:
        return [f"E08 CORRUPT OR FAKE IMAGE IN PROCESS DIR: '{img_path.name}' failed pixel decode ({exc})"]

    rgb = rgba[:, :, :3]
    is_grayscale_eq = bool(np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 1], rgb[:, :, 2]))
    if is_grayscale_eq:
        uniq_vals = set(int(v) for v in np.unique(rgb[:, :, 0]))
        if uniq_vals.issubset({0, 255}):
            errs.append(
                f"E08 DISGUISED BINARY MASK DUMP IN PROCESS DIR: '{img_path.name}' contains only binary {{0, 255}} mask values"
            )
    return errs


def verify_clean_process_dir(workspace: Path, config: dict[str, Any] | None = None) -> list[str]:
    """
    Enforce E08 recursively on structure, decoded image content, and archive provenance:
    1) <workspace>/过程图/ may ONLY contain 01_AI生图底板 and 02_轮次过程稿 at top level.
    2) Inside 01_AI生图底板 and 02_轮次过程稿, nested subdirectories, symlinks, non-images,
       fake/corrupt image headers, disguised binary {0, 255} masks, abolished tags, and
       unregistered/tampered files outside .studio/process_manifest.json are strictly forbidden.
    """
    cfg_name = str((config or {}).get("archive", {}).get("process_dir_name", "过程图")).strip()
    if cfg_name and cfg_name != "过程图":
        return [f"E08 ARCHIVE DIR OVERRIDE FORBIDDEN: process_dir_name must be '过程图', got '{cfg_name}'"]
    cfg_bak = str((config or {}).get("archive", {}).get("backup_dir_name", "备份")).strip()
    if cfg_bak and cfg_bak != "备份":
        return [f"E08 ARCHIVE DIR OVERRIDE FORBIDDEN: backup_dir_name must be '备份', got '{cfg_bak}'"]
    pdir = workspace / "过程图"
    if not pdir.exists():
        return []
    if pdir.is_symlink() or not pdir.is_dir():
        return [f"E08 PROCESS DIR POLLUTION: '{pdir}' must be a real directory, not a file or symlink"]

    pm_path = _process_manifest_path(workspace)
    reg_files: dict[str, str] = {}
    if pm_path.is_file():
        pm_doc = read_json(pm_path) or {}
        reg_files = dict(pm_doc.get("files") or {})

    errs: list[str] = []
    allowed = set(ALLOWED_PROCESS_SUBDIRS)
    for child in sorted(pdir.iterdir()):
        if child.name == ".DS_Store":
            continue
        if child.is_symlink() or not child.is_dir() or child.name not in allowed:
            errs.append(
                f"E08 PROCESS DIR POLLUTION: '{child.name}' is forbidden inside '{pdir}'; "
                f"only {list(ALLOWED_PROCESS_SUBDIRS)} are permitted (03/04 patch & slice folders are abolished)"
            )
            continue
        for sub_entry in sorted(child.iterdir()):
            if sub_entry.name == ".DS_Store":
                continue
            rel_key = f"{child.name}/{sub_entry.name}"
            if sub_entry.is_symlink() or sub_entry.is_dir():
                errs.append(
                    f"E08 PROCESS SUBDIR POLLUTION: nested directory or symlink '{rel_key}' is forbidden inside '{pdir}'"
                )
                continue
            if sub_entry.suffix.lower() not in ALLOWED_PROCESS_IMAGE_EXTS:
                errs.append(
                    f"E08 PROCESS FILE POLLUTION: non-image file '{rel_key}' is forbidden inside '{pdir}'"
                )
                continue
            low_stem = sub_entry.stem.lower()
            tag_hit = False
            for bad_tag in FORBIDDEN_PROCESS_FILENAME_TAGS:
                if bad_tag in sub_entry.name or bad_tag in low_stem:
                    errs.append(
                        f"E08 PROCESS MASK/SLICE POLLUTION: '{rel_key}' contains abolished tag '{bad_tag}'"
                    )
                    tag_hit = True
                    break
            if tag_hit:
                continue
            content_errs = _validate_real_process_image_file(sub_entry)
            if content_errs:
                errs.extend(content_errs)
                continue
            exp_sha = reg_files.get(rel_key)
            if not exp_sha:
                errs.append(
                    f"E08 UNREGISTERED PROCESS FILE: '{rel_key}' was not archived via studio register/compose provenance"
                )
            elif file_sha256(sub_entry) != exp_sha:
                errs.append(
                    f"E08 TAMPERED PROCESS FILE: '{rel_key}' SHA-256 differs from studio process_manifest.json"
                )
    return errs


def _record_process_provenance(workspace: Path, rel_key: str, sha256_hex: str) -> None:
    pm_path = _process_manifest_path(workspace)
    doc = read_json(pm_path) if pm_path.is_file() else {"files": {}}
    if not isinstance(doc, dict):
        doc = {"files": {}}
    files_map = dict(doc.get("files") or {})
    files_map[rel_key] = sha256_hex
    atomic_write_json(pm_path, {"files": files_map})


def archive_process_plate(workspace: Path, shot_id: str, gen_idx: int, src_file: Path, config: dict[str, Any] | None = None) -> Path:
    errs = verify_clean_process_dir(workspace, config)
    if errs:
        raise ValueError("; ".join(errs))
    src_errs = _validate_real_process_image_file(src_file)
    if src_errs:
        raise ValueError("; ".join(src_errs))
    pdir = process_dir(workspace, config) / "01_AI生图底板"
    ext = src_file.suffix.lower() or ".png"
    if ext not in ALLOWED_PROCESS_IMAGE_EXTS:
        ext = ".png"
    fname = f"{shot_id}_底板{gen_idx:02d}{ext}"
    dst = pdir / fname
    atomic_copy_file(src_file, dst)
    _record_process_provenance(workspace, f"01_AI生图底板/{fname}", file_sha256(dst))
    post_errs = verify_clean_process_dir(workspace, config)
    if post_errs:
        dst.unlink(missing_ok=True)
        raise ValueError("; ".join(post_errs))
    return dst


def archive_process_round(workspace: Path, shot_id: str, ver_num: int, mode_tag: str, src_png: Path, config: dict[str, Any] | None = None) -> Path:
    errs = verify_clean_process_dir(workspace, config)
    if errs:
        raise ValueError("; ".join(errs))
    src_errs = _validate_real_process_image_file(src_png)
    if src_errs:
        raise ValueError("; ".join(src_errs))
    pdir = process_dir(workspace, config) / "02_轮次过程稿"
    safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(mode_tag))
    fname = f"{shot_id}_v{ver_num:02d}_{safe_tag}.png"
    dst = pdir / fname
    atomic_copy_file(src_png, dst)
    _record_process_provenance(workspace, f"02_轮次过程稿/{fname}", file_sha256(dst))
    post_errs = verify_clean_process_dir(workspace, config)
    if post_errs:
        dst.unlink(missing_ok=True)
        raise ValueError("; ".join(post_errs))
    return dst


def _inspect_ledger_state(ledger_path: Path, head_path: Path, auto_roll_forward: bool = False) -> tuple[bool, str, int, str]:
    """
    Verify hash chain AND mandatory ledger_head.json tail anchor.
    If auto_roll_forward=True (under exclusive append lock) and ledger.jsonl has exactly 1 valid
    chained entry ahead of ledger_head.json from an interrupted mid-commit crash, rolls head forward.
    """
    if not ledger_path.is_file():
        if head_path.is_file():
            return False, "ledger.jsonl deleted while ledger_head.json exists", 0, ""
        return True, "empty ledger", 0, "0" * 64

    lines = [ln.strip() for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        if head_path.is_file():
            return False, "ledger.jsonl emptied/truncated while ledger_head.json exists", 0, ""
        return True, "empty ledger", 0, "0" * 64

    expected_prev = "0" * 64
    for idx, ln in enumerate(lines, start=1):
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON at line {idx}: {exc}", 0, ""
        if rec.get("seq") != idx:
            return False, f"sequence gap at line {idx}: got {rec.get('seq')}", 0, ""
        if rec.get("prev_hash") != expected_prev:
            return False, f"prev_hash mismatch at seq {idx}", 0, ""
        body = {k: rec.get(k) for k in ("seq", "ts", "event_type", "payload", "prev_hash")}
        actual_hash = sha256_bytes(canonical_json_bytes(body))
        if rec.get("entry_hash") != actual_hash:
            return False, f"entry_hash tampered at seq {idx}", 0, ""
        expected_prev = actual_hash

    head = read_json(head_path)
    if head is None:
        return False, "ledger_head.json missing for non-empty ledger.jsonl (possible anchor deletion)", 0, ""
    head_seq = int(head.get("seq", -1))
    if head_seq != len(lines) or head.get("entry_hash") != expected_prev:
        if auto_roll_forward and head_seq == len(lines) - 1 and len(lines) >= 1:
            prev_rec = json.loads(lines[-2]) if len(lines) >= 2 else {"entry_hash": "0" * 64}
            if head.get("entry_hash") == prev_rec.get("entry_hash"):
                atomic_write_json(head_path, {"seq": len(lines), "entry_hash": expected_prev})
                return True, f"recovered mid-commit head and verified {len(lines)} entries", len(lines), expected_prev
        return False, f"ledger tail-truncation or head mismatch: head={head} vs actual_seq={len(lines)}", 0, ""
    return True, f"verified {len(lines)} ledger entries", len(lines), expected_prev


def append_ledger_event(workspace: Path, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    sdir = studio_dir(workspace)
    lock_path = sdir / "ledger.lock"
    ledger_path = sdir / "ledger.jsonl"
    head_path = sdir / "ledger_head.json"

    with lock_path.open("a+", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            ok, msg, cur_seq, prev_hash = _inspect_ledger_state(ledger_path, head_path, auto_roll_forward=True)
            if not ok:
                raise RuntimeError(f"LEDGER INTEGRITY FAILURE BEFORE APPEND: {msg}")
            seq = cur_seq + 1

            body = {
                "seq": seq,
                "ts": utc_now_iso(),
                "event_type": event_type,
                "payload": payload,
                "prev_hash": prev_hash,
            }
            entry_hash = sha256_bytes(canonical_json_bytes(body))
            record = {**body, "entry_hash": entry_hash}
            line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            atomic_write_json(head_path, {"seq": seq, "entry_hash": entry_hash})
            return record
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def verify_ledger_chain(workspace: Path) -> tuple[bool, str]:
    sdir = workspace / ".studio"
    ledger_path = sdir / "ledger.jsonl"
    head_path = sdir / "ledger_head.json"
    ok, msg, _, _ = _inspect_ledger_state(ledger_path, head_path, auto_roll_forward=False)
    return ok, msg


def verify_signoffs_in_ledger(workspace: Path, shot_id: str, signoffs: list[dict[str, Any]]) -> tuple[bool, str]:
    """Ensure ledger chain is intact first, then verify every signoff in manifest.json matches ledger.jsonl."""
    if not signoffs:
        return True, "no signoffs to cross-check"
    chain_ok, chain_msg = verify_ledger_chain(workspace)
    if not chain_ok:
        return False, f"ledger chain invalid before signoff check: {chain_msg}"
    ledger_path = workspace / ".studio" / "ledger.jsonl"
    if not ledger_path.is_file():
        return False, "ledger.jsonl missing while manifest claims signoffs"
    ledger_signoffs = []
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("event_type") == "signoff" and rec.get("payload", {}).get("shot_id") == shot_id:
            ledger_signoffs.append(rec["payload"])

    for s in signoffs:
        matched = any(
            ls.get("type") == s.get("type")
            and ls.get("output_rgba_sha256") == s.get("output_rgba_sha256")
            and ls.get("gate_config_sha256") == s.get("gate_config_sha256")
            and ls.get("mask_sha256") == s.get("mask_sha256")
            for ls in ledger_signoffs
        )
        if not matched:
            return False, f"manifest signoff '{s.get('type')}' has no matching ledger record (possible manual JSON forgery)"
    return True, "all signoffs verified in ledger"


def shot_dir(workspace: Path, shot_id: str) -> Path:
    d = studio_dir(workspace) / "shots" / shot_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_shot_state(workspace: Path, shot_id: str) -> dict[str, Any]:
    p = shot_dir(workspace, shot_id) / "state.json"
    return read_json(
        p,
        default={
            "shot_id": shot_id,
            "gen_count": 0,
            "current_version": 0,
            "locked_approved": False,
            "locked_output_rgba_sha256": None,
            "locked_targets": [],
            "customer_filename": None,
            "issue_rounds": {},
            "confirmed_redlines": [],
            "versions": [],
        },
    )


def save_shot_state(workspace: Path, shot_id: str, data: dict[str, Any]) -> None:
    p = shot_dir(workspace, shot_id) / "state.json"
    atomic_write_json(p, data)


def load_workspace_locked_targets(workspace: Path) -> dict[str, str]:
    return read_json(studio_dir(workspace) / "locked_targets.json", default={})


def save_workspace_locked_targets(workspace: Path, mapping: dict[str, str]) -> None:
    atomic_write_json(studio_dir(workspace) / "locked_targets.json", mapping)


def load_locks(workspace: Path) -> dict[str, Any] | None:
    return read_json(studio_dir(workspace) / "locks.json", default=None)


def save_locks(workspace: Path, locks_data: dict[str, Any]) -> None:
    atomic_write_json(studio_dir(workspace) / "locks.json", locks_data)


def load_sources(workspace: Path) -> dict[str, Any]:
    return read_json(studio_dir(workspace) / "sources.json", default={"sources": {}})


def save_sources(workspace: Path, sources_data: dict[str, Any]) -> None:
    atomic_write_json(studio_dir(workspace) / "sources.json", sources_data)
