#!/usr/bin/env python3
"""
Photoshop-2026-compatible RLE PSD writer, recursive Layer Tree Inspector (v0.2),
and 2-Layer Stop-Loss Handoff PSD exporter with mandatory psd-tools + macOS sips readback check.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api import layers as api_layers
from psd_tools.composite import utils as psd_comp_utils
from psd_tools.constants import CompatibilityMode, Compression, Resource

from state import file_sha256, mask_sha256, rgba_sha256

REQUIRED_LAYER_NAMES = ("L1_Scene", "L2_Product", "L3_Material", "L4_Vector")
ADJUSTMENT_KINDS = frozenset(
    {
        "brightnesscontrast",
        "levels",
        "curves",
        "exposure",
        "vibrance",
        "huesaturation",
        "colorbalance",
        "blackandwhite",
        "photofilter",
        "channelmixer",
        "colorlookup",
        "invert",
        "posterize",
        "threshold",
        "gradientmap",
        "selectivecolor",
    }
)


def rgba_to_rgb_and_mask(rgba_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(rgba_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA array, got {arr.shape}")
    return np.ascontiguousarray(arr[:, :, :3]), np.ascontiguousarray(arr[:, :, 3])


def rgb_and_mask_to_rgba(rgb_u8: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    msk = np.asarray(mask_u8, dtype=np.uint8)
    if rgb.shape[:2] != msk.shape:
        raise ValueError(f"RGB {rgb.shape} and mask {msk.shape} size mismatch")
    return np.ascontiguousarray(np.concatenate([rgb, msk[:, :, None]], axis=2))


def composite_normal_layers(layers: list[tuple[str, np.ndarray, np.ndarray]]) -> np.ndarray:
    """
    Deterministic bottom-to-top Porter-Duff Normal 100% compositing over [(name, rgb_u8, mask_u8), ...]
    matching psd-tools float32 Compositor & PIL uint8 quantization bit-for-bit (0 pixel diff).
    """
    if not layers:
        raise ValueError("Cannot composite empty layer list")
    h, w = layers[0][2].shape
    color_0 = np.ones((h, w, 3), dtype=np.float32)
    alpha_0 = np.zeros((h, w, 1), dtype=np.float32)
    self_color = color_0.copy()
    self_alpha = alpha_0.copy()
    alpha_g = np.zeros((h, w, 1), dtype=np.float32)

    for name, rgb_u8, mask_u8 in layers:
        if rgb_u8.shape != (h, w, 3) or mask_u8.shape != (h, w):
            raise ValueError(f"Layer {name} dimensions {rgb_u8.shape} / {mask_u8.shape} do not match {(h, w)}")
        color = rgb_u8.astype(np.float32) / np.float32(255.0)
        shape = (mask_u8.astype(np.float32) / np.float32(255.0))[:, :, None]
        alpha = shape
        alpha_g = psd_comp_utils.union(alpha_g, alpha)
        alpha_previous = self_alpha
        self_alpha = psd_comp_utils.union(alpha_0, alpha_g)
        alpha_b = alpha_previous
        color_b = self_color
        color_t = (shape - alpha) * alpha_b * color_b + alpha * (
            (1.0 - alpha_b) * color + alpha_b * color
        )
        self_color = psd_comp_utils.clip(
            psd_comp_utils.divide(
                (1.0 - shape) * alpha_previous * self_color + color_t,
                self_alpha,
            )
        )

    isolated_c = psd_comp_utils.clip(
        self_color
        + (self_color - color_0)
        * (psd_comp_utils.divide(alpha_0, alpha_g, fill=1.0) - alpha_0)
    )
    rgba_f = np.concatenate((isolated_c, alpha_g), axis=2)
    rgba = np.clip(255 * rgba_f, 0, 255).astype(np.uint8)
    opaque = (alpha_g[:, :, 0] >= 1 - np.finfo(np.float32).eps) & (alpha_g[:, :, 0] <= 1)
    rgba[:, :, 3][opaque] = 255
    return np.ascontiguousarray(rgba)


def _run_sips_readback_check(psd_path: Path | str, expected_flat_rgba: np.ndarray) -> tuple[bool, int | None]:
    sips_bin = shutil.which("sips")
    if sys.platform != "darwin" or not sips_bin:
        return False, None
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = tf.name
    try:
        proc = subprocess.run(
            [sips_bin, "-s", "format", "png", str(psd_path), "--out", tmp_png],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"macOS ImageIO/sips rejected PSD ({proc.returncode}): {proc.stderr.strip()}")
        sips_rgb = np.asarray(Image.open(tmp_png).convert("RGB"), dtype=np.int16)
        alpha_exp = expected_flat_rgba[:, :, 3:4].astype(np.float32) / 255.0
        exp_merged = np.clip(
            np.rint(expected_flat_rgba[:, :, :3].astype(float) * alpha_exp + 255.0 * (1.0 - alpha_exp)),
            0,
            255,
        ).astype(np.int16)
        max_sips_diff = int(np.max(np.abs(sips_rgb - exp_merged)))
        if max_sips_diff > 2:
            raise RuntimeError(f"macOS sips decoded composite differs from expected RGB (max_abs_diff={max_sips_diff})")
        return True, max_sips_diff
    finally:
        try:
            os.unlink(tmp_png)
        except OSError:
            pass


def _finalize_and_save_rle_psd(psd_doc: PSDImage, flat_rgba: np.ndarray, psd_path: Path | str) -> Path:
    h, w = flat_rgba.shape[:2]
    for node in psd_doc.descendants():
        if hasattr(node, "_channels"):
            for ch_dat in node._channels:
                if ch_dat.compression not in (Compression.RAW, Compression.RLE):
                    raw_uncomp = ch_dat.get_data(w, h, 8, psd_doc.version)
                    ch_dat.compression = Compression.RLE
                    ch_dat.set_data(raw_uncomp, w, h, 8, psd_doc.version)

    alpha_f = flat_rgba[:, :, 3:4].astype(np.float32) / 255.0
    merged_rgb = np.clip(
        np.rint(flat_rgba[:, :, :3].astype(np.float32) * alpha_f + 255.0 * (1.0 - alpha_f)),
        0,
        255,
    ).astype(np.uint8)
    psd_doc._record.image_data.compression = Compression.RLE
    psd_doc._record.image_data.set_data(
        [np.ascontiguousarray(merged_rgb[:, :, c]).tobytes() for c in range(3)],
        psd_doc._record.header,
    )
    vinfo = psd_doc.image_resources.get_data(Resource.VERSION_INFO)
    if vinfo is None or not hasattr(vinfo, "has_composite"):
        from psd_tools.psd.image_resources import ImageResource, VersionInfo

        vinfo = VersionInfo(version=1, has_composite=True, writer="Adobe Photoshop", reader="Adobe Photoshop", file_version=1)
        psd_doc.image_resources[Resource.VERSION_INFO] = ImageResource(key=Resource.VERSION_INFO, name="", data=vinfo)
    else:
        vinfo.has_composite = True
    psd_doc._updated = False

    p = Path(psd_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    os.close(fd)
    try:
        with open(tmp_name, "wb") as f:
            psd_doc.save(f, encoding="utf-8")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, p)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return p


def verify_psd_readback(
    psd_path: Path | str,
    expected_flat_rgba: np.ndarray,
    expected_layers: list[tuple[str, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """
    Independently decode 4-layer PSD and user layer masks via psd-tools, verify Adobe Photoshop
    8-bit RLE/RAW binary compatibility, and verify Normal recomposition matches expected_flat_rgba (0 diff).
    """
    psd_in = PSDImage.open(psd_path)
    expected_hash = rgba_sha256(expected_flat_rgba, apply_exif=False)
    h, w = expected_flat_rgba.shape[:2]

    if int(psd_in.depth) == 8:
        if int(psd_in.channels) != 3:
            raise RuntimeError(
                f"Photoshop 8-bit RGB compatibility violation: header channels={psd_in.channels}, expected 3"
            )
        img_comp = psd_in._record.image_data.compression
        if img_comp not in (Compression.RAW, Compression.RLE):
            raise RuntimeError(
                f"Photoshop 8-bit compatibility violation: merged ImageData uses {img_comp} (must be RLE or RAW)"
            )
        vinfo_in = psd_in.image_resources.get_data(Resource.VERSION_INFO)
        if vinfo_in is None or not getattr(vinfo_in, "has_composite", False):
            raise RuntimeError(
                "Photoshop Maximize Compatibility violation: Resource.VERSION_INFO missing or has_composite is not True"
            )

    names = [ly.name.rstrip("\x00") for ly in psd_in]
    if tuple(names) != REQUIRED_LAYER_NAMES:
        raise RuntimeError(f"PSD layer names mismatch: got {names}, expected {list(REQUIRED_LAYER_NAMES)}")

    re_layers: list[tuple[str, np.ndarray, np.ndarray]] = []
    for idx, ly in enumerate(psd_in):
        clean_name = ly.name.rstrip("\x00")
        if int(psd_in.depth) == 8:
            for ch_dat in ly._channels:
                if ch_dat.compression not in (Compression.RAW, Compression.RLE):
                    raise RuntimeError(
                        f"Layer {clean_name} uses {ch_dat.compression} on 8-bit PSD (Photoshop requires RLE or RAW)"
                    )
        if str(ly.blend_mode) != "BlendMode.NORMAL" and getattr(ly.blend_mode, "value", None) != b"norm":
            raise RuntimeError(f"Layer {clean_name} blend_mode is {ly.blend_mode}, expected NORMAL")
        if int(ly.opacity) != 255:
            raise RuntimeError(f"Layer {clean_name} opacity is {ly.opacity}, expected 255")
        if not ly.has_mask() or ly.mask is None:
            raise RuntimeError(f"Layer {clean_name} is missing independent user layer mask")

        ly_pil = ly.topil()
        if ly_pil is None:
            ly_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            ly_rgba = np.asarray(ly_pil.convert("RGBA"), dtype=np.uint8)
            if ly.bbox != (0, 0, w, h):
                full_rgb = np.zeros((h, w, 3), dtype=np.uint8)
                full_rgb[ly.top : ly.bottom, ly.left : ly.right] = ly_rgba[:, :, :3]
                ly_rgb = full_rgb
            else:
                ly_rgb = ly_rgba[:, :, :3]

        msk_pil = ly.mask.topil()
        if msk_pil is None:
            ly_msk = np.zeros((h, w), dtype=np.uint8)
        else:
            raw_m = np.asarray(msk_pil.convert("L"), dtype=np.uint8)
            if (ly.mask.left, ly.mask.top, ly.mask.right, ly.mask.bottom) != (0, 0, w, h):
                full_m = np.zeros((h, w), dtype=np.uint8)
                full_m[ly.mask.top : ly.mask.bottom, ly.mask.left : ly.mask.right] = raw_m
                ly_msk = full_m
            else:
                ly_msk = raw_m

        if expected_layers is not None:
            exp_name, exp_rgb, exp_msk = expected_layers[idx]
            if not np.array_equal(ly_msk, exp_msk):
                raise RuntimeError(f"PSD readback mask mismatch on layer {exp_name}")
            if not np.array_equal(ly_rgb, exp_rgb):
                raise RuntimeError(f"PSD readback RGB channel mismatch on layer {exp_name}")

        re_layers.append((clean_name, ly_rgb, ly_msk))

    recomp_rgba = composite_normal_layers(re_layers)
    recomp_hash = rgba_sha256(recomp_rgba, apply_exif=False)
    if recomp_hash != expected_hash:
        raise RuntimeError(f"PSD layer+mask recomposite hash {recomp_hash} != flat PNG RGBA hash {expected_hash}")

    ext_comp_im = psd_in.composite(force=True)
    if ext_comp_im is None:
        raise RuntimeError("psd-tools composite(force=True) returned None")
    ext_comp_rgba = np.ascontiguousarray(np.asarray(ext_comp_im.convert("RGBA"), dtype=np.uint8))
    ext_comp_hash = rgba_sha256(ext_comp_rgba, apply_exif=False)
    if ext_comp_hash != expected_hash:
        diff_cnt = int(np.sum(np.any(ext_comp_rgba != expected_flat_rgba, axis=-1)))
        raise RuntimeError(
            f"psd-tools composite(force=True) mismatch ({diff_cnt} pixels differ): {ext_comp_hash} != {expected_hash}"
        )

    topil_im = psd_in.topil()
    if topil_im is None:
        raise RuntimeError("PSD merged preview image_data missing")
    topil_hash = rgba_sha256(np.asarray(topil_im.convert("RGBA"), dtype=np.uint8), apply_exif=False)
    if np.all(expected_flat_rgba[:, :, 3] == 255) and topil_hash != expected_hash:
        raise RuntimeError(f"Opaque PSD merged preview hash {topil_hash} != flat PNG RGBA hash {expected_hash}")

    sips_verified, max_sips_diff = _run_sips_readback_check(psd_path, expected_flat_rgba)

    return {
        "layer_names": names,
        "has_masks": [True, True, True, True],
        "has_composite": True,
        "sips_verified": sips_verified,
        "sips_max_abs_diff": max_sips_diff,
        "expected_rgba_sha256": expected_hash,
        "psd_recomposite_rgba_sha256": recomp_hash,
        "psd_tools_force_composite_rgba_sha256": ext_comp_hash,
        "psd_preview_rgba_sha256": topil_hash,
    }


def write_layered_psd(
    psd_path: Path | str,
    layers: list[tuple[str, np.ndarray, np.ndarray]],
    expected_flat_rgba: np.ndarray | None = None,
) -> dict[str, Any]:
    if tuple(name for name, _, _ in layers) != REQUIRED_LAYER_NAMES:
        raise ValueError(f"Layers must be ordered {REQUIRED_LAYER_NAMES}")

    flat_rgba = composite_normal_layers(layers) if expected_flat_rgba is None else expected_flat_rgba
    h, w = flat_rgba.shape[:2]

    psd_doc = PSDImage.new("RGB", (w, h), color=(255, 255, 255), depth=8)
    psd_doc.compatibility_mode = CompatibilityMode.PHOTOSHOP

    layer_rgba_hashes: dict[str, str] = {}
    layer_mask_hashes: dict[str, str] = {}

    for name, rgb_u8, msk_u8 in layers:
        rgb = np.ascontiguousarray(np.asarray(rgb_u8, dtype=np.uint8))
        msk = np.ascontiguousarray(np.asarray(msk_u8, dtype=np.uint8))
        layer_rgba_hashes[name] = rgba_sha256(rgb_and_mask_to_rgba(rgb, msk), apply_exif=False)
        layer_mask_hashes[name] = mask_sha256(msk)

        ly = api_layers.PixelLayer.frompil(
            Image.fromarray(rgb, mode="RGB"),
            psd_doc,
            name,
            0,
            0,
            Compression.RLE,
        )
        ly.name = name
        ly.create_mask(Image.fromarray(msk, mode="L"))
        psd_doc.append(ly)

    p = _finalize_and_save_rle_psd(psd_doc, flat_rgba, psd_path)
    readback = verify_psd_readback(p, flat_rgba, expected_layers=layers)
    return {
        "psd_path": str(p),
        "layer_rgba_sha256": layer_rgba_hashes,
        "layer_mask_sha256": layer_mask_hashes,
        "readback": readback,
    }


def write_ps_handoff_psd(
    psd_path: Path | str,
    original_rgba: np.ndarray,
    edited_rgba: np.ndarray,
    edit_mask_u8: np.ndarray,
    group_name: str = "AI修改组",
) -> dict[str, Any]:
    """
    Export a Photoshop-2026-compatible RLE handoff PSD for 2-round stop-loss or PS manual touchup:
    - Bottom layer 'Original_Locked': 100% untouched original pixels + full 255 user mask
    - Top group '<group_name>' -> 'AI_Edit_Masked': candidate edited RGB + independent user mask
      (so a human designer can brush the mask or toggle the group non-destructively in seconds).
    """
    orig_arr = np.asarray(original_rgba, dtype=np.uint8)
    edit_arr = np.asarray(edited_rgba, dtype=np.uint8)
    msk_arr = np.ascontiguousarray(np.asarray(edit_mask_u8, dtype=np.uint8))
    if orig_arr.shape[:2] != edit_arr.shape[:2] or orig_arr.shape[:2] != msk_arr.shape:
        raise ValueError("original_rgba, edited_rgba, and edit_mask_u8 dimensions must match")

    h, w = msk_arr.shape
    orig_rgb = np.ascontiguousarray(orig_arr[:, :, :3])
    orig_msk = np.ascontiguousarray(orig_arr[:, :, 3]) if orig_arr.shape[2] == 4 else np.full((h, w), 255, dtype=np.uint8)
    edit_rgb = np.ascontiguousarray(edit_arr[:, :, :3])

    expected_flat = composite_normal_layers(
        [
            ("Original_Locked", orig_rgb, orig_msk),
            ("AI_Edit_Masked", edit_rgb, msk_arr),
        ]
    )

    psd_doc = PSDImage.new("RGB", (w, h), color=(255, 255, 255), depth=8)
    psd_doc.compatibility_mode = CompatibilityMode.PHOTOSHOP

    ly_orig = api_layers.PixelLayer.frompil(
        Image.fromarray(orig_rgb, mode="RGB"),
        psd_doc,
        "Original_Locked",
        0,
        0,
        Compression.RLE,
    )
    ly_orig.name = "Original_Locked"
    ly_orig.create_mask(Image.fromarray(orig_msk, mode="L"))
    psd_doc.append(ly_orig)

    ly_edit = api_layers.PixelLayer.frompil(
        Image.fromarray(edit_rgb, mode="RGB"),
        psd_doc,
        "AI_Edit_Masked",
        0,
        0,
        Compression.RLE,
    )
    ly_edit.name = "AI_Edit_Masked"
    ly_edit.create_mask(Image.fromarray(msk_arr, mode="L"))
    grp = psd_doc.create_group(name=group_name, open_folder=True)
    grp.append(ly_edit)

    p = _finalize_and_save_rle_psd(psd_doc, expected_flat, psd_path)

    # Verify RLE binary header + group structure + per-layer pixel/mask readback + sips readback
    psd_chk = PSDImage.open(p)
    if int(psd_chk.depth) != 8 or int(psd_chk.channels) != 3:
        raise RuntimeError(f"Handoff PSD invalid header depth={psd_chk.depth}, channels={psd_chk.channels}")
    top_names = [ly.name.rstrip("\x00") for ly in psd_chk]
    if top_names != ["Original_Locked", group_name]:
        raise RuntimeError(f"Handoff PSD top-level structure mismatch: {top_names}")
    rb_orig_rgb, rb_orig_msk = _node_canvas_rgba_and_mask(psd_chk[0], w, h)
    if not psd_chk[1].is_group() or len(psd_chk[1]) != 1:
        raise RuntimeError("Handoff PSD AI edit group must contain exactly one masked edit layer")
    rb_edit_rgb, rb_edit_msk = _node_canvas_rgba_and_mask(psd_chk[1][0], w, h)
    orig_preserved = bool(
        np.array_equal(rb_orig_rgb, orig_rgb)
        and np.array_equal(rb_orig_msk, orig_msk)
        and np.array_equal(rb_edit_msk, msk_arr)
        and np.array_equal(rb_edit_rgb[msk_arr > 0], edit_rgb[msk_arr > 0])
    )
    if not orig_preserved:
        raise RuntimeError("Handoff PSD readback failed per-layer pixel/mask equality check")
    sips_ok, sips_diff = _run_sips_readback_check(p, expected_flat)

    return {
        "psd_path": str(p),
        "file_sha256": file_sha256(p),
        "top_layers": top_names,
        "original_layer_preserved_100pct": orig_preserved,
        "original_rgba_sha256": rgba_sha256(orig_arr, apply_exif=False),
        "expected_composite_rgba_sha256": rgba_sha256(expected_flat, apply_exif=False),
        "edit_mask_sha256": mask_sha256(msk_arr),
        "sips_verified": sips_ok,
        "sips_max_abs_diff": sips_diff,
    }


def inspect_psd_layer_tree(psd_path: Path | str) -> dict[str, Any]:
    """
    v0.2 Layer Tree Inspection for imported designer PSDs:
    Recursively inspects groups, editable type layers, smart objects, masked pixel/material layers,
    adjustment layers, and hidden sibling shot groups so import-baseline reuses existing assets
    rather than blindly flattening editable layers.
    """
    p = Path(psd_path)
    psd_in = PSDImage.open(p)
    w, h = int(psd_in.width), int(psd_in.height)
    top_names = [ly.name.rstrip("\x00") for ly in psd_in]
    is_native_4layer = tuple(top_names) == REQUIRED_LAYER_NAMES

    editable_text_layers: list[dict[str, Any]] = []
    smart_object_layers: list[dict[str, Any]] = []
    masked_layers: list[dict[str, Any]] = []
    cutout_pixel_layers: list[dict[str, Any]] = []
    adjustment_layers: list[dict[str, Any]] = []
    hidden_top_nodes: list[dict[str, Any]] = []
    total_nodes = 0

    for top_ly in psd_in:
        if not bool(top_ly.visible):
            hidden_top_nodes.append(
                {
                    "name": top_ly.name.rstrip("\x00"),
                    "kind": str(top_ly.kind),
                    "is_group": bool(top_ly.is_group()),
                    "bbox": [int(v) for v in top_ly.bbox],
                }
            )

    def _walk(container: Any, prefix: str = "", ancestor_visible: bool = True) -> list[dict[str, Any]]:
        nonlocal total_nodes
        nodes: list[dict[str, Any]] = []
        for ly in container:
            total_nodes += 1
            clean_name = ly.name.rstrip("\x00")
            cur_path = f"{prefix}/{clean_name}" if prefix else clean_name
            vis = bool(ly.visible)
            eff_vis = ancestor_visible and vis
            kind = str(ly.kind)
            bbox = [int(ly.left), int(ly.top), int(ly.right), int(ly.bottom)]
            has_msk = bool(ly.has_mask() and ly.mask is not None)
            msk_disabled = bool(getattr(ly.mask, "disabled", False)) if has_msk else False

            node_info: dict[str, Any] = {
                "path": cur_path,
                "name": clean_name,
                "kind": kind,
                "is_group": bool(ly.is_group()),
                "visible": vis,
                "effective_visible": eff_vis,
                "opacity": int(ly.opacity),
                "blend_mode": str(getattr(ly.blend_mode, "name", ly.blend_mode)),
                "has_mask": has_msk,
                "mask_disabled": msk_disabled,
                "bbox": bbox,
            }

            if kind == "type":
                txt = str(getattr(ly, "text", "") or "").replace("\r", "\n").strip()
                node_info["text"] = txt
                editable_text_layers.append(
                    {"path": cur_path, "name": clean_name, "text": txt, "effective_visible": eff_vis, "bbox": bbox}
                )
            elif kind == "smartobject":
                smart_object_layers.append(
                    {"path": cur_path, "name": clean_name, "effective_visible": eff_vis, "bbox": bbox, "has_mask": has_msk}
                )
            elif kind in ADJUSTMENT_KINDS:
                adjustment_layers.append(
                    {"path": cur_path, "name": clean_name, "kind": kind, "effective_visible": eff_vis, "has_mask": has_msk}
                )
            elif kind == "pixel" and eff_vis:
                bw, bh = max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1])
                if 0 < bw * bh < w * h or has_msk:
                    cutout_pixel_layers.append(
                        {"path": cur_path, "name": clean_name, "bbox": bbox, "has_mask": has_msk}
                    )

            if has_msk and not msk_disabled:
                masked_layers.append(
                    {"path": cur_path, "name": clean_name, "kind": kind, "effective_visible": eff_vis, "bbox": bbox}
                )

            if ly.is_group():
                node_info["children"] = _walk(ly, cur_path, eff_vis)
            nodes.append(node_info)
        return nodes

    tree = _walk(psd_in)
    vis_text_layers = [t for t in editable_text_layers if t["effective_visible"]]
    vis_cutouts = [c for c in cutout_pixel_layers]
    vis_masks = [m for m in masked_layers if m["effective_visible"]]

    recommended_strategy = (
        "native_4layer_direct"
        if is_native_4layer
        else (
            "reuse_editable_text_and_clean_base"
            if vis_text_layers
            else ("reuse_masked_or_cutout_layers" if (vis_cutouts or vis_masks) else "flat_legacy_baseline")
        )
    )

    return {
        "psd_path": str(p.resolve()),
        "file_sha256": file_sha256(p),
        "width": w,
        "height": h,
        "depth": int(psd_in.depth),
        "channels": int(psd_in.channels),
        "total_nodes": total_nodes,
        "is_native_4layer": is_native_4layer,
        "has_reusable_text_layers": len(vis_text_layers) > 0,
        "has_reusable_cutouts_or_masks": (len(vis_cutouts) + len(vis_masks)) > 0,
        "has_shared_hidden_siblings": len(hidden_top_nodes) > 0,
        "recommended_strategy": recommended_strategy,
        "editable_text_layers": editable_text_layers,
        "smart_object_layers": smart_object_layers,
        "masked_layers": masked_layers,
        "cutout_pixel_layers": cutout_pixel_layers,
        "adjustment_layers": adjustment_layers,
        "hidden_top_nodes": hidden_top_nodes,
        "tree": tree,
    }


def _node_canvas_rgba_and_mask(node: Any, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract a PSD node's RGB and effective canvas mask (combining layer alpha and user mask) clipped to (height, width)."""
    rgb_canvas = np.zeros((height, width, 3), dtype=np.uint8)
    alpha_canvas = np.zeros((height, width), dtype=np.uint8)
    pil_im = node.topil()
    if pil_im is not None:
        arr = np.asarray(pil_im.convert("RGBA"), dtype=np.uint8)
        x0, y0, x1, y1 = int(node.left), int(node.top), int(node.right), int(node.bottom)
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(width, x1), min(height, y1)
        if cx1 > cx0 and cy1 > cy0:
            sx0, sy0 = cx0 - x0, cy0 - y0
            sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
            rgb_canvas[cy0:cy1, cx0:cx1] = arr[sy0:sy1, sx0:sx1, :3]
            alpha_canvas[cy0:cy1, cx0:cx1] = arr[sy0:sy1, sx0:sx1, 3]

    if bool(node.has_mask() and node.mask is not None and not getattr(node.mask, "disabled", False)):
        m_pil = node.mask.topil()
        if m_pil is not None:
            m_arr = np.asarray(m_pil.convert("L"), dtype=np.uint8)
            mx0, my0, mx1, my1 = int(node.mask.left), int(node.mask.top), int(node.mask.right), int(node.mask.bottom)
            default_color = int(getattr(node.mask, "background_color", 0))
            user_msk = np.full((height, width), default_color, dtype=np.uint8)
            mcx0, mcy0 = max(0, mx0), max(0, my0)
            mcx1, mcy1 = min(width, mx1), min(height, my1)
            if mcx1 > mcx0 and mcy1 > mcy0:
                msx0, msy0 = mcx0 - mx0, mcy0 - my0
                msx1, msy1 = msx0 + (mcx1 - mcx0), msy0 + (mcy1 - mcy0)
                user_msk[mcy0:mcy1, mcx0:mcx1] = m_arr[msy0:msy1, msx0:msx1]
            eff_msk = np.minimum(alpha_canvas, user_msk)
            return rgb_canvas, eff_msk

    return rgb_canvas, alpha_canvas


def decompose_psd_into_reusable_4layers(
    psd_path: Path | str,
    target_flat_rgba: np.ndarray,
    shot_hint: str = "",
    shot_type: str = "scene",
) -> dict[str, Any]:
    """
    E07 True Layer Reuse for imported designer PSDs:
    Decomposes a multi-group designer PSD into genuinely separated 4-layer stacks
    (L1_Scene, L2_Product cutout, L3_Material local patch/masked overlay, L4_Vector editable text)
    while guaranteeing 0-pixel-diff composite fidelity to target_flat_rgba:
    - If native 4-layer PSD: reuses L1..L4 directly.
    - If shared multi-shot PSD (e.g., hidden top-level group matching shot_hint / customer_filename stem):
      activates the matching shot group in memory so its cutouts, masks, and background are extracted.
    - Separates visible editable 'type' layers into L4_Vector and keeps clean non-text PSD composite
      in L1..L3 so Mode A copy edits replace L4_Vector without raster text erasing.
    - Separates bounded product cutouts into L2_Product and local patch/masked layers into L3_Material
      with independent binary/alpha masks so revised PSDs retain real layer separation.
    """
    p = Path(psd_path)
    tree_rep = inspect_psd_layer_tree(p)
    h, w = target_flat_rgba.shape[:2]
    if (int(tree_rep["width"]), int(tree_rep["height"])) != (w, h):
        return {"reused": False, "reuse_mode": "dimension_mismatch", "tree_report": tree_rep, "layers": None}

    if tree_rep["is_native_4layer"]:
        cand_layers = read_layered_psd(p)
        recomp = composite_normal_layers(cand_layers)
        if rgba_sha256(recomp, apply_exif=False) == rgba_sha256(target_flat_rgba, apply_exif=False):
            return {
                "reused": True,
                "reuse_mode": "native_4layer_direct",
                "matched_shot_group": None,
                "extracted_texts": [],
                "reused_cutout_paths": list(REQUIRED_LAYER_NAMES),
                "clean_base_rgba": None,
                "tree_report": tree_rep,
                "layers": cand_layers,
            }

    psd_in = PSDImage.open(p)
    hint_clean = Path(shot_hint).stem.strip().lower() if shot_hint else ""
    hint_tokens = [tok for tok in hint_clean.replace("-", "_").split("_") if len(tok) >= 2]

    matched_group_name: str | None = None
    if tree_rep["has_shared_hidden_siblings"] and hint_tokens:
        for top_ly in psd_in:
            if not top_ly.is_group():
                continue
            desc_names = [top_ly.name.rstrip("\x00").lower()] + [
                n.name.rstrip("\x00").lower() for n in top_ly.descendants()
            ]
            joined = " ".join(desc_names)
            if (hint_clean and hint_clean in joined) or any(tok in joined for tok in hint_tokens if tok.startswith("主图") or tok.startswith("a+") or len(tok) >= 4):
                if not bool(top_ly.visible):
                    for sib in psd_in:
                        sib.visible = (sib is top_ly)
                    matched_group_name = top_ly.name.rstrip("\x00")
                break

    def _is_eff_visible(node: Any) -> bool:
        cur = node
        while cur is not None and cur is not psd_in:
            if not bool(getattr(cur, "visible", True)):
                return False
            cur = getattr(cur, "parent", None)
        return True

    active_leaves = [n for n in psd_in.descendants() if not n.is_group() and _is_eff_visible(n)]
    type_nodes = [n for n in active_leaves if str(n.kind) == "type"]
    extracted_texts = [
        str(getattr(n, "text", "") or "").replace("\r", "\n").strip()
        for n in type_nodes
        if str(getattr(n, "text", "") or "").strip()
    ]

    clean_under_text_rgba: np.ndarray | None = None
    type_union_mask = np.zeros((h, w), dtype=np.uint8)
    type_comp_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    type_comp_alpha = np.zeros((h, w), dtype=np.uint8)

    if type_nodes:
        # Composite type layers alone on transparent canvas + composite clean base without type layers
        t_layers_list: list[tuple[str, np.ndarray, np.ndarray]] = []
        for idx_t, tn in enumerate(type_nodes):
            trgb, tmsk = _node_canvas_rgba_and_mask(tn, w, h)
            if np.any(tmsk > 0):
                t_layers_list.append((f"T_{idx_t}", trgb, tmsk))
            bx0, by0, bx1, by1 = max(0, int(tn.left) - 2), max(0, int(tn.top) - 2), min(w, int(tn.right) + 2), min(h, int(tn.bottom) + 2)
            if bx1 > bx0 and by1 > by0:
                type_union_mask[by0:by1, bx0:bx1] = 255
        if t_layers_list:
            t_comp = composite_normal_layers(t_layers_list)
            type_comp_rgb = t_comp[:, :, :3]
            type_comp_alpha = t_comp[:, :, 3]

        for tn in type_nodes:
            tn.visible = False
        try:
            comp_no_txt = psd_in.composite(force=True)
        except Exception:
            comp_no_txt = None
        for tn in type_nodes:
            tn.visible = True
        if comp_no_txt is not None:
            clean_under_text_rgba = np.ascontiguousarray(np.asarray(comp_no_txt.convert("RGBA"), dtype=np.uint8))

    # Extract background, product cutout masks, and local patch/masked overlay masks from active pixel/smartobject layers
    bg_rgb_from_psd: np.ndarray | None = None
    prod_mask_bool = np.zeros((h, w), dtype=bool)
    patch_mask_bool = np.zeros((h, w), dtype=bool)
    patch_nodes: list[Any] = []
    non_patch_leaf_stack: list[tuple[str, np.ndarray, np.ndarray]] = []
    reused_cutout_paths: list[str] = []
    canvas_area = w * h

    for n in active_leaves:
        kind = str(n.kind)
        if kind not in {"pixel", "smartobject"}:
            continue
        n_rgb, n_msk = _node_canvas_rgba_and_mask(n, w, h)
        nz = int(np.sum(n_msk >= 16))
        if nz == 0:
            continue
        op_scale = float(getattr(n, "opacity", 255)) / 255.0
        eff_leaf_msk = np.clip(np.rint(n_msk.astype(np.float64) * op_scale), 0, 255).astype(np.uint8)
        has_user_msk = bool(n.has_mask() and n.mask is not None and not getattr(n.mask, "disabled", False))
        bx0, by0, bx1, by1 = max(0, int(n.left)), max(0, int(n.top)), min(w, int(n.right)), min(h, int(n.bottom))
        bbox_area = max(0, bx1 - bx0) * max(0, by1 - by0)

        if nz >= int(0.97 * canvas_area) and not has_user_msk and bg_rgb_from_psd is None:
            bg_rgb_from_psd = n_rgb
            non_patch_leaf_stack.append((f"NP_{len(non_patch_leaf_stack)}", n_rgb, eff_leaf_msk))
            reused_cutout_paths.append(f"L1:{n.name.rstrip(chr(0))}")
        elif 0 < nz < int(0.97 * canvas_area) or has_user_msk:
            if not np.any(prod_mask_bool) or (nz >= int(0.12 * canvas_area) and not has_user_msk and bbox_area >= int(0.15 * canvas_area)):
                prod_mask_bool |= (n_msk >= 16)
                non_patch_leaf_stack.append((f"NP_{len(non_patch_leaf_stack)}", n_rgb, eff_leaf_msk))
                reused_cutout_paths.append(f"L2:{n.name.rstrip(chr(0))}")
            else:
                patch_mask_bool |= (n_msk >= 16)
                patch_nodes.append(n)
                reused_cutout_paths.append(f"L3:{n.name.rstrip(chr(0))}")

    # Ensure patch_mask is a strict proper subset so L2 and L3 stay distinct
    if np.any(patch_mask_bool):
        prod_mask_bool |= patch_mask_bool
        if int(np.sum(patch_mask_bool)) >= int(np.sum(prod_mask_bool)):
            patch_mask_bool[:] = False
            patch_nodes = []

    has_cutout_separation = bool(np.any(prod_mask_bool) and int(np.sum(prod_mask_bool)) < canvas_area)
    has_text_separation = bool(type_nodes and clean_under_text_rgba is not None)

    if not has_cutout_separation and not has_text_separation:
        return {"reused": False, "reuse_mode": "flat_legacy_baseline", "tree_report": tree_rep, "layers": None}

    # Base image for full stack (without type layers)
    base_rgba = clean_under_text_rgba if has_text_separation and clean_under_text_rgba is not None else target_flat_rgba
    base_rgb = np.ascontiguousarray(base_rgba[:, :, :3])
    base_alpha = np.ascontiguousarray(base_rgba[:, :, 3])

    # Composite genuine pre-patch L2 pixels by hiding BOTH type_nodes AND patch_nodes in memory
    # (with deterministic leaf-stack fallback if psd-tools encounters optional-scipy adjustment layers),
    # so hiding L3_Material in Photoshop reveals the real underlying product layer rather than duplicate patch pixels!
    under_patch_rgb = base_rgb.copy()
    if patch_nodes and np.any(patch_mask_bool):
        for tn in type_nodes:
            tn.visible = False
        for pn in patch_nodes:
            pn.visible = False
        try:
            comp_no_patch = psd_in.composite(force=True)
        except Exception:
            comp_no_patch = None
        for pn in patch_nodes:
            pn.visible = True
        for tn in type_nodes:
            tn.visible = True
        if comp_no_patch is not None:
            up_rgba = np.asarray(comp_no_patch.convert("RGBA"), dtype=np.uint8)
            if up_rgba.shape[:2] == (h, w):
                under_patch_rgb[patch_mask_bool] = up_rgba[:, :, :3][patch_mask_bool]
        elif non_patch_leaf_stack:
            up_rgba = composite_normal_layers(non_patch_leaf_stack)
            valid_under = patch_mask_bool & (up_rgba[:, :, 3] > 0)
            under_patch_rgb[valid_under] = up_rgba[:, :, :3][valid_under]

    if shot_type == "white_bg" and bool(np.all(target_flat_rgba[:, :, 3] == 255)):
        l1_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        l1_msk = np.full((h, w), 255, dtype=np.uint8)
    elif bool(np.all(base_alpha == 255)):
        l1_rgb = base_rgb.copy()
        if bg_rgb_from_psd is not None and has_cutout_separation:
            l1_rgb[prod_mask_bool] = bg_rgb_from_psd[prod_mask_bool]
        l1_msk = np.full((h, w), 255, dtype=np.uint8)
    else:
        l1_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        l1_msk = np.zeros((h, w), dtype=np.uint8)

    if has_cutout_separation and bool(np.all(base_alpha == 255)):
        l2_msk = np.where(prod_mask_bool, 255, 0).astype(np.uint8)
        l2_rgb = np.where(prod_mask_bool[:, :, None], under_patch_rgb, 0).astype(np.uint8)
    else:
        l2_msk = base_alpha.copy()
        l2_rgb = under_patch_rgb.copy()

    if np.any(patch_mask_bool) and bool(np.all(base_alpha == 255)):
        l3_msk = np.where(patch_mask_bool, 255, 0).astype(np.uint8)
        l3_rgb = np.where(patch_mask_bool[:, :, None], base_rgb, 0).astype(np.uint8)
    else:
        l3_msk = np.zeros((h, w), dtype=np.uint8)
        l3_rgb = np.zeros((h, w, 3), dtype=np.uint8)

    l4_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    l4_msk = np.zeros((h, w), dtype=np.uint8)
    if has_text_separation:
        cand_with_freetype = [
            ("L1_Scene", l1_rgb, l1_msk),
            ("L2_Product", l2_rgb, l2_msk),
            ("L3_Material", l3_rgb, l3_msk),
            ("L4_Vector", np.ascontiguousarray(type_comp_rgb), np.ascontiguousarray(type_comp_alpha)),
        ]
        if rgba_sha256(composite_normal_layers(cand_with_freetype), apply_exif=False) == rgba_sha256(target_flat_rgba, apply_exif=False):
            l4_rgb = np.ascontiguousarray(type_comp_rgb)
            l4_msk = np.ascontiguousarray(type_comp_alpha)
        else:
            # Exact glyph pixel delta inside type_union_mask (preserves 100% clean L1..L3 + bit-exact PNG match!)
            diff_glyph = np.any(target_flat_rgba[:, :, :3] != base_rgb, axis=-1) & (type_union_mask > 0)
            outside_type_diff = np.any(target_flat_rgba[:, :, :3] != base_rgb, axis=-1) & ~(type_union_mask > 0)
            if not np.any(outside_type_diff) and np.any(diff_glyph):
                l4_msk = np.where(diff_glyph, 255, 0).astype(np.uint8)
                l4_rgb = np.where(diff_glyph[:, :, None], target_flat_rgba[:, :, :3], 0).astype(np.uint8)
            else:
                return {"reused": False, "reuse_mode": "type_composite_diverged_from_png", "tree_report": tree_rep, "layers": None}

    layers = [
        ("L1_Scene", np.ascontiguousarray(l1_rgb), np.ascontiguousarray(l1_msk)),
        ("L2_Product", np.ascontiguousarray(l2_rgb), np.ascontiguousarray(l2_msk)),
        ("L3_Material", np.ascontiguousarray(l3_rgb), np.ascontiguousarray(l3_msk)),
        ("L4_Vector", np.ascontiguousarray(l4_rgb), np.ascontiguousarray(l4_msk)),
    ]
    if rgba_sha256(composite_normal_layers(layers), apply_exif=False) != rgba_sha256(target_flat_rgba, apply_exif=False):
        return {"reused": False, "reuse_mode": "recomposite_hash_mismatch", "tree_report": tree_rep, "layers": None}

    reuse_mode = (
        "separated_editable_text_and_cutouts"
        if (has_text_separation and has_cutout_separation)
        else ("separated_editable_text_and_clean_base" if has_text_separation else "separated_cutout_and_patch_layers")
    )
    return {
        "reused": True,
        "reuse_mode": reuse_mode,
        "matched_shot_group": matched_group_name,
        "extracted_texts": extracted_texts,
        "reused_cutout_paths": reused_cutout_paths,
        "l2_nonzero_mask_px": int(np.sum(l2_msk > 0)),
        "l3_nonzero_mask_px": int(np.sum(l3_msk > 0)),
        "l4_nonzero_mask_px": int(np.sum(l4_msk > 0)),
        "clean_base_rgba": clean_under_text_rgba,
        "tree_report": tree_rep,
        "layers": layers,
    }


def extract_psd_clean_base_without_visible_text(psd_path: Path | str) -> tuple[np.ndarray | None, list[str]]:
    """
    If a designer PSD contains visible editable 'type' layers, composite the PSD with all visible
    'type' layers hidden in memory so the clean underlying product+scene base can be reused in L2
    without raster text-erasing artifacts!
    """
    psd_in = PSDImage.open(psd_path)
    extracted_texts: list[str] = []
    type_nodes: list[Any] = []

    for node in psd_in.descendants():
        if str(node.kind) == "type" and bool(node.visible):
            # Check all parent groups are visible too
            cur = node
            eff_vis = True
            while cur is not None and cur is not psd_in:
                if not bool(getattr(cur, "visible", True)):
                    eff_vis = False
                    break
                cur = getattr(cur, "parent", None)
            if eff_vis:
                type_nodes.append(node)
                txt = str(getattr(node, "text", "") or "").replace("\r", "\n").strip()
                if txt:
                    extracted_texts.append(txt)

    if not type_nodes:
        return None, []

    for n in type_nodes:
        n.visible = False
    comp_im = psd_in.composite(force=True)
    if comp_im is None:
        return None, extracted_texts
    clean_rgba = np.ascontiguousarray(np.asarray(comp_im.convert("RGBA"), dtype=np.uint8))
    return clean_rgba, extracted_texts


def read_layered_psd(psd_path: Path | str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    psd_in = PSDImage.open(psd_path)
    w, h = psd_in.width, psd_in.height
    out: list[tuple[str, np.ndarray, np.ndarray]] = []
    for ly in psd_in:
        clean_name = ly.name.rstrip("\x00")
        ly_pil = ly.topil()
        if ly_pil is None:
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            alpha = np.zeros((h, w), dtype=np.uint8)
        else:
            rgba = np.asarray(ly_pil.convert("RGBA"), dtype=np.uint8)
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            alpha = np.zeros((h, w), dtype=np.uint8)
            rgb[ly.top : ly.bottom, ly.left : ly.right] = rgba[:, :, :3]
            alpha[ly.top : ly.bottom, ly.left : ly.right] = rgba[:, :, 3]

        if ly.has_mask() and ly.mask is not None and ly.mask.topil() is not None:
            msk_raw = np.asarray(ly.mask.topil().convert("L"), dtype=np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            msk[ly.mask.top : ly.mask.bottom, ly.mask.left : ly.mask.right] = msk_raw
        else:
            msk = alpha
        out.append((clean_name, rgb, msk))
    return out
