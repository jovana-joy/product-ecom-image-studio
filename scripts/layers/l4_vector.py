#!/usr/bin/env python3
"""
L4 Vector Typography & Callout Layer:
- Pure SVG template rendering (Jinja2 with XML autoescape)
- Pure-Python TrueType/OpenType 'cmap' glyph coverage verification before rasterization
  (missing codepoint raises ValueError -> exit code 2 instead of silent blank tofu)
- Extracts actual rendered <text> content directly from compiled SVG XML for G3 byte verification
- Pinned resvg-py with skip_system_fonts=True + bundled SIL OFL NotoSans & NotoSansSC fonts
"""
from __future__ import annotations

import io
import struct
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
import resvg_py
from PIL import Image

DEFAULT_FONT_STACK = "Noto Sans, Noto Sans CJK SC, Noto Sans SC"

DEFAULT_BADGE_SVG_TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" width="{{ width }}" height="{{ height }}" viewBox="0 0 {{ width }} {{ height }}">
{% for item in elements %}
  {% if item.kind == "badge" %}
  <rect x="{{ item.x }}" y="{{ item.y }}" width="{{ item.w }}" height="{{ item.h }}" rx="{{ item.rx | default(16) }}" fill="{{ item.bg | default('#111827') }}" fill-opacity="{{ item.bg_opacity | default(0.88) }}"/>
  <text x="{{ item.x + (item.w // 2) }}" y="{{ item.text_y }}" text-anchor="middle" font-family="Noto Sans, Noto Sans CJK SC, Noto Sans SC" font-weight="{{ item.weight | default('bold') }}" font-size="{{ item.font_size | default(36) }}" fill="{{ item.color | default('#FFFFFF') }}">{{ item.text }}</text>
  {% elif item.kind == "headline" %}
  <text x="{{ item.x }}" y="{{ item.y }}" text-anchor="{{ item.anchor | default('start') }}" font-family="Noto Sans, Noto Sans CJK SC, Noto Sans SC" font-weight="{{ item.weight | default('bold') }}" font-size="{{ item.font_size | default(56) }}"{% if item.letter_spacing is defined %} letter-spacing="{{ item.letter_spacing }}"{% endif %}{% if item.opacity is defined %} fill-opacity="{{ item.opacity }}"{% endif %} fill="{{ item.color | default('#111827') }}">{{ item.text }}</text>
  {% elif item.kind == "callout_line" %}
  <line x1="{{ item.x1 }}" y1="{{ item.y1 }}" x2="{{ item.x2 }}" y2="{{ item.y2 }}" stroke="{{ item.stroke | default('#111827') }}" stroke-width="{{ item.stroke_width | default(3) }}"{% if item.stroke_opacity is defined %} stroke-opacity="{{ item.stroke_opacity }}"{% endif %}/>
  {% if item.start_dot_r is defined %}<circle cx="{{ item.x1 }}" cy="{{ item.y1 }}" r="{{ item.start_dot_r }}" fill="{{ item.stroke | default('#111827') }}"/>{% endif %}
  <circle cx="{{ item.x2 }}" cy="{{ item.y2 }}" r="{{ item.dot_r | default(6) }}" fill="{{ item.stroke | default('#111827') }}"/>
  {% endif %}
{% endfor %}
</svg>
"""


@lru_cache(maxsize=16)
def load_ttf_cmap_codepoints(font_path_str: str) -> frozenset[int]:
    """Parse TrueType/OpenType 'cmap' table (Formats 4 and 12) in pure Python stdlib."""
    data = Path(font_path_str).read_bytes()
    if len(data) < 12:
        raise ValueError(f"Invalid font file (too short): {font_path_str}")
    num_tables = struct.unpack_from(">H", data, 4)[0]
    cmap_offset = None
    for i in range(num_tables):
        tag, _, offset, _ = struct.unpack_from(">4sIII", data, 12 + i * 16)
        if tag == b"cmap":
            cmap_offset = offset
            break
    if cmap_offset is None:
        raise ValueError(f"Font missing 'cmap' table: {font_path_str}")

    _, num_sub = struct.unpack_from(">HH", data, cmap_offset)
    codepoints: set[int] = set()
    visited_sub_offsets: set[int] = set()

    for i in range(num_sub):
        _, _, rel_off = struct.unpack_from(">HHI", data, cmap_offset + 4 + i * 8)
        sub_off = cmap_offset + rel_off
        if sub_off in visited_sub_offsets or sub_off + 4 > len(data):
            continue
        visited_sub_offsets.add(sub_off)
        fmt = struct.unpack_from(">H", data, sub_off)[0]

        if fmt == 4 and sub_off + 14 <= len(data):
            seg_count_x2 = struct.unpack_from(">H", data, sub_off + 6)[0]
            seg_count = seg_count_x2 // 2
            end_pos = sub_off + 14
            start_pos = end_pos + seg_count_x2 + 2
            delta_pos = start_pos + seg_count_x2
            range_pos = delta_pos + seg_count_x2
            if range_pos + seg_count_x2 > len(data):
                continue
            end_codes = struct.unpack_from(f">{seg_count}H", data, end_pos)
            start_codes = struct.unpack_from(f">{seg_count}H", data, start_pos)
            id_deltas = struct.unpack_from(f">{seg_count}h", data, delta_pos)
            id_range_offsets = struct.unpack_from(f">{seg_count}H", data, range_pos)

            for s_idx in range(seg_count):
                sc, ec = start_codes[s_idx], end_codes[s_idx]
                if sc == 0xFFFF and ec == 0xFFFF:
                    continue
                ro = id_range_offsets[s_idx]
                delta = id_deltas[s_idx]
                if ro == 0:
                    for cp in range(sc, ec + 1):
                        if (cp + delta) & 0xFFFF:
                            codepoints.add(cp)
                else:
                    ro_addr = range_pos + s_idx * 2 + ro
                    for cp in range(sc, ec + 1):
                        g_addr = ro_addr + (cp - sc) * 2
                        if g_addr + 2 <= len(data):
                            gid = struct.unpack_from(">H", data, g_addr)[0]
                            if gid != 0 and ((gid + delta) & 0xFFFF) != 0:
                                codepoints.add(cp)

        elif fmt == 12 and sub_off + 16 <= len(data):
            num_groups = struct.unpack_from(">I", data, sub_off + 12)[0]
            grp_pos = sub_off + 16
            for g_idx in range(num_groups):
                pos = grp_pos + g_idx * 12
                if pos + 12 > len(data):
                    break
                start_cp, end_cp, start_gid = struct.unpack_from(">III", data, pos)
                for cp in range(start_cp, end_cp + 1):
                    if start_gid + (cp - start_cp) != 0:
                        codepoints.add(cp)

    return frozenset(codepoints)


def extract_svg_text_lines(svg_str: str) -> list[str]:
    """Parse compiled SVG XML and extract every non-empty <text> node's full rendered text."""
    root = ET.fromstring(svg_str)
    lines: list[str] = []
    for elem in root.iter():
        local_name = elem.tag.split("}", 1)[-1] if "}" in elem.tag else elem.tag
        if local_name == "text":
            full_txt = "".join(elem.itertext())
            if full_txt != "":
                lines.append(full_txt)
    return lines


def verify_glyph_coverage(text_lines: list[str], font_files: list[str]) -> None:
    covered: set[int] = set()
    for fp in font_files:
        covered.update(load_ttf_cmap_codepoints(fp))
    missing: list[str] = []
    for line in text_lines:
        for ch in line:
            if ch.isspace():
                continue
            if ord(ch) not in covered:
                missing.append(f"{ch!r} (U+{ord(ch):04X})")
    if missing:
        uniq = sorted(set(missing))
        raise ValueError(
            f"Bundled fonts do not cover character(s) {uniq}; add matching open-source font to config.yaml"
        )


def render_l4_vector_layer(
    width: int,
    height: int,
    font_files: list[Path | str],
    elements: list[dict[str, Any]] | None = None,
    svg_template_path: Path | str | None = None,
    template_context: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    elems = list(elements or [])
    resolved_fonts = [str(Path(f).resolve()) for f in font_files]
    for fp in resolved_fonts:
        if not Path(fp).is_file():
            raise FileNotFoundError(f"Locked L4 font file missing: {fp}")

    if not elems and svg_template_path is None:
        return (
            np.zeros((height, width, 3), dtype=np.uint8),
            np.zeros((height, width), dtype=np.uint8),
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"/>',
            [],
        )

    env = jinja2.Environment(autoescape=True, undefined=jinja2.StrictUndefined)
    tpl_str = Path(svg_template_path).read_text(encoding="utf-8") if svg_template_path is not None else DEFAULT_BADGE_SVG_TEMPLATE
    tpl = env.from_string(tpl_str)
    ctx = {"width": width, "height": height, "elements": elems, **(template_context or {})}
    svg_str = tpl.render(**ctx)

    rendered_lines = extract_svg_text_lines(svg_str)
    verify_glyph_coverage(rendered_lines, resolved_fonts)

    png_raw = resvg_py.svg_to_bytes(
        svg_string=svg_str,
        width=width,
        height=height,
        skip_system_fonts=True,
        font_files=resolved_fonts,
        font_family=DEFAULT_FONT_STACK,
        sans_serif_family=DEFAULT_FONT_STACK,
    )
    png_bytes = bytes(png_raw)
    rgba = np.ascontiguousarray(np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"), dtype=np.uint8))
    return np.ascontiguousarray(rgba[:, :, :3]), np.ascontiguousarray(rgba[:, :, 3]), svg_str, rendered_lines
