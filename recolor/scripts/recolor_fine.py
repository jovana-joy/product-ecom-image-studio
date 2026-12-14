#!/usr/bin/env python3
"""Fine recolor = the method that produced the approved blue batch, generalised to any target color.

Four rules are built in (do not work around them):
  1. Outer edge: no magic-wand cut, no MaxFilter. Inside a loose hull, every pixel is blended by its OWN
     source-color strength (hue weight x chroma weight), so the original anti-aliasing is kept 1:1.
  2. Reflections / soft shadows under the product: they go through the SAME outer mapping as the frame
     (put them inside --hull, never cut them off with a separate mask or a second LUT).
  3. Backplate / camera plateau (--interior): NO chroma gate. Every non-dark pixel there gets the target
     plate color by lightness, so sun-bleached near-white highlights are tinted too (no white patches).
  4. Lenses: never punch circles. Dark pixels (glass, LiDAR, mic, cut-outs) are skipped by a SOFT
     darkness weight (--protect-dark). Only the flash may be listed in --exclude.

Colors come from sample points: --src-tpu-pt / --src-plate-pt on the original image,
--ref-tpu-pt / --ref-plate-pt on the reference (target color) image.

Example:
  python3 recolor_fine.py --image 5.png --ref 3.png --out 5_red.png \
      --src-tpu-pt 790,700 --src-plate-pt 1000,900 --ref-tpu-pt 875,650 --ref-plate-pt 1200,1000 \
      --hull "700,350;1290,350;1300,1560;690,1560|80,90;1700,90;1700,330;80,330" \
      --interior "800,400;1250,400;1250,1460;800,1460" \
      --exclude "1160,470,1202,512" --save-mask m.png
  Optional light text (dark target on dark background): --text-hull "poly" --ref-text-pt x,y
"""
import argparse
import colorsys
from PIL import Image, ImageDraw, ImageFilter, ImageChops
from _common import parse_boxes, parse_points, mean_color


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def hls(c):
    return colorsys.rgb_to_hls(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0)


def curve(l, a, b, top):
    """Monotone piecewise-linear lightness curve through (0,0), (a,b), (1,top). Continuous => no ripples."""
    if l <= a:
        return l * b / max(a, 1e-6)
    return b + (l - a) * (top - b) / max(1.0 - a, 1e-6)


def hue_weight(deg, lo, hi, soft=18.0):
    """1 inside [lo,hi] (wrapping), fading to 0 over `soft` degrees outside."""
    def dist(d):
        if lo <= hi:
            if lo <= d <= hi:
                return 0.0
            return min(abs(d - lo), abs(d - hi), 360 - abs(d - lo), 360 - abs(d - hi))
        if d >= lo or d <= hi:
            return 0.0
        return min(abs(d - lo), abs(d - hi))
    return clamp(1.0 - dist(deg) / soft)


def polys_mask(size, spec, blur):
    m = Image.new("L", size, 0)
    if spec:
        d = ImageDraw.Draw(m)
        for poly in spec.split("|"):
            if poly.strip():
                d.polygon(parse_points(poly), fill=255)
    return m.filter(ImageFilter.GaussianBlur(blur)) if blur > 0 else m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ref", required=True, help="reference image in the target color")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src-tpu-pt", required=True)
    ap.add_argument("--src-plate-pt", required=True)
    ap.add_argument("--ref-tpu-pt", required=True)
    ap.add_argument("--ref-plate-pt", required=True)
    ap.add_argument("--hull", required=True, help="loose polygons (product + its reflection + same-color text), '|' separated")
    ap.add_argument("--interior", default="", help="backplate / camera plateau polygons, '|' separated")
    ap.add_argument("--exclude", default="", help="flash ellipses ONLY: x0,y0,x1,y1;...")
    ap.add_argument("--src-hue", default="0-72", help="source hue range in degrees, wraps if A>B (orange 0-72, blue 190-250)")
    ap.add_argument("--chroma-full", type=float, default=0.08, help="source chroma (max-min, 0..1) at which outer weight reaches 1")
    ap.add_argument("--protect-dark", type=int, default=70, help="max(r,g,b) below this keeps the original (soft over 20 levels)")
    ap.add_argument("--highlight-keep", type=float, default=0.35,
                    help="interior: how much of a pure-white highlight survives above the plate lightness (0 = flat plate)")
    ap.add_argument("--text-hull", default="", help="polygons of same-color text that must use a lighter tone")
    ap.add_argument("--ref-text-pt", default="", help="point on --ref (or any light tone of the same family) for --text-hull")
    ap.add_argument("--hull-feather", type=float, default=2.0)
    ap.add_argument("--save-mask")
    ap.add_argument("--quality", type=int, default=98)
    a = ap.parse_args()

    src = Image.open(a.image)
    has_alpha = src.mode in ("RGBA", "LA")
    im = src.convert("RGB")
    ref = Image.open(a.ref).convert("RGB")
    w, h = im.size

    def pt(img, s):
        x, y = parse_points(s)[0]
        return mean_color(img, int(x), int(y), r=5)

    s_tpu_h, s_tpu_l, s_tpu_s = hls(pt(im, a.src_tpu_pt))
    _, s_pl_l, _ = hls(pt(im, a.src_plate_pt))
    r_tpu_h, r_tpu_l, r_tpu_s = hls(pt(ref, a.ref_tpu_pt))
    r_pl_h, r_pl_l, r_pl_s = hls(pt(ref, a.ref_plate_pt))
    lo, hi = (float(v) for v in a.src_hue.split("-"))
    sat_ratio = r_tpu_s / max(s_tpu_s, 1e-3)

    def outer_target(l, s, th, tl_anchor, ts_ratio):
        # lightness: keep relative position to the source TPU tone; brighter blends (edge AA, glare) climb to white
        tl = curve(l, s_tpu_l, tl_anchor, 1.0)
        ts = clamp(s * ts_ratio)
        return colorsys.hls_to_rgb(th, tl, ts)

    def make_outer(th, tl_anchor, ts_ratio):
        def f(r, g, b):
            hh, l, s = colorsys.rgb_to_hls(r, g, b)
            ch = max(r, g, b) - min(r, g, b)
            wgt = hue_weight(hh * 360.0, lo, hi) * clamp(ch / a.chroma_full)
            if wgt <= 0.0:
                return (r, g, b)
            nr, ng, nb = outer_target(l, s, th, tl_anchor, ts_ratio)
            return (r + (nr - r) * wgt, g + (ng - g) * wgt, b + (nb - b) * wgt)
        return f

    outer_fn = make_outer(r_tpu_h, r_tpu_l, sat_ratio)
    top_plate = r_pl_l + (1.0 - r_pl_l) * a.highlight_keep
    pd = a.protect_dark / 255.0

    def interior_fn(r, g, b):
        hh, l, s = colorsys.rgb_to_hls(r, g, b)
        deg = hh * 360.0
        # saturated source TPU inside the interior polygon keeps the frame mapping
        tpu_w = hue_weight(deg, lo, hi) * clamp((s - 0.42) / 0.20) * clamp((max(r, g, b) - min(r, g, b)) / a.chroma_full)
        orr, og, ob = outer_fn(r, g, b)
        # plate: no chroma gate, every non-dark pixel by lightness
        pl = curve(l, s_pl_l, r_pl_l, top_plate)
        ps = r_pl_s * (1.0 - clamp((l - 0.97) / 0.03))  # only true specular white loses saturation
        pr_, pg, pb = colorsys.hls_to_rgb(r_pl_h, pl, ps)
        nr = pr_ + (orr - pr_) * tpu_w
        ng = pg + (og - pg) * tpu_w
        nb = pb + (ob - pb) * tpu_w
        dark_w = clamp((max(r, g, b) - pd) / (20.0 / 255.0))  # soft lens/hole protection, no circles
        return (r + (nr - r) * dark_w, g + (ng - g) * dark_w, b + (nb - b) * dark_w)

    lut_outer = ImageFilter.Color3DLUT.generate(33, outer_fn)
    lut_inner = ImageFilter.Color3DLUT.generate(33, interior_fn)
    im_outer = im.filter(lut_outer)
    im_inner = im.filter(lut_inner)

    hull = polys_mask((w, h), a.hull, a.hull_feather)
    inner = polys_mask((w, h), a.interior, 3.0)
    flash = Image.new("L", (w, h), 0)
    for b in parse_boxes(a.exclude):
        ImageDraw.Draw(flash).ellipse(b, fill=255)
    flash = flash.filter(ImageFilter.GaussianBlur(1.0))
    keep = ImageChops.invert(flash)

    res = Image.composite(im_inner, im_outer, inner)
    res = Image.composite(res, im, ImageChops.multiply(hull, keep))

    if a.text_hull and a.ref_text_pt:
        t_h, t_l, t_s = hls(pt(ref, a.ref_text_pt))
        lut_text = ImageFilter.Color3DLUT.generate(33, make_outer(t_h, t_l, t_s / max(s_tpu_s, 1e-3)))
        tm = polys_mask((w, h), a.text_hull, 1.0)
        res = Image.composite(im.filter(lut_text), res, tm)

    if has_alpha:
        res.putalpha(src.getchannel("A"))
    if a.out.lower().endswith((".jpg", ".jpeg")):
        res.convert("RGB").save(a.out, quality=a.quality, subsampling=0)
    else:
        res.save(a.out)
    if a.save_mask:
        ImageChops.lighter(ImageChops.multiply(hull, keep), inner).save(a.save_mask)
    print(f"src TPU hls=({s_tpu_h*360:.0f},{s_tpu_l:.2f},{s_tpu_s:.2f}) plate L={s_pl_l:.2f} -> "
          f"ref TPU hls=({r_tpu_h*360:.0f},{r_tpu_l:.2f},{r_tpu_s:.2f}) plate hls=({r_pl_h*360:.0f},{r_pl_l:.2f},{r_pl_s:.2f}); saved {a.out}")


if __name__ == "__main__":
    main()
