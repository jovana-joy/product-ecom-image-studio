#!/usr/bin/env python3
"""Apply a .cube LUT only inside a selection, keep every other pixel untouched.

Selection = (boxes or polygon or a mask file) AND (optional source-color filter) MINUS protections.

Usage examples:
  # recolor orange product + orange title text inside two boxes
  python3 recolor_apply.py --image 6.png --lut o2b.cube --out out/6.png \
      --boxes "1100,300,1900,1500;80,120,900,330" --hue 0-60 --min-sat 0.25 \
      --protect-dark 70 --save-mask out/6_mask.png

  # use a hand-made mask (white = recolor)
  python3 recolor_apply.py --image a.png --lut o2b.cube --mask m.png --out out/a.png

Options:
  --hue A-B        keep pixels whose hue (deg) is in [A,B]; wraps if A>B (e.g. 330-40)
  --min-sat S      HLS saturation floor for the hue filter (0..1)
  --include-neutral L   also take low-chroma pixels (max-min < 70) with lightness >= L inside the product
                        (frosted backplate / camera plateau that must pick up the tint)
  --protect-dark V      never touch pixels with max(r,g,b) < V (lenses, holes)
  --protect-skin        skip skin-like pixels (r>g>b, hue 5-35, sat 0.2-0.75)
  --grow N / --feather F   dilate then blur the mask (px)
"""
import argparse
import colorsys
from PIL import Image, ImageDraw, ImageFilter
from _common import parse_boxes, parse_points, read_cube, cube_to_filter


def in_hue(deg, lo, hi):
    return lo <= deg <= hi if lo <= hi else (deg >= lo or deg <= hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--lut", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boxes", default="")
    ap.add_argument("--poly", default="", help="x,y;x,y;... polygon region")
    ap.add_argument("--mask", help="L-mode mask file, white = recolor")
    ap.add_argument("--exclude", default="", help="x0,y0,x1,y1;... ellipses never touched (flash, logo, lens)")
    ap.add_argument("--hue", default="")
    ap.add_argument("--min-sat", type=float, default=0.0)
    ap.add_argument("--min-chroma", type=int, default=12, help="max(r,g,b)-min(r,g,b) floor for the hue filter; stops near-white/near-black noise being picked")
    ap.add_argument("--include-neutral", type=float, default=None)
    ap.add_argument("--edge-margin", type=int, default=12,
                    help="with --include-neutral: drop colored pixels more than N px outside the solid product edge (glow on background); -1 = off")
    ap.add_argument("--fill-product", action="store_true",
                    help="select EVERY pixel inside the solid product outline (frame, highlights, backplate) instead of per-pixel color tests; "
                         "pair with build_lut.py --unified. Keeps edges and bevels continuous")
    ap.add_argument("--neutral-anywhere", action="store_true",
                    help="allow neutral pixels anywhere in the region (default: only between the product edges on each row)")
    ap.add_argument("--protect-dark", type=int, default=0)
    ap.add_argument("--protect-skin", action="store_true")
    ap.add_argument("--grow", type=int, default=1)
    ap.add_argument("--feather", type=float, default=1.5)
    ap.add_argument("--save-mask")
    ap.add_argument("--quality", type=int, default=98)
    a = ap.parse_args()

    src = Image.open(a.image)
    has_alpha = src.mode in ("RGBA", "LA")
    im = src.convert("RGB")
    w, h = im.size
    p = im.load()

    region = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(region)
    for b in parse_boxes(a.boxes):
        d.rectangle(b, fill=255)
    if a.poly:
        d.polygon(parse_points(a.poly), fill=255)
    if a.mask:
        m = Image.open(a.mask).convert("L").resize((w, h))
        region = Image.composite(m, region, m) if (a.boxes or a.poly) else m
    if not (a.boxes or a.poly or a.mask):
        region = Image.new("L", (w, h), 255)
    for b in parse_boxes(a.exclude):
        ImageDraw.Draw(region).ellipse(b, fill=0)
    pr = region.load()

    lo = hi = None
    if a.hue:
        lo, hi = (float(v) for v in a.hue.split("-"))

    sel = Image.new("L", (w, h), 0)
    ps = sel.load()
    count = 0
    neutral_px = []
    rows = {}
    cols = {}

    def inside(x, y, m):
        rs, cs = rows.get(y), cols.get(x)
        in_r = rs is not None and rs[1] - rs[0] > 25 and rs[0] - m <= x <= rs[1] + m
        in_c = cs is not None and cs[1] - cs[0] > 25 and cs[0] - m <= y <= cs[1] + m
        if rs is not None and cs is not None and (rs[1] - rs[0] > 25) and (cs[1] - cs[0] > 25):
            return in_r and in_c
        return in_r or in_c
    for y in range(h):
        for x in range(w):
            if pr[x, y] < 128:
                continue
            r, g, b = p[x, y]
            if max(r, g, b) < a.protect_dark:
                continue
            hh, ll, ss = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
            deg = hh * 360
            if a.protect_skin and r > g > b and 5 <= deg <= 35 and 0.2 <= ss <= 0.75 and ll > 0.45:
                continue
            ok = True
            if lo is not None:
                ok = in_hue(deg, lo, hi) and ss >= a.min_sat and (max(r, g, b) - min(r, g, b)) >= a.min_chroma
                if not ok and a.include_neutral is not None and (max(r, g, b) - min(r, g, b)) < 70 and ll >= a.include_neutral:
                    neutral_px.append((x, y))
                    continue
            if ok:
                ps[x, y] = 255
                count += 1
                if ss >= 0.35 and (max(r, g, b) - min(r, g, b)) >= 45:  # solid product color, not sky/cloud noise
                    mn, mx = rows.get(y, (x, x))
                    rows[y] = (min(mn, x), max(mx, x))
                    mn, mx = cols.get(x, (y, y))
                    cols[x] = (min(mn, y), max(mx, y))

    if a.fill_product:
        # Bridge short specular-glare notches along the product outline using straight chords
        for span in (rows, cols):
            orig = dict(span)
            for k in list(orig.keys()):
                mn, mx = orig[k]
                for d in range(1, 26):
                    a0, b0 = orig.get(k - d), orig.get(k + d)
                    if a0 is not None and b0 is not None and (a0[1] - a0[0] > 25) and (b0[1] - b0[0] > 25):
                        if abs(a0[0] - b0[0]) <= d * 3:
                            mn = min(mn, (a0[0] + b0[0]) // 2)
                        if abs(a0[1] - b0[1]) <= d * 3:
                            mx = max(mx, (a0[1] + b0[1]) // 2)
                span[k] = (mn, mx)
        orig_sel = sel.load()
        sel = Image.new("L", (w, h), 0)
        ps = sel.load()
        count = 0
        for y in range(h):
            rs = rows.get(y)
            for x in range(w):
                if pr[x, y] < 128:
                    continue
                r, g, b = p[x, y]
                if max(r, g, b) < a.protect_dark:
                    continue
                if orig_sel[x, y] or inside(x, y, 0):
                    # Near the outer scanline boundary, never pull in cool sky/background pixels that failed the hue test
                    if not orig_sel[x, y] and rs is not None and (x < rs[0] + 16 or x > rs[1] - 16) and (b > r + 8):
                        continue
                    ps[x, y] = 255
                    count += 1
        neutral_px = []

    # drop stray glow/bloom pixels lying beyond the solid product edge on that row
    if a.include_neutral is not None and a.edge_margin >= 0 and not a.fill_product:
        dropped = 0
        for y in range(h):
            for x in range(w):
                if ps[x, y] and not inside(x, y, a.edge_margin):
                    ps[x, y] = 0
                    dropped += 1
        count -= dropped

    # neutrals (frosted backplate) only between the product's own edges on that row,
    # so clouds / white text next to the product are never tinted
    for x, y in neutral_px:
        if a.neutral_anywhere:
            ok = True
        else:
            ok = inside(x, y, 0)
        if ok:
            ps[x, y] = 255
            count += 1

    if a.grow > 0:
        sel = sel.filter(ImageFilter.MaxFilter(a.grow * 2 + 1))
    if a.feather > 0:
        sel = sel.filter(ImageFilter.GaussianBlur(a.feather))

    size, vals = read_cube(a.lut)
    recol = im.filter(cube_to_filter(size, vals))
    out = Image.composite(recol, im, sel)
    if has_alpha:
        out.putalpha(src.getchannel("A"))
    if a.out.lower().endswith((".jpg", ".jpeg")):
        out.convert("RGB").save(a.out, quality=a.quality, subsampling=0)
    else:
        out.save(a.out)
    if a.save_mask:
        sel.save(a.save_mask)
    print(f"selected {count} px ({count / (w*h) * 100:.2f}%), saved {a.out}" + (f", mask {a.save_mask}" if a.save_mask else ""))


if __name__ == "__main__":
    main()
