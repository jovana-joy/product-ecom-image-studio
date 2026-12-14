#!/usr/bin/env python3
"""Paste an AI-recolored crop back onto the full-resolution original, aligned and feathered.

AI generators return the crop at a different size/offset. This finds the affine
(scale x/y + offset) that best matches an UNCHANGED anchor area (face, hair, sky, lenses),
then composites only inside a feathered polygon/rect.

Usage:
  python3 register_patch.py --base orig_or_wip.png --patch ai_crop.jpg --box 339,866,647,1199 \
      --anchor 50,20,260,130 --paste-rect 42,130,268,265 --feather 4 --out result.png [--save-diag diag.png]

  --box         where the crop came from in --base (x0,y0,x1,y1)
  --anchor      area INSIDE the crop (crop coords) that the AI did not change, used for matching
  --paste-rect  area inside the crop to take from the patch (or --paste-poly "x,y;x,y;...")
  --params      skip search, give "sx,dx,sy,dy" (patch_x = crop_x*sx+dx)
Prints the found params and the residual error (lower is better; >35 = check visually).
"""
import argparse
from PIL import Image, ImageDraw, ImageFilter
from _common import parse_box, parse_points


def score(po, pa, aw, ah, anchor, sx, dx, sy, dy, step):
    x0, y0, x1, y1 = anchor
    err = n = 0
    for y in range(y0, y1, step):
        ay = int(y * sy + dy)
        if not 0 <= ay < ah:
            continue
        for x in range(x0, x1, step):
            ax = int(x * sx + dx)
            if not 0 <= ax < aw:
                continue
            c1, c2 = po[x, y], pa[ax, ay]
            err += abs(c1[0]-c2[0]) + abs(c1[1]-c2[1]) + abs(c1[2]-c2[2]); n += 1
    return err / n if n > 50 else 1e9


def search(crop, patch, anchor):
    cw, ch = crop.size
    pw, ph = patch.size
    po, pa = crop.load(), patch.load()
    bx, by = pw / cw, ph / ch
    best = (1e18, None)
    # coarse: allow aspect drift (AI often pads/crops one axis)
    for sxf in [bx * (0.80 + 0.04 * i) for i in range(11)]:
        for syf in [by * (0.80 + 0.04 * i) for i in range(11)]:
            for dx in range(int(-0.15 * pw), int(0.15 * pw) + 1, max(2, pw // 50)):
                for dy in range(int(-0.15 * ph), int(0.15 * ph) + 1, max(2, ph // 50)):
                    e = score(po, pa, pw, ph, anchor, sxf, dx, syf, dy, 16)
                    if e < best[0]:
                        best = (e, (sxf, dx, syf, dy))
    e0, (sx, dx, sy, dy) = best
    for rng, st in ((0.06, 0.01), (0.012, 0.003), (0.004, 0.001)):  # fine, three passes
        k = int(rng / st)
        for sxf in [sx * (1 + st * i) for i in range(-k, k + 1)]:
            for syf in [sy * (1 + st * i) for i in range(-k, k + 1)]:
                for ddx in range(-max(4, pw // 60), max(4, pw // 60) + 1, 2):
                    for ddy in range(-max(4, ph // 60), max(4, ph // 60) + 1, 2):
                        e = score(po, pa, pw, ph, anchor, sxf, dx + ddx, syf, dy + ddy, 6)
                        if e < best[0]:
                            best = (e, (sxf, dx + ddx, syf, dy + ddy))
        e0, (sx, dx, sy, dy) = best
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--box", required=True)
    ap.add_argument("--anchor")
    ap.add_argument("--params")
    ap.add_argument("--paste-rect")
    ap.add_argument("--paste-poly")
    ap.add_argument("--radius", type=int, default=12)
    ap.add_argument("--feather", type=float, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-diag")
    ap.add_argument("--quality", type=int, default=98)
    a = ap.parse_args()

    src = Image.open(a.base)
    base = src.convert("RGB")
    patch = Image.open(a.patch).convert("RGB")
    box = parse_box(a.box)
    crop = base.crop(box)
    cw, ch = crop.size

    if a.params:
        sx, dx, sy, dy = (float(v) for v in a.params.split(","))
        err = None
    else:
        if not a.anchor:
            raise SystemExit("need --anchor (unchanged area in crop coords) or --params")
        err, (sx, dx, sy, dy) = search(crop, patch, parse_box(a.anchor))
    print(f"params sx={sx:.4f} dx={dx:.1f} sy={sy:.4f} dy={dy:.1f}" + (f"  residual={err:.1f}" + ("  (check visually)" if err > 35 else "") if err is not None else ""))

    aligned = patch.transform((cw, ch), Image.Transform.AFFINE, (sx, 0, dx, 0, sy, dy), resample=Image.Resampling.BICUBIC)
    m = Image.new("L", (cw, ch), 0)
    dr = ImageDraw.Draw(m)
    if a.paste_poly:
        dr.polygon(parse_points(a.paste_poly), fill=255)
    elif a.paste_rect:
        dr.rounded_rectangle(parse_box(a.paste_rect), radius=a.radius, fill=255)
    else:
        dr.rectangle((0, 0, cw, ch), fill=255)
    if a.feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(a.feather))
    comp = Image.composite(aligned, crop, m)
    out = base.copy()
    out.paste(comp, box[:2])
    if src.mode == "RGBA":
        out.putalpha(src.getchannel("A"))
    if a.out.lower().endswith((".jpg", ".jpeg")):
        out.convert("RGB").save(a.out, quality=a.quality, subsampling=0)
    else:
        out.save(a.out)
    if a.save_diag:
        diag = Image.new("RGB", (cw * 2 + 10, ch), "white")
        diag.paste(crop, (0, 0)); diag.paste(comp, (cw + 10, 0))
        diag.save(a.save_diag)
        print(f"side-by-side (orig | result) saved {a.save_diag}  -> compare structure: lens count/position, buttons, corners, frame shape, no glowing rim")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
