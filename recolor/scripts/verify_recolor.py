#!/usr/bin/env python3
"""Verify a recolor result against the original.

Checks:
  1. size identical
  2. outside the recolor mask the image is unchanged (mean abs diff <= --max-outside, default 2)
  3. (optional) product color vs reference color: chroma difference dE(a*,b*) <= --max-de, default 8
     (lightness is reported but not judged: the scene lighting differs from the reference render)
     --ref ref.png --ref-pt x,y --out-pt x,y   (several pairs: separate with ';')
  4. (optional) --diag x0,y0,x1,y1 saves original|result side by side for the structure check
  5. (optional) --seam-box: new hard edges not in the original (jagged outline, grey ring round a lens, cut reflection)
  6. (optional) --uniform-box: backplate color uniformity (sun-bleached white patches left untinted)

If no --mask is given, the script reports where pixels changed (bounding box + %),
so you can confirm nothing outside the product moved.

Usage:
  python3 verify_recolor.py --orig 6.png --out out/6.png --mask out/6_mask.png \
      --ref 4.png --ref-pt 1300,900 --out-pt 1450,700 --diag 1100,300,1900,1500 --diag-out out/6_diag.png
Exit code 0 = all PASS, 1 = any FAIL.
"""
import argparse
import sys
from PIL import Image, ImageFilter
from _common import parse_box, parse_points, mean_color, delta_chroma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask")
    ap.add_argument("--max-outside", type=float, default=2.0)
    ap.add_argument("--ref")
    ap.add_argument("--ref-pt", default="")
    ap.add_argument("--out-pt", default="")
    ap.add_argument("--max-de", type=float, default=8.0)
    ap.add_argument("--text-box", default="", help="x0,y0,x1,y1[;x0,y0,x1,y1...] to check for anti-aliased text halo/sticking")
    ap.add_argument("--seam-box", default="", help="x0,y0,x1,y1[;...] around product outline, lenses, reflection: new hard edges")
    ap.add_argument("--max-seams", type=int, default=30)
    ap.add_argument("--uniform-box", default="", help="x0,y0,x1,y1[;...] inside the backplate/camera plateau, include the ring of plate around a lens but not the silver lens ring itself")
    ap.add_argument("--max-uneven", type=float, default=3.0)
    ap.add_argument("--diag")
    ap.add_argument("--diag-out")
    a = ap.parse_args()

    o = Image.open(a.orig).convert("RGB")
    r = Image.open(a.out).convert("RGB")
    ok = True

    if o.size != r.size:
        print(f"FAIL size: orig {o.size} vs out {r.size}")
        sys.exit(1)
    print(f"PASS size: {o.size}")

    w, h = o.size
    po, pr = o.load(), r.load()
    if a.mask:
        m = Image.new("L", (w, h), 0)
        for mp in a.mask.split(";"):
            mi = Image.open(mp).convert("L").resize((w, h))
            m = Image.composite(mi, m, mi)
        m = m.filter(ImageFilter.MaxFilter(9))
        pm = m.load()
        diff = n = 0
        worst = 0
        for y in range(0, h, 2):
            for x in range(0, w, 2):
                if pm[x, y] > 8:
                    continue
                c1, c2 = po[x, y], pr[x, y]
                dd = (abs(c1[0]-c2[0]) + abs(c1[1]-c2[1]) + abs(c1[2]-c2[2])) / 3
                diff += dd; n += 1; worst = max(worst, dd)
        mean = diff / max(n, 1)
        st = "PASS" if mean <= a.max_outside else "FAIL"
        ok &= st == "PASS"
        print(f"{st} outside-mask unchanged: mean abs diff {mean:.2f} (limit {a.max_outside}), worst pixel {worst:.0f}")
    else:
        xs, ys, cnt = [], [], 0
        for y in range(0, h, 2):
            for x in range(0, w, 2):
                c1, c2 = po[x, y], pr[x, y]
                if abs(c1[0]-c2[0]) + abs(c1[1]-c2[1]) + abs(c1[2]-c2[2]) > 24:
                    xs.append(x); ys.append(y); cnt += 1
        if cnt:
            print(f"INFO changed pixels: {cnt*4/(w*h)*100:.2f}% of image, bbox ({min(xs)},{min(ys)})-({max(xs)},{max(ys)}) -> confirm this is only the product/accent area")
        else:
            print("INFO no pixel changed noticeably")

    if a.ref and a.ref_pt and a.out_pt:
        ref = Image.open(a.ref).convert("RGB")
        for (rx, ry), (ox, oy) in zip(parse_points(a.ref_pt), parse_points(a.out_pt)):
            c_ref = mean_color(ref, int(rx), int(ry))
            c_out = mean_color(r, int(ox), int(oy))
            dc, dl = delta_chroma(c_ref, c_out)
            st = "PASS" if dc <= a.max_de else "FAIL"
            ok &= st == "PASS"
            print(f"{st} color ref({int(rx)},{int(ry)})={tuple(int(v) for v in c_ref)} vs out({int(ox)},{int(oy)})={tuple(int(v) for v in c_out)}  "
                  f"chroma dE(a*b*)={dc:.1f} (limit {a.max_de}); lightness diff {dl:+.1f} = scene lighting, info only")

    if a.text_box:
        for b_str in a.text_box.split(";"):
            if not b_str.strip():
                continue
            bx0, by0, bx1, by1 = parse_box(b_str)
            halo_cnt = 0
            for y in range(max(1, by0), min(h - 1, by1)):
                for x in range(max(1, bx0), min(w - 1, bx1)):
                    ro, go, bo = po[x, y]
                    rn, gn, bn = pr[x, y]
                    ch_o = max(ro, go, bo) - min(ro, go, bo)
                    lum_o = (ro + go + bo) / 3.0
                    lum_n = (rn + gn + bn) / 3.0
                    if 2 <= ch_o <= 28 and lum_o >= 200 and (lum_o - lum_n) > 35:
                        # Check if this pixel formed an artificial dark halo trench that didn't exist in orig
                        lo_l = sum(po[x - 1, y]) / 3.0
                        lo_r = sum(po[x + 1, y]) / 3.0
                        ln_l = sum(pr[x - 1, y]) / 3.0
                        ln_r = sum(pr[x + 1, y]) / 3.0
                        orig_monotonic = (lo_l >= lum_o >= lo_r - 3) or (lo_r >= lum_o >= lo_l - 3)
                        out_trench = (ln_l - lum_n > 18) and (ln_r - lum_n > 18)
                        if orig_monotonic and out_trench:
                            halo_cnt += 1
            st = "PASS" if halo_cnt <= 10 else "FAIL"
            ok &= st == "PASS"
            print(f"{st} text-halo check ({b_str}): {halo_cnt} darkened anti-aliased edge pixels (limit 10)")

    # 5. new hard edges that the original did not have: staircase/jagged outline, halo rings,
    #    reflection cut in two. Counts neighbour jumps that are > 40 levels stronger than in the original.
    if a.seam_box:
        for b_str in a.seam_box.split(";"):
            if not b_str.strip():
                continue
            bx0, by0, bx1, by1 = parse_box(b_str)
            seams = 0
            for y in range(max(0, by0), min(h - 1, by1)):
                for x in range(max(0, bx0), min(w - 1, bx1)):
                    for dx, dy in ((1, 0), (0, 1)):
                        o1, o2 = po[x, y], po[x + dx, y + dy]
                        n1, n2 = pr[x, y], pr[x + dx, y + dy]
                        jo = max(abs(o1[i] - o2[i]) for i in range(3))
                        jn = max(abs(n1[i] - n2[i]) for i in range(3))
                        if jn - jo > 40:
                            seams += 1
            st = "PASS" if seams <= a.max_seams else "FAIL"
            ok &= st == "PASS"
            print(f"{st} seam check ({b_str}): {seams} new hard-edge pixels (limit {a.max_seams}) -> jagged edge / ring / cut reflection if high")

    # 6. backplate uniformity: share of non-dark pixels whose a*b* is far from the box median (white patches, grey rings)
    if a.uniform_box:
        from _common import rgb_to_lab
        for b_str in a.uniform_box.split(";"):
            if not b_str.strip():
                continue
            bx0, by0, bx1, by1 = parse_box(b_str)
            ab = []
            for y in range(max(0, by0), min(h, by1), 2):
                for x in range(max(0, bx0), min(w, bx1), 2):
                    c = pr[x, y]
                    if max(c) < 70:
                        continue
                    _, la, lb = rgb_to_lab(c)
                    ab.append((la, lb))
            if not ab:
                continue
            ma = sorted(v[0] for v in ab)[len(ab) // 2]
            mb = sorted(v[1] for v in ab)[len(ab) // 2]
            off = sum(1 for la, lb in ab if ((la - ma) ** 2 + (lb - mb) ** 2) ** 0.5 > 10) / len(ab) * 100
            st = "PASS" if off <= a.max_uneven else "FAIL"
            ok &= st == "PASS"
            print(f"{st} uniform check ({b_str}): {off:.1f}% pixels off the plate color by dE(a*b*)>10 (limit {a.max_uneven}%)")

    if a.diag:
        b = parse_box(a.diag)
        c1, c2 = o.crop(b), r.crop(b)
        d = Image.new("RGB", (c1.width * 2 + 10, c1.height), "white")
        d.paste(c1, (0, 0)); d.paste(c2, (c1.width + 10, 0))
        path = a.diag_out or "verify_diag.png"
        d.save(path)
        print(f"INFO side-by-side saved {path}: check lens count/position, buttons, airbag corners, frame shape, no glowing rim")

    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
