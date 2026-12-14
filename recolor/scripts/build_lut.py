#!/usr/bin/env python3
"""Learn a smooth 3D color LUT from two pixel-aligned master renders
(same camera, same product, different product color).

Usage:
  python3 build_lut.py --src 1.png --dst 2.png --out orange_to_blue.cube [--mask product_mask.png] [--size 33]

Model (luminance-preserving, smooth):
  * product pixels = pixels that changed between the masters (or --mask).
  * source hue = circular mean hue of the saturated changed pixels (e.g. orange ~20 deg).
  * two groups: "colored" (saturated, near source hue = TPU frame, text) and
    "neutral" (low saturation = frosted backplate / camera plateau that takes the target tint).
  * per group: target luminance = a * source luminance + b (least squares), so the original
    shading / highlights / 3D form are kept; target chroma is learned per target-luminance bin.
  * each LUT cell blends the two groups by hue closeness and chroma, identity elsewhere
    (lenses, skin, sky stay as they are; the selection in recolor_apply.py limits it further).

Checks printed: alignment of the masters, source hue, number of samples per curve.
"""
import argparse
import colorsys
import math
from PIL import Image
from _common import write_cube

LB, SB = 48, 6  # lightness bins, saturation bins (colored curve)


def hue_dist(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def fill_1d(vals):
    """vals: list of (rgb or None). Linear interpolation, edge extension."""
    idx = [i for i, v in enumerate(vals) if v is not None]
    if not idx:
        return None
    out = list(vals)
    for i in range(len(out)):
        if out[i] is not None:
            continue
        lo = max([j for j in idx if j < i], default=None)
        hi = min([j for j in idx if j > i], default=None)
        if lo is None:
            out[i] = vals[hi]
        elif hi is None:
            out[i] = vals[lo]
        else:
            t = (i - lo) / (hi - lo)
            out[i] = tuple(vals[lo][k] * (1 - t) + vals[hi][k] * t for k in range(3))
    sm = []
    for i in range(len(out)):  # 3-tap smoothing
        a, b, c = out[max(0, i - 1)], out[i], out[min(len(out) - 1, i + 1)]
        sm.append(tuple((a[k] + 2 * b[k] + c[k]) / 4 for k in range(3)))
    return sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="master in the ORIGINAL color")
    ap.add_argument("--dst", required=True, help="master in the TARGET color, pixel-aligned with --src")
    ap.add_argument("--out", required=True, help="output .cube path")
    ap.add_argument("--mask", help="optional L-mode mask: white = product pixels to learn from")
    ap.add_argument("--size", type=int, default=33)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--hue-width", type=float, default=40.0, help="deg around source hue treated as product color")
    ap.add_argument("--unified", action="store_true",
                    help="ONE continuous luminance map for the whole product (frame + backplate). Use with recolor_apply.py --fill-product. "
                         "Avoids watery patches / broken edges where frame highlights and backplate meet (recommended for translucent cases)")
    a = ap.parse_args()

    src = Image.open(a.src).convert("RGB")
    dst = Image.open(a.dst).convert("RGB")
    if src.size != dst.size:
        raise SystemExit(f"FAIL: masters differ in size {src.size} vs {dst.size}")
    w, h = src.size
    ps, pd = src.load(), dst.load()
    pm = Image.open(a.mask).convert("L").resize(src.size).load() if a.mask else None

    diff = n = 0
    for y in list(range(0, 20)) + list(range(h - 20, h)):
        for x in range(0, w, 7):
            s, d = ps[x, y], pd[x, y]
            diff += sum(abs(i - j) for i, j in zip(s, d)); n += 3
    align = diff / max(n, 1)
    print(f"alignment (border mean abs diff): {align:.2f}  {'OK' if align < 6 else 'WARN: masters may not be pixel-aligned'}")

    samples = []
    sx = sy = 0.0
    for y in range(0, h, a.step):
        for x in range(0, w, a.step):
            s, d = ps[x, y], pd[x, y]
            if pm is not None:
                if pm[x, y] < 128:
                    continue
            elif sum(abs(i - j) for i, j in zip(s, d)) < 30:
                continue
            hh, ll, ss = colorsys.rgb_to_hls(s[0] / 255, s[1] / 255, s[2] / 255)
            samples.append((hh * 360, ll, ss, d, s))
            if ss > 0.45:
                sx += math.cos(math.radians(hh * 360)) * ss
                sy += math.sin(math.radians(hh * 360)) * ss
    if not samples:
        raise SystemExit("FAIL: no changed pixels between masters")
    src_hue = math.degrees(math.atan2(sy, sx)) % 360
    print(f"source hue: {src_hue:.1f} deg, product samples: {len(samples)}")

    # ---- luminance-preserving transfer: shading of the original is kept, only color is replaced ----
    def Y(c):
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]

    groups = {"colored": [], "neutral": []}
    for deg, ll, ss, d, s in samples:
        if ss >= 0.30 and hue_dist(deg, src_hue) <= a.hue_width:
            groups["colored"].append((Y(s), d))
        elif ss < 0.25:
            groups["neutral"].append((Y(s), d))
    print(f"colored samples: {len(groups['colored'])}, neutral (backplate) samples: {len(groups['neutral'])}")

    if a.unified:
        groups = {"colored": groups["colored"] + groups["neutral"], "neutral": []}
    models = {}
    for name, pts in groups.items():
        if len(pts) < 500:
            models[name] = None
            continue
        n_ = len(pts)
        mx = sum(p[0] for p in pts) / n_
        my = sum(Y(p[1]) for p in pts) / n_
        vxx = sum((p[0] - mx) ** 2 for p in pts) / n_
        vxy = sum((p[0] - mx) * (Y(p[1]) - my) for p in pts) / n_
        slope = max(0.25, min(2.5, vxy / vxx if vxx > 1e-6 else 1.0))
        icpt = my - slope * mx
        # chroma (color offset from grey) of the target, per target-luminance bin
        bins = [[0, 0, 0, 0] for _ in range(LB)]
        for _, d in pts:
            yd = Y(d)
            bi = min(LB - 1, int(yd / 256 * LB))
            b_ = bins[bi]
            b_[0] += d[0] - yd; b_[1] += d[1] - yd; b_[2] += d[2] - yd; b_[3] += 1
        chroma = fill_1d([(b_[0] / b_[3], b_[1] / b_[3], b_[2] / b_[3]) if b_[3] >= 20 else None for b_ in bins])
        models[name] = (slope, icpt, chroma)
        print(f"  {name}: target_Y = {slope:.3f} * src_Y + {icpt:.1f}")
    if models["colored"] is None:
        raise SystemExit("FAIL: too few saturated source-color pixels")

    def apply_model(m, rgb255):
        slope, icpt, chroma = m
        yt = max(0.0, min(255.0, slope * Y(rgb255) + icpt))
        ch = chroma[min(LB - 1, int(yt / 256 * LB))]
        return tuple(yt + ch[k] for k in range(3))

    N = a.size
    table = []
    for bi in range(N):
        for gi in range(N):
            for ri in range(N):
                r, g, b = ri / (N - 1), gi / (N - 1), bi / (N - 1)
                rgb = (r * 255, g * 255, b * 255)
                hh, ll, ss = colorsys.rgb_to_hls(r, g, b)
                deg = hh * 360
                wh = max(0.0, min(1.0, (a.hue_width + 15 - hue_dist(deg, src_hue)) / 30.0))
                chroma_v = max(r, g, b) - min(r, g, b)  # 0..1, unlike HLS sat it stays low for tinted whites
                if a.unified:
                    wn = max(0.0, min(1.0, (0.30 - chroma_v) / 0.12))
                    wc = 1.0 - (1.0 - wh) * (1.0 - wn)
                    tc = apply_model(models["colored"], rgb)
                    out = tuple((tc[k] * wc + rgb[k] * (1 - wc)) / 255 for k in range(3))
                else:
                    # Coverage-preserving transfer for text, callout lines, and soft surface reflections:
                    # zero-chroma background pixels stay 100% identity; anti-aliased edges and soft shadows
                    # scale luminance shift and target chroma proportionally to source chroma coverage alpha.
                    alpha = wh * max(0.0, min(1.0, (chroma_v - 0.04) / 0.61))
                    w_replace = wh * max(0.0, min(1.0, (chroma_v - 0.04) / 0.08))
                    slope, icpt, chroma = models["colored"]
                    y_orig = Y(rgb)
                    y_target = max(0.0, min(255.0, slope * y_orig + icpt))
                    y_out = (1.0 - alpha) * y_orig + alpha * y_target
                    ch = chroma[min(LB - 1, int(y_target / 256 * LB))]
                    tc = tuple(y_out + alpha * ch[k] for k in range(3))
                    out = tuple((tc[k] * w_replace + rgb[k] * (1.0 - w_replace)) / 255 for k in range(3))
                table.append(tuple(min(1.0, max(0.0, v)) for v in out))
    write_cube(a.out, N, table, title=f"{a.src} -> {a.dst}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
