"""Shared helpers for the recolor scripts. Pure Pillow, no numpy required."""
from PIL import Image, ImageFilter
import math


def load_rgb(path):
    im = Image.open(path)
    return im.convert("RGB"), im


def parse_box(s):
    x0, y0, x1, y1 = [int(round(float(v))) for v in s.split(",")]
    return x0, y0, x1, y1


def parse_boxes(s):
    if not s:
        return []
    return [parse_box(b) for b in s.split(";") if b.strip()]


def parse_points(s):
    pts = []
    for p in s.split(";"):
        p = p.strip()
        if p:
            x, y = p.split(",")
            pts.append((float(x), float(y)))
    return pts


# ---------- .cube LUT IO ----------
def write_cube(path, size, table, title="recolor"):
    """table: flat list of (r,g,b) floats 0..1, red varies fastest (cube standard)."""
    with open(path, "w") as f:
        f.write(f'TITLE "{title}"\n')
        f.write(f"LUT_3D_SIZE {size}\n")
        f.write("DOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n")
        for r, g, b in table:
            f.write(f"{r:.6f} {g:.6f} {b:.6f}\n")


def read_cube(path):
    size = None
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("TITLE"):
                continue
            if line.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            if line[0].isalpha():
                continue
            r, g, b = (float(v) for v in line.split()[:3])
            vals.append((r, g, b))
    if size is None or len(vals) != size ** 3:
        raise ValueError(f"bad cube file {path}: size={size} entries={len(vals)}")
    return size, vals


def cube_to_filter(size, vals):
    flat = []
    for r, g, b in vals:
        flat.extend((r, g, b))
    return ImageFilter.Color3DLUT(size, flat, channels=3)


# ---------- color science ----------
def _lin(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_to_lab(rgb):
    r, g, b = (_lin(v) for v in rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = (0.2126 * r + 0.7152 * g + 0.0722 * b)
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def delta_e(c1, c2):
    a, b = rgb_to_lab(c1), rgb_to_lab(c2)
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def mean_color(im, x, y, r=4):
    p = im.load()
    w, h = im.size
    acc = [0, 0, 0]
    n = 0
    for yy in range(max(0, y - r), min(h, y + r + 1)):
        for xx in range(max(0, x - r), min(w, x + r + 1)):
            c = p[xx, yy]
            acc[0] += c[0]; acc[1] += c[1]; acc[2] += c[2]
            n += 1
    return tuple(v / n for v in acc)


def delta_chroma(c1, c2):
    """Color difference ignoring lightness (a*, b* only): same paint under different scene lighting."""
    a, b = rgb_to_lab(c1), rgb_to_lab(c2)
    return math.sqrt((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2), b[0] - a[0]
