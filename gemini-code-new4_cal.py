import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from scipy.ndimage import gaussian_filter
from skimage.draw import polygon as sk_poly
from skimage.measure import find_contours
from shapely.geometry import box, Point, Polygon, MultiPolygon, MultiPoint, GeometryCollection
from shapely.ops import unary_union, nearest_points, polylabel

# --- Rules (all in nm) ---
VIA_W, VIA_H = 32.0, 32.0
OVL_X, OVL_Y = 4.0, 4.0
DRC_ENC = 8.0
WARN_MARGIN = 4.0
MIN_VIA_SPACE = 36.0

# Optical blur proxy for inner PV-band contour
PSF_SIGMA = 18.0
THRESH = 0.58
ETCH_BIAS = -1.0


def get_polys(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g] if g.area > 1e-6 else []
    if isinstance(g, (MultiPolygon, GeometryCollection)):
        out = []
        for p in g.geoms:
            out.extend(get_polys(p))
        return out
    return []


def rect(cx, cy, hx, hy):
    return box(cx - hx, cy - hy, cx + hx, cy + hy)


def sim_contour(poly):
    """Rasterize at 1nm/px, apply Gaussian PSF blur, threshold + etch bias."""
    minx, miny, maxx, maxy = poly.bounds
    pad = int(PSF_SIGMA * 4) + 10
    x0, y0 = int(np.floor(minx)) - pad, int(np.floor(miny)) - pad
    w = int(np.ceil(maxx)) + pad - x0 + 1
    h = int(np.ceil(maxy)) + pad - y0 + 1

    mask = np.zeros((h, w), dtype=np.float32)
    for p in get_polys(poly):
        xs, ys = p.exterior.xy
        rr, cc = sk_poly(np.asarray(ys) - y0, np.asarray(xs) - x0, shape=mask.shape)
        mask[rr, cc] = 1.0

    img = gaussian_filter(mask, sigma=PSF_SIGMA)
    out = []
    for c in find_contours(img, THRESH):
        if len(c) < 4:
            continue
        p = Polygon(np.column_stack([x0 + c[:, 1], y0 + c[:, 0]])).buffer(ETCH_BIAS)
        if not p.is_empty and p.area > 10:
            out.append(p)
    return unary_union(out) if out else Polygon()


def sweep_box(geom, hx, hy):
    """Slide a sharp (2*hx x 2*hy) box along every boundary edge."""
    bands = []
    for p in get_polys(geom):
        p = p.simplify(0.25, preserve_topology=True)
        for ring in [p.exterior, *p.interiors]:
            pts = list(ring.coords)
            for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
                corners = [
                    (x1 - hx, y1 - hy), (x1 + hx, y1 - hy), (x1 + hx, y1 + hy), (x1 - hx, y1 + hy),
                    (x2 - hx, y2 - hy), (x2 + hx, y2 - hy), (x2 + hx, y2 + hy), (x2 - hx, y2 + hy),
                ]
                bands.append(MultiPoint(corners).convex_hull)
    return unary_union(bands) if bands else Polygon()


def erode_box(poly, hx, hy):
    if poly.is_empty:
        return Polygon()
    res = poly.difference(sweep_box(poly, hx, hy))
    return res if (not res.is_empty and res.area > 1e-6) else Polygon()


def dilate_box(poly, hx, hy):
    if poly.is_empty:
        return Polygon()
    return unary_union([poly, sweep_box(poly, hx, hy)])


def check_via(case):
    cx, cy = case["via"]
    p0 = Point(cx, cy)
    hw, hh = VIA_W / 2, VIA_H / 2
    ehw, ehh = hw + OVL_X, hh + OVL_Y
    nbrs = case.get("nbr_vias", [])

    # 1. Conventional geometric DRC
    req = rect(cx, cy, hw + DRC_ENC - 1e-6, hh + DRC_ENC - 1e-6)
    v_box = rect(cx, cy, hw, hh)
    drc_ok = (
        case["m1"].covers(req)
        and case["m2"].covers(req)
        and all(v_box.distance(nv) >= MIN_VIA_SPACE - 1e-6 for nv in nbrs)
    )

    # 2. Simulate realistic inner contours (OPC mask overrides drawn if given)
    c_m1 = sim_contour(case.get("opc_m1", case["m1"]))
    c_m2 = sim_contour(case.get("opc_m2", case["m2"]))

    # 3. Dual-layer valid via-center region minus neighbor keep-outs
    r_valid = erode_box(c_m1, ehw, ehh).intersection(erode_box(c_m2, ehw, ehh))
    keepout = unary_union([dilate_box(nv, hw, hh).buffer(MIN_VIA_SPACE) for nv in nbrs]) if nbrs else Polygon()
    if not keepout.is_empty:
        r_valid = r_valid.difference(keepout)

    # 4. Score margin and find safe shift
    if r_valid.is_empty or r_valid.area < 1e-6:
        return dict(drc=drc_ok, status="UNFIXABLE", margin=None, shift=None,
                    c_m1=c_m1, c_m2=c_m2, r_valid=Polygon(), keepout=keepout)

    margin = p0.distance(r_valid.boundary) if r_valid.covers(p0) else -p0.distance(r_valid)

    target = r_valid.buffer(-WARN_MARGIN)
    if target.is_empty:
        polys = get_polys(r_valid)
        target = max((polylabel(p, tolerance=0.2) for p in polys), key=lambda pt: pt.distance(r_valid.boundary))

    shift = (0.0, 0.0)
    if margin < 0:
        status = "ACTION"
        _, dst = nearest_points(p0, target)
        shift = (round(dst.x - cx, 1), round(dst.y - cy, 1))
    elif margin < WARN_MARGIN:
        status = "LOW_MARGIN"
        _, dst = nearest_points(p0, target)
        shift = (round(dst.x - cx, 1), round(dst.y - cy, 1))
    else:
        status = "SAFE" if drc_ok else "WAIVER_OK"

    return dict(drc=drc_ok, status=status, margin=round(margin, 1), shift=shift,
                c_m1=c_m1, c_m2=c_m2, r_valid=r_valid, keepout=keepout)


def draw(ax, geom, fc="none", ec="k", alpha=0.3, lw=1.2, ls="-"):
    for p in get_polys(geom):
        ax.add_patch(MplPoly(list(p.exterior.coords), closed=True,
                             facecolor=fc, edgecolor=ec, alpha=alpha, lw=lw, ls=ls))


# --- 6 Testcases ---
cases = [
    dict(
        name="1. Line-end pullback",
        via=(25, 0),
        m1=box(0, -32, 160, 32),
        m2=box(-20, -80, 120, 80),
    ),
    dict(
        name="2. L-bend corner",
        via=(25, 25),
        m1=unary_union([box(0, 0, 160, 64), box(0, 0, 64, 160)]),
        m2=box(-20, -20, 140, 140),
    ),
    dict(
        name="3. DRC fail / OPC bulge",
        via=(80, 0),
        m1=box(0, -22, 160, 22),
        opc_m1=unary_union([box(0, -22, 160, 22), box(35, -36, 125, 36)]),
        m2=box(30, -80, 130, 80),
    ),
    dict(
        name="4. Dual-layer M2 stub",
        via=(0, 25),
        m1=box(-50, -10, 150, 82),
        m2=box(-32, 0, 32, 160),
    ),
    dict(
        name="5. Neighbor via keep-out",
        via=(25, 0),
        m1=unary_union([box(0, -32, 180, 32), box(24, -32, 180, 100)]),
        m2=box(-10, -60, 180, 120),
        nbr_vias=[rect(96, -24, VIA_W / 2, VIA_H / 2)],
    ),
    dict(
        name="6. Necking pinch",
        via=(70, 0),
        m1=box(0, -24, 140, 24),
        m2=box(20, -70, 120, 70),
    ),
]


# --- Run & Plot ---
fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
print(f"{'Case':<25} {'DRC':<6} {'Status':<12} {'Margin':>8} {'Shift (dx, dy)'}")
print("-" * 70)

for ax, case in zip(axes.ravel(), cases):
    r = check_via(case)
    drc_s = "PASS" if r["drc"] else "FAIL"
    m_s = f"{r['margin']:+.1f}nm" if r["margin"] is not None else "EMPTY"
    sh_s = f"{r['shift']}" if r["shift"] is not None else "RESHAPE"
    print(f"{case['name']:<25} {drc_s:<6} {r['status']:<12} {m_s:>8} {sh_s}")

    draw(ax, case["m1"], fc="#cccccc", ec="#555555", alpha=0.25, lw=1.0, ls="--")
    draw(ax, case["m2"], fc="#ffe8b3", ec="#c98a00", alpha=0.15, lw=0.9, ls=":")
    draw(ax, r["c_m1"], fc="#6baed6", ec="#08519c", alpha=0.30, lw=1.4)
    draw(ax, r["c_m2"], fc="#fdae6b", ec="#d94801", alpha=0.18, lw=1.1)
    draw(ax, r["keepout"], fc="#fb6a4a", ec="#a50f15", alpha=0.18, lw=0.9, ls="--")
    draw(ax, r["r_valid"], fc="#74c476", ec="#006d2c", alpha=0.45, lw=1.3)

    for nv in case.get("nbr_vias", []):
        draw(ax, nv, fc="#444444", ec="k", alpha=0.75, lw=1.0)

    cx, cy = case["via"]
    draw(ax, rect(cx, cy, VIA_W / 2, VIA_H / 2), ec="#cb181d", alpha=1.0, lw=1.8)
    ax.plot(cx, cy, "ro", ms=3.5)

    if r["shift"] and r["shift"] != (0.0, 0.0):
        nx, ny = cx + r["shift"][0], cy + r["shift"][1]
        draw(ax, rect(nx, ny, VIA_W / 2, VIA_H / 2), ec="#006d2c", alpha=1.0, lw=1.8, ls="--")
        ax.annotate("", xy=(nx, ny), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.8))

    ax.set_title(f"{case['name']}\nDRC:{drc_s} | {r['status']} | m={m_s} | shift={sh_s}", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, ls=":", alpha=0.3)

plt.tight_layout()
plt.savefig("via_poc_results.png", dpi=160)
print("\nSaved -> via_poc_results.png")