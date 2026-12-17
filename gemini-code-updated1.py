"""
Simple SEM-contour via landing check matching the 3 slide examples.
Units: nm. Sharp-cornered vias, single SEM contour with edge roughness.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPoly
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from shapely.geometry import GeometryCollection, MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, polylabel, unary_union
from skimage.draw import polygon as sk_poly
from skimage.measure import find_contours

# Rules (nm)
VIA_W, VIA_H = 32.0, 32.0
OVERLAY = 2.0
DRC_ENC = 5.0
WARN_MARGIN = 3.0

HALF_W, HALF_H = VIA_W / 2.0, VIA_H / 2.0
EFF_HW, EFF_HH = HALF_W + OVERLAY, HALF_H + OVERLAY


def rect(cx, cy, hw, hh):
    return box(cx - hw, cy - hh, cx + hw, cy + hh)


def iter_polys(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon) and geom.area > 1e-4:
        yield geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for g in geom.geoms:
            yield from iter_polys(g)


def _add_roughness(poly, rng, amp=0.9, corr=22.0):
    """Add smooth SEM-like edge wiggle along both 1D lines and 2D bends."""
    coords = np.asarray(poly.exterior.coords, dtype=float)
    segs = np.hypot(np.diff(coords[:, 0]), np.diff(coords[:, 1]))
    perim = float(np.sum(segs))
    if perim < 15.0:
        return poly

    step = 2.0
    n = max(32, int(round(perim / step)))
    s_orig = np.concatenate([[0.0], np.cumsum(segs)])
    s_even = np.linspace(0.0, perim, n, endpoint=False)
    xs = np.interp(s_even, s_orig, coords[:, 0])
    ys = np.interp(s_even, s_orig, coords[:, 1])

    tx = np.roll(xs, -1) - np.roll(xs, 1)
    ty = np.roll(ys, -1) - np.roll(ys, 1)
    norm = np.hypot(tx, ty) + 1e-9
    nx, ny = ty / norm, -tx / norm

    wiggle = gaussian_filter1d(rng.normal(size=n), sigma=corr / step, mode="wrap")
    wiggle *= amp / (float(np.std(wiggle)) + 1e-9)

    p = Polygon(np.column_stack([xs + wiggle * nx, ys + wiggle * ny])).buffer(0)
    return p if not p.is_empty else poly


def make_sem_contours(target_mask, neighbors, seed=1, sigma=12.0, thresh=0.52, etch_bias=-1.0):
    """Single extracted SEM contour from blurred 2D mask + edge roughness."""
    all_shapes = unary_union([target_mask] + list(neighbors))
    minx, miny, maxx, maxy = all_shapes.bounds
    pad = sigma * 3.5 + 10.0
    x0, y0 = np.floor(minx - pad), np.floor(miny - pad)
    x1, y1 = np.ceil(maxx + pad), np.ceil(maxy + pad)

    grid = np.zeros((int(y1 - y0) + 1, int(x1 - x0) + 1), dtype=np.float32)
    for poly in iter_polys(all_shapes):
        px, py = poly.exterior.xy
        rr, cc = sk_poly(np.asarray(py) - y0, np.asarray(px) - x0, shape=grid.shape)
        grid[rr, cc] = 1.0

    img = gaussian_filter(grid, sigma=sigma)
    rng = np.random.default_rng(seed)

    target_loops, nbr_loops = [], []
    for loop in find_contours(img, level=thresh):
        if len(loop) < 4:
            continue
        p = Polygon(np.column_stack([x0 + loop[:, 1], y0 + loop[:, 0]])).buffer(0)
        if p.is_empty or p.area < 20.0:
            continue
        p = _add_roughness(p, rng).buffer(etch_bias)
        if p.is_empty or p.area < 20.0:
            continue
        if p.intersection(target_mask).area > 0.3 * p.area:
            target_loops.append(p)
        else:
            nbr_loops.append(p)

    return unary_union(target_loops) if target_loops else Polygon(), nbr_loops


def erode_sharp_box(contour, hw, hh):
    """Valid via-center locus where sharp (2*hw x 2*hh) box stays inside contour."""
    bands = []
    for poly in iter_polys(contour):
        simple = poly.simplify(0.4, preserve_topology=True)
        for ring in [simple.exterior, *simple.interiors]:
            pts = list(ring.coords)
            for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
                corners = [
                    (x1 - hw, y1 - hh), (x1 + hw, y1 - hh), (x1 + hw, y1 + hh), (x1 - hw, y1 + hh),
                    (x2 - hw, y2 - hh), (x2 + hw, y2 - hh), (x2 + hw, y2 + hh), (x2 - hw, y2 + hh),
                ]
                bands.append(MultiPoint(corners).convex_hull)
    if not bands:
        return Polygon()
    res = contour.difference(unary_union(bands))
    return res if (not res.is_empty and res.area > 1e-4) else Polygon()


def evaluate_case(case):
    sem_metal, sem_nbrs = make_sem_contours(
        case.get("print_mask", case["drawn_metal"]),
        case.get("neighbors", []),
        seed=case["seed"],
    )
    r_valid = erode_sharp_box(sem_metal, EFF_HW, EFF_HH)

    results = []
    for v in case["vias"]:
        cx, cy = v["xy"]
        p0 = Point(cx, cy)

        # Conventional geometric DRC enclosure check
        req = rect(cx, cy, HALF_W + DRC_ENC - 1e-5, HALF_H + DRC_ENC - 1e-5)
        drc_ok = bool(case["drawn_metal"].covers(req))

        # Restrict valid region to the metal island containing this via
        r_local = r_valid
        for poly in iter_polys(sem_metal):
            if poly.covers(p0) or poly.distance(p0) < 2