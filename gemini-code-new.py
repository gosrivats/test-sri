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
            if poly.covers(p0) or poly.distance(p0) < 25.0:
                r_local = r_valid.intersection(poly)
                break

        if r_local.is_empty:
            status, margin, shift = "NO_VALID_SPACE", float("-inf"), None
        else:
            margin = float(p0.distance(r_local.boundary)) if r_local.covers(p0) else -float(p0.distance(r_local))
            core = r_local.buffer(-WARN_MARGIN)
            target = core if (not core.is_empty and core.area > 1e-4) else max(
                (polylabel(p, tolerance=0.2) for p in iter_polys(r_local)),
                key=lambda pt: pt.distance(r_local.boundary),
            )
            if margin < 0.0:
                status = "ACTION_REQ"
                _, dst = nearest_points(p0, target)
                shift = (round(dst.x - cx, 1), round(dst.y - cy, 1))
            elif margin < WARN_MARGIN:
                status = "LOW_MARGIN"
                _, dst = nearest_points(p0, target)
                shift = (round(dst.x - cx, 1), round(dst.y - cy, 1))
            else:
                status = "SAFE" if drc_ok else "WAIVER_OK"
                shift = (0.0, 0.0)

        vbox = rect(cx, cy, HALF_W, HALF_H)
        ov_pct = 100.0 * sem_metal.intersection(vbox).area / vbox.area
        results.append({
            "id": v["id"], "xy": (cx, cy), "drc": "PASS" if drc_ok else "FAIL",
            "status": status, "margin": round(margin, 1) if np.isfinite(margin) else None,
            "ov_pct": round(ov_pct, 1), "shift": shift, "r_valid": r_local,
        })

    return sem_metal, sem_nbrs, results


def build_cases():
    # 1. Nested L-bend (matches slide: outer corner rounding + inner L neighbor)
    outer_l = unary_union([box(0, 146, 180, 200), box(126, 70, 180, 200), box(132, 0, 180, 76)])
    inner_l = unary_union([box(0, 56, 86, 102), box(40, 0, 86, 102)])
    case1 = {
        "name": "1. L-Bend Corner",
        "seed": 11,
        "drawn_metal": outer_l,
        "neighbors": [inner_l],
        "vias": [
            {"id": "V1", "xy": (159.0, 179.0)},  # DRC pass, corner rounding clips via
            {"id": "V2", "xy": (21.0, 173.0)},   # DRC pass, line-end pullback clips via
        ],
    }

    # 2. Side-by-side L-hooks (matches slide: pullback vs inward margin)
    hook_l = unary_union([box(0, 0, 54, 200), box(0, 0, 100, 54)])
    hook_r = unary_union([box(140, 0, 194, 200), box(140, 0, 266, 54)])
    case2 = {
        "name": "2. L-Hook Pullback vs Safe",
        "seed": 22,
        "drawn_metal": unary_union([hook_l, hook_r]),
        "neighbors": [],
        "vias": [
            {"id": "V1", "xy": (79.0, 27.0)},    # DRC pass, line-end pullback -> shift inward
            {"id": "V2", "xy": (216.0, 27.0)},   # DRC pass, safe inward margin
        ],
    }

    # 3. DRC fail pad with positive SEM margin (matches slide right panel)
    drawn_pad = unary_union([box(0, 74, 88, 122), box(88, 18, 126, 124)])
    print_pad = unary_union([box(0, 74, 88, 122), box(76, 6, 138, 136)])
    right_t = unary_union([box(168, 4, 198, 136), box(198, 52, 228, 88)])
    case3 = {
        "name": "3. DRC Fail -> Positive Margin",
        "seed": 33,
        "drawn_metal": drawn_pad,
        "print_mask": print_pad,
        "neighbors": [box(0, 34, 50, 52), box(0, 10, 38, 24), box(46, 10, 58, 22), right_t],
        "vias": [
            {"id": "V1", "xy": (107.0, 104.0)},  # 3nm drawn enc -> DRC fail, SEM safe
            {"id": "V2", "xy": (107.0, 38.0)},   # 3nm drawn enc -> DRC fail, SEM safe
        ],
    }

    return [case1, case2, case3]


def _draw(ax, geom, fc="none", ec="black", alpha=1.0, lw=1.0, ls="-", hatch=None, zorder=2, label=None):
    first = True
    for p in iter_polys(geom):
        ax.add_patch(MplPoly(
            list(p.exterior.coords), closed=True,
            facecolor=fc, edgecolor=ec, alpha=alpha,
            linewidth=lw, linestyle=ls, hatch=hatch, zorder=zorder,
            label=label if first else None,
        ))
        first = False


def main():
    cases = build_cases()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), facecolor="white")

    print(f"\n{'Case':<30} {'Via':<4} {'DRC':<5} {'Status':<14} {'Margin':>8} {'SEM Ov%':>8} {'Shift (dx,dy)':>15}")
    print("-" * 92)

    for ax, case in zip(axes, cases):
        sem_m, sem_n, res = evaluate_case(case)

        _draw(ax, case["drawn_metal"], fc="#b8d8b0", ec="#4f7a46", alpha=0.45, lw=0.9, hatch="///", zorder=1, label="Drawn metal")
        for nm in case.get("neighbors", []):
            _draw(ax, nm, fc="#e8d89b", ec="#9e8b47", alpha=0.55, lw=0.8, zorder=1, label="Neighbor metal")

        _draw(ax, sem_m, fc="none", ec="#6d1b1b", lw=1.7, zorder=4, label="SEM contour")
        for sn in sem_n:
            _draw(ax, sn, fc="none", ec="#8c5454", lw=1.1, zorder=3)

        r_all = unary_union([r["r_valid"] for r in res if not r["r_valid"].is_empty])
        if not r_all.is_empty:
            _draw(ax, r_all, fc="#4caf50", ec="#2e7d32", alpha=0.22, lw=1.0, ls="--", zorder=2, label="Valid center region")

        for r in res:
            cx, cy = r["xy"]
            ec = "#b71c1c" if r["status"] == "ACTION_REQ" else "#1b1b1b"
            _draw(ax, rect(cx, cy, HALF_W, HALF_H), fc="none", ec=ec, lw=1.5, hatch="xxx", zorder=5, label="Drawn via")
            ax.text(cx, cy + HALF_H + 5, f"{r['id']} ({r['drc']})", ha="center", va="bottom", fontsize=7.5, zorder=7)

            if r["shift"] and (r["shift"][0] != 0.0 or r["shift"][1] != 0.0):
                dx, dy = r["shift"]
                nx, ny = cx + dx, cy + dy
                _draw(ax, rect(nx, ny, HALF_W, HALF_H), fc="none", ec="#1565c0", lw=1.4, ls="--", zorder=6, label="Shifted via")
                ax.annotate("", xy=(nx, ny), xytext=(cx, cy),
                            arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.5), zorder=7)

            m_s = "EMPTY" if r["margin"] is None else f"{r['margin']:+.1f}nm"
            sh_s = "reshape" if r["shift"] is None else f"({r['shift'][0]:+.1f},{r['shift'][1]:+.1f})"
            print(f"{case['name']:<30} {r['id']:<4} {r['drc']:<5} {r['status']:<14} {m_s:>8} {r['ov_pct']:>7.1f}% {sh_s:>15}")

        # Explicitly frame all shapes so axes never stay at [0, 1]
        everything = unary_union([case["drawn_metal"], sem_m] + case.get("neighbors", []) + sem_n)
        minx, miny, maxx, maxy = everything.bounds
        ax.set_xlim(minx - 20, maxx + 20)
        ax.set_ylim(miny - 20, maxy + 20)
        ax.set_aspect("equal")
        ax.set_title(case["name"], fontsize=10)
        ax.set_xlabel("X (nm)", fontsize=8.5)
        ax.set_ylabel("Y (nm)", fontsize=8.5)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.35)

    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=6, fontsize=8.5, frameon=False)

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig("sem_via_poc.png", dpi=180)
    print("\nSaved sem_via_poc.png (closing window exits script).")
    plt.show()


if __name__ == "__main__":
    main()