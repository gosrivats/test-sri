"""
PoC: Diverse Offline SEM Calibration (44 Sites, 6 Families) -> Blind Dense-Tile Transfer
----------------------------------------------------------------------------------------
Stage 1 (Offline): Calibrate 44 diverse DOE sites across 6 topology families
                   (SIDEWALL, LINE_END + ORTHO, LBEND, TJUNC, ZJOG, UTURN/PAD)
                   -> saves outputs/calibrated_rules.json, calibration_doe.gds,
                      6 family gallery PNGs, calibration curves PNG, & 44 site zooms
Stage 2 (Online) : Run on unseen 720x460 nm dense 2-D logic tile (11 sharp-corner vias)
                   using ONLY drawn polygons + calibrated_rules.json
Stage 3 (Proof)  : Grade Stage 2 blindly against hidden full-tile ground-truth contours
                   -> saves outputs/dense_tile_report.csv, dense_tile_validation.png,
                      and 11 individual zoomed via PNGs

Units: nanometers (nm). All vias are sharp-cornered rectangles.
"""

import csv
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPoly
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, polylabel, unary_union
from skimage.draw import polygon as sk_poly
from skimage.measure import find_contours

try:
    import gdstk
    HAS_GDSTK = True
except ImportError:
    HAS_GDSTK = False

# --- Output Settings ---
OUT_DIR = Path("outputs")
SAVE_INDIVIDUAL_SITES = True   # Set False to skip the 44 individual DOE zoom PNGs

# --- Process Rules (nm) ---
VIA_W, VIA_H = 32.0, 32.0
OVL_X, OVL_Y = 4.0, 4.0
DRC_ENC = 8.0
WARN_MARGIN = 4.5
MIN_VIA_SPACE = 36.0
MIN_METAL_SPACE = 18.0
MODEL_GUARDBAND = 0.5          # Baseline conservative inward guardband
OOD_EXTRA_GUARDBAND = 1.5      # Extra guardband if dense context falls outside DOE bounds

# --- Ground-Truth Wafer Contour Proxy (Defocus PSF + Etch Bias + LER) ---
SIGMA_IN, THRESH_IN = 18.0, 0.58
SIGMA_OUT, THRESH_OUT = 14.0, 0.42
ETCH_BIAS = -1.0
LER_SIGMA, LER_CORR = 0.5, 14.0


# =============================================================================
# Common Geometry, Plotting & Ground-Truth Contour Helpers
# =============================================================================

def iter_polys(g):
    if g is None or g.is_empty:
        return
    if isinstance(g, Polygon):
        if g.area > 1e-6:
            yield g
    elif isinstance(g, (MultiPolygon, GeometryCollection)):
        for p in g.geoms:
            yield from iter_polys(p)


def pick_poly_near(geom, ref_xy):
    """Return the polygon inside `geom` covering or closest to `ref_xy`."""
    pt = Point(ref_xy)
    polys = list(iter_polys(geom))
    if not polys:
        return Polygon()
    for p in polys:
        if p.covers(pt):
            return p
    return min(polys, key=lambda p: p.distance(pt))


def rect(cx, cy, hx, hy):
    return box(cx - hx, cy - hy, cx + hx, cy + hy)


def draw_geom(ax, geom, fc="none", ec="k", alpha=0.3, lw=1.1, ls="-", label=None):
    first = True
    for p in iter_polys(geom):
        ax.add_patch(MplPoly(
            list(p.exterior.coords), closed=True,
            facecolor=fc, edgecolor=ec, alpha=alpha, lw=lw, ls=ls,
            label=label if first else None,
        ))
        first = False


def sweep_box(geom, hx, hy):
    """Slide a sharp (2*hx x 2*hy) box along every boundary edge."""
    bands = []
    for p in iter_polys(geom):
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
    if poly is None or poly.is_empty:
        return Polygon()
    res = poly.difference(sweep_box(poly, hx, hy))
    return res if (not res.is_empty and res.area > 1e-6) else Polygon()


def dilate_box(poly, hx, hy):
    if poly is None or poly.is_empty:
        return Polygon()
    return unary_union([poly, sweep_box(poly, hx, hy)])


def add_ler(poly, rng):
    if LER_SIGMA <= 0 or poly.is_empty:
        return poly
    coords = np.asarray(poly.exterior.coords, dtype=float)
    lens = np.hypot(*np.diff(coords, axis=0).T)
    total = float(lens.sum())
    if total < 12.0:
        return poly
    step = 2.0
    n = max(24, int(round(total / step)))
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    su = np.linspace(0.0, total, n, endpoint=False)
    xs, ys = np.interp(su, cum, coords[:, 0]), np.interp(su, cum, coords[:, 1])
    tx, ty = np.roll(xs, -1) - np.roll(xs, 1), np.roll(ys, -1) - np.roll(ys, 1)
    tn = np.hypot(tx, ty) + 1e-9
    nx, ny = ty / tn, -tx / tn
    noise = gaussian_filter1d(rng.normal(0.0, 1.0, n), sigma=max(1.0, LER_CORR / step), mode="wrap")
    noise *= LER_SIGMA / (float(noise.std()) + 1e-9)
    p = Polygon(np.column_stack([xs + noise * nx, ys + noise * ny])).buffer(0)
    return p if not p.is_empty else poly


def sim_contours(geom, seed=42):
    """Simulate realistic inner (defocus shrink) and outer (expand) contours."""
    minx, miny, maxx, maxy = geom.bounds
    pad = int(SIGMA_IN * 4) + 14
    x0, y0 = int(np.floor(minx)) - pad, int(np.floor(miny)) - pad
    w = int(np.ceil(maxx)) + pad - x0 + 1
    h = int(np.ceil(maxy)) + pad - y0 + 1

    mask = np.zeros((h, w), dtype=np.float32)
    for p in iter_polys(geom):
        xs, ys = p.exterior.xy
        rr, cc = sk_poly(np.asarray(ys) - y0, np.asarray(xs) - x0, shape=mask.shape)
        mask[rr, cc] = 1.0

    rng = np.random.default_rng(seed)

    def extract(sigma, thresh):
        img = gaussian_filter(mask, sigma=sigma)
        out = []
        for c in find_contours(img, thresh):
            if len(c) < 4:
                continue
            p = Polygon(np.column_stack([x0 + c[:, 1], y0 + c[:, 0]])).buffer(0)
            if p.is_empty or p.area < 10:
                continue
            p = add_ler(p, rng).buffer(ETCH_BIAS)
            if not p.is_empty and p.area > 10:
                out.append(p)
        return unary_union(out) if out else Polygon()

    return extract(SIGMA_IN, THRESH_IN), extract(SIGMA_OUT, THRESH_OUT)


def first_ray_hit(geom, p_start, p_end):
    """Return distance along ray from p_start to first intersection with geom."""
    if geom is None or geom.is_empty:
        return None
    hit = geom.intersection(LineString([p_start, p_end]))
    if hit.is_empty:
        return None
    s = Point(p_start)
    pts = []
    if isinstance(hit, Point):
        pts.append(hit)
    elif isinstance(hit, LineString):
        pts.extend(Point(c) for c in hit.coords)
    elif isinstance(hit, (MultiLineString, MultiPoint, GeometryCollection)):
        for g in hit.geoms:
            if isinstance(g, Point):
                pts.append(g)
            elif isinstance(g, LineString):
                pts.extend(Point(c) for c in g.coords)
    return min(s.distance(p) for p in pts) if pts else None


def ray_segment_length(geom, p_start, p_end, ref_xy):
    """Return cross-section segment length of `geom` closest to `ref_xy`."""
    if geom is None or geom.is_empty:
        return None
    hit = geom.intersection(LineString([p_start, p_end]))
    segs = [hit] if isinstance(hit, LineString) else [
        g for g in getattr(hit, "geoms", []) if isinstance(g, LineString)
    ]
    if not segs:
        return None
    ref = Point(ref_xy)
    return float(min(segs, key=lambda ls: ls.distance(ref)).length)


# =============================================================================
# STAGE 1 (OFFLINE): Calibrate Diverse 44-Site DOE Across 6 Topology Families
# =============================================================================

def calibrate_rules(n_dies=3):
    doe_cells = []
    k_diag = 1.0 - 1.0 / math.sqrt(2.0)

    # -------------------------------------------------------------------------
    # Family 1: SIDEWALL (4 widths x 4 spaces = 16 sites)
    # -------------------------------------------------------------------------
    doe_w = [44.0, 48.0, 64.0, 80.0]
    doe_s = [36.0, 52.0, 80.0, 200.0]
    sw_in = {w: {} for w in doe_w}
    outer_expands = []

    for w in doe_w:
        for s in doe_s:
            shapes = [box(0, -w / 2, 220, w / 2)]
            if s < 200.0:
                shapes.append(box(0, w / 2 + s, 220, w / 2 + s + w))
                shapes.append(box(0, -w / 2 - s - w, 220, -w / 2 - s))
            geom = unary_union(shapes)
            ray_pts = [(110, -w / 2 - 12), (110, w / 2 + 12)]

            in_ws, out_ws = [], []
            best_in, best_out, min_w = Polygon(), Polygon(), float("inf")
            for d in range(n_dies):
                c_in, c_out = sim_contours(geom, seed=1000 + int(w) * 10 + int(s) + d)
                li = ray_segment_length(c_in, *ray_pts, (110, 0))
                lo = ray_segment_length(c_out, *ray_pts, (110, 0))
                if li is not None:
                    in_ws.append(li)
                    if li < min_w:
                        min_w, best_in, best_out = li, c_in, c_out
                if lo is not None:
                    out_ws.append(lo)

            val = round(max(0.0, (w - min(in_ws)) / 2.0), 2) if in_ws else 0.0
            sw_in[w][s] = val
            if out_ws:
                outer_expands.append(max(0.0, (max(out_ws) - w) / 2.0))
            doe_cells.append(dict(
                family="SIDEWALL", name=f"SW_W{int(w)}_S{int(s)}", w=w, s=s,
                drawn=geom, c_in=best_in, c_out=best_out,
                rays=[ray_pts], metric=f"sw_in={val}nm (inW={min_w:.1f})", value=val,
            ))

    # -------------------------------------------------------------------------
    # Family 2: LINE_END (9 Tip-to-Tip + 4 Facing Orthogonal Bus = 13 sites)
    # -------------------------------------------------------------------------
    le_w = [48.0, 64.0, 80.0]
    le_s = [36.0, 56.0, 200.0]
    le_pull = {w: {} for w in le_w}
    r_le_list = []

    for w in le_w:
        for s in le_s:
            shapes = [box(0, -w / 2, 180, w / 2)]
            if s < 200.0:
                shapes.append(box(-s - 120, -w / 2, -s, w / 2))
            geom = unary_union(shapes)
            sw_ref = sw_in[w][200.0]
            y_probe = max(2.0, (w / 2.0 - sw_ref) - 6.0)

            tips, corners = [], []
            best_in, best_out, max_tip = Polygon(), Polygon(), -1.0
            for d in range(n_dies):
                c_in, c_out = sim_contours(geom, seed=2000 + int(w) * 10 + int(s) + d)
                wire = pick_poly_near(c_in, (120, 0))
                t = first_ray_hit(wire, (-15, 0), (120, 0))
                ct = first_ray_hit(wire, (-15, y_probe), (120, y_probe))
                cb = first_ray_hit(wire, (-15, -y_probe), (120, -y_probe))
                if t is not None:
                    tv = t - 15.0
                    tips.append(tv)
                    if tv > max_tip:
                        max_tip, best_in, best_out = tv, c_in, c_out
                if ct is not None and cb is not None:
                    corners.append(max(ct, cb) - 15.0)

            tip_wc = max(tips) if tips else sw_ref
            val = round(max(sw_ref, tip_wc), 2)
            le_pull[w][s] = val
            if w == 64.0 and s == 200.0 and corners:
                delta_c = max(0.5, max(corners) - tip_wc)
                d_edge = (w / 2.0 - sw_ref) - y_probe
                r_le_list.append(min((d_edge + delta_c) + math.sqrt(2 * d_edge * delta_c), 0.48 * (w - 2 * sw_ref)))

            doe_cells.append(dict(
                family="LINE_END", name=f"LE_T2T_W{int(w)}_S{int(s)}", w=w, s=s,
                drawn=geom, c_in=best_in, c_out=best_out,
                rays=[[(-15, 0), (50, 0)], [(-15, y_probe), (50, y_probe)], [(-15, -y_probe), (50, -y_probe)]],
                metric=f"le_in={val}nm", value=val,
            ))

    # Orthogonal-bar line-ends (line-end facing a perpendicular wide bus)
    le_ortho = {}
    for w in [48.0, 64.0]:
        le_ortho[str(int(w))] = {}
        for s in [40.0, 64.0]:
            geom = unary_union([box(0, -w / 2, 180, w / 2), box(-s - 64, -100, -s, 100)])
            tips, best_in, best_out, max_tip = [], Polygon(), Polygon(), -1.0
            for d in range(n_dies):
                c_in, c_out = sim_contours(geom, seed=2500 + int(w) * 10 + int(s) + d)
                wire = pick_poly_near(c_in, (120, 0))
                t = first_ray_hit(wire, (-15, 0), (120, 0))
                if t is not None:
                    tv = t - 15.0
                    tips.append(tv)
                    if tv > max_tip:
                        max_tip, best_in, best_out = tv, c_in, c_out
            val = round(max(sw_in[w][200.0], max(tips) if tips else 0.0), 2)
            le_ortho[str(int(w))][str(int(s))] = val
            doe_cells.append(dict(
                family="LINE_END", name=f"LE_ORTHO_W{int(w)}_S{int(s)}", w=w, s=s,
                drawn=geom, c_in=best_in, c_out=best_out,
                rays=[[(-15, 0), (55, 0)]],
                metric=f"le_ortho={val}nm", value=val,
            ))

    # -------------------------------------------------------------------------
    # Family 3: 90-DEG L-BENDS (3 iso widths + 1 dense nested L-bend = 4 sites)
    # -------------------------------------------------------------------------
    r_out_by_w, r_in_by_w = {}, {}
    lb_configs = [
        ("LBEND_W48_ISO", 48.0, False),
        ("LBEND_W64_ISO", 64.0, False),
        ("LBEND_W80_ISO", 80.0, False),
        ("LBEND_W64_DENSE", 64.0, True),
    ]
    for name, w, dense in lb_configs:
        shapes = [box(0, 0, 180, w), box(0, 0, w, 180)]
        if dense:
            # Outer nested L-neighbor (gap=44nm) + inner island (gap=44nm)
            shapes.extend([
                box(-104, -104, 180, -44),
                box(-104, -104, -44, 180),
                box(w + 44, w + 44, 180, 180),
            ])
        geom = unary_union(shapes)
        u_outs, u_ins = [], []
        best_in, best_out = Polygon(), Polygon()
        p_out_start, p_in_start = (-15.0, -15.0), (w + 35.0, w + 35.0)

        for d in range(n_dies):
            c_in, c_out = sim_contours(geom, seed=3000 + int(w) * 10 + (50 if dense else 0) + d)
            main_p = pick_poly_near(c_in, (w / 2, w / 2))
            ho = first_ray_hit(main_p, p_out_start, p_in_start)
            hi = first_ray_hit(main_p, p_in_start, p_out_start)
            if ho is not None:
                u_outs.append(-15.0 + ho / math.sqrt(2.0))
            if hi is not None:
                u_ins.append((w + 35.0) - hi / math.sqrt(2.0))
            best_in, best_out = c_in, c_out

        sw_ref = sw_in[w][200.0]
        r_out = round(max(1.0, (max(u_outs) if u_outs else sw_ref) - sw_ref) / k_diag, 2)
        r_in = round(max(0.0, (min(u_ins) if u_ins else (w - sw_ref)) - (w - sw_ref)) / k_diag, 2)
        if not dense:
            r_out_by_w[str(int(w))] = r_out
            r_in_by_w[str(int(w))] = r_in

        doe_cells.append(dict(
            family="LBEND", name=name, w=w, s=44.0 if dense else 200.0,
            drawn=geom, c_in=best_in, c_out=best_out,
            rays=[[p_out_start, p_in_start]],
            metric=f"Rout={r_out}, Rin={r_in}nm", value=r_out,
        ))

    # -------------------------------------------------------------------------
    # Family 4: T-JUNCTIONS (W=48 iso, W=64 iso, W=64 dense = 3 sites)
    # -------------------------------------------------------------------------
    tjunc_metrics = {}
    tj_configs = [("TJUNC_W48_ISO", 48.0, False), ("TJUNC_W64_ISO", 64.0, False), ("TJUNC_W64_DENSE", 64.0, True)]
    for name, w, dense in tj_configs:
        shapes = [box(0, 0, 220, w), box(110 - w / 2, 0, 110 + w / 2, 160)]
        if dense:
            shapes.append(box(0, -104, 220, -44))
        geom = unary_union(shapes)
        sw_ref = sw_in[w][200.0]
        r_back_pts = [(110, -20), (110, w / 2)]
        p_el_start = (110 + w / 2 + 35, w + 35)
        p_el_end = (110 + w / 2 - 15, w - 15)

        backs, elbows = [], []
        best_in, best_out = Polygon(), Polygon()
        for d in range(n_dies):
            c_in, c_out = sim_contours(geom, seed=4000 + int(w) * 10 + (50 if dense else 0) + d)
            main_p = pick_poly_near(c_in, (110, w / 2))
            hb = first_ray_hit(main_p, *r_back_pts)
            he = first_ray_hit(main_p, p_el_start, p_el_end)
            if hb is not None:
                backs.append(hb - 20.0)
            if he is not None:
                u_from_corner = 35.0 - he / math.sqrt(2.0)
                elbows.append(max(0.0, u_from_corner + sw_ref) / k_diag)
            best_in, best_out = c_in, c_out

        b_wc = round(max(backs) if backs else sw_ref, 2)
        e_wc = round(min(elbows) if elbows else 0.0, 2)
        tjunc_metrics[name] = {"back_shrink_nm": b_wc, "inner_elbow_r_nm": e_wc}
        doe_cells.append(dict(
            family="TJUNC", name=name, w=w, s=44.0 if dense else 200.0,
            drawn=geom, c_in=best_in, c_out=best_out,
            rays=[r_back_pts, [p_el_start, p_el_end]],
            metric=f"back={b_wc}nm, Rin={e_wc}nm", value=b_wc,
        ))

    # -------------------------------------------------------------------------
    # Family 5: Z-JOGS / STAIR-STEPS (W=48, 64 x Step=24, 48 = 4 sites)
    # -------------------------------------------------------------------------
    zjog_metrics = {}
    for w in [48.0, 64.0]:
        for step in [24.0, 48.0]:
            name = f"ZJOG_W{int(w)}_STEP{int(step)}"
            geom = unary_union([
                box(0, 0, 100, w),
                box(100 - w, 0, 100, step + w),
                box(100 - w, step, 200, step + w),
            ])
            # Diagonal probe into bottom-right outer corner (100, 0) & top-left corner (100-w, step+w)
            r1 = [(115.0, -15.0), (100.0 - w + 5, w - 5)]
            r2 = [(100.0 - w - 15.0, step + w + 15.0), (95.0, step + 5.0)]
            diag_pulls = []
            best_in, best_out = Polygon(), Polygon()
            for d in range(n_dies):
                c_in, c_out = sim_contours(geom, seed=5000 + int(w) * 10 + int(step) + d)
                h1 = first_ray_hit(c_in, *r1)
                h2 = first_ray_hit(c_in, *r2)
                if h1 is not None:
                    diag_pulls.append(h1 - 15.0 * math.sqrt(2.0))
                if h2 is not None:
                    diag_pulls.append(h2 - 15.0 * math.sqrt(2.0))
                best_in, best_out = c_in, c_out

            dp_wc = round(max(diag_pulls) if diag_pulls else 0.0, 2)
            zjog_metrics[name] = {"outer_diag_pull_nm": dp_wc}
            doe_cells.append(dict(
                family="ZJOG", name=name, w=w, s=step,
                drawn=geom, c_in=best_in, c_out=best_out,
                rays=[r1, r2],
                metric=f"diag_pull={dp_wc}nm", value=dp_wc,
            ))

    # -------------------------------------------------------------------------
    # Family 6: U-TURNS (2) & OPC LANDING PADS / HAMMERHEADS (2) = 4 sites
    # -------------------------------------------------------------------------
    uturn_metrics = {}
    for w, slot in [(48.0, 44.0), (64.0, 44.0)]:
        name = f"UTURN_W{int(w)}_SLOT{int(slot)}"
        geom = unary_union([
            box(0, 0, w, 165),
            box(w + slot, 0, 2 * w + slot, 165),
            box(0, 0, 2 * w + slot, w),
        ])
        y_slot = w + 55.0
        r_slot = [(0.0, y_slot), (2 * w + slot, y_slot)]
        r_bridge = [(w + slot / 2.0, -15.0), (w + slot / 2.0, w + 25.0)]

        slot_gaps, bridges = [], []
        best_in, best_out = Polygon(), Polygon()
        for d in range(n_dies):
            c_in, c_out = sim_contours(geom, seed=6000 + int(w) * 10 + d)
            hit = c_out.intersection(LineString(r_slot))
            segs = [hit] if isinstance(hit, LineString) else [
                g for g in getattr(hit, "geoms", []) if isinstance(g, LineString)
            ]
            if len(segs) >= 2:
                segs.sort(key=lambda ls: ls.bounds[0])
                slot_gaps.append(max(0.0, segs[1].bounds[0] - segs[0].bounds[2]))
            else:
                slot_gaps.append(0.0)
            lb = ray_segment_length(c_in, *r_bridge, (w + slot / 2.0, w / 2.0))
            if lb is not None:
                bridges.append(lb)
            best_in, best_out = c_in, c_out

        sg_wc = round(min(slot_gaps) if slot_gaps else 0.0, 2)
        br_wc = round(min(bridges) if bridges else 0.0, 2)
        uturn_metrics[name] = {"outer_slot_clearance_nm": sg_wc, "bridge_in_w_nm": br_wc}
        doe_cells.append(dict(
            family="UTURN_PAD", name=name, w=w, s=slot,
            drawn=geom, c_in=best_in, c_out=best_out,
            rays=[r_slot, r_bridge],
            metric=f"slot_clr={sg_wc}nm, brW={br_wc}nm", value=sg_wc,
        ))

    pad_metrics = {}
    for w, pad_w in [(44.0, 68.0), (48.0, 76.0)]:
        name = f"PAD_W{int(w)}_P{int(pad_w)}"
        geom = unary_union([box(0, -w / 2, 220, w / 2), box(75, -pad_w / 2, 145, pad_w / 2)])
        r_pad = [(110.0, -pad_w / 2 - 12), (110.0, pad_w / 2 + 12)]
        r_shk = [(30.0, -w / 2 - 12), (30.0, w / 2 + 12)]

        p_ws, s_ws = [], []
        best_in, best_out = Polygon(), Polygon()
        for d in range(n_dies):
            c_in, c_out = sim_contours(geom, seed=6500 + int(w) * 10 + int(pad_w) + d)
            lp = ray_segment_length(c_in, *r_pad, (110.0, 0.0))
            ls = ray_segment_length(c_in, *r_shk, (30.0, 0.0))
            if lp is not None:
                p_ws.append(lp)
            if ls is not None:
                s_ws.append(ls)
            best_in, best_out = c_in, c_out

        pw_wc = round(min(p_ws) if p_ws else 0.0, 2)
        sw_wc = round(min(s_ws) if s_ws else 0.0, 2)
        gain = round(pw_wc - sw_wc, 2)
        pad_metrics[name] = {"pad_in_w_nm": pw_wc, "shank_in_w_nm": sw_wc, "width_gain_nm": gain}
        doe_cells.append(dict(
            family="UTURN_PAD", name=name, w=w, s=pad_w,
            drawn=geom, c_in=best_in, c_out=best_out,
            rays=[r_pad, r_shk],
            metric=f"padW={pw_wc}nm (+{gain}nm)", value=gain,
        ))

    rules = {
        "total_calibration_sites": len(doe_cells),
        "widths_nm": doe_w,
        "spaces_nm": doe_s,
        "sidewall_in_nm": {str(int(w)): {str(int(s)): v for s, v in row.items()} for w, row in sw_in.items()},
        "line_end_in_nm": {str(int(w)): {str(int(s)): v for s, v in row.items()} for w, row in le_pull.items()},
        "line_end_ortho_in_nm": le_ortho,
        "line_end_corner_r_nm": round(float(np.mean(r_le_list)) if r_le_list else 22.0, 2),
        "outer_90_r_by_width_nm": r_out_by_w,
        "inner_270_r_by_width_nm": r_in_by_w,
        "outer_90_r_nm": round(max(r_out_by_w.values()), 2),
        "inner_270_r_nm": round(min(r_in_by_w.values()), 2),
        "tjunc_calibration": tjunc_metrics,
        "zjog_calibration": zjog_metrics,
        "uturn_calibration": uturn_metrics,
        "pad_calibration": pad_metrics,
        "outer_expand_nm": round(max(outer_expands) if outer_expands else 6.0, 2),
        "model_guardband_nm": MODEL_GUARDBAND,
        "ood_extra_guardband_nm": OOD_EXTRA_GUARDBAND,
    }
    return rules, doe_cells


# =============================================================================
# Calibration Image Galleries, Individual Site Zooms, & KLayout GDSII Export
# =============================================================================

def _plot_doe_cell(ax, c, show_legend=False):
    draw_geom(ax, c["drawn"], fc="#e0e0e0", ec="#555555", alpha=0.25, lw=1.0, ls="--", label="Drawn Mask")
    draw_geom(ax, c["c_out"], fc="#9ecae1", ec="#3182bd", alpha=0.18, lw=0.8, ls=":", label="Outer Contour")
    draw_geom(ax, c["c_in"],  fc="#4292c6", ec="#08519c", alpha=0.35, lw=1.5, label="Inner Contour")
    for idx, ((x1, y1), (x2, y2)) in enumerate(c["rays"]):
        ax.plot([x1, x2], [y1, y2], color="#cb181d", lw=1.5, ls="-.", label="Probe Ray" if idx == 0 else None)
    ax.set_title(f"{c['name']}\n{c['metric']}", fontsize=8.8, fontweight="bold")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, ls=":", alpha=0.3)
    if show_legend:
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)


def export_calibration_outputs(rules, doe_cells):
    plot_dir = OUT_DIR / "calibration_plots"
    site_dir = plot_dir / "sites"
    plot_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_INDIVIDUAL_SITES:
        site_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibration Summary Curves (4-panel chart)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    ax_sw, ax_le, ax_rad, ax_fam = axes.ravel()

    ws_sw = sorted(int(k) for k in rules["sidewall_in_nm"])
    for s_key in sorted(rules["sidewall_in_nm"][str(ws_sw[0])].keys(), key=int):
        lbl = "Iso (200nm)" if s_key == "200" else f"S={s_key}nm"
        ax_sw.plot(ws_sw, [rules["sidewall_in_nm"][str(w)][s_key] for w in ws_sw], "o-", lw=1.8, label=lbl)
    ax_sw.set_title("1. Sidewall Inner Shrink vs. Width & Space", fontweight="bold")
    ax_sw.set_xlabel("Drawn Width W (nm)")
    ax_sw.set_ylabel("Inner Shrink per Edge (nm)")
    ax_sw.grid(True, ls=":", alpha=0.4)
    ax_sw.legend(fontsize=8)

    ws_le = sorted(int(k) for k in rules["line_end_in_nm"])
    for s_key in sorted(rules["line_end_in_nm"][str(ws_le[0])].keys(), key=int):
        lbl = "Iso (200nm)" if s_key == "200" else f"St2t={s_key}nm"
        ax_le.plot(ws_le, [rules["line_end_in_nm"][str(w)][s_key] for w in ws_le], "s-", lw=1.8, label=lbl)
    for s_key in ["40", "64"]:
        ws_o = sorted(int(k) for k in rules["line_end_ortho_in_nm"])
        ax_le.plot(ws_o, [rules["line_end_ortho_in_nm"][str(w)][s_key] for w in ws_o],
                   "^--", lw=1.5, label=f"Ortho Gap={s_key}nm")
    ax_le.set_title("2. Line-End Pullback (Tip-to-Tip & Ortho Bar)", fontweight="bold")
    ax_le.set_xlabel("Drawn Width W (nm)")
    ax_le.set_ylabel("Total Tip Pullback (nm)")
    ax_le.grid(True, ls=":", alpha=0.4)
    ax_le.legend(fontsize=8)

    ws_lb = sorted(int(k) for k in rules["outer_90_r_by_width_nm"])
    ax_rad.plot(ws_lb, [rules["outer_90_r_by_width_nm"][str(w)] for w in ws_lb], "o-", lw=2.0, color="#c62828", label="Outer 90° R_out")
    ax_rad.plot(ws_lb, [rules["inner_270_r_by_width_nm"][str(w)] for w in ws_lb], "s-", lw=2.0, color="#1565c0", label="Inner 270° R_in")
    ax_rad.axhline(rules["line_end_corner_r_nm"], color="#6a1b9a", ls="--", lw=1.4, label=f"LE Corner R ({rules['line_end_corner_r_nm']}nm)")
    ax_rad.set_title("3. Calibrated Corner Rounding & Elbow Fillet Radii", fontweight="bold")
    ax_rad.set_xlabel("Drawn Width W (nm)")
    ax_rad.set_ylabel("Equivalent Radius (nm)")
    ax_rad.grid(True, ls=":", alpha=0.4)
    ax_rad.legend(fontsize=8)

    # Bar summary of complex 2-D DOE metrics (T-junc, Z-jog, U-turn, Pad)
    bar_labels, bar_vals, bar_cols = [], [], []
    for k, v in rules["tjunc_calibration"].items():
        bar_labels.append(k.replace("TJUNC_", "TJ_"))
        bar_vals.append(v["back_shrink_nm"])
        bar_cols.append("#42a5f5")
    for k, v in rules["zjog_calibration"].items():
        bar_labels.append(k.replace("ZJOG_", "ZJ_"))
        bar_vals.append(v["outer_diag_pull_nm"])
        bar_cols.append("#ef6c00")
    for k, v in rules["pad_calibration"].items():
        bar_labels.append(k.replace("PAD_", "PAD_"))
        bar_vals.append(v["width_gain_nm"])
        bar_cols.append("#2e7d32")
    x_pos = np.arange(len(bar_labels))
    ax_fam.bar(x_pos, bar_vals, color=bar_cols, alpha=0.85)
    ax_fam.set_xticks(x_pos)
    ax_fam.set_xticklabels(bar_labels, rotation=32, ha="right", fontsize=7.8)
    ax_fam.set_title("4. 2-D Topology Metrics (TJ Back / ZJ Pull / Pad Gain)", fontweight="bold")
    ax_fam.set_ylabel("Measured Shift / Gain (nm)")
    ax_fam.grid(True, axis="y", ls=":", alpha=0.4)

    fig.suptitle(f"Offline SEM Calibration Summary ({len(doe_cells)} Diverse Sites Across 6 Families)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plot_dir / "00_calibration_curves.png", dpi=180)
    plt.close(fig)

    # 2. One Multi-Panel Gallery Sheet per Topology Family (6 PNGs)
    family_order = [
        ("SIDEWALL",  "01_doe_sidewalls.png",       "Family 1: Sidewall Width x Spacing Sweep (16 Sites)"),
        ("LINE_END",  "02_doe_line_ends.png",       "Family 2: Line-End Tip-to-Tip & Orthogonal Bar Sweep (13 Sites)"),
        ("LBEND",     "03_doe_lbends.png",          "Family 3: 90-Deg L-Bends — Iso Widths & Dense Nested (4 Sites)"),
        ("TJUNC",     "04_doe_tjunctions.png",      "Family 4: T-Junction Back-Wall & Inner Elbow Sweep (3 Sites)"),
        ("ZJOG",      "05_doe_zjogs.png",           "Family 5: Z-Jog / Stair-Step Corner Pullback Sweep (4 Sites)"),
        ("UTURN_PAD", "06_doe_uturns_and_pads.png", "Family 6: U-Turn Slot Clearance & OPC Landing Pads (4 Sites)"),
    ]

    for fam_key, fname, title in family_order:
        cells = [c for c in doe_cells if c["family"] == fam_key]
        ncols = min(4, len(cells))
        nrows = math.ceil(len(cells) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.8 * nrows))
        ax_flat = np.atleast_1d(axes).ravel()
        for ax, c in zip(ax_flat, cells):
            _plot_doe_cell(ax, c)
        for ax in ax_flat[len(cells):]:
            ax.axis("off")

        h, l = ax_flat[0].get_legend_handles_labels()
        seen = dict(zip(l, h))
        fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=4, fontsize=9, frameon=True)
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0.05, 1, 0.94])
        fig.savefig(plot_dir / fname, dpi=175)
        plt.close(fig)

    # 3. Individual Zoomed PNG for Every Calibration Site (44 PNGs)
    if SAVE_INDIVIDUAL_SITES:
        for c in doe_cells:
            fig, ax = plt.subplots(figsize=(5.8, 4.8))
            _plot_doe_cell(ax, c, show_legend=True)
            ax.set_xlabel("X (nm)", fontsize=8.5)
            ax.set_ylabel("Y (nm)", fontsize=8.5)
            plt.tight_layout()
            fig.savefig(site_dir / f"{c['name']}.png", dpi=140)
            plt.close(fig)

    print(f"  Saved 7 calibration gallery/curve PNGs -> {plot_dir}/")
    if SAVE_INDIVIDUAL_SITES:
        print(f"  Saved {len(doe_cells)} individual site PNGs        -> {site_dir}/")

    # 4. KLayout GDSII Testchip (all 44 DOE cells arrayed by family row)
    if not HAS_GDSTK:
        print("  Skipped calibration GDS (install `gdstk` to enable)")
        return

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    top = lib.new_cell("TOP_CALIBRATION_DOE")
    pitch_x_um, pitch_y_um = 0.45, 0.38

    def _add(cell, geom, layer, dt=0):
        for p in iter_polys(geom):
            cell.add(gdstk.Polygon(np.asarray(p.exterior.coords, dtype=float) * 1e-3, layer=layer, datatype=dt))

    row_cursor = 0
    for fam_key, _, _ in family_order:
        cells = [c for c in doe_cells if c["family"] == fam_key]
        for idx, c in enumerate(cells):
            cell = lib.new_cell(c["name"])
            _add(cell, c["drawn"], layer=10, dt=0)
            _add(cell, c["c_in"],  layer=100, dt=0)
            _add(cell, c["c_out"], layer=100, dt=2)
            for (x1, y1), (x2, y2) in c["rays"]:
                cell.add(gdstk.FlexPath([(x1 * 1e-3, y1 * 1e-3), (x2 * 1e-3, y2 * 1e-3)],
                                        0.002, layer=130, datatype=1))
            cell.add(gdstk.Label(f"{c['name']} | {c['metric']}", (0.0, 0.14), layer=130, texttype=0))
            col = idx % 8
            row = row_cursor + (idx // 8)
            top.add(gdstk.Reference(cell, origin=(col * pitch_x_um, -row * pitch_y_um)))
        row_cursor += math.ceil(len(cells) / 8)

    gds_path = OUT_DIR / "calibration_doe.gds"
    lib.write_gds(str(gds_path))
    print(f"  Saved calibration GDS                  -> {gds_path} ({len(doe_cells)} cells)")


# =============================================================================
# STAGE 2 (ONLINE): Synthesize Contours from Drawn Layout + Rules & Verify Tile
# =============================================================================

def lookup_1d(table_dict, x):
    xs = sorted(float(k) for k in table_dict.keys())
    ys = [table_dict[str(int(k))] for k in xs]
    return float(np.interp(float(np.clip(x, xs[0], xs[-1])), xs, ys))


def lookup_2d(table_dict, w, s):
    """Bilinear interpolation on calibrated (W, S) table + OOD detection."""
    ws = sorted(float(k) for k in table_dict.keys())
    ss = sorted(float(k) for k in next(iter(table_dict.values())).keys())
    is_ood = (w < ws[0] - 0.5) or (s < ss[0] - 0.5)
    wc = float(np.clip(w, ws[0], ws[-1]))
    sc = float(np.clip(s, ss[0], ss[-1]))

    row_vals = []
    for wk in ws:
        row = table_dict[str(int(wk))]
        row_vals.append(float(np.interp(sc, ss, [row[str(int(sk))] for sk in ss])))
    val = float(np.interp(wc, ws, row_vals))
    return val, is_ood


def corner_spandrel(v, a_hat, b_hat, r):
    sq = Polygon([v, v + r * a_hat, v + r * a_hat + r * b_hat, v + r * b_hat])
    c = v + r * a_hat + r * b_hat
    return sq.difference(Point(c[0], c[1]).buffer(r, resolution=16))


def synthesize_layer_from_rules(layer_polys, rules):
    """
    Decompose every drawn Manhattan polygon into LINE_END / SIDEWALL edges and
    OUTER_90 / INNER_270 corners, measure local (W, S), look up calibrated offsets,
    and reconstruct inner contours (ZERO simulation, ZERO live SEM).
    """
    all_layer = unary_union(layer_polys)
    pred_polys = []
    ood_edges = 0

    for raw_poly in layer_polys:
        for poly in iter_polys(raw_poly):
            p = orient(poly.simplify(0.05, preserve_topology=True), sign=1.0)
            pts = np.asarray(p.exterior.coords[:-1], dtype=float)
            n = len(pts)
            if n < 4:
                continue

            turns = []
            for i in range(n):
                e_in = pts[i] - pts[(i - 1) % n]
                e_out = pts[(i + 1) % n] - pts[i]
                turns.append(1 if (e_in[0] * e_out[1] - e_in[1] * e_out[0]) > 0 else -1)

            offsets, le_midpoints = [], []
            for i in range(n):
                v1, v2 = pts[i], pts[(i + 1) % n]
                vec = v2 - v1
                elen = float(np.hypot(vec[0], vec[1]))
                t_hat = vec / (elen + 1e-9)
                n_in = np.array([-t_hat[1], t_hat[0]])
                mid = 0.5 * (v1 + v2)

                d_in = first_ray_hit(p.boundary, mid + 0.5 * n_in, mid + 300.0 * n_in)
                depth = (d_in + 0.5) if d_in is not None else elen
                d_out = first_ray_hit(all_layer, mid - 0.5 * n_in, mid - 200.0 * n_in)
                space = (d_out + 0.5) if d_out is not None else 200.0

                is_le = (turns[i] == 1 and turns[(i + 1) % n] == 1 and elen <= 76.0 and depth > 0.7 * elen)
                if is_le:
                    d_off, ood = lookup_2d(rules["line_end_in_nm"], elen, space)
                    le_midpoints.append(mid)
                else:
                    d_off, ood = lookup_2d(rules["sidewall_in_nm"], depth, space)

                d_off += rules["model_guardband_nm"]
                if ood:
                    d_off += rules["ood_extra_guardband_nm"]
                    ood_edges += 1
                offsets.append(d_off)

            strips = []
            for i in range(n):
                v1, v2 = pts[i], pts[(i + 1) % n]
                t_hat = (v2 - v1) / (float(np.linalg.norm(v2 - v1)) + 1e-9)
                n_in = np.array([-t_hat[1], t_hat[0]])
                d = offsets[i]
                ext_b = offsets[(i - 1) % n] if turns[i] == -1 else 1.0
                ext_f = offsets[(i + 1) % n] if turns[(i + 1) % n] == -1 else 1.0
                a, b = v1 - ext_b * t_hat, v2 + ext_f * t_hat
                strips.append(Polygon([a, b, b + d * n_in, a + d * n_in]))

            shrunk = p.difference(unary_union(strips))
            if shrunk.is_empty:
                continue

            for sub in iter_polys(shrunk):
                sub = orient(sub.simplify(0.05, preserve_topology=True), sign=1.0)
                spts = np.asarray(sub.exterior.coords[:-1], dtype=float)
                m = len(spts)
                cuts, adds = [], []
                for i in range(m):
                    vp, v, vn = spts[(i - 1) % m], spts[i], spts[(i + 1) % m]
                    va, vb = vp - v, vn - v
                    la, lb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                    if la < 2.0 or lb < 2.0:
                        continue
                    ah, bh = va / la, vb / lb
                    if abs(float(np.dot(ah, bh))) > 0.08:
                        continue
                    is_convex = ((v[0] - vp[0]) * (vn[1] - v[1]) - (v[1] - vp[1]) * (vn[0] - v[0])) > 0
                    est_w = min(la, lb) + 12.0
                    if is_convex:
                        near_le = any(np.linalg.norm(v - lm) < 42.0 for lm in le_midpoints)
                        r_tgt = (
                            rules["line_end_corner_r_nm"]
                            if near_le
                            else lookup_1d(rules["outer_90_r_by_width_nm"], est_w)
                        )
                        r = min(r_tgt, 0.48 * min(la, lb))
                        if r > 0.5:
                            cuts.append(corner_spandrel(v, ah, bh, r))
                    else:
                        r_tgt = lookup_1d(rules["inner_270_r_by_width_nm"], est_w)
                        r = min(r_tgt, 0.48 * min(la, lb))
                        if r > 0.5:
                            adds.append(corner_spandrel(v, ah, bh, r))

                if cuts:
                    sub = sub.difference(unary_union(cuts))
                if adds:
                    sub = unary_union([sub, *adds])
                if not sub.is_empty:
                    pred_polys.append(sub)

    return unary_union(pred_polys) if pred_polys else Polygon(), ood_edges


def verify_tile(tile, m1_in, m2_in, m1_out):
    """Dual-layer sharp-via verification with coupled multi-via shift resolution."""
    hw, hh = VIA_W / 2.0, VIA_H / 2.0
    ehw, ehh = hw + OVL_X, hh + OVL_Y
    m1_drawn = unary_union(tile["m1_drawn"])
    m2_drawn = unary_union(tile["m2_drawn"])

    r_m1_all = erode_box(m1_in, ehw, ehh)
    r_m2_all = erode_box(m2_in, ehw, ehh)
    m1_out_parts = list(iter_polys(m1_out))

    def own_poly(parts, pt):
        for p in parts:
            if p.covers(pt):
                return p
        return min(parts, key=lambda p: p.distance(pt)) if parts else Polygon()

    def build_rv(v_idx, active_centers):
        vx, vy = tile["vias"][v_idx]["xy"]
        p0 = Point(vx, vy)
        own_m1 = own_poly(tile["m1_mask"], p0)
        own_m2 = own_poly(tile["m2_drawn"], p0)
        rv = r_m1_all.intersection(own_m1).intersection(r_m2_all.intersection(own_m2))

        forb = []
        for j, (nx, ny) in enumerate(active_centers):
            if j != v_idx and math.hypot(nx - vx, ny - vy) < 150.0:
                nv = rect(nx, ny, hw, hh)
                forb.append(dilate_box(nv, hw, hh).buffer(MIN_VIA_SPACE))
        own_out = own_poly(m1_out_parts, p0)
        for nm in m1_out_parts:
            if nm is not own_out and nm.distance(p0) < 120.0:
                forb.append(dilate_box(nm, ehw, ehh).buffer(MIN_METAL_SPACE))

        if forb:
            rv = rv.difference(unary_union(forb))
        return rv if (not rv.is_empty and rv.area > 1e-6) else Polygon()

    def margin_of(pt, rv):
        if rv.is_empty:
            return float("-inf")
        return float(pt.distance(rv.boundary)) if rv.covers(pt) else -float(pt.distance(rv))

    active_centers = [v["xy"] for v in tile["vias"]]
    init_info = []
    for i, v in enumerate(tile["vias"]):
        vx, vy = v["xy"]
        req = rect(vx, vy, hw + DRC_ENC - 1e-6, hh + DRC_ENC - 1e-6)
        vb = rect(vx, vy, hw, hh)
        drc_ok = (
            m1_drawn.covers(req)
            and m2_drawn.covers(req)
            and all(
                vb.distance(rect(*tile["vias"][j]["xy"], hw, hh)) >= MIN_VIA_SPACE - 1e-6
                for j in range(len(tile["vias"])) if j != i
            )
        )
        rv = build_rv(i, active_centers)
        init_info.append((i, drc_ok, rv, margin_of(Point(vx, vy), rv)))

    order = sorted(init_info, key=lambda x: (x[2].area, x[3]))
    out = {}
    for i, drc_ok, _, _ in order:
        v = tile["vias"][i]
        vx, vy = v["xy"]
        p0 = Point(vx, vy)
        rv = build_rv(i, active_centers)
        m = margin_of(p0, rv)

        if rv.is_empty:
            out[i] = dict(name=v["name"], xy=(vx, vy), drc=drc_ok, status="UNFIXABLE_RESHAPE",
                          margin=None, shift=None, rv=rv)
            continue

        if m >= WARN_MARGIN:
            status, shift = ("SAFE" if drc_ok else "WAIVER_OK"), (0.0, 0.0)
        else:
            status = "ACTION_REQUIRED" if m < 0 else "LOW_MARGIN"
            core = rv.buffer(-WARN_MARGIN)
            if not core.is_empty and core.area > 1e-6:
                target = core
            else:
                target = max((polylabel(p, tolerance=0.2) for p in iter_polys(rv)),
                             key=lambda pt: pt.distance(rv.boundary))
            _, dst = nearest_points(p0, target)
            shift = (round(dst.x - vx, 1), round(dst.y - vy, 1))
            active_centers[i] = (vx + shift[0], vy + shift[1])

        out[i] = dict(name=v["name"], xy=(vx, vy), drc=drc_ok, status=status,
                      margin=round(m, 1), shift=shift, rv=rv)

    return [out[i] for i in range(len(tile["vias"]))]


# =============================================================================
# Dense 2-D Logic Tile Generator (720 x 460 nm, 11 Vias)
# =============================================================================

def build_dense_logic_tile():
    m2_drawn = [
        box(20, 20, 175, 440),
        box(220, 20, 300, 440),
        box(350, 20, 430, 440),
        box(488, 225, 552, 440),   # M2 stub ending at y=225
        box(480, 20, 560, 175),
        box(605, 20, 705, 440),
    ]

    m1_top = box(45, 345, 425, 409)
    m1_lbend = unary_union([box(560, 345, 685, 409), box(621, 285, 685, 409)])
    m1_jog = unary_union([
        box(215, 230, 422, 294), box(228, 170, 292, 294),
        box(358, 170, 422, 294), box(358, 170, 445, 234),
    ])
    m1_dual = box(485, 220, 580, 305)
    m1_coupled = unary_union([box(30, 32, 165, 96), box(62, 32, 165, 175)])
    m1_opc_drawn = box(215, 52, 450, 96)
    m1_opc_mask = unary_union([m1_opc_drawn, box(348, 36, 432, 112)])
    m1_pinch = box(478, 56, 562, 104)
    m1_dense_mid = box(608, 88, 705, 152)
    m1_dense_bot = box(608, 0, 705, 44)
    m1_dense_top = box(608, 196, 705, 240)

    m1_drawn = [m1_top, m1_lbend, m1_jog, m1_dual, m1_coupled, m1_opc_drawn,
                m1_pinch, m1_dense_mid, m1_dense_bot, m1_dense_top]
    m1_mask = [m1_top, m1_lbend, m1_jog, m1_dual, m1_coupled, m1_opc_mask,
               m1_pinch, m1_dense_mid, m1_dense_bot, m1_dense_top]

    vias = [
        dict(name="V01_LineEnd",    xy=(70.0,  377.0)),
        dict(name="V02_LBend",      xy=(660.0, 384.0)),
        dict(name="V03_TJunction",  xy=(260.0, 262.0)),
        dict(name="V04_JogOuter",   xy=(397.0, 269.0)),
        dict(name="V05_OPCWaiver",  xy=(390.0,  74.0)),
        dict(name="V06_DualM2Stub", xy=(520.0, 250.0)),
        dict(name="V07_NeckPinch",  xy=(520.0,  80.0)),
        dict(name="V08_CoupledDet", xy=(55.0,   64.0)),
        dict(name="V09_Blocker",    xy=(127.0,  64.0)),
        dict(name="V10_LowMargin",  xy=(387.0, 377.0)),
        dict(name="V11_DenseTrack", xy=(655.0, 120.0)),
    ]
    return dict(m1_drawn=m1_drawn, m1_mask=m1_mask, m2_drawn=m2_drawn, vias=vias)


# =============================================================================
# STAGE 3: Dense-Tile Full Map + 11 Individual Via Zoom PNGs
# =============================================================================

STATUS_COL = {
    "SAFE": "#2e7d32", "WAIVER_OK": "#1565c0", "LOW_MARGIN": "#ef6c00",
    "ACTION_REQUIRED": "#c62828", "UNFIXABLE_RESHAPE": "#6a1b9a",
}


def _draw_tile_layers(ax, tile, m1_pred, m1_gt, m2_gt, res_online):
    draw_geom(ax, unary_union(tile["m2_drawn"]), fc="#f5e6c8", ec="#c49a45", alpha=0.20, lw=0.8, ls=":", label="Drawn M2")
    draw_geom(ax, m2_gt, fc="none", ec="#c47f17", alpha=0.55, lw=1.0, ls="-", label="Ground-Truth M2")
    draw_geom(ax, unary_union(tile["m1_drawn"]), fc="#e0e0e0", ec="#666666", alpha=0.25, lw=1.0, ls="--", label="Drawn M1")
    draw_geom(ax, m1_gt, fc="#6baed6", ec="#08519c", alpha=0.30, lw=1.4, label="Ground-Truth SEM M1")
    draw_geom(ax, m1_pred, fc="none", ec="#980043", alpha=0.95, lw=1.6, ls="--", label="Online Rule-Predicted M1")

    rv_lbl = True
    for r in res_online:
        if not r["rv"].is_empty:
            draw_geom(ax, r["rv"], fc="#74c476", ec="#006d2c", alpha=0.35, lw=0.9,
                      label="R_valid (Online)" if rv_lbl else None)
            rv_lbl = False

    hw, hh = VIA_W / 2.0, VIA_H / 2.0
    drawn_lbl, shift_lbl = True, True
    for r in res_online:
        vx, vy = r["xy"]
        col = STATUS_COL[r["status"]]
        draw_geom(ax, rect(vx, vy, hw, hh), ec=col, alpha=1.0, lw=1.9,
                  label="Drawn Via (status color)" if drawn_lbl else None)
        drawn_lbl = False
        if r["shift"] and r["shift"] != (0.0, 0.0):
            nx, ny = vx + r["shift"][0], vy + r["shift"][1]
            draw_geom(ax, rect(nx, ny, hw, hh), ec="#006d2c", alpha=1.0, lw=1.8, ls="--",
                      label="Online Shifted Via" if shift_lbl else None)
            shift_lbl = False
            ax.annotate("", xy=(nx, ny), xytext=(vx, vy),
                        arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.8))


def plot_dense_tile_and_zooms(tile, m1_pred, m1_gt, m2_gt, res_online, res_gt, speedup):
    # 1. Full 720x460 nm dense tile
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    _draw_tile_layers(ax, tile, m1_pred, m1_gt, m2_gt, res_online)
    for r in res_online:
        vx, vy = r["xy"]
        col = STATUS_COL[r["status"]]
        short_tag = r["status"].replace("_REQUIRED", "").replace("_RESHAPE", "")
        ax.text(vx, vy + 21, f"{r['name'].split('_')[0]}:{short_tag}", ha="center",
                fontsize=7.8, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

    ax.set_xlim(5, 720)
    ax.set_ylim(-10, 455)
    ax.set_aspect("equal")
    ax.grid(True, ls=":", alpha=0.3)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")
    ax.set_title(
        f"Dense 2-D Logic Tile Transfer Proof (Online Rules vs. Hidden Ground-Truth SEM | {speedup:.1f}x Faster)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "dense_tile_validation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Individual zoomed close-up PNG for each of the 11 vias
    via_dir = OUT_DIR / "dense_tile_vias"
    via_dir.mkdir(parents=True, exist_ok=True)
    for ro, rg in zip(res_online, res_gt):
        vx, vy = ro["xy"]
        fig, ax = plt.subplots(figsize=(6.0, 5.4))
        _draw_tile_layers(ax, tile, m1_pred, m1_gt, m2_gt, res_online)
        ax.set_xlim(vx - 85, vx + 85)
        ax.set_ylim(vy - 85, vy + 85)
        ax.set_aspect("equal")
        ax.grid(True, ls=":", alpha=0.35)
        ax.set_xlabel("X (nm)")
        ax.set_ylabel("Y (nm)")
        mo = f"{ro['margin']:+.1f}nm" if ro["margin"] is not None else "EMPTY"
        mg = f"{rg['margin']:+.1f}nm" if rg["margin"] is not None else "EMPTY"
        sh = f"{ro['shift']}" if ro["shift"] is not None else "RESHAPE"
        ax.set_title(
            f"{ro['name']}  |  DRC:{'PASS' if ro['drc'] else 'FAIL'} -> {ro['status']}\n"
            f"Online m={mo} vs GT m={mg}  |  Shift={sh}",
            fontsize=9.2, fontweight="bold", color=STATUS_COL[ro["status"]],
        )
        ax.legend(loc="upper right", fontsize=7.0, framealpha=0.9)
        plt.tight_layout()
        fig.savefig(via_dir / f"{ro['name']}.png", dpi=150)
        plt.close(fig)

    print(f"  Saved dense tile map + 11 via zooms    -> {OUT_DIR}/dense_tile_validation.png, {via_dir}/")


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- STAGE 1: Offline Diverse Calibration ---
    print("[Stage 1] Running Offline Calibration DOE (44 diverse sites across 6 families)...")
    t0 = time.perf_counter()
    rules, doe_cells = calibrate_rules(n_dies=3)
    t_cal = (time.perf_counter() - t0) * 1000
    with open(OUT_DIR / "calibrated_rules.json", "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)
    print(f"  Calibrated {len(doe_cells)} sites in {t_cal:.0f} ms -> {OUT_DIR}/calibrated_rules.json")
    print(f"  Sidewall shrink (64nm iso/dense) : {rules['sidewall_in_nm']['64']['200']} / {rules['sidewall_in_nm']['64']['36']} nm")
    print(f"  Line-end pullback (64nm iso)     : {rules['line_end_in_nm']['64']['200']} nm (corner R={rules['line_end_corner_r_nm']} nm)")
    print(f"  L-bend outer R by W              : {rules['outer_90_r_by_width_nm']}")
    print(f"  L-bend inner R by W              : {rules['inner_270_r_by_width_nm']}")
    export_calibration_outputs(rules, doe_cells)

    tile = build_dense_logic_tile()

    # --- STAGE 2: Online Blind Transfer on Dense 2-D Logic Tile (NO SEM, NO BLUR) ---
    print("\n[Stage 2] Running online rule transfer on unseen 720x460 nm dense logic tile...")
    t0 = time.perf_counter()
    m1_pred, ood_m1 = synthesize_layer_from_rules(tile["m1_mask"], rules)
    m2_pred, ood_m2 = synthesize_layer_from_rules(tile["m2_drawn"], rules)
    m1_out_pred = unary_union([p.buffer(rules["outer_expand_nm"]) for p in tile["m1_mask"]])
    res_online = verify_tile(tile, m1_pred, m2_pred, m1_out_pred)
    t_online = (time.perf_counter() - t0) * 1000

    # --- STAGE 3: Blind Ground-Truth Validation ---
    print("[Stage 3] Grading blindly against hidden ground-truth full-tile contours...")
    t0 = time.perf_counter()
    m1_gt, m1_out_gt = sim_contours(unary_union(tile["m1_mask"]), seed=9901)
    m2_gt, _ = sim_contours(unary_union(tile["m2_drawn"]), seed=9902)
    res_gt = verify_tile(tile, m1_gt, m2_gt, m1_out_gt)
    t_gt = (time.perf_counter() - t0) * 1000
    speedup = t_gt / max(t_online, 1e-6)

    hdr = (f"{'Via':<15} | {'DRC':<4} | {'Online Rule Status':<18} | {'Ground Truth':<18} | "
           f"{'Onl m':>6} | {'GT m':>6} | {'Shift (Online)':>14} | {'GT Post-m':>9}")
    print("\n" + hdr)
    print("-" * len(hdr))

    rows, errs = [], []
    exact_match, false_safe, shifts_total, shifts_safe_on_gt = 0, 0, 0, 0

    for ro, rg in zip(res_online, res_gt):
        drc_s = "PASS" if ro["drc"] else "FAIL"
        mo_s = f"{ro['margin']:+.1f}" if ro["margin"] is not None else "EMPTY"
        mg_s = f"{rg['margin']:+.1f}" if rg["margin"] is not None else "EMPTY"
        sh_s = f"({ro['shift'][0]:+.1f},{ro['shift'][1]:+.1f})" if ro["shift"] is not None else "RESHAPE"

        gt_post = None
        if ro["shift"] is not None and not rg["rv"].is_empty:
            pt = Point(ro["xy"][0] + ro["shift"][0], ro["xy"][1] + ro["shift"][1])
            gt_post = round(float(pt.distance(rg["rv"].boundary) if rg["rv"].covers(pt) else -pt.distance(rg["rv"])), 1)
            if ro["status"] == "ACTION_REQUIRED":
                shifts_total += 1
                if gt_post >= 0.0:
                    shifts_safe_on_gt += 1

        gt_post_s = f"{gt_post:+.1f}nm" if gt_post is not None else "N/A"
        print(f"{ro['name']:<15} | {drc_s:<4} | {ro['status']:<18} | {rg['status']:<18} | "
              f"{mo_s:>6} | {mg_s:>6} | {sh_s:>14} | {gt_post_s:>9}")

        if ro["status"] == rg["status"]:
            exact_match += 1
        if rg["status"] in ("ACTION_REQUIRED", "UNFIXABLE_RESHAPE") and ro["status"] in ("SAFE", "WAIVER_OK"):
            false_safe += 1
        if ro["margin"] is not None and rg["margin"] is not None:
            errs.append(abs(ro["margin"] - rg["margin"]))

        rows.append({
            "via": ro["name"], "geom_drc": drc_s,
            "online_status": ro["status"], "gt_status": rg["status"],
            "online_margin_nm": ro["margin"], "gt_margin_nm": rg["margin"],
            "shift_dx_nm": ro["shift"][0] if ro["shift"] else None,
            "shift_dy_nm": ro["shift"][1] if ro["shift"] else None,
            "gt_post_shift_margin_nm": gt_post,
        })

    with open(OUT_DIR / "dense_tile_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plot_dense_tile_and_zooms(tile, m1_pred, m1_gt, m2_gt, res_online, res_gt, speedup)

    mae = float(np.mean(errs)) if errs else 0.0
    print("\n--- Blind Transfer Summary ---")
    print(f"  False-Safe Escapes     : {false_safe}/{len(rows)} ({100.0 * false_safe / len(rows):.0f}%)")
    print(f"  Exact Status Agreement : {exact_match}/{len(rows)} ({100.0 * exact_match / len(rows):.0f}%)")
    print(f"  Mean Margin Error      : {mae:.2f} nm (OOD edges guarded: {ood_m1 + ood_m2})")
    print(f"  Online Shifts Safe GT  : {shifts_safe_on_gt}/{shifts_total}")
    print(f"  Runtime                : {t_online:.0f} ms (Online) vs {t_gt:.0f} ms (Full-Tile Sim) -> {speedup:.1f}x faster")


if __name__ == "__main__":
    main()