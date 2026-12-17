"""
PoC: Offline SEM Rule Calibration -> Blind Online Transfer to a Dense 2-D Logic Tile
-------------------------------------------------------------------------------------
Stage 1 (Offline): Calibrate (SIDEWALL, LINE_END, OUTER_90, INNER_270) rules from a
                   22-cell canonical DOE -> saves calibrated_rules.json,
                   calibration_doe.png, and calibration_doe.gds (if gdstk installed)
Stage 2 (Online) : Run on an unseen 720x460 nm dense 2-D logic tile (11 vias across
                   line-ends, L-bend, T-junction, Z-jog, OPC pad, pinch, dense tracks,
                   and a coupled via pair) using ONLY drawn polygons + calibrated rules
Stage 3 (Proof)  : Grade Stage 2 blindly against full-tile ground-truth contours ->
                   exports dense_tile_report.csv & dense_tile_validation.png

Units: nanometers (nm). All vias are sharp-cornered rectangles.
"""

import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from skimage.draw import polygon as sk_poly
from skimage.measure import find_contours
from shapely.geometry import (
    box, Point, Polygon, MultiPolygon, MultiPoint,
    LineString, MultiLineString, GeometryCollection,
)
from shapely.geometry.polygon import orient
from shapely.ops import unary_union, nearest_points, polylabel

try:
    import gdstk
    HAS_GDSTK = True
except ImportError:
    HAS_GDSTK = False

# --- Process Rules (nm) ---
VIA_W, VIA_H = 32.0, 32.0
OVL_X, OVL_Y = 4.0, 4.0
DRC_ENC = 8.0
WARN_MARGIN = 4.5
MIN_VIA_SPACE = 36.0
MIN_METAL_SPACE = 18.0
MODEL_GUARDBAND = 0.5       # Baseline conservative inward guardband
OOD_EXTRA_GUARDBAND = 1.5   # Extra guardband if dense context is outside DOE bounds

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


# =============================================================================
# STAGE 1 (OFFLINE): Calibrate Labeled Edge/Corner Rules from Canonical DOE
# =============================================================================

def calibrate_rules(n_dies=3):
    doe_w = [44.0, 48.0, 64.0, 80.0]
    doe_s = [40.0, 64.0, 200.0]
    doe_cells = []

    # 1. SIDEWALL: width x side-to-side space
    sw_in = {w: {} for w in doe_w}
    outer_expands = []
    for w in doe_w:
        for s in doe_s:
            shapes = [box(0, -w / 2, 220, w / 2)]
            if s < 200.0:
                shapes.append(box(0, w / 2 + s, 220, w / 2 + s + w))
                shapes.append(box(0, -w / 2 - s - w, 220, -w / 2 - s))
            geom = unary_union(shapes)
            ray_pts = [(110, -w / 2 - 10), (110, w / 2 + 10)]
            ray = LineString(ray_pts)

            in_ws, out_ws = [], []
            best_c_in, best_c_out, min_w = None, None, float("inf")
            for d in range(n_dies):
                c_in, c_out = sim_contours(geom, seed=1000 + int(w) * 10 + int(s) + d)
                for arr, c in [(in_ws, c_in), (out_ws, c_out)]:
                    hit = c.intersection(ray)
                    segs = [hit] if isinstance(hit, LineString) else [
                        g for g in getattr(hit, "geoms", []) if isinstance(g, LineString)
                    ]
                    if segs:
                        seg = min(segs, key=lambda ls: ls.distance(Point(110, 0)))
                        arr.append(seg.length)
                if in_ws and in_ws[-1] < min_w:
                    min_w, best_c_in, best_c_out = in_ws[-1], c_in, c_out

            val = round(max(0.0, (w - min(in_ws)) / 2.0), 2)
            sw_in[w][s] = val
            outer_expands.append(max(0.0, (max(out_ws) - w) / 2.0))
            doe_cells.append(dict(
                name=f"SW_W{int(w)}_S{int(s)}", kind="SIDEWALL", w=w, s=s,
                drawn=geom, c_in=best_c_in, c_out=best_c_out,
                rays=[ray_pts], metric=f"sw_in={val}nm",
            ))

    # 2. LINE_END: width x tip-to-tip space + corner fillet radius
    le_w = [48.0, 64.0, 80.0]
    le_pull = {w: {} for w in le_w}
    r_le_list = []
    for w in le_w:
        for s in doe_s:
            shapes = [box(0, -w / 2, 180, w / 2)]
            if s < 200.0:
                shapes.append(box(-s - 120, -w / 2, -s, w / 2))
            geom = unary_union(shapes)
            tips, corners = [], []
            sw_ref = sw_in[w][200.0]
            y_probe = max(2.0, (w / 2.0 - sw_ref) - 6.0)
            best_c_in, best_c_out, max_tip = None, None, -1.0

            for d in range(n_dies):
                c_in, c_out = sim_contours(geom, seed=2000 + int(w) * 10 + int(s) + d)
                wire = unary_union([p for p in iter_polys(c_in) if p.bounds[2] > 20])
                t = first_ray_hit(wire, (-15, 0), (120, 0))
                c_top = first_ray_hit(wire, (-15, y_probe), (120, y_probe))
                c_bot = first_ray_hit(wire, (-15, -y_probe), (120, -y_probe))
                if t is not None:
                    tip_val = t - 15.0
                    tips.append(tip_val)
                    if tip_val > max_tip:
                        max_tip, best_c_in, best_c_out = tip_val, c_in, c_out
                if c_top is not None and c_bot is not None:
                    corners.append(max(c_top, c_bot) - 15.0)

            tip_wc = max(tips)
            val = round(max(sw_ref, tip_wc), 2)
            le_pull[w][s] = val
            if w == 64.0 and s == 200.0 and corners:
                delta_c = max(0.5, max(corners) - tip_wc)
                d_edge = (w / 2.0 - sw_ref) - y_probe
                r_le_list.append(min((d_edge + delta_c) + math.sqrt(2 * d_edge * delta_c), 0.48 * (w - 2 * sw_ref)))

            doe_cells.append(dict(
                name=f"LE_W{int(w)}_S{int(s)}", kind="LINE_END", w=w, s=s,
                drawn=geom, c_in=best_c_in, c_out=best_c_out,
                rays=[[(-15, 0), (50, 0)], [(-15, y_probe), (50, y_probe)], [(-15, -y_probe), (50, -y_probe)]],
                metric=f"le_in={val}nm",
            ))

    # 3. L-BEND: outer 90-deg rounding & inner 270-deg elbow fillet (64 nm ref)
    lb = unary_union([box(0, 0, 180, 64), box(0, 0, 64, 180)])
    u_outs, u_ins = [], []
    best_c_in, best_c_out = None, None
    for d in range(n_dies):
        c_in, c_out = sim_contours(lb, seed=3000 + d)
        h_out = first_ray_hit(c_in, (-10, -10), (110, 110))
        h_in = first_ray_hit(c_in, (110, 110), (-10, -10))
        if h_out is not None:
            u_outs.append(-10.0 + h_out / math.sqrt(2))
        if h_in is not None:
            u_ins.append(110.0 - h_in / math.sqrt(2))
        best_c_in, best_c_out = c_in, c_out

    sw_64 = sw_in[64.0][200.0]
    k_diag = 1.0 - 1.0 / math.sqrt(2)
    r_outer_90 = round(max(1.0, max(u_outs) - sw_64) / k_diag, 2)
    r_inner_270 = round(max(0.0, min(u_ins) - (64.0 - sw_64)) / k_diag, 2)

    doe_cells.append(dict(
        name="LBEND_W64", kind="LBEND", w=64.0, s=200.0,
        drawn=lb, c_in=best_c_in, c_out=best_c_out,
        rays=[[(-10, -10), (110, 110)]],
        metric=f"R_out={r_outer_90}, R_in={r_inner_270}nm",
    ))

    rules = {
        "widths_nm": doe_w,
        "spaces_nm": doe_s,
        "sidewall_in_nm": {str(int(w)): {str(int(s)): v for s, v in row.items()} for w, row in sw_in.items()},
        "line_end_in_nm": {str(int(w)): {str(int(s)): v for s, v in row.items()} for w, row in le_pull.items()},
        "line_end_corner_r_nm": round(float(np.mean(r_le_list)) if r_le_list else 22.0, 2),
        "outer_90_r_nm": r_outer_90,
        "inner_270_r_nm": r_inner_270,
        "outer_expand_nm": round(max(outer_expands), 2),
        "model_guardband_nm": MODEL_GUARDBAND,
        "ood_extra_guardband_nm": OOD_EXTRA_GUARDBAND,
    }
    return rules, doe_cells


def export_calibration_outputs(rules, doe_cells, out_png="calibration_doe.png", out_gds="calibration_doe.gds"):
    """Export (1) Matplotlib visual of DOE structures + curves, and (2) KLayout GDSII testchip."""
    pick = ["SW_W48_S200", "SW_W64_S40", "LE_W48_S200", "LE_W64_S200", "LE_W64_S40", "LBEND_W64"]
    by_name = {c["name"]: c for c in doe_cells}

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    ax_list = axes.ravel()

    for ax, name in zip(ax_list[:6], pick):
        c = by_name[name]
        draw_geom(ax, c["drawn"], fc="#e0e0e0", ec="#555", alpha=0.25, lw=1.0, ls="--", label="Drawn Mask")
        draw_geom(ax, c["c_out"], fc="#9ecae1", ec="#3182bd", alpha=0.18, lw=0.8, ls=":", label="Outer Contour")
        draw_geom(ax, c["c_in"],  fc="#4292c6", ec="#08519c", alpha=0.35, lw=1.5, label="Inner Contour")
        for (x1, y1), (x2, y2) in c["rays"]:
            ax.plot([x1, x2], [y1, y2], color="#cb181d", lw=1.5, ls="-.", label="Probe Ray")
        ax.set_title(f"{name}\n{c['metric']}", fontsize=9.5, fontweight="bold")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, ls=":", alpha=0.3)

    # Panel 7: Sidewall Shrink vs Width & Space
    ax_sw = ax_list[6]
    ws_sw = sorted(int(k) for k in rules["sidewall_in_nm"])
    for s_key in ["40", "64", "200"]:
        lbl = "Iso (200nm)" if s_key == "200" else f"S={s_key}nm"
        vals = [rules["sidewall_in_nm"][str(w)][s_key] for w in ws_sw]
        ax_sw.plot(ws_sw, vals, "o-", lw=1.8, label=lbl)
    ax_sw.set_title("Calibrated Sidewall Shrink", fontsize=9.5, fontweight="bold")
    ax_sw.set_xlabel("Drawn Width W (nm)")
    ax_sw.set_ylabel("Inner Shrink per Edge (nm)")
    ax_sw.grid(True, ls=":", alpha=0.4)
    ax_sw.legend(fontsize=8)

    # Panel 8: Line-End Pullback vs Width & Space
    ax_le = ax_list[7]
    ws_le = sorted(int(k) for k in rules["line_end_in_nm"])
    for s_key in ["40", "64", "200"]:
        lbl = "Iso (200nm)" if s_key == "200" else f"St2t={s_key}nm"
        vals = [rules["line_end_in_nm"][str(w)][s_key] for w in ws_le]
        ax_le.plot(ws_le, vals, "s-", lw=1.8, label=lbl)
    ax_le.set_title("Calibrated Line-End Pullback", fontsize=9.5, fontweight="bold")
    ax_le.set_xlabel("Drawn Width W (nm)")
    ax_le.set_ylabel("Total Tip Pullback (nm)")
    ax_le.grid(True, ls=":", alpha=0.4)
    ax_le.legend(fontsize=8)

    handles, labels = ax_list[0].get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=4, fontsize=9, frameon=True)
    fig.suptitle("Stage 1 Offline Calibration DOE: Test Structures, Probe Rays & Extracted Rules",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"  Saved calibration plot -> {out_png}")

    # KLayout GDSII Testchip (all 22 DOE cells)
    if not HAS_GDSTK:
        print("  Skipped calibration GDS (install `gdstk` to enable)")
        return

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    top = lib.new_cell("TOP_CALIBRATION_DOE")
    pitch_x_um, pitch_y_um = 0.45, 0.35

    def _add(cell, geom, layer, dt=0):
        for p in iter_polys(geom):
            cell.add(gdstk.Polygon(np.asarray(p.exterior.coords, dtype=float) * 1e-3, layer=layer, datatype