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
            cell.add(gdstk.Polygon(np.asarray(p.exterior.coords, dtype=float) * 1e-3, layer=layer, datatype=dt))

    for idx, c in enumerate(doe_cells):
        cell = lib.new_cell(c["name"])
        _add(cell, c["drawn"], layer=10, dt=0)     # Drawn M1 DOE mask
        _add(cell, c["c_in"],  layer=100, dt=0)    # Worst-case Inner contour
        _add(cell, c["c_out"], layer=100, dt=2)    # Worst-case Outer contour
        for (x1, y1), (x2, y2) in c["rays"]:       # Probe rays as thin paths
            cell.add(gdstk.FlexPath([(x1 * 1e-3, y1 * 1e-3), (x2 * 1e-3, y2 * 1e-3)],
                                    0.002, layer=130, datatype=1))
        cell.add(gdstk.Label(f"{c['name']} | {c['metric']}", (0.0, 0.13), layer=130, texttype=0))
        col, row = idx % 6, idx // 6
        top.add(gdstk.Reference(cell, origin=(col * pitch_x_um, -row * pitch_y_um)))

    lib.write_gds(out_gds)
    print(f"  Saved calibration GDS  -> {out_gds} ({len(doe_cells)} cells)")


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


# =============================================================================
# STAGE 2 (ONLINE): Synthesize Contours from Drawn Layout + Rules & Verify Tile
# =============================================================================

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

            # Vertex turn signs (+1 = OUTER_90 convex, -1 = INNER_270 concave)
            turns = []
            for i in range(n):
                e_in = pts[i] - pts[(i - 1) % n]
                e_out = pts[(i + 1) % n] - pts[i]
                turns.append(1 if (e_in[0] * e_out[1] - e_in[1] * e_out[0]) > 0 else -1)

            # Classify edges, measure local (W, S), and look up inward offsets
            offsets = []
            le_midpoints = []
            for i in range(n):
                v1, v2 = pts[i], pts[(i + 1) % n]
                vec = v2 - v1
                elen = float(np.hypot(vec[0], vec[1]))
                t_hat = vec / (elen + 1e-9)
                n_in = np.array([-t_hat[1], t_hat[0]])  # Inward normal for CCW ring
                mid = 0.5 * (v1 + v2)

                # Inward ray -> perpendicular local width/depth
                d_in = first_ray_hit(p.boundary, mid + 0.5 * n_in, mid + 300.0 * n_in)
                depth = (d_in + 0.5) if d_in is not None else elen

                # Outward ray -> facing neighbor spacing (S_t2t or S_s2s)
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

            # Subtract exact variable-offset inward edge strips
            strips = []
            for i in range(n):
                v1, v2 = pts[i], pts[(i + 1) % n]
                t_hat = (v2 - v1) / (float(np.linalg.norm(v2 - v1)) + 1e-9)
                n_in = np.array([-t_hat[1], t_hat[0]])
                d = offsets[i]
                ext_b = offsets[(i - 1) % n] if turns[i] == -1 else 1.0
                ext_f = offsets[(i + 1) % n] if turns[(i + 1) % n] == -1 else 1.0
                a = v1 - ext_b * t_hat
                b = v2 + ext_f * t_hat
                strips.append(Polygon([a, b, b + d * n_in, a + d * n_in]))

            shrunk = p.difference(unary_union(strips))
            if shrunk.is_empty:
                continue

            # Apply calibrated OUTER_90 corner rounding and INNER_270 elbow filleting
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
                    if is_convex:
                        near_le = any(np.linalg.norm(v - lm) < 42.0 for lm in le_midpoints)
                        r_tgt = rules["line_end_corner_r_nm"] if near_le else rules["outer_90_r_nm"]
                        r = min(r_tgt, 0.48 * min(la, lb))
                        if r > 0.5:
                            cuts.append(corner_spandrel(v, ah, bh, r))
                    else:
                        r = min(rules["inner_270_r_nm"], 0.48 * min(la, lb))
                        if r > 0.5:
                            adds.append(corner_spandrel(v, ah, bh, r))

                if cuts:
                    sub = sub.difference(unary_union(cuts))
                if adds:
                    sub = unary_union([sub, *adds])
                if not sub.is_empty:
                    pred_polys.append(sub)

    return unary_union(pred_polys) if pred_polys else Polygon(), ood_edges


def verify_tile(tile, m1_in, m2_in, m1_out, rules_mode="ONLINE"):
    """
    Dual-layer sharp-via verification with coupled multi-via shift resolution
    (tightest failing via shifts first and locks its keep-out for neighbors).
    """
    hw, hh = VIA_W / 2.0, VIA_H / 2.0
    ehw, ehh = hw + OVL_X, hh + OVL_Y
    m1_drawn = unary_union(tile["m1_drawn"])
    m2_drawn = unary_union(tile["m2_drawn"])

    # Pre-erode full M1 & M2 inner contours once for the tile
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

    # Pass 1: Score initial DRC + physical margin for every via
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
        m = margin_of(Point(vx, vy), rv)
        init_info.append((i, drc_ok, rv, m))

    # Pass 2: Coupled conflict solver — tightest failing via moves first & locks keep-out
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
            status = "SAFE" if drc_ok else "WAIVER_OK"
            shift = (0.0, 0.0)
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
# Dense 2-D Logic Tile Generator (720 x 460 nm, 11 Vias Across All Topologies)
# =============================================================================

def build_dense_logic_tile():
    m2_drawn = [
        box(20, 20, 175, 440),     # M2_1: wide left rail (hosts coupled pair V08/V09 + V01)
        box(220, 20, 300, 440),    # M2_2
        box(350, 20, 430, 440),    # M2_3
        box(488, 225, 552, 440),   # M2_4_stub (64 nm wide, ends at y=225)
        box(480, 20, 560, 175),    # M2_4_bot
        box(605, 20, 705, 440),    # M2_5
    ]

    m1_top = box(45, 345, 425, 409)                                                   # 64nm line
    m1_lbend = unary_union([box(560, 345, 685, 409), box(621, 285, 685, 409)])        # 90-deg L-bend
    m1_jog = unary_union([
        box(215, 230, 422, 294), box(228, 170, 292, 294),                             # T-junction
        box(358, 170, 422, 294), box(358, 170, 445, 234),                             # Z-jog corner
    ])
    m1_dual = box(485, 220, 580, 305)                                                 # Wide M1 under M2 stub
    m1_coupled = unary_union([box(30, 32, 165, 96), box(62, 32, 165, 175)])           # Line-end + pad (V08/V09)
    m1_opc_drawn = box(215, 52, 450, 96)                                              # 44nm drawn (fails 8nm DRC)
    m1_opc_mask = unary_union([m1_opc_drawn, box(348, 36, 432, 112)])                 # + OPC landing pad
    m1_pinch = box(478, 56, 562, 104)                                                 # 48nm min-DRC pinch
    m1_dense_mid = box(608, 88, 705, 152)                                             # Dense track (S=44nm)
    m1_dense_bot = box(608, 0, 705, 44)                                               # Neighbor track below
    m1_dense_top = box(608, 196, 705, 240)                                            # Neighbor track above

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
# STAGE 3: Blind Transfer Validation, CSV Export, & Clean Engineering Plot
# =============================================================================

def plot_dense_tile(tile, m1_pred, m1_gt, m2_gt, res_online, speedup, out_png):
    fig, ax = plt.subplots(figsize=(13.5, 8.2))

    # M2 subtle background
    draw_geom(ax, unary_union(tile["m2_drawn"]), fc="#f5e6c8", ec="#c49a45", alpha=0.20, lw=0.8, ls=":", label="Drawn M2")
    draw_geom(ax, m2_gt, fc="none", ec="#c47f17", alpha=0.55, lw=1.0, ls="-", label="Ground-Truth M2")

    # M1 drawn vs Ground-Truth SEM vs Online Rule-Predicted
    draw_geom(ax, unary_union(tile["m1_drawn"]), fc="#e0e0e0", ec="#666666", alpha=0.25, lw=1.0, ls="--", label="Drawn M1")
    draw_geom(ax, m1_gt, fc="#6baed6", ec="#08519c", alpha=0.30, lw=1.4, label="Ground-Truth SEM M1")
    draw_geom(ax, m1_pred, fc="none", ec="#980043", alpha=0.95, lw=1.6, ls="--", label="Online Rule-Predicted M1")

    # Valid center regions (Online)
    for r in res_online:
        if not r["rv"].is_empty:
            draw_geom(ax, r["rv"], fc="#74c476", ec="#006d2c", alpha=0.35, lw=0.9)

    status_col = {
        "SAFE": "#2e7d32", "WAIVER_OK": "#1565c0", "LOW_MARGIN": "#ef6c00",
        "ACTION_REQUIRED": "#c62828", "UNFIXABLE_RESHAPE": "#6a1b9a",
    }
    hw, hh = VIA_W / 2.0, VIA_H / 2.0
    drawn_lbl, shift_lbl = True, True
    for r in res_online:
        vx, vy = r["xy"]
        col = status_col[r["status"]]
        draw_geom(ax, rect(vx, vy, hw, hh), ec=col, alpha=1.0, lw=1.9,
                  label="Drawn Via (colored by status)" if drawn_lbl else None)
        drawn_lbl = False

        if r["shift"] and r["shift"] != (0.0, 0.0):
            nx, ny = vx + r["shift"][0], vy + r["shift"][1]
            draw_geom(ax, rect(nx, ny, hw, hh), ec="#006d2c", alpha=1.0, lw=1.8, ls="--",
                      label="Online Shifted Via" if shift_lbl else None)
            shift_lbl = False
            ax.annotate("", xy=(nx, ny), xytext=(vx, vy),
                        arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.8))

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
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    # --- STAGE 1: Offline Calibration ---
    print("[Stage 1] Calibrating primitive rules from canonical DOE...")
    t0 = time.perf_counter()
    rules, doe_cells = calibrate_rules(n_dies=3)
    t_cal = (time.perf_counter() - t0) * 1000
    with open("calibrated_rules.json", "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)
    print(f"  Done in {t_cal:.0f} ms -> calibrated_rules.json")
    print(f"  Sidewall shrink (64nm iso/dense) : {rules['sidewall_in_nm']['64']['200']} / {rules['sidewall_in_nm']['64']['40']} nm")
    print(f"  Line-end pullback (64nm iso)     : {rules['line_end_in_nm']['64']['200']} nm (corner R={rules['line_end_corner_r_nm']} nm)")
    print(f"  L-bend outer / inner R           : {rules['outer_90_r_nm']} / {rules['inner_270_r_nm']} nm")
    export_calibration_outputs(rules, doe_cells)

    tile = build_dense_logic_tile()

    # --- STAGE 2: Online Blind Transfer on Dense 2-D Logic Tile (NO SEM, NO BLUR) ---
    print("\n[Stage 2] Running online rule transfer on unseen 720x460 nm dense logic tile...")
    t0 = time.perf_counter()
    m1_pred, ood_m1 = synthesize_layer_from_rules(tile["m1_mask"], rules)
    m2_pred, ood_m2 = synthesize_layer_from_rules(tile["m2_drawn"], rules)
    m1_out_pred = unary_union([p.buffer(rules["outer_expand_nm"]) for p in tile["m1_mask"]])
    res_online = verify_tile(tile, m1_pred, m2_pred, m1_out_pred, rules_mode="ONLINE")
    t_online = (time.perf_counter() - t0) * 1000

    # --- STAGE 3: Blind Ground-Truth Validation ---
    print("[Stage 3] Grading blindly against hidden ground-truth full-tile contours...")
    t0 = time.perf_counter()
    m1_gt, m1_out_gt = sim_contours(unary_union(tile["m1_mask"]), seed=9901)
    m2_gt, _ = sim_contours(unary_union(tile["m2_drawn"]), seed=9902)
    res_gt = verify_tile(tile, m1_gt, m2_gt, m1_out_gt, rules_mode="GROUND_TRUTH")
    t_gt = (time.perf_counter() - t0) * 1000
    speedup = t_gt / max(t_online, 1e-6)

    # Report table & cross-validation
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

    with open("dense_tile_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plot_dense_tile(tile, m1_pred, m1_gt, m2_gt, res_online, speedup, "dense_tile_validation.png")

    mae = float(np.mean(errs)) if errs else 0.0
    print("\n--- Blind Transfer Summary ---")
    print(f"  False-Safe Escapes     : {false_safe}/{len(rows)} ({100.0 * false_safe / len(rows):.0f}%)")
    print(f"  Exact Status Agreement : {exact_match}/{len(rows)} ({100.0 * exact_match / len(rows):.0f}%)")
    print(f"  Mean Margin Error      : {mae:.2f} nm (OOD edges guarded: {ood_m1 + ood_m2})")
    print(f"  Online Shifts Safe GT  : {shifts_safe_on_gt}/{shifts_total}")
    print(f"  Runtime                : {t_online:.0f} ms (Online) vs {t_gt:.0f} ms (Full-Tile Sim) -> {speedup:.1f}x faster")
    gds_note = ", calibration_doe.gds" if HAS_GDSTK else ""
    print(f"  Outputs                : calibrated_rules.json, calibration_doe.png{gds_note}, dense_tile_report.csv, dense_tile_validation.png")


if __name__ == "__main__":
    main()