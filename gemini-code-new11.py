"""
Revision 2 — Single-Metal (M1 + Sharp V1) PoC:
  Stage 1 (Offline): Calibrate 37 canonical DOE sites (Sidewall, Line-End, L-Bend, OPC Pad)
                     -> saves calibrated_rules.json, 3 family galleries, summary curves,
                        all 37 individual site PNGs (outputs_dense/calibration_plots/sites/),
                        and calibration_doe.gds (if gdstk installed)
  Stage 2 (Online) : Generate 3 RANDOM tight standard-cell M1+V1 interconnect tiles
                     (including 1-2 vias tucked into concave 270-deg inner corners -> WAIVER_OK)
                     and apply calibrated rules blindly with small shifts (<= MAX_SHIFT_NM)
  Stage 3 (Proof)  : Grade all 3 tiles against hidden SEM-like ground-truth contours
                     -> saves plots, CSV report, & optional GDSII in outputs_dense/

Units: nanometers (nm). Single metal layer (M1) + sharp-cornered vias (V1).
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
from shapely.ops import nearest_points, unary_union
from skimage.draw import polygon as sk_poly
from skimage.measure import find_contours

try:
    import gdstk
    HAS_GDSTK = True
except ImportError:
    HAS_GDSTK = False

# --- Run Settings ---
OUT_DIR = Path("outputs_dense")
NUM_TILES = 3
TILE_SEEDS = None                    # None = 3 fresh random tiles every run; or pass [s1, s2, s3]
REUSE_CALIBRATION = False            # Keep False to regenerate calibration plots & sites
SAVE_INDIVIDUAL_CALIBRATION = True   # Saves all 37 individual DOE site PNGs under calibration_plots/sites/

# --- Process & Shift Rules (nm) ---
VIA_W, VIA_H = 32.0, 32.0
OVL_X, OVL_Y = 4.0, 4.0
DRC_ENC = 8.0
WARN_MARGIN = 3.5
MAX_SHIFT_NM = 11.0                  # Hard cap: only small corrective shifts allowed
MIN_VIA_SPACE = 36.0
MIN_METAL_SPACE = 16.0
MODEL_GUARDBAND = 0.4
OOD_EXTRA_GUARDBAND = 1.2

# --- Hidden SEM-Like Contour Proxy (PSF Blur + Etch Bias + 1D LER) ---
SIGMA_IN, THRESH_IN = 16.0, 0.59
SIGMA_OUT, THRESH_OUT = 13.0, 0.42
ETCH_BIAS = -1.0
LER_SIGMA, LER_CORR = 0.45, 14.0


# =============================================================================
# Geometry & SEM-Like Contour Helpers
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
    minx, miny, maxx, maxy = geom.bounds
    pad = int(SIGMA_IN * 4) + 12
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


def ray_seg_len(geom, p_start, p_end, ref_xy):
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
# STAGE 1 (OFFLINE): Calibrate 37 Canonical DOE Sites + Full Plot/Site Exports
# =============================================================================

def calibrate_rules(n_dies=3):
    doe_w = [44.0, 48.0, 60.0, 64.0, 80.0]
    doe_s = [36.0, 52.0, 80.0, 200.0]
    k_diag = 1.0 - 1.0 / math.sqrt(2.0)
    doe_cells = []

    # 1. SIDEWALL shrink (5 widths x 4 spaces = 20 sites)
    sw_in = {w: {} for w in doe_w}
    outer_expands = []
    for w in doe_w:
        for s in doe_s:
            shapes = [box(0, -w / 2, 200, w / 2)]
            if s < 200.0:
                shapes.append(box(0, w / 2 + s, 200, w / 2 + s + w))
                shapes.append(box(0, -w / 2 - s - w, 200, -w / 2 - s))
            geom = unary_union(shapes)
            ray = [(100, -w / 2 - 12), (100, w / 2 + 12)]
            in_ws, out_ws = [], []
            best_in, best_out, min_w = Polygon(), Polygon(), float("inf")
            for d in range(n_dies):
                ci, co = sim_contours(geom, seed=1000 + int(w) * 10 + int(s) + d)
                li = ray_seg_len(ci, *ray, (100, 0))
                lo = ray_seg_len(co, *ray, (100, 0))
                if li is not None:
                    in_ws.append(li)
                    if li < min_w:
                        min_w, best_in, best_out = li, ci, co
                if lo is not None:
                    out_ws.append(lo)
            val = round(max(0.0, (w - min(in_ws)) / 2.0), 2) if in_ws else 0.0
            sw_in[w][s] = val
            if out_ws:
                outer_expands.append(max(0.0, (max(out_ws) - w) / 2.0))
            doe_cells.append(dict(
                family="SIDEWALL", name=f"SW_W{int(w)}_S{int(s)}",
                drawn=geom, c_in=best_in, c_out=best_out,
                rays=[ray], metric=f"sw_in={val}nm (inW={min_w:.1f}nm)",
            ))

    # 2. LINE_END pullback (4 widths x 3 spaces = 12 sites) + corner radius
    le_w = [48.0, 60.0, 64.0, 80.0]
    le_s = [36.0, 56.0, 200.0]
    le_pull = {w: {} for w in le_w}
    r_le = 18.0
    for w in le_w:
        for s in le_s:
            shapes = [box(0, -w / 2, 180, w / 2)]
            if s < 200.0:
                shapes.append(box(-s - 100, -w / 2, -s, w / 2))
            geom = unary_union(shapes)
            sw_ref = sw_in[w][200.0]
            yp = max(2.0, (w / 2.0 - sw_ref) - 6.0)
            tips, corners = [], []
            best_in, best_out, max_tip = Polygon(), Polygon(), -1.0
            for d in range(n_dies):
                ci, co = sim_contours(geom, seed=2000 + int(w) * 10 + int(s) + d)
                wire = pick_poly_near(ci, (120, 0))
                t = first_ray_hit(wire, (-15, 0), (120, 0))
                ct = first_ray_hit(wire, (-15, yp), (120, yp))
                cb = first_ray_hit(wire, (-15, -yp), (120, -yp))
                if t is not None:
                    tv = t - 15.0
                    tips.append(tv)
                    if tv > max_tip:
                        max_tip, best_in, best_out = tv, ci, co
                if ct is not None and cb is not None:
                    corners.append(max(ct, cb) - 15.0)
            tip_wc = max(tips) if tips else sw_ref
            val = round(max(sw_ref, tip_wc), 2)
            le_pull[w][s] = val
            if w == 64.0 and s == 200.0 and corners:
                dc = max(0.5, max(corners) - tip_wc)
                de = (w / 2.0 - sw_ref) - yp
                r_le = round(min((de + dc) + math.sqrt(2 * de * dc), 0.48 * (w - 2 * sw_ref)), 2)
            doe_cells.append(dict(
                family="LINE_END", name=f"LE_W{int(w)}_S{int(s)}",
                drawn=geom, c_in=best_in, c_out=best_out,
                rays=[[(-15, 0), (45, 0)], [(-15, yp), (45, yp)], [(-15, -yp), (45, -yp)]],
                metric=f"le_in={val}nm",
            ))

    # 3. L-BEND outer 90-deg & inner 270-deg concave radii (4 widths = 4 sites)
    r_out_w, r_in_w = {}, {}
    for w in [48.0, 60.0, 64.0, 80.0]:
        geom = unary_union([box(0, 0, 170, w), box(0, 0, w, 170)])
        p_out, p_in = (-15.0, -15.0), (w + 35.0, w + 35.0)
        u_outs, u_ins = [], []
        best_in, best_out = Polygon(), Polygon()
        for d in range(n_dies):
            ci, co = sim_contours(geom, seed=3000 + int(w) * 10 + d)
            ho = first_ray_hit(ci, p_out, p_in)
            hi = first_ray_hit(ci, p_in, p_out)
            if ho is not None:
                u_outs.append(-15.0 + ho / math.sqrt(2.0))
            if hi is not None:
                u_ins.append((w + 35.0) - hi / math.sqrt(2.0))
            best_in, best_out = ci, co
        sw_ref = sw_in[w][200.0]
        ro = round(max(1.0, (max(u_outs) if u_outs else sw_ref) - sw_ref) / k_diag, 2)
        ri = round(max(0.0, (min(u_ins) if u_ins else (w - sw_ref)) - (w - sw_ref)) / k_diag, 2)
        r_out_w[str(int(w))], r_in_w[str(int(w))] = ro, ri
        doe_cells.append(dict(
            family="LBEND_PAD", name=f"LBEND_W{int(w)}",
            drawn=geom, c_in=best_in, c_out=best_out,
            rays=[[p_out, p_in]], metric=f"Rout={ro}, Rin={ri}nm",
        ))

    # 4. OPC Landing Pad check site (1 site)
    pad_g = unary_union([box(0, -22, 200, 22), box(65, -36, 135, 36)])
    pad_ci, pad_co = sim_contours(pad_g, seed=4001)
    pad_w_in = ray_seg_len(pad_ci, (100, -45), (100, 45), (100, 0)) or 0.0
    doe_cells.append(dict(
        family="LBEND_PAD", name="OPC_PAD_W44_P72",
        drawn=pad_g, c_in=pad_ci, c_out=pad_co,
        rays=[[(100, -45), (100, 45)]], metric=f"pad_inW={pad_w_in:.1f}nm",
    ))

    rules = {
        "total_calibration_sites": len(doe_cells),
        "sidewall_in_nm": {str(int(w)): {str(int(s)): v for s, v in row.items()} for w, row in sw_in.items()},
        "line_end_in_nm": {str(int(w)): {str(int(s)): v for s, v in row.items()} for w, row in le_pull.items()},
        "line_end_corner_r_nm": r_le,
        "outer_90_r_by_width_nm": r_out_w,
        "inner_270_r_by_width_nm": r_in_w,
        "outer_expand_nm": round(max(outer_expands) if outer_expands else 5.0, 2),
        "model_guardband_nm": MODEL_GUARDBAND,
        "ood_extra_guardband_nm": OOD_EXTRA_GUARDBAND,
    }
    return rules, doe_cells


def _plot_doe_site(ax, c, show_legend=False):
    draw_geom(ax, c["drawn"], fc="#e5e5e5", ec="#555", alpha=0.30, lw=1.0, ls="--", label="Drawn")
    draw_geom(ax, c["c_out"], fc="#9ecae1", ec="#3182bd", alpha=0.16, lw=0.8, ls=":", label="SEM Outer")
    draw_geom(ax, c["c_in"],  fc="#6baed6", ec="#08519c", alpha=0.35, lw=1.4, label="SEM Inner")
    for idx, ((x1, y1), (x2, y2)) in enumerate(c["rays"]):
        ax.plot([x1, x2], [y1, y2], color="#cb181d", lw=1.3, ls="-.", label="Probe Ray" if idx == 0 else None)
    ax.set_title(f"{c['name']}\n{c['metric']}", fontsize=8.6, fontweight="bold")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, ls=":", alpha=0.3)
    if show_legend:
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)


def export_calibration_outputs(rules, doe_cells):
    cal_dir = OUT_DIR / "calibration_plots"
    site_dir = cal_dir / "sites"
    cal_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_INDIVIDUAL_CALIBRATION:
        site_dir.mkdir(parents=True, exist_ok=True)

    by_name = {c["name"]: c for c in doe_cells}

    # 1. Summary sheet (6 key samples + 2 extracted curves)
    picks = ["SW_W48_S200", "SW_W64_S36", "LE_W64_S200", "LE_W64_S36", "LBEND_W64", "OPC_PAD_W44_P72"]
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2))
    ax_list = axes.ravel()
    for ax, name in zip(ax_list[:6], picks):
        _plot_doe_site(ax, by_name[name])

    ax_sw, ax_le = ax_list[6], ax_list[7]
    ws_sw = sorted(int(k) for k in rules["sidewall_in_nm"])
    for sk in ["36", "52", "80", "200"]:
        ax_sw.plot(ws_sw, [rules["sidewall_in_nm"][str(w)][sk] for w in ws_sw], "o-", lw=1.6,
                   label=("Iso" if sk == "200" else f"S={sk}nm"))
    ax_sw.set_title("Sidewall Shrink vs W & S", fontsize=9.5, fontweight="bold")
    ax_sw.set_xlabel("Width W (nm)"); ax_sw.set_ylabel("Shrink / Edge (nm)")
    ax_sw.grid(True, ls=":", alpha=0.35); ax_sw.legend(fontsize=7.5)

    ws_le = sorted(int(k) for k in rules["line_end_in_nm"])
    for sk in ["36", "56", "200"]:
        ax_le.plot(ws_le, [rules["line_end_in_nm"][str(w)][sk] for w in ws_le], "s-", lw=1.6,
                   label=("Iso" if sk == "200" else f"St2t={sk}nm"))
    ax_le.set_title("Line-End Pullback vs W & S", fontsize=9.5, fontweight="bold")
    ax_le.set_xlabel("Width W (nm)"); ax_le.set_ylabel("Tip Pullback (nm)")
    ax_le.grid(True, ls=":", alpha=0.35); ax_le.legend(fontsize=7.5)

    h, l = ax_list[0].get_legend_handles_labels()
    fig.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="lower center", ncol=4, fontsize=9)
    fig.suptitle(f"Stage 1 Offline Calibration Summary ({len(doe_cells)} DOE Sites)", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(cal_dir / "00_calibration_summary.png", dpi=165)
    plt.close(fig)

    # 2. Family Gallery Sheets (all 37 DOE sites grouped by topology)
    fams = [
        ("SIDEWALL",  "01_doe_sidewalls.png",       "DOE Family 1: Sidewalls (20 Sites)", 4),
        ("LINE_END",  "02_doe_line_ends.png",       "DOE Family 2: Line-Ends (12 Sites)", 3),
        ("LBEND_PAD", "03_doe_lbends_and_pad.png",  "DOE Family 3: L-Bends (Outer 90° & Inner 270°) + OPC Pad (5 Sites)", 3),
    ]
    for fkey, fname, title, ncols in fams:
        cells = [c for c in doe_cells if c["family"] == fkey]
        nrows = math.ceil(len(cells) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows))
        ax_flat = np.atleast_1d(axes).ravel()
        for ax, c in zip(ax_flat, cells):
            _plot_doe_site(ax, c)
        for ax in ax_flat[len(cells):]:
            ax.axis("off")
        h, l = ax_flat[0].get_legend_handles_labels()
        fig.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="lower center", ncol=4, fontsize=9)
        fig.suptitle(title, fontsize=11.5, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0.04, 1, 0.95])
        fig.savefig(cal_dir / fname, dpi=160)
        plt.close(fig)

    # 3. Individual Close-Up PNG for Every Calibration Site (37 PNGs)
    if SAVE_INDIVIDUAL_CALIBRATION:
        for c in doe_cells:
            fig, ax = plt.subplots(figsize=(5.8, 4.8))
            _plot_doe_site(ax, c, show_legend=True)
            ax.set_xlabel("X (nm)", fontsize=8.5)
            ax.set_ylabel("Y (nm)", fontsize=8.5)
            plt.tight_layout()
            fig.savefig(site_dir / f"{c['name']}.png", dpi=140)
            plt.close(fig)

    print(f"  Saved 4 calibration summary/gallery PNGs -> {cal_dir}/")
    if SAVE_INDIVIDUAL_CALIBRATION:
        print(f"  Saved {len(doe_cells)} individual calibration site PNGs  -> {site_dir}/")

    # 4. KLayout Calibration DOE GDSII (if gdstk installed)
    if HAS_GDSTK:
        lib = gdstk.Library(unit=1e-6, precision=1e-9)
        top = lib.new_cell("TOP_CALIBRATION_DOE")
        row_cursor = 0
        for fkey, _, _, _ in fams:
            cells = [c for c in doe_cells if c["family"] == fkey]
            for idx, c in enumerate(cells):
                cell = lib.new_cell(c["name"])
                for p in iter_polys(c["drawn"]):
                    cell.add(gdstk.Polygon(np.asarray(p.exterior.coords) * 1e-3, layer=10, datatype=0))
                for p in iter_polys(c["c_in"]):
                    cell.add(gdstk.Polygon(np.asarray(p.exterior.coords) * 1e-3, layer=100, datatype=0))
                for p in iter_polys(c["c_out"]):
                    cell.add(gdstk.Polygon(np.asarray(p.exterior.coords) * 1e-3, layer=100, datatype=2))
                for (x1, y1), (x2, y2) in c["rays"]:
                    cell.add(gdstk.FlexPath([(x1 * 1e-3, y1 * 1e-3), (x2 * 1e-3, y2 * 1e-3)],
                                            0.002, layer=130, datatype=1))
                cell.add(gdstk.Label(f"{c['name']} | {c['metric']}", (0.0, 0.14), layer=130, texttype=0))
                top.add(gdstk.Reference(cell, origin=((idx % 8) * 0.45, -(row_cursor + idx // 8) * 0.38)))
            row_cursor += math.ceil(len(cells) / 8)
        lib.write_gds(str(OUT_DIR / "calibration_doe.gds"))
        print(f"  Saved calibration DOE GDSII              -> {OUT_DIR}/calibration_doe.gds")


# =============================================================================
# STAGE 2A: Random Tight Standard-Cell M1 + V1 Layout Generator
#           (Now includes 1-2 vias tucked near concave 270-deg inner corners)
# =============================================================================

def generate_random_stdcell_tile(seed):
    rng = np.random.default_rng(seed)
    N_ROWS, N_COLS = 5, 8
    PITCH = 104.0
    RAIL_H = 64.0
    X_OFF = 64.0
    Y_OFF = RAIL_H + 42.0 + 32.0   # Row 0 center at y=138 (42nm gap to VSS top=64)

    def nxy(r, c):
        return (X_OFF + c * PITCH, Y_OFF + r * PITCH)

    tile_w = X_OFF + (N_COLS - 1) * PITCH + 64.0
    vss_y0, vss_y1 = 0.0, RAIL_H
    vdd_y0 = Y_OFF + (N_ROWS - 1) * PITCH + 32.0 + 42.0
    vdd_y1 = vdd_y0 + RAIL_H

    vss_parts = [box(12.0, vss_y0, tile_w - 12.0, vss_y1)]
    vdd_parts = [box(12.0, vdd_y0, tile_w - 12.0, vdd_y1)]

    # 1. Partition 5x8 grid into non-shorting random 2-D std-cell nets
    grid = np.full((N_ROWS, N_COLS), -1, dtype=int)
    all_cells = [(r, c) for r in range(N_ROWS) for c in range(N_COLS)]
    rng.shuffle(all_cells)

    nets = []
    for r0, c0 in all_cells:
        if grid[r0, c0] != -1:
            continue
        nid = len(nets)
        tgt_len = int(rng.choice([2, 3, 4, 5], p=[0.20, 0.36, 0.28, 0.16]))
        nodes, edges = [(r0, c0)], []
        grid[r0, c0] = nid
        for _ in range(tgt_len - 1):
            base = nodes[-1] if rng.random() < 0.74 else nodes[int(rng.integers(len(nodes)))]
            br, bc = base
            nbrs = [
                (br + dr, bc + dc)
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                if 0 <= br + dr < N_ROWS and 0 <= bc + dc < N_COLS and grid[br + dr, bc + dc] == -1
            ]
            if not nbrs:
                break
            nxt = nbrs[int(rng.integers(len(nbrs)))]
            grid[nxt[0], nxt[1]] = nid
            nodes.append(nxt)
            edges.append((base, nxt))
        if len(nodes) >= 2:
            nets.append({"id": nid, "nodes": nodes, "edges": edges})
        else:
            nets.append({"id": nid, "nodes": nodes, "edges": [], "stub": True})

    # 2. Assign net roles: pinch (48nm), OPC waiver (44nm+pad), power taps, standard (60-64nm)
    multi = [n["id"] for n in nets if len(n["nodes"]) >= 2]
    rng.shuffle(multi)
    pinch_ids = set(multi[:1])
    waiver_ids = set(multi[1:3])

    bot_cands = [n["id"] for n in nets if n["id"] not in pinch_ids | waiver_ids and any(r == 0 for r, _ in n["nodes"])]
    top_cands = [n["id"] for n in nets if n["id"] not in pinch_ids | waiver_ids and any(r == N_ROWS - 1 for r, _ in n["nodes"])]
    rng.shuffle(bot_cands); rng.shuffle(top_cands)
    vss_tap_ids = set(bot_cands[:2])
    vdd_tap_ids = set(top_cands[:2]) - vss_tap_ids

    m1_drawn_list, m1_mask_list = [], []
    candidates = []   # (bucket, tag, vx, vy)

    for net in nets:
        nid = net["id"]
        nodes, edges = net["nodes"], net["edges"]
        node_set = set(nodes)
        if nid in pinch_ids:
            w = 48.0
        elif nid in waiver_ids:
            w = 44.0
        else:
            w = float(rng.choice([60.0, 64.0]))
        hw = w / 2.0

        pieces = []
        if net.get("stub"):
            x, y = nxy(*nodes[0])
            pieces.append(box(x - 36.0, y - hw, x + 36.0, y + hw))
        else:
            for r, c in nodes:
                x, y = nxy(r, c)
                pieces.append(box(x - hw, y - hw, x + hw, y + hw))
            for (r1, c1), (r2, c2) in edges:
                x1, y1 = nxy(r1, c1)
                x2, y2 = nxy(r2, c2)
                pieces.append(box(min(x1, x2) - hw, min(y1, y2) - hw, max(x1, x2) + hw, max(y1, y2) + hw))

        tapped_rail = None
        if nid in vss_tap_ids:
            r0_nodes = [(r, c) for r, c in nodes if r == 0]
            tx, ty = nxy(*r0_nodes[0])
            pieces.append(box(tx - hw, vss_y1 - 2.0, tx + hw, ty))
            vss_parts.extend(pieces)
            tapped_rail = "VSS"
        elif nid in vdd_tap_ids:
            rt_nodes = [(r, c) for r, c in nodes if r == N_ROWS - 1]
            tx, ty = nxy(*rt_nodes[0])
            pieces.append(box(tx - hw, ty, tx + hw, vdd_y0 + 2.0))
            vdd_parts.extend(pieces)
            tapped_rail = "VDD"

        drawn_poly = unary_union(pieces)
        mask_poly = drawn_poly

        if nid in waiver_ids:
            wx, wy = nxy(*nodes[int(rng.integers(len(nodes)))])
            mask_poly = unary_union([drawn_poly, box(wx - 36.0, wy - 36.0, wx + 36.0, wy + 36.0)])
            candidates.append(("WAIVER", "OPC_Pad", wx, wy))
        elif nid in pinch_ids:
            px, py = nxy(*nodes[len(nodes) // 2])
            candidates.append(("PINCH", "Pinch48", px, py))
        elif not net.get("stub"):
            adj = {nd: [] for nd in nodes}
            for u, v in edges:
                adj[u].append(v); adj[v].append(u)

            for nd in nodes:
                x, y = nxy(*nd)
                nbrs = adj[nd]
                deg = len(nbrs)
                if deg == 1:
                    nr, nc = nbrs[0]
                    dx, dy = float(nc - nd[1]), float(nr - nd[0])
                    if rng.random() < 0.72:
                        vx, vy = x + (-hw + 25.0) * dx, y + (-hw + 25.0) * dy
                        candidates.append(("LE_ACTION", "LineEnd", vx, vy))
                    else:
                        vx, vy = x + (-hw + 32.0) * dx, y + (-hw + 32.0) * dy
                        candidates.append(("LOW_MARG", "LE_Border", vx, vy))
                elif deg == 2:
                    (r1, c1), (r2, c2) = nbrs
                    d1x, d1y = float(c1 - nd[1]), float(r1 - nd[0])
                    d2x, d2y = float(c2 - nd[1]), float(r2 - nd[0])
                    if d1x * d2x + d1y * d2y == 0:
                        sx, sy = d1x + d2x, d1y + d2y
                        # Outer 90-deg corner (DRC PASS, contour rounds inward -> ACTION)
                        vx_out, vy_out = x + (-hw + 25.0) * sx, y + (-hw + 25.0) * sy
                        candidates.append(("LB_ACTION", "LBendOut", vx_out, vy_out))

                        # Inner 270-deg concave corner (tucked ~2.5nm from drawn corner ->
                        # DRC FAIL, but contour fillets outward -> WAIVER_OK!)
                        diag_cell = (nd[0] + int(sy), nd[1] + int(sx))
                        probe_empty = Point(x + (hw + 4.0) * sx, y + (hw + 4.0) * sy)
                        if diag_cell not in node_set and not drawn_poly.covers(probe_empty):
                            off_in = hw - 18.5
                            candidates.append(("CONCAVE_WAIVER", "ConcaveIn", x + off_in * sx, y + off_in * sy))
                    else:
                        candidates.append(("SAFE_INT", "TrackMid", x, y))
                elif deg >= 3:
                    # Check open concave elbows on T-junctions as well
                    for a_i in range(len(nbrs)):
                        for b_i in range(a_i + 1, len(nbrs)):
                            (r1, c1), (r2, c2) = nbrs[a_i], nbrs[b_i]
                            d1x, d1y = float(c1 - nd[1]), float(r1 - nd[0])
                            d2x, d2y = float(c2 - nd[1]), float(r2 - nd[0])
                            if d1x * d2x + d1y * d2y == 0:
                                sx, sy = d1x + d2x, d1y + d2y
                                diag_cell = (nd[0] + int(sy), nd[1] + int(sx))
                                probe_empty = Point(x + (hw + 4.0) * sx, y + (hw + 4.0) * sy)
                                if diag_cell not in node_set and not drawn_poly.covers(probe_empty):
                                    off_in = hw - 18.5
                                    candidates.append(("CONCAVE_WAIVER", "ConcaveIn", x + off_in * sx, y + off_in * sy))
                    candidates.append(("SAFE_INT", "TJunc", x, y))

        if tapped_rail is None:
            m1_drawn_list.append(drawn_poly)
            m1_mask_list.append(mask_poly)

    vss_poly = unary_union(vss_parts)
    vdd_poly = unary_union(vdd_parts)
    m1_drawn_list.extend([vss_poly, vdd_poly])
    m1_mask_list.extend([vss_poly, vdd_poly])

    candidates.append(("SAFE_PWR", "VSS_Tap", float(rng.uniform(120, tile_w - 120)), RAIL_H / 2.0))
    candidates.append(("SAFE_PWR", "VDD_Tap", float(rng.uniform(120, tile_w - 120)), (vdd_y0 + vdd_y1) / 2.0))

    # 3. Pick a diverse, well-spaced subset including 1-2 concave inner-corner vias per tile
    quotas = [
        ("PINCH", 1),
        ("CONCAVE_WAIVER", 2),
        ("WAIVER", 1),
        ("LE_ACTION", 3),
        ("LB_ACTION", 2),
        ("LOW_MARG", 2),
        ("SAFE_INT", 2),
        ("SAFE_PWR", 2),
    ]
    vias = []
    min_center_dist = VIA_W + MIN_VIA_SPACE + 16.0   # 84 nm

    for bucket, limit in quotas:
        pool = [c for c in candidates if c[0] == bucket]
        rng.shuffle(pool)
        picked = 0
        for _, tag, vx, vy in pool:
            if picked >= limit:
                break
            if all(math.hypot(vx - v["xy"][0], vy - v["xy"][1]) >= min_center_dist for v in vias):
                vias.append({"name": f"V{len(vias) + 1:02d}_{tag}", "xy": (round(vx, 1), round(vy, 1))})
                picked += 1

    return {
        "seed": seed,
        "bounds": (0.0, 0.0, tile_w, vdd_y1),
        "m1_drawn": m1_drawn_list,
        "m1_mask": m1_mask_list,
        "vias": vias,
    }


# =============================================================================
# STAGE 2B (ONLINE): Rule-Based Contour Synthesis & Single-Layer Verification
# =============================================================================

def lookup_1d(tbl, x):
    xs = sorted(float(k) for k in tbl.keys())
    ys = [tbl[str(int(k))] for k in xs]
    return float(np.interp(float(np.clip(x, xs[0], xs[-1])), xs, ys))


def lookup_2d(tbl, w, s):
    ws = sorted(float(k) for k in tbl.keys())
    ss = sorted(float(k) for k in next(iter(tbl.values())).keys())
    is_ood = (w < ws[0] - 0.5) or (s < ss[0] - 0.5)
    wc, sc = float(np.clip(w, ws[0], ws[-1])), float(np.clip(s, ss[0], ss[-1]))
    row_vals = [float(np.interp(sc, ss, [tbl[str(int(wk))][str(int(sk))] for sk in ss])) for wk in ws]
    return float(np.interp(wc, ws, row_vals)), is_ood


def corner_spandrel(v, ah, bh, r):
    sq = Polygon([v, v + r * ah, v + r * ah + r * bh, v + r * bh])
    c = v + r * ah + r * bh
    return sq.difference(Point(c[0], c[1]).buffer(r, resolution=16))


def synthesize_m1_from_rules(layer_polys, rules):
    """Synthesize predicted M1 inner contours using ONLY drawn polygons + calibrated rules."""
    all_layer = unary_union(layer_polys)
    pred_polys, ood_edges = [], 0

    for raw_poly in layer_polys:
        for poly in iter_polys(raw_poly):
            p = orient(poly.simplify(0.05, preserve_topology=True), sign=1.0)
            pts = np.asarray(p.exterior.coords[:-1], dtype=float)
            n = len(pts)
            if n < 4:
                continue

            turns = []
            for i in range(n):
                ei = pts[i] - pts[(i - 1) % n]
                eo = pts[(i + 1) % n] - pts[i]
                turns.append(1 if (ei[0] * eo[1] - ei[1] * eo[0]) > 0 else -1)

            offsets, le_mids = [], []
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
                    le_mids.append(mid)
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
                eb = offsets[(i - 1) % n] if turns[i] == -1 else 1.0
                ef = offsets[(i + 1) % n] if turns[(i + 1) % n] == -1 else 1.0
                a, b = v1 - eb * t_hat, v2 + ef * t_hat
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
                    est_w = min(la, lb) + 10.0
                    if is_convex:
                        near_le = any(np.linalg.norm(v - lm) < 40.0 for lm in le_mids)
                        r_tgt = rules["line_end_corner_r_nm"] if near_le else lookup_1d(rules["outer_90_r_by_width_nm"], est_w)
                        r = min(r_tgt, 0.48 * min(la, lb))
                        if r > 0.5:
                            cuts.append(corner_spandrel(v, ah, bh, r))
                    else:
                        r = min(lookup_1d(rules["inner_270_r_by_width_nm"], est_w), 0.48 * min(la, lb))
                        if r > 0.5:
                            adds.append(corner_spandrel(v, ah, bh, r))
                if cuts:
                    sub = sub.difference(unary_union(cuts))
                if adds:
                    sub = unary_union([sub, *adds])
                if not sub.is_empty:
                    pred_polys.append(sub)

    return unary_union(pred_polys) if pred_polys else Polygon(), ood_edges


def verify_m1_tile(tile, m1_in, m1_out):
    """Single-layer M1 + sharp-corner V1 verification with bounded small shifts (<= MAX_SHIFT_NM)."""
    hw, hh = VIA_W / 2.0, VIA_H / 2.0
    ehw, ehh = hw + OVL_X, hh + OVL_Y
    m1_drawn_u = unary_union(tile["m1_drawn"])
    r_m1_all = erode_box(m1_in, ehw, ehh)
    m1_out_parts = list(iter_polys(m1_out))

    def own_poly(parts, pt):
        for p in parts:
            if p.covers(pt):
                return p
        return min(parts, key=lambda p: p.distance(pt)) if parts else Polygon()

    def build_rv(v_idx, active_centers):
        vx, vy = tile["vias"][v_idx]["xy"]
        p0 = Point(vx, vy)
        # Small +8nm halo around own_m1 ensures outward concave-corner fillets are never clipped
        own_m1 = own_poly(tile["m1_mask"], p0).buffer(8.0)
        rv = r_m1_all.intersection(own_m1)

        forb = []
        for j, (nx, ny) in enumerate(active_centers):
            if j != v_idx and math.hypot(nx - vx, ny - vy) < 130.0:
                forb.append(dilate_box(rect(nx, ny, hw, hh), hw, hh).buffer(MIN_VIA_SPACE))
        own_out = own_poly(m1_out_parts, p0)
        for nm in m1_out_parts:
            if nm is not own_out and nm.distance(p0) < 95.0:
                forb.append(dilate_box(nm, ehw, ehh).buffer(MIN_METAL_SPACE))
        if forb:
            rv = rv.difference(unary_union(forb))
        return rv if (not rv.is_empty and rv.area > 1e-6) else Polygon()

    def margin_of(pt, rv):
        if rv.is_empty:
            return float("-inf")
        return float(pt.distance(rv.boundary)) if rv.covers(pt) else -float(pt.distance(rv))

    active_centers = [v["xy"] for v in tile["vias"]]
    init = []
    for i, v in enumerate(tile["vias"]):
        vx, vy = v["xy"]
        req = rect(vx, vy, hw + DRC_ENC - 1e-6, hh + DRC_ENC - 1e-6)
        vb = rect(vx, vy, hw, hh)
        drc_ok = m1_drawn_u.covers(req) and all(
            vb.distance(rect(*tile["vias"][j]["xy"], hw, hh)) >= MIN_VIA_SPACE - 1e-6
            for j in range(len(tile["vias"])) if j != i
        )
        rv = build_rv(i, active_centers)
        init.append((i, drc_ok, rv, margin_of(Point(vx, vy), rv)))

    order = sorted(init, key=lambda x: (x[2].area, x[3]))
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
            target = core if (not core.is_empty and core.area > 1e-6) else rv
            _, dst = nearest_points(p0, target)
            dx, dy = round(dst.x - vx, 1), round(dst.y - vy, 1)

            if math.hypot(dx, dy) > MAX_SHIFT_NM:
                _, dst0 = nearest_points(p0, rv)
                dx0, dy0 = round(dst0.x - vx, 1), round(dst0.y - vy, 1)
                if math.hypot(dx0, dy0) <= MAX_SHIFT_NM:
                    shift = (dx0, dy0)
                    active_centers[i] = (vx + dx0, vy + dy0)
                else:
                    status, shift = "UNFIXABLE_RESHAPE", None
            else:
                shift = (dx, dy)
                active_centers[i] = (vx + dx, vy + dy)

        out[i] = dict(name=v["name"], xy=(vx, vy), drc=drc_ok, status=status,
                      margin=round(m, 1), shift=shift, rv=rv)

    return [out[i] for i in range(len(tile["vias"]))]


# =============================================================================
# STAGE 3: Plotting & Optional KLayout GDSII Export
# =============================================================================

STATUS_COL = {
    "SAFE": "#2e7d32", "WAIVER_OK": "#1565c0", "LOW_MARGIN": "#ef6c00",
    "ACTION_REQUIRED": "#c62828", "UNFIXABLE_RESHAPE": "#6a1b9a",
}


def render_tile_on_ax(ax, tile, m1_pred, m1_gt, res_online, title_str, show_labels=True):
    draw_geom(ax, unary_union(tile["m1_drawn"]), fc="#e4e4e4", ec="#666666", alpha=0.35, lw=0.9, ls="--", label="Drawn M1")
    draw_geom(ax, m1_gt, fc="#6baed6", ec="#08519c", alpha=0.32, lw=1.2, label="Ground-Truth SEM M1")
    draw_geom(ax, m1_pred, fc="none", ec="#980043", alpha=0.95, lw=1.4, ls="--", label="Online Rule-Predicted M1")

    rv_lbl = True
    for r in res_online:
        if not r["rv"].is_empty:
            local_rv = r["rv"].intersection(Point(r["xy"]).buffer(45.0))
            draw_geom(ax, local_rv, fc="#74c476", ec="#006d2c", alpha=0.38, lw=0.8,
                      label="R_valid (Online)" if rv_lbl else None)
            rv_lbl = False

    hw, hh = VIA_W / 2.0, VIA_H / 2.0
    d_lbl, s_lbl = True, True
    for r in res_online:
        vx, vy = r["xy"]
        col = STATUS_COL[r["status"]]
        draw_geom(ax, rect(vx, vy, hw, hh), ec=col, alpha=1.0, lw=1.8,
                  label="Drawn Sharp Via" if d_lbl else None)
        d_lbl = False

        if r["shift"] and r["shift"] != (0.0, 0.0):
            nx, ny = vx + r["shift"][0], vy + r["shift"][1]
            draw_geom(ax, rect(nx, ny, hw, hh), ec="#006d2c", alpha=1.0, lw=1.7, ls="--",
                      label="Small Shifted Via" if s_lbl else None)
            s_lbl = False
            ax.annotate("", xy=(nx, ny), xytext=(vx, vy),
                        arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.7))

        if show_labels:
            short = r["status"].replace("_REQUIRED", "").replace("_RESHAPE", "")
            tag = "Concave:" if "ConcaveIn" in r["name"] else f"{r['name'].split('_')[0]}:"
            sh_s = f" {r['shift']}" if (r["shift"] and r["shift"] != (0.0, 0.0)) else ""
            ax.text(vx, vy + 21, f"{tag}{short}{sh_s}", ha="center",
                    fontsize=7.2, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.78))

    x0, y0, x1, y1 = tile["bounds"]
    ax.set_xlim(x0 - 5, x1 + 5)
    ax.set_ylim(y0 - 10, y1 + 12)
    ax.set_aspect("equal")
    ax.grid(True, ls=":", alpha=0.28)
    ax.set_xlabel("X (nm)", fontsize=8.5)
    ax.set_ylabel("Y (nm)", fontsize=8.5)
    ax.set_title(title_str, fontsize=10, fontweight="bold")


def export_3tiles_gds(tile_bundles, out_gds):
    if not HAS_GDSTK:
        return False
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    top = lib.new_cell("TOP_3_RANDOM_STDCELL_TILES")
    hw, hh = VIA_W / 2.0, VIA_H / 2.0

    def _add(cell, geom, layer, dt=0):
        for p in iter_polys(geom):
            cell.add(gdstk.Polygon(np.asarray(p.exterior.coords, dtype=float) * 1e-3, layer=layer, datatype=dt))

    for idx, b in enumerate(tile_bundles):
        cell = lib.new_cell(f"TILE_{idx + 1:02d}_SEED_{b['tile']['seed']}")
        _add(cell, unary_union(b["tile"]["m1_drawn"]), 10, 0)
        _add(cell, b["m1_gt"], 100, 0)
        _add(cell, b["m1_pred"], 105, 0)
        for r in b["res_online"]:
            vx, vy = r["xy"]
            _add(cell, rect(vx, vy, hw, hh), 11, 0)
            _add(cell, r["rv"], 111, 0)
            if r["shift"] and r["shift"] != (0.0, 0.0):
                _add(cell, rect(vx + r["shift"][0], vy + r["shift"][1], hw, hh), 120, 0)
            cell.add(gdstk.Label(f"{r['name']}|{r['status']}|{r['shift']}",
                                 (vx * 1e-3, (vy + 22) * 1e-3), layer=130, texttype=0))
        top.add(gdstk.Reference(cell, origin=(idx * 1.05, 0.0)))

    lib.write_gds(str(out_gds))
    return True


# =============================================================================
# Main: Stage 1 Calibration -> Stage 2 & 3 on 3 Random Std-Cell Tiles
# =============================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rules_path = OUT_DIR / "calibrated_rules.json"

    # --- STAGE 1: Offline Calibration + Individual Plots & Sites ---
    if REUSE_CALIBRATION and rules_path.exists():
        with open(rules_path, "r", encoding="utf-8") as f:
            rules = json.load(f)
        print(f"[Stage 1] Reused calibrated rules from {rules_path}")
    else:
        print("[Stage 1] Running Offline Calibration DOE (37 sites)...")
        t0 = time.perf_counter()
        rules, doe_cells = calibrate_rules(n_dies=3)
        with open(rules_path, "w", encoding="utf-8") as f:
            json.dump(rules, f, indent=2)
        print(f"  Calibrated {len(doe_cells)} sites in {(time.perf_counter() - t0) * 1000:.0f} ms -> {rules_path}")
        export_calibration_outputs(rules, doe_cells)

    master_rng = np.random.default_rng()
    seeds = TILE_SEEDS if TILE_SEEDS is not None else [int(master_rng.integers(1000, 999999)) for _ in range(NUM_TILES)]

    all_rows, bundles = [], []
    tot_match, tot_vias, tot_false_safe = 0, 0, 0
    tot_shifts, tot_shifts_ok, all_errs, max_shift_seen = 0, 0, [], 0.0

    # --- STAGE 2 & 3: Run Blind Rule Transfer on 3 Random Tight Std-Cell Tiles ---
    for t_idx, seed in enumerate(seeds, start=1):
        tile = generate_random_stdcell_tile(seed=seed)

        t0 = time.perf_counter()
        m1_pred, _ = synthesize_m1_from_rules(tile["m1_mask"], rules)
        m1_out_pred = unary_union([p.buffer(rules["outer_expand_nm"]) for p in tile["m1_mask"]])
        res_online = verify_m1_tile(tile, m1_pred, m1_out_pred)
        t_onl = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        m1_gt, m1_out_gt = sim_contours(unary_union(tile["m1_mask"]), seed=seed + 50000)
        res_gt = verify_m1_tile(tile, m1_gt, m1_out_gt)
        t_gt = (time.perf_counter() - t0) * 1000
        speedup = t_gt / max(t_onl, 1e-6)

        print(f"\n=== Tile {t_idx:02d} (seed={seed}, {len(res_online)} vias, {speedup:.1f}x faster) ===")
        hdr = f"{'Via':<15} | {'DRC':<4} | {'Online Status':<18} | {'GT Status':<18} | {'Onl m':>6} | {'GT m':>6} | {'Shift (nm)':>13} | {'Dist':>5} | {'GT Post':>7}"
        print(hdr); print("-" * len(hdr))

        t_match = 0
        for ro, rg in zip(res_online, res_gt):
            drc_s = "PASS" if ro["drc"] else "FAIL"
            mo_s = f"{ro['margin']:+.1f}" if ro["margin"] is not None else "EMPTY"
            mg_s = f"{rg['margin']:+.1f}" if rg["margin"] is not None else "EMPTY"
            if ro["shift"] is not None:
                sdist = round(math.hypot(*ro["shift"]), 1)
                sh_s = f"({ro['shift'][0]:+.1f},{ro['shift'][1]:+.1f})"
                max_shift_seen = max(max_shift_seen, sdist)
            else:
                sdist, sh_s = None, "RESHAPE"

            gt_post = None
            if ro["shift"] is not None and not rg["rv"].is_empty:
                pt = Point(ro["xy"][0] + ro["shift"][0], ro["xy"][1] + ro["shift"][1])
                gt_post = round(float(pt.distance(rg["rv"].boundary) if rg["rv"].covers(pt) else -pt.distance(rg["rv"])), 1)
                if ro["status"] == "ACTION_REQUIRED":
                    tot_shifts += 1
                    if gt_post >= 0.0:
                        tot_shifts_ok += 1

            print(f"{ro['name']:<15} | {drc_s:<4} | {ro['status']:<18} | {rg['status']:<18} | "
                  f"{mo_s:>6} | {mg_s:>6} | {sh_s:>13} | {str(sdist) if sdist is not None else '-':>5} | "
                  f"{f'{gt_post:+.1f}' if gt_post is not None else 'N/A':>7}")

            tot_vias += 1
            if ro["status"] == rg["status"]:
                t_match += 1; tot_match += 1
            if rg["status"] in ("ACTION_REQUIRED", "UNFIXABLE_RESHAPE") and ro["status"] in ("SAFE", "WAIVER_OK"):
                tot_false_safe += 1
            if ro["margin"] is not None and rg["margin"] is not None:
                all_errs.append(abs(ro["margin"] - rg["margin"]))

            all_rows.append({
                "tile": f"tile_{t_idx:02d}", "seed": seed, "via": ro["name"], "geom_drc": drc_s,
                "online_status": ro["status"], "gt_status": rg["status"],
                "online_margin_nm": ro["margin"], "gt_margin_nm": rg["margin"],
                "shift_dx_nm": ro["shift"][0] if ro["shift"] else None,
                "shift_dy_nm": ro["shift"][1] if ro["shift"] else None,
                "shift_dist_nm": sdist, "gt_post_shift_margin_nm": gt_post,
            })

        title = (f"Random Std-Cell Tile {t_idx:02d} (seed={seed}) | M1+V1 Only | "
                 f"Match {t_match}/{len(res_online)} | MaxShift<={MAX_SHIFT_NM:.0f}nm | {speedup:.1f}x faster")
        fig, ax = plt.subplots(figsize=(12.0, 9.2))
        render_tile_on_ax(ax, tile, m1_pred, m1_gt, res_online, title, show_labels=True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=8.5, frameon=True)
        plt.tight_layout()
        fig.savefig(OUT_DIR / f"tile_{t_idx:02d}_seed{seed}.png", dpi=175, bbox_inches="tight")
        plt.close(fig)

        bundles.append(dict(tile=tile, m1_pred=m1_pred, m1_gt=m1_gt, res_online=res_online, title=title))

    # Combined 3-tile side-by-side overview sheet
    fig, axes = plt.subplots(1, NUM_TILES, figsize=(7.6 * NUM_TILES, 6.8))
    for ax, b in zip(np.atleast_1d(axes), bundles):
        render_tile_on_ax(ax, b["tile"], b["m1_pred"], b["m1_gt"], b["res_online"], b["title"], show_labels=True)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="lower center", ncol=6, fontsize=8.8, frameon=True)
    fig.suptitle(f"Blind Rule Transfer Across {NUM_TILES} Random Tight Std-Cell M1+V1 Tiles (Max Shift Cap = {MAX_SHIFT_NM:.0f} nm)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(OUT_DIR / "all_3_tiles_overview.png", dpi=170)
    plt.close(fig)

    with open(OUT_DIR / "dense_tiles_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    gds_ok = export_3tiles_gds(bundles, OUT_DIR / "dense_3tiles_verified.gds")

    mae = float(np.mean(all_errs)) if all_errs else 0.0
    print("\n================ 3-TILE TRANSFER SUMMARY ================")
    print(f"  Seeds Used             : {seeds}")
    print(f"  False-Safe Escapes     : {tot_false_safe}/{tot_vias} ({100.0 * tot_false_safe / max(tot_vias, 1):.1f}%)")
    print(f"  Exact Status Match     : {tot_match}/{tot_vias} ({100.0 * tot_match / max(tot_vias, 1):.1f}%)")
    print(f"  Mean Margin Error      : {mae:.2f} nm")
    print(f"  Max Shift Applied      : {max_shift_seen:.1f} nm (cap = {MAX_SHIFT_NM:.1f} nm)")
    print(f"  Online Shifts Safe GT  : {tot_shifts_ok}/{tot_shifts}")
    print(f"  Outputs Folder         : {OUT_DIR}/ (calibration_plots/ + 3 tile PNGs + overview + CSV" + (" + GDS)" if gds_ok else ")"))
    print("=========================================================")


if __name__ == "__main__":
    main()