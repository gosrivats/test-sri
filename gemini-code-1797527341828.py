"""
SEM-contour via landing check for 2D logic routing clips.
All units in nm. Vias are sharp-cornered rectangles.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPoly
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from shapely.geometry import GeometryCollection, MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, polylabel, unary_union
from skimage.draw import polygon as sk_poly
from skimage.measure import find_contours


# Process parameters (nm)
VIA_W = 32.0
VIA_H = 32.0
OVERLAY = 2.5          # x/y alignment budget added to sharp via box
DRC_ENC = 5.0          # conventional drawn enclosure rule
MIN_VIA_SPACE = 32.0   # edge-to-edge min via spacing
MIN_METAL_SPACE = 16.0 # edge-to-edge clearance to neighbor metal
WARN_MARGIN = 3.0      # low-margin threshold inside R_valid

HALF_W = VIA_W / 2.0
HALF_H = VIA_H / 2.0
EFF_HW = HALF_W + OVERLAY
EFF_HH = HALF_H + OVERLAY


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


# ---------------------------------------------------------------------
# 1. Extracted SEM contour proxy (single contour + 1D/2D edge roughness)
# ---------------------------------------------------------------------

def _add_sem_roughness(poly, rng, low_amp=0.85, low_corr=26.0, high_amp=0.35, high_corr=7.0):
    """Add two-scale correlated normal wiggle so 1D straight edges look like real SEM traces."""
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

    # Low-frequency edge drift + higher-frequency LER
    w_low = gaussian_filter1d(rng.normal(size=n), sigma=low_corr / step, mode="wrap")
    w_low *= low_amp / (float(np.std(w_low)) + 1e-9)

    w_hi = gaussian_filter1d(rng.normal(size=n), sigma=high_corr / step, mode="wrap")
    w_hi *= high_amp / (float(np.std(w_hi)) + 1e-9)

    shift = w_low + w_hi
    out = Polygon(np.column_stack([xs + shift * nx, ys + shift * ny])).buffer(0)
    return out if not out.is_empty else poly


def extract_sem_contours(target_mask, neighbor_masks, seed=10, sigma=15.0, thresh=0.54, etch_bias=-1.2):
    """
    Simulate an extracted SEM contour for a 2D clip (all polygons blurred together
    so neighbor proximity is preserved, then split back into target vs neighbor loops).
    """
    all_shapes = unary_union([target_mask] + list(neighbor_masks))
    minx, miny, maxx, maxy = all_shapes.bounds
    pad = sigma * 3.5 + 12.0
    x0, y0 = np.floor(minx - pad), np.floor(miny - pad)
    x1, y1 = np.ceil(maxx + pad), np.ceil(maxy + pad)

    w = int(x1 - x0) + 1
    h = int(y1 - y0) + 1
    grid = np.zeros((h, w), dtype=np.float32)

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
        pts = np.column_stack([x0 + loop[:, 1], y0 + loop[:, 0]])
        p = Polygon(pts).buffer(0)
        if p.is_empty or p.area < 20.0:
            continue
        p = _add_sem_roughness(p, rng)
        if etch_bias != 0.0:
            p = p.buffer(etch_bias)
        if p.is_empty or p.area < 20.0:
            continue

        if p.intersection(target_mask).area > 0.3 * p.area:
            target_loops.append(p)
        else:
            nbr_loops.append(p)

    return unary_union(target_loops) if target_loops else Polygon(), nbr_loops


# ---------------------------------------------------------------------
# 2. Sharp-corner box erosion, keep-outs, and via verification
# ---------------------------------------------------------------------

def _sweep_edges(geom, hw, hh):
    bands = []
    for poly in iter_polys(geom):
        simple = poly.simplify(0.4, preserve_topology=True)
        for ring in [simple.exterior, *simple.interiors]:
            pts = list(ring.coords)
            for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
                corners = [
                    (x1 - hw, y1 - hh), (x1 + hw, y1 - hh), (x1 + hw, y1 + hh), (x1 - hw, y1 + hh),
                    (x2 - hw, y2 - hh), (x2 + hw, y2 - hh), (x2 + hw, y2 + hh), (x2 - hw, y2 + hh),
                ]
                bands.append(MultiPoint(corners).convex_hull)
    return unary_union(bands) if bands else Polygon()


def erode_box(contour, hw, hh):
    if contour.is_empty:
        return Polygon()
    res = contour.difference(_sweep_edges(contour, hw, hh))
    return res if (not res.is_empty and res.area > 1e-4) else Polygon()


def dilate_box(shape, hw, hh):
    if shape.is_empty:
        return Polygon()
    return unary_union([shape, _sweep_edges(shape, hw, hh)])


def check_drc(via_xy, drawn_metal, other_vias):
    cx, cy = via_xy
    req = rect(cx, cy, HALF_W + DRC_ENC - 1e-5, HALF_H + DRC_ENC - 1e-5)
    if not drawn_metal.covers(req):
        return False, "enc_fail"
    vbox = rect(cx, cy, HALF_W, HALF_H)
    for ov in other_vias:
        if vbox.distance(ov) < MIN_VIA_SPACE - 1e-5:
            return False, "via_space"
    return True, "pass"


def signed_margin(pt, region):
    if region.is_empty:
        return float("-inf")
    return float(pt.distance(region.boundary)) if region.covers(pt) else -float(pt.distance(region))


def target_core(r_valid):
    core = r_valid.buffer(-WARN_MARGIN)
    if not core.is_empty and core.area > 1e-4:
        return core
    best_pt, best_d = None, -1.0
    for poly in iter_polys(r_valid):
        c = polylabel(poly, tolerance=0.2)
        d = c.distance(poly.boundary)
        if d > best_d:
            best_pt, best_d = c, d
    return best_pt


def evaluate_clip(clip):
    mask_m = clip.get("print_mask", clip["drawn_metal"])
    nbr_drawn = clip.get("neighbor_metals", [])

    sem_metal, sem_nbrs = extract_sem_contours(mask_m, nbr_drawn, seed=clip["seed"])
    r_land = erode_box(sem_metal, EFF_HW, EFF_HH)

    # Neighbor metal clearance applies to every via in this clip
    metal_ko = unary_union([
        dilate_box(nm, EFF_HW, EFF_HH).buffer(MIN_METAL_SPACE) for nm in sem_nbrs
    ]) if sem_nbrs else Polygon()

    fixed_vias = [rect(x, y, HALF_W, HALF_H) for (x, y) in clip.get("fixed_vias", [])]
    all_via_boxes = [rect(v["xy"][0], v["xy"][1], HALF_W, HALF_H) for v in clip["vias"]]

    results = []
    for i, v in enumerate(clip["vias"]):
        cx, cy = v["xy"]
        p0 = Point(cx, cy)
        other_vias = fixed_vias + [b for j, b in enumerate(all_via_boxes) if j != i]

        drc_ok, drc_note = check_drc((cx, cy), clip["drawn_metal"], other_vias)

        via_ko_list = [dilate_box(ov, HALF_W, HALF_H).buffer(MIN_VIA_SPACE) for ov in other_vias]
        if not metal_ko.is_empty:
            via_ko_list.append(metal_ko)
        keepout = unary_union(via_ko_list) if via_ko_list else Polygon()

        r_valid = r_land.difference(keepout) if (not r_land.is_empty and not keepout.is_empty) else r_land
        if r_valid.is_empty or r_valid.area < 1e-4:
            r_valid = Polygon()

        # Restrict shift search to the same connected metal island as the via
        island = Polygon()
        for poly in iter_polys(sem_metal):
            if poly.covers(p0) or poly.distance(p0) < 25.0:
                island = poly
                break
        r_local = r_valid.intersection(island) if (not r_valid.is_empty and not island.is_empty) else r_valid
        if r_local.is_empty or r_local.area < 1e-4:
            r_local = Polygon()

        vbox = rect(cx, cy, HALF_W, HALF_H)
        ov_pct = 100.0 * sem_metal.intersection(vbox).area / vbox.area

        if r_local.is_empty:
            status, margin, shift, post_m = "NO_VALID_SPACE", float("-inf"), None, None
        else:
            margin = signed_margin(p0, r_local)
            tgt = target_core(r_local)
            if margin < 0.0:
                status = "ACTION_REQ"
                _, dst = nearest_points(p0, tgt)
                shift = (round(dst.x - cx, 1), round(dst.y - cy, 1))
                post_m = round(signed_margin(Point(cx + shift[0], cy + shift[1]), r_local), 1)
            elif margin < WARN_MARGIN:
                status = "LOW_MARGIN"
                _, dst = nearest_points(p0, tgt)
                shift = (round(dst.x - cx, 1), round(dst.y - cy, 1))
                post_m = round(signed_margin(Point(cx + shift[0], cy + shift[1]), r_local), 1)
            else:
                status = "SAFE" if drc_ok else "WAIVER_CANDIDATE"
                shift, post_m = (0.0, 0.0), round(margin, 1)

        results.append({
            "clip": clip["name"],
            "via_id": v["id"],
            "xy": (cx, cy),
            "drc": "PASS" if drc_ok else f"FAIL({drc_note})",
            "status": status,
            "margin_nm": None if not np.isfinite(margin) else round(margin, 1),
            "sem_ov_pct": round(ov_pct, 1),
            "shift": shift,
            "post_margin_nm": post_m,
            "r_valid": r_local,
        })

    return sem_metal, sem_nbrs, fixed_vias, results


# ---------------------------------------------------------------------
# 3. 2D logic test clips (modeled from slides)
# ---------------------------------------------------------------------

def build_clips():
    # Case 1: Two adjacent L-hooks (short foot pullback vs extended foot)
    hook_left = unary_union([box(0, 0, 52, 220), box(0, 0, 104, 52)])
    hook_right = unary_union([box(148, 0, 200, 220), box(148, 0, 276, 52)])
    c1 = {
        "name": "case1_l_hooks",
        "title": "Case 1: L-Hook Pullback vs Inward Margin",
        "seed": 11,
        "drawn_metal": unary_union([hook_left, hook_right]),
        "neighbor_metals": [],
        "vias": [
            {"id": "V1", "xy": (83.0, 26.0)},   # DRC pass (5nm right enc), pullback clips it
            {"id": "V2", "xy": (222.0, 26.0)},  # Inward margin -> safe
        ],
    }

    # Case 2: Outer inverted-L with leg jog + nested inner L-shape
    outer_l = unary_union([
        box(0, 148, 180, 200),
        box(128, 70, 180, 200),
        box(134, 0, 180, 76),   # slight step on lower leg
    ])
    inner_l = unary_union([box(0, 56, 82, 102), box(36, 0, 82, 102)])
    c2 = {
        "name": "case2_nested_l_bend",
        "title": "Case 2: Nested 2D L-Bend Corner Rounding",
        "seed": 22,
        "drawn_metal": outer_l,
        "neighbor_metals": [inner_l],
        "vias": [
            {"id": "V1", "xy": (159.0, 179.0)}, # outer corner: DRC pass, clipped by rounding
            {"id": "V2", "xy": (21.0, 174.0)},  # left line-end: DRC pass, clipped by pullback
        ],
    }

    # Case 3: DRC fail on tight vertical landing pad, but printed bulge keeps positive margin
    drawn_pad = unary_union([box(0, 74, 94, 122), box(91, 14, 129, 126)])
    opc_pad = unary_union([box(0, 74, 94, 122), box(80, 4, 142, 136)])
    right_t = unary_union([box(168, 0, 202, 140), box(202, 46, 238, 92)])
    c3 = {
        "name": "case3_logic_pad_waiver",
        "title": "Case 3: DRC Fail with Positive Physical Margin",
        "seed": 33,
        "drawn_metal": drawn_pad,
        "print_mask": opc_pad,
        "neighbor_metals": [
            box(0, 38, 54, 58),
            box(0, 8, 42, 24),
            box(52, 8, 66, 22),
            right_t,
        ],
        "vias": [
            {"id": "V1", "xy": (110.0, 106.0)}, # 3nm drawn enc -> DRC FAIL, SEM safe
            {"id": "V2", "xy": (110.0, 34.0)},  # 3nm drawn enc -> DRC FAIL, SEM safe
        ],
    }

    # Case 4: Dense logic Z-jog (keep-out detour around neighbor via + narrow bridge pinch)
    jog_net = unary_union([
        box(0, 0, 114, 54),
        box(18, 0, 114, 120),
        box(110, 68, 214, 110), # 42nm bridge: passes 5nm DRC, pinches below 37nm eff via
    ])
    c4 = {
        "name": "case4_dense_jog",
        "title": "Case 4: Dense Logic Jog (Detour & Pinch)",
        "seed": 44,
        "drawn_metal": jog_net,
        "neighbor_metals": [
            box(0, 148, 130, 190),
            box(30, -72, 210, -32),
        ],
        "fixed_vias": [(89.0, 25.0)],
        "vias": [
            {"id": "V1", "xy": (21.0, 27.0)},   # pullback wants +X, neighbor via forces (+X,+Y)
            {"id": "V2", "xy": (162.0, 89.0)},  # narrow bridge pinches -> no valid shift
        ],
    }

    return [c1, c2, c3, c4]


# ---------------------------------------------------------------------
# 4. Understated EDA-style plotting
# ---------------------------------------------------------------------

def _patch(ax, geom, fc="none", ec="black", alpha=1.0, lw=1.0, ls="-", hatch=None, zorder=2, label=None):
    first = True
    for p in iter_polys(geom):
        ax.add_patch(MplPoly(
            list(p.exterior.coords), closed=True,
            facecolor=fc, edgecolor=ec, alpha=alpha,
            linewidth=lw, linestyle=ls, hatch=hatch, zorder=zorder,
            label=label if first else None,
        ))
        first = False


def plot_clip(ax, clip, sem_metal, sem_nbrs, fixed_vias, results):
    # Drawn metal (layout-viewer style)
    _patch(ax, clip["drawn_metal"], fc="#b8d8b0", ec="#4f7a46", alpha=0.45, lw=0.9, hatch="///", zorder=1, label="Drawn metal")
    for nm in clip.get("neighbor_metals", []):
        _patch(ax, nm, fc="#e8d89b", ec="#9e8b47", alpha=0.55, lw=0.8, zorder=1, label="Neighbor metal")

    # Single extracted SEM contours
    _patch(ax, sem_metal, fc="none", ec="#5c1a1a", lw=1.7, zorder=4, label="SEM contour")
    for sn in sem_nbrs:
        _patch(ax, sn, fc="none", ec="#7a4b4b", lw=1.1, ls="-", zorder=3)

    # Valid placement region (union across vias in clip for display)
    r_all = unary_union([r["r_valid"] for r in results if not r["r_valid"].is_empty])
    if not r_all.is_empty:
        _patch(ax, r_all, fc="#4caf50", ec="#2e7d32", alpha=0.22, lw=1.0, ls="--", zorder=2, label="Valid center region")

    # Neighbor fixed vias
    for fv in fixed_vias:
        _patch(ax, fv, fc="#9e9e9e", ec="#212121", alpha=0.7, lw=1.1, hatch="xx", zorder=5, label="Neighbor via")

    # Evaluated vias + shift arrows
    for r in results:
        cx, cy = r["xy"]
        vbox = rect(cx, cy, HALF_W, HALF_H)
        ec = "#b71c1c" if r["status"] in ("ACTION_REQ", "NO_VALID_SPACE") else "#1b1b1b"
        _patch(ax, vbox, fc="none", ec=ec, lw=1.5, hatch="xxx", zorder=6, label="Drawn via")
        ax.text(cx, cy + HALF_H + 5, r["via_id"], ha="center", va="bottom", fontsize=8, color="#222222", zorder=8)

        if r["shift"] and (r["shift"][0] != 0.0 or r["shift"][1] != 0.0):
            dx, dy = r["shift"]
            nx, ny = cx + dx, cy + dy
            _patch(ax, rect(nx, ny, HALF_W, HALF_H), fc="none", ec="#1565c0", lw=1.4, ls="--", zorder=7, label="Shifted via")
            ax.annotate("", xy=(nx, ny), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.5), zorder=8)

    ax.set_title(clip["title"], fontsize=10, pad=8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.35)
    ax.set_xlabel("X (nm)", fontsize=8.5)
    ax.set_ylabel("Y (nm)", fontsize=8.5)
    ax.tick_params(labelsize=8)


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    clips = build_clips()
    all_rows = []

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), facecolor="white")
    axes = axes.ravel()

    print(f"\n{'Clip':<24} {'Via':<4} {'DRC':<14} {'Status':<17} {'Margin':>8} {'SEM Ov%':>8} {'Shift (dx,dy)':>15}")
    print("-" * 96)

    for ax, clip in zip(axes, clips):
        sem_m, sem_n, f_vias, res = evaluate_clip(clip)
        plot_clip(ax, clip, sem_m, sem_n, f_vias, res)

        # Save clean individual figure for slides
        f_one, ax_one = plt.subplots(figsize=(6.2, 5.2), facecolor="white")
        plot_clip(ax_one, clip, sem_m, sem_n, f_vias, res)
        handles, labels = ax_one.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax_one.legend(uniq.values(), uniq.keys(), loc="best", fontsize=7.5, framealpha=0.9)
        plt.tight_layout()
        f_one.savefig(out_dir / f"{clip['name']}.png", dpi=200)
        plt.close(f_one)

        for r in res:
            m_s = "EMPTY" if r["margin_nm"] is None else f"{r['margin_nm']:+.1f}nm"
            sh_s = "reshape" if r["shift"] is None else f"({r['shift'][0]:+.1f},{r['shift'][1]:+.1f})"
            print(f"{r['clip']:<24} {r['via_id']:<4} {r['drc']:<14} {r['status']:<17} {m_s:>8} {r['sem_ov_pct']:>7.1f}% {sh_s:>15}")
            all_rows.append({
                "clip": r["clip"], "via_id": r["via_id"], "drc": r["drc"],
                "status": r["status"], "margin_nm": r["margin_nm"],
                "sem_ov_pct": r["sem_ov_pct"],
                "shift_dx_nm": r["shift"][0] if r["shift"] else None,
                "shift_dy_nm": r["shift"][1] if r["shift"] else None,
                "post_margin_nm": r["post_margin_nm"],
            })

    # Shared compact legend on the 2x2 sheet
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_dir / "overview_2d_logic.png", dpi=180)
    plt.close(fig)

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    print(f"\nSaved plots and summary.csv to ./{out_dir}/")


if __name__ == "__main__":
    main()