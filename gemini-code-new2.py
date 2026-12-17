"""
Dense 2D logic routing PoC for SEM-contour via landing verification.
Units: nm. Sharp-cornered vias, single extracted SEM contour per net.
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


# Process & verification rules (nm)
VIA_W, VIA_H = 32.0, 32.0
OVERLAY = 2.5          # x/y alignment budget on sharp via box -> 37x37 nm effective via
DRC_ENC = 5.0          # conventional drawn enclosure rule (min DRC track width = 42 nm)
MIN_VIA_SPACE = 32.0   # edge-to-edge min via spacing
MIN_METAL_SPACE = 16.0 # edge-to-edge min via-to-neighbor-metal clearance
WARN_MARGIN = 2.5      # low-margin threshold inside R_valid
MAX_SHIFT = 25.0       # max legal shift radius before flagging reshape/reroute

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


# ---------------------------------------------------------------------
# 1. Single SEM contour extraction (whole block blurred together + LER)
# ---------------------------------------------------------------------

def _add_sem_roughness(poly, rng, low_amp=0.8, low_corr=24.0, high_amp=0.3, high_corr=7.0):
    """Two-scale correlated normal wiggle on both straight 1D edges and 2D bends."""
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

    w1 = gaussian_filter1d(rng.normal(size=n), sigma=low_corr / step, mode="wrap")
    w1 *= low_amp / (float(np.std(w1)) + 1e-9)

    w2 = gaussian_filter1d(rng.normal(size=n), sigma=high_corr / step, mode="wrap")
    w2 *= high_amp / (float(np.std(w2)) + 1e-9)

    out = Polygon(np.column_stack([xs + (w1 + w2) * nx, ys + (w1 + w2) * ny])).buffer(0)
    return out if not out.is_empty else poly


def extract_block_sem_contours(nets, seed=10, sigma=11.5, thresh=0.54, etch_bias=-1.5):
    """Blur all nets in the block together and map extracted SEM loops back to each net."""
    print_masks = {n["id"]: n.get("print_mask", n["drawn"]) for n in nets}
    all_geom = unary_union(list(print_masks.values()))
    minx, miny, maxx, maxy = all_geom.bounds

    pad = sigma * 3.5 + 12.0
    x0, y0 = np.floor(minx - pad), np.floor(miny - pad)
    x1, y1 = np.ceil(maxx + pad), np.ceil(maxy + pad)

    grid = np.zeros((int(y1 - y0) + 1, int(x1 - x0) + 1), dtype=np.float32)
    for mask in print_masks.values():
        for poly in iter_polys(mask):
            px, py = poly.exterior.xy
            rr, cc = sk_poly(np.asarray(py) - y0, np.asarray(px) - x0, shape=grid.shape)
            grid[rr, cc] = 1.0

    img = gaussian_filter(grid, sigma=sigma)
    rng = np.random.default_rng(seed)

    sem_by_net = {n["id"]: [] for n in nets}
    for loop in find_contours(img, level=thresh):
        if len(loop) < 4:
            continue
        p = Polygon(np.column_stack([x0 + loop[:, 1], y0 + loop[:, 0]])).buffer(0)
        if p.is_empty or p.area < 25.0:
            continue
        p = _add_sem_roughness(p, rng).buffer(etch_bias)
        if p.is_empty or p.area < 25.0:
            continue

        # Assign loop to the net with largest overlap
        best_id = max(print_masks, key=lambda nid: p.intersection(print_masks[nid]).area)
        if p.intersection(print_masks[best_id]).area > 0.2 * p.area:
            sem_by_net[best_id].append(p)

    return {nid: (unary_union(ps) if ps else Polygon()) for nid, ps in sem_by_net.items()}


# ---------------------------------------------------------------------
# 2. Sharp-corner box erosion, keep-outs, and block verification
# ---------------------------------------------------------------------

def _sweep_edges(geom, hw, hh):
    bands = []
    for poly in iter_polys(geom):
        simple = poly.simplify(0.6, preserve_topology=True)
        for ring in [simple.exterior, *simple.interiors]:
            pts = list(ring.coords)
            for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
                corners = [
                    (x1 - hw, y1 - hh), (x1 + hw, y1 - hh), (x1 + hw, y1 + hh), (x1 - hw, y1 + hh),
                    (x2 - hw, y2 - hh), (x2 + hw, y2 - hh), (x2 + hw, y2 + hh), (x2 - hw, y2 + hh),
                ]
                bands.append(MultiPoint(corners).convex_hull)
    return unary_union(bands) if bands else Polygon()


def erode_sharp_box(contour, hw, hh):
    if contour.is_empty:
        return Polygon()
    res = contour.difference(_sweep_edges(contour, hw, hh))
    return res if (not res.is_empty and res.area > 1e-4) else Polygon()


def dilate_sharp_box(shape, hw, hh):
    if shape.is_empty:
        return Polygon()
    return unary_union([shape, _sweep_edges(shape, hw, hh)])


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
        c = polylabel(poly, tolerance=0.25)
        d = c.distance(poly.boundary)
        if d > best_d:
            best_pt, best_d = c, d
    return best_pt


def evaluate_block(block):
    nets = block["nets"]
    sem_by_net = extract_block_sem_contours(nets, seed=block["seed"])

    # Compute valid landing region once per net
    r_land_by_net = {nid: erode_sharp_box(sem, EFF_HW, EFF_HH) for nid, sem in sem_by_net.items()}

    # Collect all vias in the block for via-to-via spacing & keep-out checks
    all_vias = []
    for n in nets:
        for v in n["vias"]:
            cx, cy = v["xy"]
            all_vias.append((n["id"], v["id"], cx, cy, rect(cx, cy, HALF_W, HALF_H)))

    results = []
    for n in nets:
        nid = n["id"]
        sem_m = sem_by_net[nid]
        r_land = r_land_by_net[nid]

        for v in n["vias"]:
            vid = v["id"]
            cx, cy = v["xy"]
            p0 = Point(cx, cy)
            vbox = rect(cx, cy, HALF_W, HALF_H)

            other_vias = [b for (_, ovid, _, _, b) in all_vias if ovid != vid]

            # Conventional geometric DRC check
            req = rect(cx, cy, HALF_W + DRC_ENC - 1e-5, HALF_H + DRC_ENC - 1e-5)
            drc_ok = bool(n["drawn"].covers(req))
            drc_note = "PASS" if drc_ok else "FAIL(enc)"
            if drc_ok:
                for ov in other_vias:
                    if vbox.distance(ov) < MIN_VIA_SPACE - 1e-5:
                        drc_ok, drc_note = False, "FAIL(v2v)"
                        break

            # Local keep-out zones (only nearby vias & nearby neighbor nets)
            ko_parts = []
            for ov in other_vias:
                if ov.distance(p0) < 120.0:
                    ko_parts.append(dilate_sharp_box(ov, HALF_W, HALF_H).buffer(MIN_VIA_SPACE))
            for onid, osem in sem_by_net.items():
                if onid != nid and (not osem.is_empty) and osem.distance(p0) < 90.0:
                    ko_parts.append(dilate_sharp_box(osem, EFF_HW, EFF_HH).buffer(MIN_METAL_SPACE))

            keepout = unary_union(ko_parts) if ko_parts else Polygon()
            r_valid = r_land.difference(keepout) if (not r_land.is_empty and not keepout.is_empty) else r_land
            if r_valid.is_empty or r_valid.area < 1e-4:
                r_valid = Polygon()

            # Restrict search to local reachable neighborhood around the via
            r_local = r_valid.intersection(p0.buffer(MAX_SHIFT + WARN_MARGIN + 2.0)) if not r_valid.is_empty else Polygon()
            if r_local.is_empty or r_local.area < 1e-4:
                r_local = Polygon()

            ov_pct = 100.0 * sem_m.intersection(vbox).area / vbox.area

            if r_local.is_empty:
                status, margin, shift = "NO_LOCAL_FIX", None, None
            else:
                margin = signed_margin(p0, r_valid)
                if margin < 0.0:
                    tgt = target_core(r_local)
                    _, dst = nearest_points(p0, tgt)
                    dx, dy = dst.x - cx, dst.y - cy
                    if np.hypot(dx, dy) > MAX_SHIFT:
                        status, shift = "NO_LOCAL_FIX", None
                    else:
                        status, shift = "ACTION_REQ", (round(dx, 1), round(dy, 1))
                elif margin < WARN_MARGIN:
                    tgt = target_core(r_local)
                    _, dst = nearest_points(p0, tgt)
                    status = "LOW_MARGIN"
                    shift = (round(dst.x - cx, 1), round(dst.y - cy, 1))
                else:
                    status = "SAFE" if drc_ok else "WAIVER_OK"
                    shift = (0.0, 0.0)
                margin = round(margin, 1)

            results.append({
                "block": block["name"], "net": nid, "via_id": vid, "xy": (cx, cy),
                "drc": drc_note, "status": status, "margin": margin,
                "ov_pct": round(ov_pct, 1), "shift": shift,
            })

    return sem_by_net, r_land_by_net, results


# ---------------------------------------------------------------------
# 3. Two Large Tight 2D Logic Routing Blocks (all net gaps >= 34 nm)
# ---------------------------------------------------------------------

def build_blocks():
    # Block 1: Dense Logic Routing Tile (640 x 480 nm, 7 nets, 16 vias)
    b1_nets = [
        {
            "id": "N1",  # Left C-channel + upward hook + top staircase jog
            "drawn": unary_union([
                box(0, 0, 52, 310),
                box(0, 0, 230, 52),
                box(178, 0, 230, 134),
                box(0, 258, 160, 310),
                box(108, 258, 160, 390),
                box(108, 338, 260, 390),
            ]),
            "vias": [
                {"id": "V1", "xy": (21.0, 21.0)},    # outer 90-deg corner -> diagonal shift
                {"id": "V2", "xy": (204.0, 113.0)},  # upward hook line-end -> shift -Y
                {"id": "V3", "xy": (134.0, 284.0)},  # inner corner -> SAFE
                {"id": "V4", "xy": (239.0, 364.0)},  # staircase line-end -> shift -X
            ],
        },
        {
            "id": "N2",  # Nested S-bend tucked inside N1 cavity
            "drawn": unary_union([
                box(88, 88, 140, 222),
                box(88, 170, 316, 222),
                box(264, 170, 316, 304),
            ]),
            "vias": [
                {"id": "V5", "xy": (109.0, 109.0)},  # outer corner/end -> shift +X/+Y
                {"id": "V6", "xy": (295.0, 191.0)},  # outer 90-deg corner -> diagonal shift
            ],
        },
        {
            "id": "N3",  # Top-left L-hook
            "drawn": unary_union([box(0, 346, 72, 398), box(0, 346, 52, 476)]),
            "vias": [
                {"id": "V7", "xy": (26.0, 455.0)},   # top line-end -> shift -Y
            ],
        },
        {
            "id": "N4",  # Bottom-right snake + wide pad + 42nm pinched bridge + right stub
            "drawn": unary_union([
                box(266, 0, 456, 52),
                box(352, 0, 456, 134),
                box(456, 62, 544, 104),  # 42nm bridge: DRC PASS, pinches under SEM
                box(544, 0, 598, 150),
            ]),
            "vias": [
                {"id": "V8", "xy": (287.0, 26.0)},   # left line-end -> shift +X
                {"id": "V9", "xy": (373.0, 113.0)},  # pad outer corner -> diagonal shift
                {"id": "V10", "xy": (430.0, 32.0)},  # interior pad via -> SAFE
                {"id": "V11", "xy": (500.0, 83.0)},  # narrow bridge pinch -> NO_LOCAL_FIX
                {"id": "V12", "xy": (571.0, 129.0)}, # right stub line-end -> shift -Y
            ],
        },
        {
            "id": "N5",  # DRC-fail narrow pad (38nm drawn) with OPC landing bulge -> WAIVER_OK
            "drawn": unary_union([box(352, 270, 474, 322), box(470, 198, 508, 330)]),
            "print_mask": unary_union([box(352, 270, 474, 322), box(458, 186, 520, 342)]),
            "vias": [
                {"id": "V13", "xy": (489.0, 306.0)}, # DRC FAIL (3nm enc), SEM safe
                {"id": "V14", "xy": (489.0, 222.0)}, # DRC FAIL (3nm enc), SEM safe
            ],
        },
        {
            "id": "N6",  # Far-right T-bar
            "drawn": unary_union([box(556, 186, 604, 410), box(556, 358, 640, 410)]),
            "vias": [
                {"id": "V15", "xy": (580.0, 260.0)}, # straight body -> SAFE
            ],
        },
        {
            "id": "N7",  # Top cranked rail with downward finger
            "drawn": unary_union([box(108, 426, 520, 476), box(352, 358, 404, 476)]),
            "vias": [
                {"id": "V16", "xy": (378.0, 379.0)}, # bottom line-end -> shift +Y
            ],
        },
    ]

    # Block 2: Tight Standard-Cell Interconnect (620 x 440 nm, 7 nets, 19 vias)
    b2_nets = [
        {
            "id": "M1",  # Bottom staircase meander
            "drawn": unary_union([
                box(0, 0, 290, 50),
                box(240, 0, 290, 150),
                box(240, 100, 390, 150),
            ]),
            "vias": [
                {"id": "V1", "xy": (21.0, 25.0)},    # left line-end
                {"id": "V2", "xy": (269.0, 21.0)},   # bottom-right corner
                {"id": "V3", "xy": (369.0, 125.0)},  # right line-end
            ],
        },
        {
            "id": "M2",  # Bottom-right L-trunk with dense via keep-out interaction
            "drawn": unary_union([
                box(326, 0, 510, 62),
                box(426, 0, 510, 194),
                box(426, 144, 620, 194),
            ]),
            "vias": [
                {"id": "V4", "xy": (347.0, 25.0)},   # left line-end
                {"id": "V5", "xy": (447.0, 173.0)},  # outer corner near V6 keep-out
                {"id": "V6", "xy": (486.0, 98.0)},   # interior trunk via
                {"id": "V7", "xy": (599.0, 169.0)},  # right line-end
            ],
        },
        {
            "id": "M3",  # Left U-bend with upward finger
            "drawn": unary_union([
                box(0, 86, 204, 136),
                box(154, 86, 204, 240),
                box(56, 190, 204, 240),
                box(56, 190, 106, 330),
            ]),
            "vias": [
                {"id": "V8", "xy": (183.0, 107.0)},  # bottom-right outer corner
                {"id": "V9", "xy": (183.0, 219.0)},  # top-right outer corner
                {"id": "V10", "xy": (81.0, 309.0)},  # top line-end
            ],
        },
        {
            "id": "M4",  # Center multi-jog snake
            "drawn": unary_union([
                box(240, 186, 390, 236),
                box(240, 186, 290, 340),
                box(142, 290, 290, 340),
                box(142, 290, 192, 440),
            ]),
            "vias": [
                {"id": "V11", "xy": (265.0, 211.0)}, # inner bend -> SAFE
                {"id": "V12", "xy": (369.0, 211.0)}, # right line-end
                {"id": "V13", "xy": (167.0, 419.0)}, # top line-end
            ],
        },
        {
            "id": "M5",  # Top-right T-junction cross
            "drawn": unary_union([
                box(326, 272, 540, 322),
                box(490, 230, 540, 440),
                box(326, 390, 620, 440),
            ]),
            "vias": [
                {"id": "V14", "xy": (347.0, 297.0)}, # left line-end
                {"id": "V15", "xy": (515.0, 251.0)}, # bottom line-end
                {"id": "V16", "xy": (515.0, 415.0)}, # T-junction center -> SAFE
                {"id": "V17", "xy": (599.0, 415.0)}, # right line-end
            ],
        },
        {
            "id": "M6",  # Top-left DRC-fail strip with OPC pad -> WAIVER_OK
            "drawn": box(0, 382, 106, 420),
            "print_mask": box(0, 370, 106, 432),
            "vias": [
                {"id": "V18", "xy": (53.0, 401.0)},  # DRC FAIL (3nm enc), SEM safe
            ],
        },
        {
            "id": "M7",  # Far-right 42nm narrow vertical track -> pinches -> NO_LOCAL_FIX
            "drawn": box(576, 230, 618, 354),
            "vias": [
                {"id": "V19", "xy": (597.0, 292.0)}, # DRC PASS (5nm enc), SEM pinches
            ],
        },
    ]

    return [
        {"name": "block1_logic_tile", "title": "Block 1: Dense Logic Routing Tile (7 nets, 16 vias)", "seed": 101, "nets": b1_nets},
        {"name": "block2_stdcell_interconnect", "title": "Block 2: Tight Std-Cell Interconnect (7 nets, 19 vias)", "seed": 202, "nets": b2_nets},
    ]


# ---------------------------------------------------------------------
# 4. Understated EDA-style plotting
# ---------------------------------------------------------------------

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


def plot_block(ax, block, sem_by_net, r_land_by_net, results):
    first_drawn = first_sem = first_valid = True
    for n in block["nets"]:
        _draw(ax, n["drawn"], fc="#b8d8b0", ec="#4f7a46", alpha=0.42, lw=0.8, hatch="///",
              zorder=1, label="Drawn metal" if first_drawn else None)
        first_drawn = False

        sem = sem_by_net[n["id"]]
        _draw(ax, sem, fc="none", ec="#6d1b1b", lw=1.4, zorder=4,
              label="SEM contour" if first_sem else None)
        first_sem = False

        rl = r_land_by_net[n["id"]]
        if not rl.is_empty:
            _draw(ax, rl, fc="#4caf50", ec="#2e7d32", alpha=0.20, lw=0.7, ls="--",
                  zorder=2, label="Valid center region" if first_valid else None)
            first_valid = False

    seen_lbl = set()
    for r in results:
        cx, cy = r["xy"]
        st = r["status"]
        if st in ("ACTION_REQ", "NO_LOCAL_FIX"):
            ec, lbl = "#b71c1c", "Via (action / unfixable)"
        elif st == "WAIVER_OK":
            ec, lbl = "#1565c0", "Via (DRC fail -> waiver OK)"
        elif st == "LOW_MARGIN":
            ec, lbl = "#e65100", "Via (low margin)"
        else:
            ec, lbl = "#1b1b1b", "Via (safe)"

        _draw(ax, rect(cx, cy, HALF_W, HALF_H), fc="none", ec=ec, lw=1.4, hatch="xxx",
              zorder=5, label=lbl if lbl not in seen_lbl else None)
        seen_lbl.add(lbl)

        ax.text(
            cx, cy + HALF_H + 3, r["via_id"], ha="center", va="bottom",
            fontsize=6.8, color="#111111", zorder=8,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.75),
        )

        if r["shift"] and (r["shift"][0] != 0.0 or r["shift"][1] != 0.0):
            dx, dy = r["shift"]
            nx, ny = cx + dx, cy + dy
            _draw(ax, rect(nx, ny, HALF_W, HALF_H), fc="none", ec="#1565c0", lw=1.2, ls="--",
                  zorder=6, label="Shifted via" if "Shifted via" not in seen_lbl else None)
            seen_lbl.add("Shifted via")
            ax.annotate("", xy=(nx, ny), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.3), zorder=7)

    all_geoms = [n["drawn"] for n in block["nets"]] + list(sem_by_net.values())
    minx, miny, maxx, maxy = unary_union(all_geoms).bounds
    ax.set_xlim(minx - 24, maxx + 24)
    ax.set_ylim(miny - 24, maxy + 32)
    ax.set_aspect("equal")
    ax.set_title(block["title"], fontsize=10.5, pad=8)
    ax.set_xlabel("X (nm)", fontsize=8.5)
    ax.set_ylabel("Y (nm)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.3)


def main():
    out_dir = Path("outputs_dense")
    out_dir.mkdir(exist_ok=True)

    blocks = build_blocks()
    all_rows = []

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.6), facecolor="white")

    print(f"\n{'Block':<27} {'Net':<4} {'Via':<4} {'DRC':<10} {'Status':<13} {'Margin':>8} {'SEM Ov%':>8} {'Shift (dx,dy)':>14}")
    print("-" * 96)

    for ax, block in zip(axes, blocks):
        sem_map, rland_map, res = evaluate_block(block)
        plot_block(ax, block, sem_map, rland_map, res)

        # Save full-size individual PNG per block
        f_one, ax_one = plt.subplots(figsize=(9.5, 7.5), facecolor="white")
        plot_block(ax_one, block, sem_map, rland_map, res)
        h, l = ax_one.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax_one.legend(uniq.values(), uniq.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.07),
                      ncol=4, fontsize=8, frameon=False)
        plt.tight_layout()
        f_one.savefig(out_dir / f"{block['name']}.png", dpi=220, bbox_inches="tight")
        plt.close(f_one)

        for r in res:
            m_s = "EMPTY" if r["margin"] is None else f"{r['margin']:+.1f}nm"
            sh_s = "reshape" if r["shift"] is None else f"({r['shift'][0]:+.1f},{r['shift'][1]:+.1f})"
            print(f"{r['block']:<27} {r['net']:<4} {r['via_id']:<4} {r['drc']:<10} {r['status']:<13} {m_s:>8} {r['ov_pct']:>7.1f}% {sh_s:>14}")
            all_rows.append({
                "block": r["block"], "net": r["net"], "via_id": r["via_id"],
                "drc": r["drc"], "status": r["status"], "margin_nm": r["margin"],
                "sem_ov_pct": r["ov_pct"],
                "shift_dx_nm": r["shift"][0] if r["shift"] else None,
                "shift_dy_nm": r["shift"][1] if r["shift"] else None,
            })

    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=5, fontsize=8.5, frameon=False)

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(out_dir / "dense_blocks_overview.png", dpi=200)

    with open(out_dir / "dense_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    print(f"\nSaved plots and dense_summary.csv in ./{out_dir}/ (close window to exit).")
    plt.show()


if __name__ == "__main__":
    main()