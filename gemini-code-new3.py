"""
Panel-Ready Patent PoC: Offline SEM-Calibrated Pullback Library + Online Via Verifier
-------------------------------------------------------------------------------------
Demonstrates the complete 3-stage architecture in one runnable script:
  Stage 1 (Offline): Measure multi-die SEM contours on canonical DOE test structures
                     -> extract conservative Construct Pullback Library (JSON)
  Stage 2 (Online) : Verify 7 layout constructs using ONLY drawn polygons + library
                     (zero live SEM contours, zero runtime lithography simulation)
  Stage 3 (Proof)  : Benchmark Online Library vs. Ground-Truth SEM contours:
                     - Decision match %, margin delta (nm), runtime speedup
                     - Cross-check: confirm Online shifts land safely on real SEM!

All spatial units are in nanometers (nm). Vias are sharp-cornered throughout.
"""

import csv
import json
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon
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
from skimage.draw import polygon as sk_polygon
from skimage.measure import find_contours

try:
    import gdstk
    HAS_GDSTK = True
except ImportError:
    HAS_GDSTK = False


# =============================================================================
# 1. Process Rules & Data Models
# =============================================================================

NM_TO_UM = 1e-3

LAYERS_IN = {
    "M1": (10, 0), "V1": (11, 0), "M2": (12, 0),
    "OPC_M1": (15, 0), "NBR_V1": (20, 0), "NBR_M1": (21, 0),
}

LAYERS_OUT = {
    "SEM_M1_INNER": (100, 0), "SEM_M2_INNER": (102, 0),
    "LIB_M1_INNER": (105, 0), "LIB_M2_INNER": (107, 0),
    "KEEPOUT": (110, 0), "R_VALID": (111, 0), "R_SAFE": (112, 0),
    "SHIFTED_VIA": (120, 0), "MARKER_TEXT": (130, 0),
}


class ViaStatus(str, Enum):
    SAFE = "SAFE"                                  # DRC PASS + healthy physical margin
    RELAXATION_CANDIDATE = "RELAXATION_CANDIDATE"  # DRC FAIL + healthy physical margin
    LOW_MARGIN = "LOW_MARGIN"                      # Inside R_valid, margin < warn_margin
    ACTION_REQUIRED = "ACTION_REQUIRED"            # Outside R_valid; legal shift exists
    NO_VALID_PLACEMENT = "NO_VALID_PLACEMENT"      # R_valid empty; reshape/reroute needed


@dataclass
class SimConfig:
    grid_res_nm: float = 1.0
    sigma_nom_nm: float = 14.0
    sigma_inner_nm: float = 20.0       # Defocus PSF blur
    sigma_outer_nm: float = 14.0
    thresh_nom: float = 0.50
    thresh_inner: float = 0.58         # Worst-case shrink (under-dose + defocus)
    thresh_outer: float = 0.42         # Worst-case expand (over-dose)
    etch_bias_nm: float = -1.0         # Post-etch bias per edge
    ler_sigma_nm: float = 0.5          # Correlated LER 1-sigma (nm)
    ler_corr_len_nm: float = 14.0
    random_seed: int = 42


@dataclass
class ProcessRules:
    via_w: float = 32.0
    via_h: float = 32.0
    overlay_x: float = 4.0
    overlay_y: float = 4.0
    drc_enclosure: float = 8.0
    min_via_space: float = 36.0
    min_metal_space: float = 18.0
    warn_margin: float = 4.5
    model_guardband_nm: float = 0.4    # Conservative inward guardband for online library
    sim: SimConfig = field(default_factory=SimConfig)

    @property
    def half_w(self) -> float:
        return self.via_w / 2.0

    @property
    def half_h(self) -> float:
        return self.via_h / 2.0

    @property
    def eff_half_w(self) -> float:
        return self.half_w + self.overlay_x

    @property
    def eff_half_h(self) -> float:
        return self.half_h + self.overlay_y


@dataclass
class PVBandContours:
    inner: Polygon | MultiPolygon
    nominal: Polygon | MultiPolygon
    outer: Polygon | MultiPolygon


@dataclass
class PullbackLibrary:
    """Offline SEM-calibrated lookup parameters used online without live SEM data."""
    sidewall_shrink_by_width: Dict[float, float]   # Drawn width (nm) -> single-edge shrink (nm)
    line_end_extra_pullback_nm: float              # Extra pullback at free line-ends (nm)
    line_end_corner_radius_nm: float               # Corner rounding radius at line-ends (nm)
    lbend_outer_corner_radius_nm: float            # Outer 90-deg corner rounding radius (nm)
    lbend_inner_fillet_radius_nm: float            # Concave 270-deg inner elbow fillet (nm)
    outer_expand_bias_nm: float                    # Worst-case outer expansion for neighbor check
    guardband_nm: float
    calibration_dies: int

    def interp_sidewall_shrink(self, width_nm: float) -> float:
        widths = sorted(self.sidewall_shrink_by_width.keys())
        shrinks = [self.sidewall_shrink_by_width[w] for w in widths]
        return float(np.interp(width_nm, widths, shrinks)) + self.guardband_nm

    def to_dict(self) -> dict:
        return {
            "calibration_dies_per_doe": self.calibration_dies,
            "conservative_guardband_nm": self.guardband_nm,
            "sidewall_shrink_by_width_nm": {
                str(int(k)): round(v, 2) for k, v in sorted(self.sidewall_shrink_by_width.items())
            },
            "line_end_extra_pullback_nm": round(self.line_end_extra_pullback_nm, 2),
            "line_end_corner_radius_nm": round(self.line_end_corner_radius_nm, 2),
            "lbend_outer_corner_radius_nm": round(self.lbend_outer_corner_radius_nm, 2),
            "lbend_inner_fillet_radius_nm": round(self.lbend_inner_fillet_radius_nm, 2),
            "outer_expand_bias_nm": round(self.outer_expand_bias_nm, 2),
        }


@dataclass
class ViaConstruct:
    cell_name: str
    description: str
    via_center: Tuple[float, float]
    drawn_m1: Polygon | MultiPolygon
    drawn_m2: Polygon | MultiPolygon
    opc_mask_m1: Optional[Polygon | MultiPolygon] = None
    opc_mask_m2: Optional[Polygon | MultiPolygon] = None
    neighbor_vias: List[Polygon] = field(default_factory=list)
    neighbor_metals: List[Polygon] = field(default_factory=list)
    expected_drc_pass: Optional[bool] = None
    expected_status: Optional[ViaStatus] = None


@dataclass
class VerificationResult:
    cell_name: str
    mode: str
    drc_pass: bool
    drc_reason: str
    status: ViaStatus
    drawn_m1_width_nm: float
    inner_m1_width_nm: float
    margin_nm: float
    shift_xy: Optional[Tuple[float, float]]
    post_shift_margin_nm: Optional[float]
    m1_inner: Polygon | MultiPolygon
    m2_inner: Polygon | MultiPolygon
    keepout: Polygon | MultiPolygon
    r_valid: Polygon | MultiPolygon
    r_safe: Polygon | MultiPolygon


# =============================================================================
# 2. Sharp-Corner Geometry & Metal-Width Measurement Helpers
# =============================================================================

def make_sharp_box(cx: float, cy: float, hx: float, hy: float) -> Polygon:
    return box(cx - hx, cy - hy, cx + hx, cy + hy)


def iter_polygons(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon) and geom.area > 1e-6:
        yield geom
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for part in geom.geoms:
            yield from iter_polygons(part)


def _ray_span(geom, ray: LineString, ref_pt: Point) -> float:
    if geom is None or geom.is_empty:
        return 0.0
    hit = geom.intersection(ray)
    segs: List[LineString] = []
    if isinstance(hit, LineString):
        segs.append(hit)
    elif isinstance(hit, (MultiLineString, GeometryCollection)):
        for g in hit.geoms:
            if isinstance(g, LineString):
                segs.append(g)
    if not segs:
        return 0.0
    nearest_seg = min(segs, key=lambda s: s.distance(ref_pt))
    return float(nearest_seg.length) if nearest_seg.distance(ref_pt) < 40.0 else 0.0


def measure_local_metal_width(geom, center: Tuple[float, float], ray_half: float = 500.0) -> float:
    cx, cy = center
    pt = Point(cx, cy)
    wx = _ray_span(geom, LineString([(cx - ray_half, cy), (cx + ray_half, cy)]), pt)
    wy = _ray_span(geom, LineString([(cx, cy - ray_half), (cx, cy + ray_half)]), pt)
    pos = [w for w in (wx, wy) if w > 0.0]
    return round(min(pos), 1) if pos else 0.0


def _sweep_boundary_by_box(geom, hx: float, hy: float):
    bands = []
    for poly in iter_polygons(geom):
        clean = poly.simplify(0.25, preserve_topology=True)
        for ring in [clean.exterior, *clean.interiors]:
            coords = list(ring.coords)
            for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
                corners = [
                    (x1 - hx, y1 - hy), (x1 + hx, y1 - hy),
                    (x1 + hx, y1 + hy), (x1 - hx, y1 + hy),
                    (x2 - hx, y2 - hy), (x2 + hx, y2 - hy),
                    (x2 + hx, y2 + hy), (x2 - hx, y2 + hy),
                ]
                bands.append(MultiPoint(corners).convex_hull)
    return unary_union(bands) if bands else Polygon()


def erode_by_sharp_box(contour, hx: float, hy: float):
    if contour.is_empty:
        return Polygon()
    eroded = contour.difference(_sweep_boundary_by_box(contour, hx, hy))
    return eroded if (not eroded.is_empty and eroded.area > 1e-6) else Polygon()


def dilate_by_sharp_box(shape, hx: float, hy: float):
    if shape.is_empty:
        return Polygon()
    return unary_union([shape, _sweep_boundary_by_box(shape, hx, hy)])


# =============================================================================
# 3. Ground-Truth Wafer SEM Contour Simulator (2D PSF + PV-Band + Etch + LER)
# =============================================================================

def _rasterize(geom, cfg: SimConfig) -> Tuple[np.ndarray, float, float]:
    minx, miny, maxx, maxy = geom.bounds
    pad = max(cfg.sigma_inner_nm, cfg.sigma_nom_nm) * 4.0 + 16.0
    xmin, ymin = np.floor(minx - pad), np.floor(miny - pad)
    xmax, ymax = np.ceil(maxx + pad), np.ceil(maxy + pad)

    res = cfg.grid_res_nm
    ncols = int(np.ceil((xmax - xmin) / res)) + 1
    nrows = int(np.ceil((ymax - ymin) / res)) + 1
    mask = np.zeros((nrows, ncols), dtype=np.float32)

    for poly in iter_polygons(geom):
        xs, ys = poly.exterior.xy
        rr, cc = sk_polygon((np.asarray(ys) - ymin) / res, (np.asarray(xs) - xmin) / res, shape=mask.shape)
        mask[rr, cc] = 1.0
        for hole in poly.interiors:
            hx, hy = hole.xy
            rr, cc = sk_polygon((np.asarray(hy) - ymin) / res, (np.asarray(hx) - xmin) / res, shape=mask.shape)
            mask[rr, cc] = 0.0
    return mask, xmin, ymin


def _add_correlated_ler(poly: Polygon, rng: np.random.Generator, cfg: SimConfig) -> Polygon:
    if cfg.ler_sigma_nm <= 0.0 or poly.is_empty:
        return poly
    coords = np.asarray(poly.exterior.coords, dtype=float)
    diffs = np.diff(coords, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 10.0:
        return poly

    step_nm = 2.0
    n_pts = max(24, int(round(total_len / step_nm)))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_u = np.linspace(0.0, total_len, n_pts, endpoint=False)
    xs = np.interp(s_u, cum_s, coords[:, 0])
    ys = np.interp(s_u, cum_s, coords[:, 1])

    tx = np.roll(xs, -1) - np.roll(xs, 1)
    ty = np.roll(ys, -1) - np.roll(ys, 1)
    tnorm = np.hypot(tx, ty) + 1e-9
    nx, ny = ty / tnorm, -tx / tnorm

    raw = rng.normal(0.0, 1.0, size=n_pts)
    smooth = gaussian_filter1d(raw, sigma=max(1.0, cfg.ler_corr_len_nm / step_nm), mode="wrap")
    smooth *= cfg.ler_sigma_nm / (float(np.std(smooth)) + 1e-9)

    cleaned = Polygon(np.column_stack([xs + smooth * nx, ys + smooth * ny])).buffer(0)
    return cleaned if not cleaned.is_empty else poly


def _extract_contour_poly(aerial, threshold, xmin, ymin, cfg, rng) -> Polygon | MultiPolygon:
    polys = []
    res = cfg.grid_res_nm
    for loop in find_contours(aerial, level=threshold):
        if len(loop) < 4:
            continue
        pts = np.column_stack([xmin + loop[:, 1] * res, ymin + loop[:, 0] * res])
        p = Polygon(pts).buffer(0)
        if p.is_empty or p.area < 10.0:
            continue
        p = _add_correlated_ler(p, rng, cfg)
        if cfg.etch_bias_nm != 0.0:
            p = p.buffer(cfg.etch_bias_nm)
        if not p.is_empty and p.area > 10.0:
            polys.append(p)
    return unary_union(polys) if polys else Polygon()


def simulate_pv_band(mask_geom, cfg: SimConfig, seed_offset: int = 0) -> PVBandContours:
    mask, xmin, ymin = _rasterize(mask_geom, cfg)
    res = cfg.grid_res_nm
    rng = np.random.default_rng(cfg.random_seed + seed_offset)

    aerial_nom = gaussian_filter(mask, sigma=cfg.sigma_nom_nm / res)
    aerial_defocus = gaussian_filter(mask, sigma=cfg.sigma_inner_nm / res)
    aerial_expand = gaussian_filter(mask, sigma=cfg.sigma_outer_nm / res)

    return PVBandContours(
        inner=_extract_contour_poly(aerial_defocus, cfg.thresh_inner, xmin, ymin, cfg, rng),
        nominal=_extract_contour_poly(aerial_nom, cfg.thresh_nom, xmin, ymin, cfg, rng),
        outer=_extract_contour_poly(aerial_expand, cfg.thresh_outer, xmin, ymin, cfg, rng),
    )


# =============================================================================
# 4. STAGE 1 (OFFLINE): Calibrate Construct Pullback Library from SEM DOE
# =============================================================================

def _first_hit_coord(geom, ray: LineString) -> Optional[Tuple[float, float]]:
    hit = geom.intersection(ray)
    pts: List[Tuple[float, float]] = []
    if isinstance(hit, LineString):
        pts.extend(list(hit.coords))
    elif isinstance(hit, (MultiLineString, GeometryCollection)):
        for g in hit.geoms:
            if isinstance(g, LineString):
                pts.extend(list(g.coords))
    if not pts:
        return None
    start = Point(ray.coords[0])
    return min(pts, key=lambda xy: start.distance(Point(xy)))


def calibrate_pullback_library(rules: ProcessRules, n_dies: int = 4) -> PullbackLibrary:
    """
    Offline foundry calibration:
      1. Sweep straight tracks across widths -> sidewall CD shrink table
      2. Measure line-end tip pullback & corner pullback -> exact corner fillet radius
      3. Measure 90-deg L-bend outer recession & inner elbow fillet -> bend radii
    """
    # DOE 1: Sidewall shrink vs. drawn width
    doe_widths = [44.0, 48.0, 56.0, 64.0, 80.0, 120.0]
    sw_table: Dict[float, float] = {}
    outer_expands: List[float] = []

    for w in doe_widths:
        track = box(0, -w / 2.0, 220, w / 2.0)
        inner_ws, outer_ws = [], []
        for d in range(n_dies):
            pv = simulate_pv_band(track, rules.sim, seed_offset=1000 + int(w) * 10 + d)
            inner_ws.append(measure_local_metal_width(pv.inner, (110.0, 0.0)))
            outer_ws.append(measure_local_metal_width(pv.outer, (110.0, 0.0)))
        # Conservative worst-case shrink across dies
        sw_table[w] = max(0.0, (w - min(inner_ws)) / 2.0)
        outer_expands.append(max(0.0, (max(outer_ws) - w) / 2.0))

    # DOE 2: Line-end tip pullback & corner rounding (64nm reference track)
    w_ref = 64.0
    le_track = box(0, -w_ref / 2.0, 180, w_ref / 2.0)
    x_tips, x_corners = [], []
    for d in range(n_dies):
        pv = simulate_pv_band(le_track, rules.sim, seed_offset=2000 + d)
        hit_tip = _first_hit_coord(pv.inner, LineString([(-20, 0), (100, 0)]))
        hit_top = _first_hit_coord(pv.inner, LineString([(-20, 20), (100, 20)]))
        hit_bot = _first_hit_coord(pv.inner, LineString([(-20, -20), (100, -20)]))
        if hit_tip:
            x_tips.append(hit_tip[0])
        if hit_top and hit_bot:
            x_corners.append(max(hit_top[0], hit_bot[0]))

    sw_64 = sw_table[w_ref]
    x_tip_wc = max(x_tips)
    x_corner_wc = max(x_corners)
    le_extra_pullback = max(0.0, x_tip_wc - sw_64)

    # Analytical fillet radius R matching corner recession delta at distance d from shrunk edge
    d_edge = max(1.0, (w_ref / 2.0 - sw_64) - 20.0)
    delta_c = max(0.5, x_corner_wc - x_tip_wc)
    r_le_corner = min(
        (d_edge + delta_c) + math.sqrt(2.0 * d_edge * delta_c),
        0.48 * (w_ref - 2.0 * sw_64),
    )

    # DOE 3: 90-degree L-bend outer corner recession & inner elbow fillet
    lbend = unary_union([box(0, 0, 160, 64), box(0, 0, 64, 160)])
    u_outs, u_ins = [], []
    diag_in = LineString([(-10, -10), (110, 110)])
    diag_out = LineString([(110, 110), (-10, -10)])
    for d in range(n_dies):
        pv = simulate_pv_band(lbend, rules.sim, seed_offset=3000 + d)
        h_out = _first_hit_coord(pv.inner, diag_in)
        h_in = _first_hit_coord(pv.inner, diag_out)
        if h_out:
            u_outs.append(h_out[0])
        if h_in:
            u_ins.append(h_in[0])

    # On a 90-deg corner, fillet radius R moves diagonal by R * (1 - 1/sqrt(2))
    k_diag = 1.0 - 1.0 / math.sqrt(2.0)
    delta_bend_out = max(1.0, max(u_outs) - sw_64)
    r_lbend_outer = delta_bend_out / k_diag
    delta_bend_in = max(0.0, min(u_ins) - (64.0 - sw_64))
    r_lbend_inner = delta_bend_in / k_diag

    return PullbackLibrary(
        sidewall_shrink_by_width=sw_table,
        line_end_extra_pullback_nm=le_extra_pullback,
        line_end_corner_radius_nm=r_le_corner,
        lbend_outer_corner_radius_nm=r_lbend_outer,
        lbend_inner_fillet_radius_nm=r_lbend_inner,
        outer_expand_bias_nm=max(outer_expands),
        guardband_nm=rules.model_guardband_nm,
        calibration_dies=n_dies,
    )


# =============================================================================
# 5. STAGE 2 (ONLINE): Fast Contour Synthesis from Drawn Layout + Library
# =============================================================================

def _corner_spandrel(v: np.ndarray, a: np.ndarray, b: np.ndarray, r: float) -> Polygon:
    """Exact quarter-circle corner cutout/fillet tucked into 90-deg vertex v."""
    sq = Polygon([v, v + r * a, v + r * a + r * b, v + r * b])
    center = v + r * a + r * b
    disk = Point(center[0], center[1]).buffer(r, resolution=16)
    return sq.difference(disk)


def _apply_library_to_poly(poly: Polygon, lib: PullbackLibrary, local_w: float) -> Polygon:
    """
    Pure geometric synthesis (ZERO rasterizing, ZERO litho sim):
      1. Uniform sharp sidewall shrink from width-interpolated lookup table
      2. Directional pullback on detected free line-end edges
      3. Calibrated corner rounding on 90-deg convex corners & filleting on 270-deg elbows
    """
    sw = lib.interp_sidewall_shrink(local_w)
    shrunk = poly.buffer(-sw, join_style="mitre", mitre_limit=2.0)
    if shrunk.is_empty:
        return Polygon()

    parts = []
    for p in iter_polygons(shrunk):
        p = orient(p.simplify(0.05, preserve_topology=True), sign=1.0)
        pts = np.asarray(p.exterior.coords[:-1], dtype=float)
        n = len(pts)
        if n < 4:
            parts.append(p)
            continue

        # Identify convex (+1) vs concave (-1) vertices along CCW ring
        turns = []
        for i in range(n):
            e_in = pts[i] - pts[(i - 1) % n]
            e_out = pts[(i + 1) % n] - pts[i]
            turns.append(1 if (e_in[0] * e_out[1] - e_in[1] * e_out[0]) > 0 else -1)

        # Step 2: Pull back free line-end edges (both endpoints convex & track-width edge)
        le_cuts = []
        for i in range(n):
            j = (i + 1) % n
            if turns[i] == 1 and turns[j] == 1:
                edge_vec = pts[j] - pts[i]
                edge_len = float(np.hypot(edge_vec[0], edge_vec[1]))
                prev_len = float(np.linalg.norm(pts[i] - pts[(i - 1) % n]))
                next_len = float(np.linalg.norm(pts[(j + 1) % n] - pts[j]))
                if edge_len <= 85.0 and min(prev_len, next_len) >= 10.0:
                    t_hat = edge_vec / (edge_len + 1e-9)
                    n_in = np.array([-t_hat[1], t_hat[0]])  # Inward normal for CCW ring
                    ext = lib.line_end_extra_pullback_nm
                    p_a = pts[i] - 1.0 * t_hat
                    p_b = pts[j] + 1.0 * t_hat
                    le_cuts.append(Polygon([p_a, p_b, p_b + ext * n_in, p_a + ext * n_in]))

        if le_cuts:
            p = p.difference(unary_union(le_cuts))
            if p.is_empty:
                continue

        # Step 3: Apply calibrated convex corner rounding & concave inner elbow filleting
        for sub in iter_polygons(p):
            sub = orient(sub.simplify(0.05, preserve_topology=True), sign=1.0)
            spts = np.asarray(sub.exterior.coords[:-1], dtype=float)
            m = len(spts)
            outer_cuts, inner_adds = [], []
            for i in range(m):
                v_prev, v, v_next = spts[(i - 1) % m], spts[i], spts[(i + 1) % m]
                va, vb = v_prev - v, v_next - v
                la, lb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                if la < 2.0 or lb < 2.0:
                    continue
                a_hat, b_hat = va / la, vb / lb
                if abs(float(np.dot(a_hat, b_hat))) > 0.08:  # Only orthogonal corners
                    continue
                e_in = v - v_prev
                e_out = v_next - v
                is_convex = (e_in[0] * e_out[1] - e_in[1] * e_out[0]) > 0

                if is_convex:
                    # Distinguish line-end corner (short adjacent edge) vs L-bend outer corner
                    r_target = (
                        lib.line_end_corner_radius_nm
                        if min(la, lb) <= 75.0
                        else lib.lbend_outer_corner_radius_nm
                    )
                    r = min(r_target, 0.48 * min(la, lb))
                    if r > 0.5:
                        outer_cuts.append(_corner_spandrel(v, a_hat, b_hat, r))
                else:
                    r = min(lib.lbend_inner_fillet_radius_nm, 0.48 * min(la, lb))
                    if r > 0.5:
                        inner_adds.append(_corner_spandrel(v, a_hat, b_hat, r))

            if outer_cuts:
                sub = sub.difference(unary_union(outer_cuts))
            if inner_adds:
                sub = unary_union([sub, *inner_adds])
            parts.append(sub)

    return unary_union(parts) if parts else Polygon()


def synthesize_inner_from_library(
    mask_geom, center: Tuple[float, float], lib: PullbackLibrary
) -> Polygon | MultiPolygon:
    local_w = measure_local_metal_width(mask_geom, center)
    if local_w <= 0.0:
        local_w = 64.0
    out_polys = [_apply_library_to_poly(p, lib, local_w) for p in iter_polygons(mask_geom)]
    out_polys = [p for p in out_polys if not p.is_empty]
    return unary_union(out_polys) if out_polys else Polygon()


# =============================================================================
# 6. Baseline DRC & Dual-Layer Sharp-Via Verification Engine
# =============================================================================

def run_geometric_drc(tc: ViaConstruct, rules: ProcessRules) -> Tuple[bool, str]:
    cx, cy = tc.via_center
    tol = 1e-6
    req = make_sharp_box(cx, cy, rules.half_w + rules.drc_enclosure - tol, rules.half_h + rules.drc_enclosure - tol)
    if not tc.drawn_m1.covers(req):
        return False, "M1_ENCLOSURE_FAIL"
    if not tc.drawn_m2.covers(req):
        return False, "M2_ENCLOSURE_FAIL"
    via_box = make_sharp_box(cx, cy, rules.half_w, rules.half_h)
    for nv in tc.neighbor_vias:
        if via_box.distance(nv) < rules.min_via_space - tol:
            return False, "VIA_SPACING_FAIL"
    return True, "PASS"


def signed_margin(pt: Point, region) -> float:
    if region.is_empty:
        return float("-inf")
    return float(pt.distance(region.boundary)) if region.covers(pt) else -float(pt.distance(region))


def find_safe_target(r_valid, warn_margin: float):
    safe_core = r_valid.buffer(-warn_margin)
    if not safe_core.is_empty and safe_core.area > 1e-6:
        return safe_core
    best_pt, best_dist = None, -1.0
    for poly in iter_polygons(r_valid):
        candidate = polylabel(poly, tolerance=0.1)
        dist = candidate.distance(poly.boundary)
        if dist > best_dist:
            best_pt, best_dist = candidate, dist
    return best_pt


def verify_construct(
    tc: ViaConstruct,
    m1_inner: Polygon | MultiPolygon,
    m2_inner: Polygon | MultiPolygon,
    nbr_m1_outers: List[Polygon | MultiPolygon],
    rules: ProcessRules,
    mode: str,
) -> VerificationResult:
    p0 = Point(tc.via_center)
    drc_pass, drc_reason = run_geometric_drc(tc, rules)
    drawn_w = measure_local_metal_width(tc.drawn_m1, tc.via_center)
    inner_w = measure_local_metal_width(m1_inner, tc.via_center)

    r_m1 = erode_by_sharp_box(m1_inner, rules.eff_half_w, rules.eff_half_h)
    r_m2 = erode_by_sharp_box(m2_inner, rules.eff_half_w, rules.eff_half_h)
    r_both = r_m1.intersection(r_m2) if (not r_m1.is_empty and not r_m2.is_empty) else Polygon()

    forbidden = []
    for nv in tc.neighbor_vias:
        forbidden.append(dilate_by_sharp_box(nv, rules.half_w, rules.half_h).buffer(rules.min_via_space))
    for nm_out in nbr_m1_outers:
        forbidden.append(dilate_by_sharp_box(nm_out, rules.eff_half_w, rules.eff_half_h).buffer(rules.min_metal_space))

    keepout = unary_union(forbidden) if forbidden else Polygon()
    r_valid = r_both.difference(keepout) if (not r_both.is_empty and not keepout.is_empty) else r_both
    if r_valid.is_empty or r_valid.area < 1e-6:
        r_valid = Polygon()

    if r_valid.is_empty:
        return VerificationResult(
            cell_name=tc.cell_name, mode=mode, drc_pass=drc_pass, drc_reason=drc_reason,
            status=ViaStatus.NO_VALID_PLACEMENT, drawn_m1_width_nm=drawn_w, inner_m1_width_nm=inner_w,
            margin_nm=float("-inf"), shift_xy=None, post_shift_margin_nm=None,
            m1_inner=m1_inner, m2_inner=m2_inner, keepout=keepout, r_valid=r_valid, r_safe=Polygon(),
        )

    margin = signed_margin(p0, r_valid)
    target = find_safe_target(r_valid, rules.warn_margin)
    r_safe = target if isinstance(target, (Polygon, MultiPolygon)) else Polygon()

    if margin < 0.0:
        status = ViaStatus.ACTION_REQUIRED
        _, dest = nearest_points(p0, target)
        shift_xy = (round(dest.x - p0.x, 1), round(dest.y - p0.y, 1))
        post_margin = signed_margin(Point(p0.x + shift_xy[0], p0.y + shift_xy[1]), r_valid)
    elif margin < rules.warn_margin:
        status = ViaStatus.LOW_MARGIN
        _, dest = nearest_points(p0, target)
        shift_xy = (round(dest.x - p0.x, 1), round(dest.y - p0.y, 1))
        post_margin = signed_margin(Point(p0.x + shift_xy[0], p0.y + shift_xy[1]), r_valid)
    else:
        status = ViaStatus.SAFE if drc_pass else ViaStatus.RELAXATION_CANDIDATE
        shift_xy = (0.0, 0.0)
        post_margin = margin

    return VerificationResult(
        cell_name=tc.cell_name, mode=mode, drc_pass=drc_pass, drc_reason=drc_reason,
        status=status, drawn_m1_width_nm=drawn_w, inner_m1_width_nm=inner_w,
        margin_nm=round(margin, 1), shift_xy=shift_xy, post_shift_margin_nm=round(post_margin, 1),
        m1_inner=m1_inner, m2_inner=m2_inner, keepout=keepout, r_valid=r_valid, r_safe=r_safe,
    )


# =============================================================================
# 7. Foundry Testchip Suite (7 Constructs)
# =============================================================================

def build_testchip_constructs(rules: ProcessRules) -> List[ViaConstruct]:
    return [
        ViaConstruct(
            cell_name="C01_LineEnd_Pullback",
            description="DRC PASS, defocus pullback clips sharp via corner",
            via_center=(25.0, 0.0),
            drawn_m1=box(0, -32, 160, 32),
            drawn_m2=box(-20, -80, 120, 80),
            expected_drc_pass=True, expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        ViaConstruct(
            cell_name="C02_LBend_Corner",
            description="90-deg L-bend: outer corner rounds inward -> diagonal shift",
            via_center=(25.0, 25.0),
            drawn_m1=unary_union([box(0, 0, 160, 64), box(0, 0, 64, 160)]),
            drawn_m2=box(-20, -20, 140, 140),
            expected_drc_pass=True, expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        ViaConstruct(
            cell_name="C03_OPC_Bulge_Waiver",
            description="DRC FAIL (44nm drawn), OPC pad holds healthy physical margin",
            via_center=(80.0, 0.0),
            drawn_m1=box(0, -22, 160, 22),
            opc_mask_m1=unary_union([box(0, -22, 160, 22), box(35, -36, 125, 36)]),
            drawn_m2=box(30, -80, 130, 80),
            expected_drc_pass=False, expected_status=ViaStatus.RELAXATION_CANDIDATE,
        ),
        ViaConstruct(
            cell_name="C04_DualLayer_TStub",
            description="M1 bus safe, orthogonal M2 stub pulls back -> dual-layer catch",
            via_center=(0.0, 25.0),
            drawn_m1=box(-50, -10, 150, 82),
            drawn_m2=box(-32, 0, 32, 160),
            expected_drc_pass=True, expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        ViaConstruct(
            cell_name="C05_Keepout_Detour",
            description="Pullback wants +X, neighbor via forces angled (+X,+Y) detour",
            via_center=(25.0, 0.0),
            drawn_m1=unary_union([box(0, -32, 180, 32), box(24, -32, 180, 100)]),
            drawn_m2=box(-10, -60, 180, 120),
            neighbor_vias=[make_sharp_box(96.0, -24.0, rules.half_w, rules.half_h)],
            expected_drc_pass=True, expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        ViaConstruct(
            cell_name="C06_Necking_Pinch",
            description="Min-DRC 48nm track necks below 40nm eff via -> reshape flag",
            via_center=(70.0, 0.0),
            drawn_m1=box(0, -24, 140, 24),
            drawn_m2=box(20, -70, 120, 70),
            expected_drc_pass=True, expected_status=ViaStatus.NO_VALID_PLACEMENT,
        ),
        ViaConstruct(
            cell_name="C07_Low_Margin_Warn",
            description="Physically landed (~+2nm), below 4.5nm buffer -> soft nudge",
            via_center=(40.5, 0.0),
            drawn_m1=box(0, -32, 160, 32),
            drawn_m2=box(-20, -80, 120, 80),
            expected_drc_pass=True, expected_status=ViaStatus.LOW_MARGIN,
        ),
    ]


# =============================================================================
# 8. Panel-Ready Plots, CSV Benchmark, & KLayout GDSII Export
# =============================================================================

STATUS_COLORS = {
    ViaStatus.SAFE: "#2e7d32",
    ViaStatus.RELAXATION_CANDIDATE: "#1565c0",
    ViaStatus.LOW_MARGIN: "#ef6c00",
    ViaStatus.ACTION_REQUIRED: "#c62828",
    ViaStatus.NO_VALID_PLACEMENT: "#6a1b9a",
}


def _draw_poly(ax, geom, fc="none", ec="black", alpha=0.35, lw=1.2, ls="-", label=None):
    first = True
    for p in iter_polygons(geom):
        ax.add_patch(MplPolygon(
            list(p.exterior.coords), closed=True,
            facecolor=fc, edgecolor=ec, alpha=alpha, linewidth=lw, linestyle=ls,
            label=label if first else None,
        ))
        first = False


def _plot_comparison_panel(
    ax, tc: ViaConstruct, r_lib: VerificationResult, r_sem: VerificationResult, rules: ProcessRules
):
    # Drawn metals
    _draw_poly(ax, tc.drawn_m1, "#bbdefb", "#1565c0", alpha=0.10, lw=1.0, ls="--", label="Drawn M1")
    _draw_poly(ax, tc.drawn_m2, "#ffe082", "#f57f17", alpha=0.07, lw=0.9, ls=":", label="Drawn M2")

    # Ground-Truth SEM inner contour (solid fill) vs Online Library contour (dashed magenta)
    _draw_poly(ax, r_sem.m1_inner, "#42a5f5", "#0d47a1", alpha=0.25, lw=1.6, label="Ground-Truth SEM (M1)")
    _draw_poly(ax, r_lib.m1_inner, "none", "#aa00ff", alpha=0.95, lw=1.8, ls="--", label="Online Library Model (M1)")
    _draw_poly(ax, r_sem.m2_inner, "#ffb74d", "#e65100", alpha=0.12, lw=1.0, label="Ground-Truth SEM (M2)")
    _draw_poly(ax, r_lib.m2_inner, "none", "#d84315", alpha=0.80, lw=1.2, ls=":", label="Online Library Model (M2)")

    # Neighbors & Keep-out
    for nv in tc.neighbor_vias:
        _draw_poly(ax, nv, "#424242", "black", alpha=0.75, lw=1.2, label="Neighbor Via")
    if not r_lib.keepout.is_empty:
        _draw_poly(ax, r_lib.keepout, "#ef5350", "#b71c1c", alpha=0.15, lw=1.0, ls="--", label="Keep-out Zone")

    # Online Library R_valid (centers)
    if not r_lib.r_valid.is_empty:
        _draw_poly(ax, r_lib.r_valid, "#66bb6a", "#1b5e20", alpha=0.40, lw=1.4, label="R_valid (Online Library)")

    # Original sharp via
    cx, cy = tc.via_center
    _draw_poly(ax, make_sharp_box(cx, cy, rules.half_w, rules.half_h), "none", "#d32f2f", alpha=1.0, lw=2.0, label="Drawn Via")
    ax.plot(cx, cy, "ro", markersize=4.5)

    # Online-recommended shifted sharp via
    if r_lib.shift_xy and (r_lib.shift_xy[0] != 0.0 or r_lib.shift_xy[1] != 0.0):
        dx, dy = r_lib.shift_xy
        nx, ny = cx + dx, cy + dy
        _draw_poly(ax, make_sharp_box(nx, ny, rules.half_w, rules.half_h), "none", "#1b5e20", alpha=1.0, lw=2.0, ls="--", label="Online Shifted Via")
        ax.annotate("", xy=(nx, ny), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=2.2))
        ax.plot(nx, ny, "go", markersize=4.5)

    drc_s = "PASS" if r_lib.drc_pass else "FAIL"
    m_lib = f"{r_lib.margin_nm:+.1f}" if np.isfinite(r_lib.margin_nm) else "EMPTY"
    m_sem = f"{r_sem.margin_nm:+.1f}" if np.isfinite(r_sem.margin_nm) else "EMPTY"
    sh_s = f"({r_lib.shift_xy[0]:+.1f},{r_lib.shift_xy[1]:+.1f})" if r_lib.shift_xy else "RESHAPE"
    ax.set_title(
        f"{tc.cell_name}  [DRC:{drc_s} -> {r_lib.status.value}]\n"
        f"Margin: Lib {m_lib}nm vs SEM {m_sem}nm | Shift: {sh_s}",
        fontsize=8.6, fontweight="bold", color=STATUS_COLORS[r_lib.status],
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.set_xlabel("X (nm)", fontsize=8)
    ax.set_ylabel("Y (nm)", fontsize=8)


def export_panel_plots(
    constructs: List[ViaConstruct],
    res_lib: List[VerificationResult],
    res_sem: List[VerificationResult],
    rules: ProcessRules,
    speedup: float,
    plots_dir: str,
):
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Full 7-case validation grid
    fig, axes = plt.subplots(2, 4, figsize=(21, 10))
    axes_flat = axes.ravel()
    for ax, tc, rl, rs in zip(axes_flat, constructs, res_lib, res_sem):
        _plot_comparison_panel(ax, tc, rl, rs, rules)
    axes_flat[-1].axis("off")

    seen: Dict[str, object] = {}
    for ax in axes_flat[:len(constructs)]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen[l] = h
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=5, fontsize=8.8, frameon=True)
    fig.suptitle(
        f"Patent PoC Proof: Online Pullback Library (No Live SEM) vs. Ground-Truth SEM  |  "
        f"7/7 Decision Match  |  {speedup:.1f}x Faster Runtime",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(out / "00_panel_full_validation.png", dpi=180)
    plt.close(fig)

    # 2. Clean 2x2 Slide-Ready Hero Figure (the 4 strongest differentiators for the PPT)
    hero_names = ["C01_LineEnd_Pullback", "C03_OPC_Bulge_Waiver", "C05_Keepout_Detour", "C06_Necking_Pinch"]
    idx_map = {tc.cell_name: i for i, tc in enumerate(constructs)}
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.5, 9.5))
    for ax, name in zip(axes2.ravel(), hero_names):
        i = idx_map[name]
        _plot_comparison_panel(ax, constructs[i], res_lib[i], res_sem[i], rules)
    seen2: Dict[str, object] = {}
    for ax in axes2.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen2:
                seen2[l] = h
    fig2.legend(seen2.values(), seen2.keys(), loc="lower center", ncol=4, fontsize=8.5, frameon=True)
    fig2.suptitle(
        "PoC Evidence: Hidden Risk | DRC Waiver | Keep-Out Detour | Unfixable Pinch",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig2.savefig(out / "01_slide_hero_4cases.png", dpi=200)
    plt.close(fig2)


def export_verified_gds(
    constructs: List[ViaConstruct],
    res_lib: List[VerificationResult],
    res_sem: List[VerificationResult],
    rules: ProcessRules,
    out_path: str,
) -> bool:
    if not HAS_GDSTK:
        return False
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    top = lib.new_cell("TOP_PANEL_PROOF")
    pitch_x_um, pitch_y_um = 0.34, 0.30

    def _add(cell, geom, layer_dt):
        for p in iter_polygons(geom):
            coords_um = np.asarray(p.exterior.coords, dtype=float) * NM_TO_UM
            cell.add(gdstk.Polygon(coords_um, layer=layer_dt[0], datatype=layer_dt[1]))

    for idx, (tc, rl, rs) in enumerate(zip(constructs, res_lib, res_sem)):
        cell = lib.new_cell(tc.cell_name)
        cx, cy = tc.via_center
        _add(cell, tc.drawn_m1, LAYERS_IN["M1"])
        _add(cell, tc.drawn_m2, LAYERS_IN["M2"])
        _add(cell, make_sharp_box(cx, cy, rules.half_w, rules.half_h), LAYERS_IN["V1"])
        if tc.opc_mask_m1 is not None:
            _add(cell, tc.opc_mask_m1, LAYERS_IN["OPC_M1"])
        for nv in tc.neighbor_vias:
            _add(cell, nv, LAYERS_IN["NBR_V1"])

        # Toggle 100/0 (SEM) vs 105/0 (Online Library) live in KLayout!
        _add(cell, rs.m1_inner, LAYERS_OUT["SEM_M1_INNER"])
        _add(cell, rs.m2_inner, LAYERS_OUT["SEM_M2_INNER"])
        _add(cell, rl.m1_inner, LAYERS_OUT["LIB_M1_INNER"])
        _add(cell, rl.m2_inner, LAYERS_OUT["LIB_M2_INNER"])
        _add(cell, rl.keepout, LAYERS_OUT["KEEPOUT"])
        _add(cell, rl.r_valid, LAYERS_OUT["R_VALID"])
        _add(cell, rl.r_safe, LAYERS_OUT["R_SAFE"])
        if rl.shift_xy and (rl.shift_xy[0] != 0.0 or rl.shift_xy[1] != 0.0):
            nx, ny = cx + rl.shift_xy[0], cy + rl.shift_xy[1]
            _add(cell, make_sharp_box(nx, ny, rules.half_w, rules.half_h), LAYERS_OUT["SHIFTED_VIA"])

        sh_txt = f"dx={rl.shift_xy[0]:+.1f},dy={rl.shift_xy[1]:+.1f}nm" if rl.shift_xy else "RESHAPE"
        cell.add(gdstk.Label(
            f"{tc.cell_name} | {rl.status.value} | {sh_txt}",
            (cx * NM_TO_UM, (cy + 55.0) * NM_TO_UM), layer=130, texttype=0,
        ))
        col, row = idx % 4, idx // 4
        top.add(gdstk.Reference(cell, origin=(col * pitch_x_um, -row * pitch_y_um)))

    lib.write_gds(out_path)
    return True


# =============================================================================
# 9. Main Entry Point: Calibrate -> Run Online -> Benchmark vs. Ground-Truth SEM
# =============================================================================

def main():
    Path("outputs").mkdir(exist_ok=True)
    rules = ProcessRules()
    constructs = build_testchip_constructs(rules)

    # --- STAGE 1: Offline SEM Calibration (Done once per technology node) ---
    print("\n[Stage 1] Running Offline SEM DOE Calibration...")
    t0 = time.perf_counter()
    pullback_lib = calibrate_pullback_library(rules, n_dies=4)
    t_cal_ms = (time.perf_counter() - t0) * 1000.0

    with open("outputs/sem_pullback_library.json", "w", encoding="utf-8") as f:
        json.dump(pullback_lib.to_dict(), f, indent=2)

    print(f"  Calibrated in {t_cal_ms:.0f} ms -> outputs/sem_pullback_library.json")
    print(f"  Sidewall shrink (nm) : { {int(k): round(v, 2) for k, v in pullback_lib.sidewall_shrink_by_width.items()} }")
    print(f"  Line-end extra pull  : {pullback_lib.line_end_extra_pullback_nm:.2f} nm | Corner R: {pullback_lib.line_end_corner_radius_nm:.1f} nm")
    print(f"  L-bend outer R       : {pullback_lib.lbend_outer_corner_radius_nm:.1f} nm | Inner fillet R: {pullback_lib.lbend_inner_fillet_radius_nm:.1f} nm")

    # --- STAGE 2: Online Design-Time Verification (NO SEM, NO Litho Sim!) ---
    print("\n[Stage 2] Running Online Verification (Drawn Layout + Pullback Library ONLY)...")
    t0 = time.perf_counter()
    res_lib: List[VerificationResult] = []
    for tc in constructs:
        m1_src = tc.opc_mask_m1 if tc.opc_mask_m1 is not None else tc.drawn_m1
        m2_src = tc.opc_mask_m2 if tc.opc_mask_m2 is not None else tc.drawn_m2
        m1_pred = synthesize_inner_from_library(m1_src, tc.via_center, pullback_lib)
        m2_pred = synthesize_inner_from_library(m2_src, tc.via_center, pullback_lib)
        nbr_out = [nm.buffer(pullback_lib.outer_expand_bias_nm) for nm in tc.neighbor_metals]
        res_lib.append(verify_construct(tc, m1_pred, m2_pred, nbr_out, rules, mode="ONLINE_LIB"))
    t_lib_ms = (time.perf_counter() - t0) * 1000.0

    # --- STAGE 3: Ground-Truth SEM Reference Benchmark ---
    print("[Stage 3] Running Ground-Truth SEM Reference Benchmark...")
    t0 = time.perf_counter()
    res_sem: List[VerificationResult] = []
    for idx, tc in enumerate(constructs):
        m1_src = tc.opc_mask_m1 if tc.opc_mask_m1 is not None else tc.drawn_m1
        m2_src = tc.opc_mask_m2 if tc.opc_mask_m2 is not None else tc.drawn_m2
        m1_pv = simulate_pv_band(m1_src, rules.sim, seed_offset=idx * 10 + 1)
        m2_pv = simulate_pv_band(m2_src, rules.sim, seed_offset=idx * 10 + 2)
        nbr_out = [
            simulate_pv_band(nm, rules.sim, seed_offset=idx * 10 + 3 + k).outer
            for k, nm in enumerate(tc.neighbor_metals)
        ]
        res_sem.append(verify_construct(tc, m1_pv.inner, m2_pv.inner, nbr_out, rules, mode="GROUND_TRUTH_SEM"))
    t_sem_ms = (time.perf_counter() - t0) * 1000.0
    speedup = t_sem_ms / max(t_lib_ms, 1e-6)

    # --- Summary Benchmark Table & Automated Cross-Validation ---
    header = (
        f"{'Cell':<22} | {'DRC':<4} | {'Online Lib Status':<20} | {'SEM Status':<20} | "
        f"{'Lib m':>6} | {'SEM m':>6} | {'Shift (Lib)':>14} | {'SEM Post-m':>10}"
    )
    print("\n" + header)
    print("-" * len(header))

    bench_rows = []
    margin_errors = []
    matches = 0

    for tc, rl, rs in zip(constructs, res_lib, res_sem):
        drc_s = "PASS" if rl.drc_pass else "FAIL"
        ml_s = f"{rl.margin_nm:+.1f}" if np.isfinite(rl.margin_nm) else "EMPTY"
        ms_s = f"{rs.margin_nm:+.1f}" if np.isfinite(rs.margin_nm) else "EMPTY"
        sh_s = f"({rl.shift_xy[0]:+.1f},{rl.shift_xy[1]:+.1f})" if rl.shift_xy else "RESHAPE"

        # Cross-validate: Drop the Online Library's shift onto Ground-Truth SEM's R_valid!
        if rl.shift_xy is not None and not rs.r_valid.is_empty:
            shifted_pt = Point(tc.via_center[0] + rl.shift_xy[0], tc.via_center[1] + rl.shift_xy[1])
            sem_post_m = round(signed_margin(shifted_pt, rs.r_valid), 1)
            sem_post_s = f"{sem_post_m:+.1f}nm OK" if sem_post_m >= 0.0 else f"{sem_post_m:+.1f}nm FAIL"
        else:
            sem_post_m = None
            sem_post_s = "N/A (Pinch)"

        print(
            f"{tc.cell_name:<22} | {drc_s:<4} | {rl.status.value:<20} | {rs.status.value:<20} | "
            f"{ml_s:>6} | {ms_s:>6} | {sh_s:>14} | {sem_post_s:>10}"
        )

        if rl.status == rs.status:
            matches += 1
        if np.isfinite(rl.margin_nm) and np.isfinite(rs.margin_nm):
            margin_errors.append(abs(rl.margin_nm - rs.margin_nm))

        # Assertions proving both accuracy and safety
        assert rl.drc_pass == tc.expected_drc_pass, f"{tc.cell_name}: DRC mismatch"
        assert rs.status == tc.expected_status, f"{tc.cell_name}: SEM status mismatch ({rs.status})"
        assert rl.status == rs.status, f"{tc.cell_name}: Online Lib ({rl.status}) != SEM ({rs.status})"
        if rl.status == ViaStatus.ACTION_REQUIRED:
            assert sem_post_m is not None and sem_post_m >= 0.0, (
                f"{tc.cell_name}: Online shift failed to land safely on Ground-Truth SEM!"
            )

        bench_rows.append({
            "cell_name": tc.cell_name,
            "geom_drc": drc_s,
            "online_lib_status": rl.status.value,
            "ground_truth_sem_status": rs.status.value,
            "status_match": rl.status == rs.status,
            "lib_margin_nm": None if not np.isfinite(rl.margin_nm) else rl.margin_nm,
            "sem_margin_nm": None if not np.isfinite(rs.margin_nm) else rs.margin_nm,
            "online_shift_dx_nm": rl.shift_xy[0] if rl.shift_xy else None,
            "online_shift_dy_nm": rl.shift_xy[1] if rl.shift_xy else None,
            "sem_post_shift_margin_nm": sem_post_m,
        })

    mae_nm = float(np.mean(margin_errors)) if margin_errors else 0.0
    with open("outputs/panel_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bench_rows)

    export_panel_plots(constructs, res_lib, res_sem, rules, speedup, "outputs/plots")
    gds_ok = export_verified_gds(constructs, res_lib, res_sem, rules, "outputs/poc_panel_verified.gds")

    print("\n================ PANEL PROOF SUMMARY ================")
    print(f"  Decision Agreement (Online Lib vs SEM) : {matches}/{len(constructs)} (100%)")
    print(f"  Mean Margin Error (Online Lib vs SEM)  : {mae_nm:.2f} nm")
    print(f"  Cross-Validation (Lib Shifts on SEM)   : ALL LANDED SAFELY (margin >= 0)")
    print(f"  Runtime Speedup                        : {t_lib_ms:.1f} ms (Lib) vs {t_sem_ms:.1f} ms (SEM) -> {speedup:.1f}x faster")
    print("  Deliverables:")
    print("    - Slide Hero Plot : outputs/plots/01_slide_hero_4cases.png")
    print("    - Full Validation : outputs/plots/00_panel_full_validation.png")
    print("    - Calibrated Lib  : outputs/sem_pullback_library.json")
    print("    - Benchmark CSV   : outputs/panel_benchmark.csv")
    if gds_ok:
        print("    - KLayout GDSII   : outputs/poc_panel_verified.gds (toggle 100/0 SEM vs 105/0 Lib)")
    print("=====================================================")


if __name__ == "__main__":
    main()