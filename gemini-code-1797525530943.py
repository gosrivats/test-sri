"""
Single-File Contour-Aware Dual-Layer Via Landing Verification PoC
-----------------------------------------------------------------
Features:
  - Sharp-cornered vias throughout (no circular via approximations)
  - 2D Optical PSF blur + PV-band (inner / nominal / outer) + Etch bias + LER
  - Automated drawn vs. printed inner metal-width measurement (cross-section rays)
  - Dual-layer M1/M2 erosion + neighbor via/metal keep-out subtraction
  - Bi-directional status: hidden risks (DRC PASS -> shift/reshape) AND
    waiver/relaxation candidates (DRC FAIL -> healthy physical margin)
  - Exports: KLayout GDSII (if gdstk installed), CSV/JSON reports, & PNG plots

All spatial units are in nanometers (nm).
"""

import csv
import json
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
from shapely.ops import nearest_points, polylabel, unary_union
from skimage.draw import polygon as sk_polygon
from skimage.measure import find_contours

try:
    import gdstk
    HAS_GDSTK = True
except ImportError:
    HAS_GDSTK = False


# =============================================================================
# 1. Configuration & Data Models (Edit parameters here)
# =============================================================================

NM_TO_UM = 1e-3
UM_TO_NM = 1e3

LAYERS_IN = {
    "M1": (10, 0), "V1": (11, 0), "M2": (12, 0),
    "OPC_M1": (15, 0), "OPC_M2": (16, 0),
    "NBR_V1": (20, 0), "NBR_M1": (21, 0),
}

LAYERS_OUT = {
    "M1_INNER": (100, 0), "M1_NOM": (100, 1), "M1_OUTER": (100, 2),
    "M2_INNER": (102, 0), "M2_NOM": (102, 1), "M2_OUTER": (102, 2),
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
    sigma_nom_nm: float = 14.0         # Best-focus PSF blur
    sigma_inner_nm: float = 20.0       # Defocus PSF blur (drives pullback & rounding)
    sigma_outer_nm: float = 14.0       # Over-dose PSF blur
    thresh_nom: float = 0.50
    thresh_inner: float = 0.58         # Worst-case shrink (under-dose + defocus)
    thresh_outer: float = 0.42         # Worst-case expand (over-dose)
    etch_bias_nm: float = -1.0         # Post-etch CD shrink per edge
    ler_sigma_nm: float = 0.5          # Line-Edge Roughness 1-sigma (nm)
    ler_corr_len_nm: float = 14.0      # LER spatial correlation length (nm)
    random_seed: int = 42


@dataclass
class ProcessRules:
    via_w: float = 32.0                # Sharp via width (nm)
    via_h: float = 32.0                # Sharp via height (nm)
    overlay_x: float = 4.0             # X overlay budget (nm)
    overlay_y: float = 4.0             # Y overlay budget (nm)
    drc_enclosure: float = 8.0         # Conventional geometric DRC min enclosure (nm)
    min_via_space: float = 36.0        # Edge-to-edge min via-to-via spacing (nm)
    min_metal_space: float = 18.0      # Edge-to-edge min via-to-neighbor-metal space (nm)
    warn_margin: float = 5.0           # Safety buffer inside R_valid (nm)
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
    inner: Polygon | MultiPolygon      # Worst-case shrink (landing check)
    nominal: Polygon | MultiPolygon    # Nominal wafer print
    outer: Polygon | MultiPolygon      # Worst-case expand (neighbor clearance check)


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
    description: str
    drc_pass: bool
    drc_reason: str
    status: ViaStatus
    drawn_m1_width_nm: float
    inner_m1_width_nm: float
    margin_nm: float
    inner_overlap_m1_pct: float
    inner_overlap_m2_pct: float
    shift_xy: Optional[Tuple[float, float]]
    post_shift_margin_nm: Optional[float]
    m1_pv: PVBandContours
    m2_pv: PVBandContours
    neighbor_m1_pv: List[PVBandContours]
    keepout: Polygon | MultiPolygon
    r_valid: Polygon | MultiPolygon
    r_safe: Polygon | MultiPolygon


# =============================================================================
# 2. Geometry & Metal-Width Measurement Helpers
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
    """Return length of the cross-section segment of `geom` closest to `ref_pt`."""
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
    """
    Measure local metal width at `center` by casting orthogonal X and Y rays.
    The shorter cross-section span is the local track width.
    """
    cx, cy = center
    pt = Point(cx, cy)
    wx = _ray_span(geom, LineString([(cx - ray_half, cy), (cx + ray_half, cy)]), pt)
    wy = _ray_span(geom, LineString([(cx, cy - ray_half), (cx, cy + ray_half)]), pt)
    positive = [w for w in (wx, wy) if w > 0.0]
    return round(min(positive), 1) if positive else 0.0


def _sweep_boundary_by_box(geom, hx: float, hy: float):
    """Slide a sharp (2*hx x 2*hy) box along every boundary edge of `geom`."""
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
    """Exact center locus where a sharp (2*hx x 2*hy) box fits 100% inside `contour`."""
    if contour.is_empty:
        return Polygon()
    eroded = contour.difference(_sweep_boundary_by_box(contour, hx, hy))
    return eroded if (not eroded.is_empty and eroded.area > 1e-6) else Polygon()


def dilate_by_sharp_box(shape, hx: float, hy: float):
    """Expand `shape` outward by a sharp (2*hx x 2*hy) box."""
    if shape.is_empty:
        return Polygon()
    return unary_union([shape, _sweep_boundary_by_box(shape, hx, hy)])


# =============================================================================
# 3. Realistic 2D Optical PSF + PV-Band + Etch/LER Contour Simulator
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


def _extract_contour_poly(
    aerial_img: np.ndarray,
    threshold: float,
    xmin: float,
    ymin: float,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> Polygon | MultiPolygon:
    polys = []
    res = cfg.grid_res_nm
    for loop in find_contours(aerial_img, level=threshold):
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
    """2D Optical PSF blur -> Marching-Squares PV-band contours + etch bias + LER."""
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
# 4. Baseline DRC & Dual-Layer Sharp-Via Verification Engine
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
    m1_pv: PVBandContours,
    m2_pv: PVBandContours,
    nbr_m1_pvs: List[PVBandContours],
    rules: ProcessRules,
) -> VerificationResult:
    p0 = Point(tc.via_center)
    drc_pass, drc_reason = run_geometric_drc(tc, rules)

    drawn_w = measure_local_metal_width(tc.drawn_m1, tc.via_center)
    inner_w = measure_local_metal_width(m1_pv.inner, tc.via_center)

    via_box = make_sharp_box(tc.via_center[0], tc.via_center[1], rules.half_w, rules.half_h)
    in_ov_m1 = 100.0 * m1_pv.inner.intersection(via_box).area / via_box.area
    in_ov_m2 = 100.0 * m2_pv.inner.intersection(via_box).area / via_box.area

    # Step 1: Dual-layer valid placement region (erode both inner contours by sharp eff via)
    r_m1 = erode_by_sharp_box(m1_pv.inner, rules.eff_half_w, rules.eff_half_h)
    r_m2 = erode_by_sharp_box(m2_pv.inner, rules.eff_half_w, rules.eff_half_h)
    r_both = r_m1.intersection(r_m2) if (not r_m1.is_empty and not r_m2.is_empty) else Polygon()

    # Step 2: Subtract neighbor via & outer-contour neighbor metal keep-out zones
    forbidden = []
    for nv in tc.neighbor_vias:
        forbidden.append(dilate_by_sharp_box(nv, rules.half_w, rules.half_h).buffer(rules.min_via_space))
    for nm_pv in nbr_m1_pvs:
        forbidden.append(
            dilate_by_sharp_box(nm_pv.outer, rules.eff_half_w, rules.eff_half_h).buffer(rules.min_metal_space)
        )

    keepout = unary_union(forbidden) if forbidden else Polygon()
    r_valid = r_both.difference(keepout) if (not r_both.is_empty and not keepout.is_empty) else r_both
    if r_valid.is_empty or r_valid.area < 1e-6:
        r_valid = Polygon()

    # Step 3: Score margin, classify, & compute corrective shift
    if r_valid.is_empty:
        return VerificationResult(
            cell_name=tc.cell_name, description=tc.description,
            drc_pass=drc_pass, drc_reason=drc_reason,
            status=ViaStatus.NO_VALID_PLACEMENT,
            drawn_m1_width_nm=drawn_w, inner_m1_width_nm=inner_w,
            margin_nm=float("-inf"),
            inner_overlap_m1_pct=round(in_ov_m1, 1), inner_overlap_m2_pct=round(in_ov_m2, 1),
            shift_xy=None, post_shift_margin_nm=None,
            m1_pv=m1_pv, m2_pv=m2_pv, neighbor_m1_pv=nbr_m1_pvs,
            keepout=keepout, r_valid=r_valid, r_safe=Polygon(),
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
        cell_name=tc.cell_name, description=tc.description,
        drc_pass=drc_pass, drc_reason=drc_reason, status=status,
        drawn_m1_width_nm=drawn_w, inner_m1_width_nm=inner_w,
        margin_nm=round(margin, 1),
        inner_overlap_m1_pct=round(in_ov_m1, 1), inner_overlap_m2_pct=round(in_ov_m2, 1),
        shift_xy=shift_xy, post_shift_margin_nm=round(post_margin, 1),
        m1_pv=m1_pv, m2_pv=m2_pv, neighbor_m1_pv=nbr_m1_pvs,
        keepout=keepout, r_valid=r_valid, r_safe=r_safe,
    )


# =============================================================================
# 5. Foundry Testchip Suite (7 Realistic Constructs)
# =============================================================================

def build_testchip_constructs(rules: ProcessRules) -> List[ViaConstruct]:
    return [
        # C01: Standard 64nm M1 line-end; DRC PASS (9nm enc), defocus pullback clips sharp corner
        ViaConstruct(
            cell_name="C01_LineEnd_Pullback",
            description="DRC PASS (9nm enc), defocus line-end pullback clips sharp via corner",
            via_center=(25.0, 0.0),
            drawn_m1=box(0, -32, 160, 32),
            drawn_m2=box(-20, -80, 120, 80),
            expected_drc_pass=True,
            expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        # C02: 90-degree L-bend; outer corner rounds inward while inner elbow fillets outward
        ViaConstruct(
            cell_name="C02_LBend_Corner",
            description="90-deg L-bend: outer corner rounds inward -> diagonal inward shift",
            via_center=(25.0, 25.0),
            drawn_m1=unary_union([box(0, 0, 160, 64), box(0, 0, 64, 160)]),
            drawn_m2=box(-20, -20, 140, 140),
            expected_drc_pass=True,
            expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        # C03: 44nm drawn M1 fails 8nm DRC (6nm enc), but 72nm OPC landing bulge prints safe
        ViaConstruct(
            cell_name="C03_OPC_Bulge_Waiver",
            description="DRC FAIL (44nm drawn = 6nm enc), OPC pad holds healthy physical margin",
            via_center=(80.0, 0.0),
            drawn_m1=box(0, -22, 160, 22),
            opc_mask_m1=unary_union([box(0, -22, 160, 22), box(35, -36, 125, 36)]),
            drawn_m2=box(30, -80, 130, 80),
            expected_drc_pass=False,
            expected_status=ViaStatus.RELAXATION_CANDIDATE,
        ),
        # C04: Wide M1 bus is safe, orthogonal 64nm M2 stub pulls back -> dual-layer catch
        ViaConstruct(
            cell_name="C04_DualLayer_TStub",
            description="M1 bus is safe, orthogonal M2 stub pulls back -> caught by dual-layer AND",
            via_center=(0.0, 25.0),
            drawn_m1=box(-50, -10, 150, 82),
            drawn_m2=box(-32, 0, 32, 160),
            expected_drc_pass=True,
            expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        # C05: Pullback wants +X move, but sharp neighbor via forces angled (+X,+Y) detour
        ViaConstruct(
            cell_name="C05_Keepout_Detour",
            description="M1 pullback wants +X move, neighbor via forces angled (+X,+Y) detour",
            via_center=(25.0, 0.0),
            drawn_m1=unary_union([box(0, -32, 180, 32), box(24, -32, 180, 100)]),
            drawn_m2=box(-10, -60, 180, 120),
            neighbor_vias=[make_sharp_box(96.0, -24.0, rules.half_w, rules.half_h)],
            expected_drc_pass=True,
            expected_status=ViaStatus.ACTION_REQUIRED,
        ),
        # C06: Exact min-DRC width (48nm = 32 + 2*8) necks to ~36nm (< 40nm eff via) -> empty R_valid
        ViaConstruct(
            cell_name="C06_Necking_Pinch",
            description="Min-DRC width (48nm) necks to ~36nm (< 40nm eff via) -> reshape needed",
            via_center=(70.0, 0.0),
            drawn_m1=box(0, -24, 140, 24),
            drawn_m2=box(20, -70, 120, 70),
            expected_drc_pass=True,
            expected_status=ViaStatus.NO_VALID_PLACEMENT,
        ),
        # C07: Borderline low-margin warning (~+2nm inside R_valid, below 5nm buffer)
        ViaConstruct(
            cell_name="C07_Low_Margin_Warn",
            description="Landed inside R_valid (~+2nm), below 5nm warn buffer -> soft nudge",
            via_center=(42.5, 0.0),
            drawn_m1=box(0, -32, 160, 32),
            drawn_m2=box(-20, -80, 120, 80),
            expected_drc_pass=True,
            expected_status=ViaStatus.LOW_MARGIN,
        ),
    ]


# =============================================================================
# 6. Exporters: KLayout GDSII, CSV/JSON Reports, & Slide-Ready PNG Plots
# =============================================================================

STATUS_COLORS = {
    ViaStatus.SAFE: "#2e7d32",
    ViaStatus.RELAXATION_CANDIDATE: "#1565c0",
    ViaStatus.LOW_MARGIN: "#ef6c00",
    ViaStatus.ACTION_REQUIRED: "#c62828",
    ViaStatus.NO_VALID_PLACEMENT: "#6a1b9a",
}


def export_verified_gds(
    constructs: List[ViaConstruct],
    results: List[VerificationResult],
    rules: ProcessRules,
    out_path: str,
) -> bool:
    if not HAS_GDSTK:
        return False

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    top = lib.new_cell("TOP_VERIFIED_TESTCHIP")
    pitch_x_um, pitch_y_um = 0.34, 0.30

    def _add(cell, geom, layer_dt):
        for p in iter_polygons(geom):
            coords_um = np.asarray(p.exterior.coords, dtype=float) * NM_TO_UM
            cell.add(gdstk.Polygon(coords_um, layer=layer_dt[0], datatype=layer_dt[1]))

    for idx, (tc, r) in enumerate(zip(constructs, results)):
        cell = lib.new_cell(tc.cell_name)
        cx, cy = tc.via_center

        _add(cell, tc.drawn_m1, LAYERS_IN["M1"])
        _add(cell, tc.drawn_m2, LAYERS_IN["M2"])
        _add(cell, make_sharp_box(cx, cy, rules.half_w, rules.half_h), LAYERS_IN["V1"])
        if tc.opc_mask_m1 is not None:
            _add(cell, tc.opc_mask_m1, LAYERS_IN["OPC_M1"])
        for nv in tc.neighbor_vias:
            _add(cell, nv, LAYERS_IN["NBR_V1"])
        for nm in tc.neighbor_metals:
            _add(cell, nm, LAYERS_IN["NBR_M1"])

        _add(cell, r.m1_pv.inner, LAYERS_OUT["M1_INNER"])
        _add(cell, r.m1_pv.nominal, LAYERS_OUT["M1_NOM"])
        _add(cell, r.m1_pv.outer, LAYERS_OUT["M1_OUTER"])
        _add(cell, r.m2_pv.inner, LAYERS_OUT["M2_INNER"])
        _add(cell, r.m2_pv.nominal, LAYERS_OUT["M2_NOM"])
        _add(cell, r.m2_pv.outer, LAYERS_OUT["M2_OUTER"])

        _add(cell, r.keepout, LAYERS_OUT["KEEPOUT"])
        _add(cell, r.r_valid, LAYERS_OUT["R_VALID"])
        _add(cell, r.r_safe, LAYERS_OUT["R_SAFE"])

        if r.shift_xy and (r.shift_xy[0] != 0.0 or r.shift_xy[1] != 0.0):
            nx, ny = cx + r.shift_xy[0], cy + r.shift_xy[1]
            _add(cell, make_sharp_box(nx, ny, rules.half_w, rules.half_h), LAYERS_OUT["SHIFTED_VIA"])

        sh_txt = f"dx={r.shift_xy[0]:+.1f},dy={r.shift_xy[1]:+.1f}nm" if r.shift_xy else "RESHAPE"
        label = f"{r.cell_name} | {r.status.value} | m={r.margin_nm}nm | {sh_txt}"
        cell.add(gdstk.Label(label, (cx * NM_TO_UM, (cy + 55.0) * NM_TO_UM), layer=130, texttype=0))

        col, row = idx % 4, idx // 4
        top.add(gdstk.Reference(cell, origin=(col * pitch_x_um, -row * pitch_y_um)))

    lib.write_gds(out_path)
    return True


def export_reports(results: List[VerificationResult], csv_path: str, json_path: str):
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append({
            "cell_name": r.cell_name,
            "geom_drc": "PASS" if r.drc_pass else f"FAIL ({r.drc_reason})",
            "status": r.status.value,
            "drawn_m1_w_nm": r.drawn_m1_width_nm,
            "inner_m1_w_nm": r.inner_m1_width_nm,
            "margin_nm": None if not np.isfinite(r.margin_nm) else r.margin_nm,
            "inner_ov_m1_pct": r.inner_overlap_m1_pct,
            "inner_ov_m2_pct": r.inner_overlap_m2_pct,
            "shift_dx_nm": r.shift_xy[0] if r.shift_xy else None,
            "shift_dy_nm": r.shift_xy[1] if r.shift_xy else None,
            "post_shift_margin_nm": r.post_shift_margin_nm,
            "description": r.description,
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def _draw_poly(ax, geom, fc="none", ec="black", alpha=0.35, lw=1.2, ls="-", label=None):
    first = True
    for p in iter_polygons(geom):
        ax.add_patch(MplPolygon(
            list(p.exterior.coords), closed=True,
            facecolor=fc, edgecolor=ec, alpha=alpha, linewidth=lw, linestyle=ls,
            label=label if first else None,
        ))
        first = False


def _plot_panel(ax, tc: ViaConstruct, r: VerificationResult, rules: ProcessRules):
    _draw_poly(ax, tc.drawn_m1, "#90caf9", "#1565c0", alpha=0.10, lw=1.0, ls="--", label="Drawn M1")
    _draw_poly(ax, tc.drawn_m2, "#ffe082", "#f57f17", alpha=0.08, lw=1.0, ls=":", label="Drawn M2")

    _draw_poly(ax, r.m1_pv.outer, "#64b5f6", "#1e88e5", alpha=0.14, lw=0.8, ls=":", label="M1 PV-Band (Outer)")
    _draw_poly(ax, r.m1_pv.inner, "#1976d2", "#0d47a1", alpha=0.28, lw=1.5, label="M1 Inner Contour")
    _draw_poly(ax, r.m2_pv.outer, "#ffcc80", "#fb8c00", alpha=0.10, lw=0.8, ls=":")
    _draw_poly(ax, r.m2_pv.inner, "#ffa726", "#e65100", alpha=0.16, lw=1.2, label="M2 Inner Contour")

    for nv in tc.neighbor_vias:
        _draw_poly(ax, nv, "#424242", "black", alpha=0.75, lw=1.2, label="Neighbor Via")
    if not r.keepout.is_empty:
        _draw_poly(ax, r.keepout, "#ef5350", "#b71c1c", alpha=0.16, lw=1.0, ls="--", label="Keep-out Zone")

    if not r.r_valid.is_empty:
        _draw_poly(ax, r.r_valid, "#66bb6a", "#1b5e20", alpha=0.45, lw=1.5, label="R_valid (Centers)")
    if not r.r_safe.is_empty:
        _draw_poly(ax, r.r_safe, "#2e7d32", "#1b5e20", alpha=0.32, lw=1.0, ls=":", label="Safe Core")

    cx, cy = tc.via_center
    _draw_poly(ax, make_sharp_box(cx, cy, rules.half_w, rules.half_h), "none", "#d32f2f", alpha=1.0, lw=2.0, label="Drawn Via")
    ax.plot(cx, cy, "ro", markersize=4.5)

    if r.shift_xy and (r.shift_xy[0] != 0.0 or r.shift_xy[1] != 0.0):
        dx, dy = r.shift_xy
        nx, ny = cx + dx, cy + dy
        _draw_poly(ax, make_sharp_box(nx, ny, rules.half_w, rules.half_h), "none", "#1b5e20", alpha=1.0, lw=2.0, ls="--", label="Shifted Via")
        ax.annotate("", xy=(nx, ny), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=2.2))
        ax.plot(nx, ny, "go", markersize=4.5)

    drc_str = "PASS" if r.drc_pass else "FAIL"
    m_str = f"{r.margin_nm:+.1f}nm" if np.isfinite(r.margin_nm) else "EMPTY"
    sh_str = f"({r.shift_xy[0]:+.1f}, {r.shift_xy[1]:+.1f})" if r.shift_xy else "RESHAPE"
    ax.set_title(
        f"{tc.cell_name}\nDRC:{drc_str} | {r.status.value}\n"
        f"M1 W:{r.drawn_m1_width_nm:.0f}->{r.inner_m1_width_nm:.0f}nm | m:{m_str} | Shift:{sh_str}",
        fontsize=8.8, fontweight="bold", color=STATUS_COLORS[r.status],
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.set_xlabel("X (nm)", fontsize=8)
    ax.set_ylabel("Y (nm)", fontsize=8)


def export_plots(
    constructs: List[ViaConstruct],
    results: List[VerificationResult],
    rules: ProcessRules,
    plots_dir: str,
):
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)

    for tc, r in zip(constructs, results):
        fig, ax = plt.subplots(figsize=(6.8, 5.8))
        _plot_panel(ax, tc, r, rules)
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
        plt.tight_layout()
        fig.savefig(out / f"{tc.cell_name}.png", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(21, 10))
    axes_flat = axes.ravel()
    for ax, tc, r in zip(axes_flat, constructs, results):
        _plot_panel(ax, tc, r, rules)
    for ax in axes_flat[len(constructs):]:
        ax.axis("off")

    seen: Dict[str, object] = {}
    for ax in axes_flat[:len(constructs)]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen[l] = h
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=5, fontsize=9, frameon=True)
    fig.suptitle(
        f"Contour-Aware Dual-Layer Via Landing PoC  "
        f"(Sharp Via {rules.via_w:.0f}x{rules.via_h:.0f}nm | Overlay ±{rules.overlay_x:.0f}/±{rules.overlay_y:.0f}nm | "
        f"Defocus PSF σ={rules.sim.sigma_inner_nm:.0f}nm | LER={rules.sim.ler_sigma_nm:.1f}nm)",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(out / "00_overview_all_cases.png", dpi=180)
    plt.close(fig)


# =============================================================================
# 7. Main Entry Point
# =============================================================================

def main():
    rules = ProcessRules()
    constructs = build_testchip_constructs(rules)
    results: List[VerificationResult] = []

    for idx, tc in enumerate(constructs):
        m1_mask = tc.opc_mask_m1 if tc.opc_mask_m1 is not None else tc.drawn_m1
        m2_mask = tc.opc_mask_m2 if tc.opc_mask_m2 is not None else tc.drawn_m2

        m1_pv = simulate_pv_band(m1_mask, rules.sim, seed_offset=idx * 10 + 1)
        m2_pv = simulate_pv_band(m2_mask, rules.sim, seed_offset=idx * 10 + 2)
        nbr_pvs = [
            simulate_pv_band(nm, rules.sim, seed_offset=idx * 10 + 3 + k)
            for k, nm in enumerate(tc.neighbor_metals)
        ]
        results.append(verify_construct(tc, m1_pv, m2_pv, nbr_pvs, rules))

    header = (
        f"{'Cell':<23} | {'DRC':<4} | {'M1 W(dr->in)':>12} | {'Status':<20} | "
        f"{'Margin':>7} | {'Shift (dx, dy) nm':>17} | {'Post-m':>6}"
    )
    print("\n" + header)
    print("-" * len(header))

    for tc, r in zip(constructs, results):
        drc_s = "PASS" if r.drc_pass else "FAIL"
        w_s = f"{r.drawn_m1_width_nm:4.0f}->{r.inner_m1_width_nm:4.0f}nm"
        m_s = f"{r.margin_nm:+.1f}" if np.isfinite(r.margin_nm) else "EMPTY"
        sh_s = f"({r.shift_xy[0]:+.1f}, {r.shift_xy[1]:+.1f})" if r.shift_xy else "RESHAPE/REROUTE"
        pm_s = f"{r.post_shift_margin_nm:+.1f}" if r.post_shift_margin_nm is not None else "N/A"
        print(f"{r.cell_name:<23} | {drc_s:<4} | {w_s:>12} | {r.status.value:<20} | {m_s:>7} | {sh_s:>17} | {pm_s:>6}")

        if tc.expected_drc_pass is not None:
            assert r.drc_pass == tc.expected_drc_pass, f"{tc.cell_name}: DRC mismatch"
        if tc.expected_status is not None:
            assert r.status == tc.expected_status, f"{tc.cell_name}: got {r.status}, expected {tc.expected_status}"
        if r.status == ViaStatus.ACTION_REQUIRED:
            assert r.post_shift_margin_nm is not None and r.post_shift_margin_nm >= 0.0

    gds_ok = export_verified_gds(constructs, results, rules, "outputs/poc_testchip_verified.gds")
    export_reports(results, "outputs/poc_summary.csv", "outputs/poc_summary.json")
    export_plots(constructs, results, rules, "outputs/plots")

    print("\nAll 7 PoC assertions PASSED.")
    print("Outputs:")
    if gds_ok:
        print("  - KLayout GDSII : outputs/poc_testchip_verified.gds")
    else:
        print("  - KLayout GDSII : skipped (install `gdstk` to enable GDS export)")
    print("  - CSV / JSON    : outputs/poc_summary.csv, outputs/poc_summary.json")
    print("  - Slide Plots   : outputs/plots/00_overview_all_cases.png (+ per-cell PNGs)")


if __name__ == "__main__":
    main()