import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter, binary_erosion, distance_transform_edt, label

# --- Rules (1 pixel = 1 nm) ---
VIA_W = 32
OVL = 4
DRC_ENC = 8
WARN_MARGIN = 4
MIN_VIA_SPACE = 36
PSF_SIGMA, THRESH = 18.0, 0.60   # Optical blur proxy for inner contour

# --- Build one 2-D clip (560 x 340 nm) with 5 vias ---
H, W = 340, 560
m1_drawn = np.zeros((H, W), dtype=bool)
m1_opc   = np.zeros((H, W), dtype=bool)
m2_drawn = np.zeros((H, W), dtype=bool)

# M1 shapes: line-end track, narrow track + OPC pad, L-bend, min-DRC narrow track
m1_drawn[240:304, 30:245]  = True   # Track 1 (64 nm)
m1_drawn[118:162, 30:245]  = True   # Track 2 (44 nm -> fails 8 nm DRC)
m1_drawn[210:274, 300:520] = True   # Track 3 L-bend horizontal (64 nm)
m1_drawn[210:320, 300:364] = True   # Track 3 L-bend vertical (64 nm)
m1_drawn[96:144,  360:530] = True   # Track 4 (48 nm -> passes DRC, pinches under blur)

m1_opc[:] = m1_drawn
m1_opc[102:178, 155:245] = True     # OPC landing bulge on Track 2

# M2 vertical bus tracks
for x0, x1 in [(20, 100), (160, 240), (300, 385), (445, 520)]:
    m2_drawn[20:320, x0:x1] = True

vias = [
    ("V1_LineEnd", 54,  272),
    ("V2_Safe",    200, 272),
    ("V3_LBend",   324, 234),
    ("V4_Waiver",  200, 140),
    ("V5_Pinch",   482, 120),
]

# --- 1. Simulate inner contours for the whole 2-D clip ---
c_m1 = gaussian_filter(m1_opc.astype(float), sigma=PSF_SIGMA) >= THRESH
c_m2 = gaussian_filter(m2_drawn.astype(float), sigma=PSF_SIGMA) >= THRESH

# --- 2. Sharp-corner erosion (effective via = 32 + 2*4 = 40 nm) ---
eff = VIA_W + 2 * OVL + 1
via_box = np.ones((eff, eff), dtype=bool)
r_valid_all = binary_erosion(c_m1, structure=via_box) & binary_erosion(c_m2, structure=via_box)

# Connected-component IDs so a via never jumps to a different net
m1_net, _ = label(m1_drawn)
m2_net, _ = label(m2_drawn)

# --- 3. Check each via in the 2-D clip ---
d_drc = VIA_W // 2 + DRC_ENC
k_sp  = VIA_W + MIN_VIA_SPACE
results = []

print(f"{'Via':<12} {'DRC':<5} {'Status':<11} {'Margin':>8} {'Shift (dx, dy)'}")
print("-" * 55)

for name, vx, vy in vias:
    drc_ok = (
        m1_drawn[vy-d_drc:vy+d_drc, vx-d_drc:vx+d_drc].all()
        and m2_drawn[vy-d_drc:vy+d_drc, vx-d_drc:vx+d_drc].all()
    )

    # Restrict valid region to same M1/M2 nets and subtract neighbor via keep-outs
    rv = r_valid_all & (m1_net == m1_net[vy, vx]) & (m2_net == m2_net[vy, vx])
    for n2, nx, ny in vias:
        if n2 != name:
            rv[max(0, ny-k_sp):ny+k_sp+1, max(0, nx-k_sp):nx+k_sp+1] = False

    if not rv.any():
        status, margin, shift = "UNFIXABLE", None, None
    else:
        dist_in = distance_transform_edt(rv)
        dist_out = distance_transform_edt(~rv)
        margin = round(float(dist_in[vy, vx] if rv[vy, vx] else -dist_out[vy, vx]), 1)

        if margin >= WARN_MARGIN:
            status, shift = ("SAFE" if drc_ok else "WAIVER_OK"), (0, 0)
        else:
            status = "ACTION" if margin < 0 else "LOW_MARGIN"
            safe = dist_in >= WARN_MARGIN
            if safe.any():
                ys, xs = np.where(safe)
                k = np.argmin((xs - vx) ** 2 + (ys - vy) ** 2)
                shift = (int(xs[k] - vx), int(ys[k] - vy))
            else:
                ty, tx = np.unravel_index(np.argmax(dist_in), dist_in.shape)
                shift = (int(tx - vx), int(ty - vy))

    results.append((name, vx, vy, drc_ok, status, margin, shift))
    m_s = f"{margin:+.1f}nm" if margin is not None else "EMPTY"
    sh_s = str(shift) if shift is not None else "RESHAPE"
    print(f"{name:<12} {'PASS' if drc_ok else 'FAIL':<5} {status:<11} {m_s:>8} {sh_s}")

# --- 4. Plot the full 2-D clip ---
fig, ax = plt.subplots(figsize=(11, 6.5))
ax.contour(m1_drawn, levels=[0.5], colors="#555", linestyles="--", linewidths=1.0, origin="lower")
ax.contourf(c_m1, levels=[0.5, 1.5], colors=["#6baed6"], alpha=0.35, origin="lower")
ax.contour(c_m1, levels=[0.5], colors="#08519c", linewidths=1.4, origin="lower")
ax.contourf(c_m2, levels=[0.5, 1.5], colors=["#fdae6b"], alpha=0.18, origin="lower")
ax.contourf(r_valid_all, levels=[0.5, 1.5], colors=["#41ab5d"], alpha=0.45, origin="lower")

h = VIA_W / 2
for name, vx, vy, drc_ok, status, margin, shift in results:
    ax.add_patch(Rectangle((vx - h, vy - h), VIA_W, VIA_W, fill=False, ec="#cb181d", lw=1.8))
    ax.text(vx, vy + 22, f"{name}\n{status}", ha="center", fontsize=8, fontweight="bold")
    if shift and shift != (0, 0):
        nx, ny = vx + shift[0], vy + shift[1]
        ax.add_patch(Rectangle((nx - h, ny - h), VIA_W, VIA_W, fill=False, ec="#006d2c", lw=1.8, ls="--"))
        ax.annotate("", xy=(nx, ny), xytext=(vx, cy := vy), arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.8))

ax.set_aspect("equal")
ax.set_xlabel("X (nm)")
ax.set_ylabel("Y (nm)")
ax.set_title("2-D Clip: Drawn M1 (--), Printed Contour (Blue), Valid Centers (Green), Sharp Vias (Red -> Green)")
plt.tight_layout()
plt.savefig("via_2d_clip.png", dpi=160)