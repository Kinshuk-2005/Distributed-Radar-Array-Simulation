"""
╔══════════════════════════════════════════════════════════════╗
║   PHASED ARRAY RADAR SIMULATOR — WITH PATCH ELEMENT PATTERN  ║
║   Arbitrary 3D element placement | Dynamic beam steering     ║
║   Pattern Multiplication: AF(θ,φ) × E_elem(θ,φ)            ║
╚══════════════════════════════════════════════════════════════╝

DEPENDENCIES:
    pip install numpy matplotlib

ELEMENT PATTERN MODEL:
    Rectangular microstrip patch antenna (two-radiating-slot cavity model)
    All dimensions normalised to wavelength (lambda = 1)

    Patch lies in XY plane, boresight along +Z
      L = lambda/2 = 0.5  (resonant length, x-axis)
      W = lambda/2 = 0.5  (width, y-axis)
      Ground plane at Z=0 → no radiation for theta > 90°

    E_elem(θ,φ) = [(1+cosθ)/2]  · sinc[kW/2·sinθ·sinφ]  · cos[kL/2·sinθ·cosφ]
                  ──────────────   ───────────────────────   ─────────────────────
                  obliquity         slot aperture factor       two-slot AF
                  (smooths          (along width W)            (resonant in-phase)
                   horizon)

    Pattern multiplication (when enabled):
      E_total(θ,φ)  = E_elem(θ,φ) × [AF(θ,φ) / N]
      P_total(θ,φ)  = |E_total|²

CSV FORMAT (for file input):
    Header row required: x,y,z
    Example:   0,0,0
               0.5,0,0
"""

import csv
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, Button, RadioButtons
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from matplotlib.colors import Normalize
from matplotlib import cm

# ══════════════════════════════════════════════════════════════
#  PHYSICS CONSTANTS  (normalised: lambda = 1)
# ══════════════════════════════════════════════════════════════

LAMBDA    = 1.0
K         = 2.0 * np.pi / LAMBDA   # wavenumber

THETA_RES = 72    # default elevation grid points
PHI_RES   = 144   # default azimuth   grid points

# Resonant patch dimensions (lambda = 1)
PATCH_L   = 0.5   # resonant length along x-axis  (lambda/2)
PATCH_W   = 0.5   # width along y-axis             (lambda/2)


# ══════════════════════════════════════════════════════════════
#  PATCH ANTENNA ELEMENT PATTERN
# ══════════════════════════════════════════════════════════════

def patch_element_pattern(THETA, PHI, L=PATCH_L, W=PATCH_W):
    """
    Normalised far-field amplitude pattern of a resonant rectangular
    microstrip patch antenna using the two-radiating-slot cavity model.

    Reference: Balanis, "Antenna Theory: Analysis and Design", Ch.14

    Geometry
    --------
    • Patch lies in the XY plane.
    • Resonant length L along X  (separation between the two radiating slots).
    • Width W along Y            (aperture dimension of each slot).
    • Infinite PEC ground plane at Z = 0.
      → E_elem = 0 for theta > 90°  (ground plane blocks back radiation).

    Parameters
    ----------
    THETA, PHI : ndarray   Observation angles (radians). May be 1-D or 2-D.
    L          : float     Patch length  (default PATCH_L = 0.5 λ)
    W          : float     Patch width   (default PATCH_W = 0.5 λ)

    Physics terms
    -------------
    obliquity  = (1 + cosθ) / 2
        Polarisation / obliquity factor; smoothly rolls off toward the horizon
        and ensures continuity at θ = 0 and θ = 90°.

    sinc_W = sinc(kW/2 · sinθ · sinφ)
        Single-slot aperture pattern along the slot width W (y-direction).
        Produces broadening in the H-plane as W increases.

    cos_L  = cos(kL/2 · sinθ · cosφ)
        Two-slot array factor: the two radiating edges (at x = ±L/2) radiate
        in-phase at resonance, giving a cosine interference term.  Produces
        the characteristic E-plane null at the horizon along x (φ=0, θ=90°)
        because cos(π/2) = 0 for L = λ/2.

    Returns
    -------
    ndarray, shape == THETA.shape.  Amplitude, normalised so peak = 1.
    """
    k = 2.0 * np.pi   # k = 2π / λ, λ = 1

    # 1. Ground-plane mask: zero for lower hemisphere
    mask = np.where(THETA <= np.pi / 2 + 1e-9, 1.0, 0.0)

    # 2. Slot sinc factor (aperture width W, y-direction)
    u      = k * (W / 2.0) * np.sin(THETA) * np.sin(PHI)
    sinc_W = np.where(np.abs(u) < 1e-12, 1.0, np.sin(u) / u)

    # 3. Two-slot array factor (resonant in-phase, separation L, x-direction)
    v      = k * (L / 2.0) * np.sin(THETA) * np.cos(PHI)
    cos_L  = np.cos(v)

    # 4. Obliquity / polarisation factor
    obliq  = (1.0 + np.cos(THETA)) / 2.0

    # 5. Combined amplitude; multiply all four terms
    E = obliq * np.abs(sinc_W) * np.abs(cos_L) * mask

    # 6. Normalise so that peak = 1
    peak = E.max() if E.size > 0 else 1.0
    return E / peak if peak > 1e-12 else E


# ══════════════════════════════════════════════════════════════
#  ARRAY FACTOR  (vectorised, arbitrary 3-D positions)
# ══════════════════════════════════════════════════════════════

def steering_phases(positions: np.ndarray, theta_s: float, phi_s: float) -> np.ndarray:
    """
    Progressive phase applied to each element so that all contributions
    arrive in-phase at the steering direction (theta_s, phi_s).

    alpha_n = -k · (x_n·u_x + y_n·u_y + z_n·u_z)
    where (u_x, u_y, u_z) is the unit vector toward the steering direction.
    """
    ux = np.sin(theta_s) * np.cos(phi_s)
    uy = np.sin(theta_s) * np.sin(phi_s)
    uz = np.cos(theta_s)
    return -K * (positions[:, 0] * ux +
                 positions[:, 1] * uy +
                 positions[:, 2] * uz)


def array_factor(positions: np.ndarray,
                 THETA: np.ndarray, PHI: np.ndarray,
                 theta_s: float, phi_s: float) -> np.ndarray:
    """
    Vectorised array factor over a THETA / PHI grid (1-D or 2-D).

    AF(θ,φ) = Σ_n  exp[ j (k·r_n·r̂(θ,φ) + α_n) ]

    Returns complex ndarray, shape == THETA.shape.
    """
    alpha = steering_phases(positions, theta_s, phi_s)   # (N,)

    sx = np.sin(THETA) * np.cos(PHI)
    sy = np.sin(THETA) * np.sin(PHI)
    sz = np.cos(THETA)

    # Broadcast positions (N,) over the observation grid shape
    extra = sx.ndim
    sl    = (slice(None),) + (None,) * extra          # e.g. (:, None, None)

    phase = K * (positions[:, 0][sl] * sx +
                 positions[:, 1][sl] * sy +
                 positions[:, 2][sl] * sz) + alpha[sl]

    return np.sum(np.exp(1j * phase), axis=0)         # shape == THETA.shape


# ══════════════════════════════════════════════════════════════
#  COMBINED PATTERN  (AF × element pattern, optional)
# ══════════════════════════════════════════════════════════════

def compute_pattern(positions, theta_s_deg, phi_s_deg,
                    res_t=THETA_RES, res_p=PHI_RES,
                    apply_elem=False):
    """
    Compute the full 3-D radiation pattern on a (res_t × res_p) spherical grid.

    When apply_elem=True the array factor is multiplied by the patch element
    pattern before squaring to get power — this is the pattern multiplication
    theorem:  P_total(θ,φ) = |E_elem(θ,φ)|² · |AF(θ,φ)/N|²

    Returns X, Y, Z (Cartesian surface for plotting), pat (power), THETA, PHI.
    """
    ts    = np.radians(theta_s_deg)
    ps    = np.radians(phi_s_deg)
    theta = np.linspace(0, np.pi,      res_t)
    phi   = np.linspace(0, 2 * np.pi,  res_p)
    THETA, PHI = np.meshgrid(theta, phi)

    AF     = array_factor(positions, THETA, PHI, ts, ps)
    af_amp = np.abs(AF) / len(positions)     # normalised ∈ [0, 1]

    if apply_elem:
        elem    = patch_element_pattern(THETA, PHI)
        pattern = af_amp * elem              # pattern multiplication
    else:
        pattern = af_amp

    pat = pattern ** 2                       # power (for display)
    X   = pat * np.sin(THETA) * np.cos(PHI)
    Y   = pat * np.sin(THETA) * np.sin(PHI)
    Z   = pat * np.cos(THETA)
    return X, Y, Z, pat, THETA, PHI


# ══════════════════════════════════════════════════════════════
#  1-D PATTERN CUTS
# ══════════════════════════════════════════════════════════════

def azimuth_cut(positions, theta_s_deg, phi_s_deg,
                samples=360, apply_elem=False):
    """Azimuth cut: fix θ = θ_steer, sweep φ 0 → 360°."""
    ts  = np.radians(theta_s_deg)
    ps  = np.radians(phi_s_deg)
    phi = np.linspace(0, 2 * np.pi, samples)
    tht = np.full_like(phi, ts)
    AF  = array_factor(positions, tht, phi, ts, ps)
    amp = np.abs(AF) / len(positions)
    if apply_elem:
        amp = amp * patch_element_pattern(tht, phi)
    return np.degrees(phi), 20 * np.log10(amp + 1e-12)


def elevation_cut(positions, theta_s_deg, phi_s_deg,
                  samples=180, apply_elem=False):
    """Elevation cut: fix φ = φ_steer, sweep θ 0 → 180°."""
    ts  = np.radians(theta_s_deg)
    ps  = np.radians(phi_s_deg)
    tht = np.linspace(0, np.pi, samples)
    phi = np.full_like(tht, ps)
    AF  = array_factor(positions, tht, phi, ts, ps)
    amp = np.abs(AF) / len(positions)
    if apply_elem:
        amp = amp * patch_element_pattern(tht, phi)
    return np.degrees(tht), 20 * np.log10(amp + 1e-12)


def _elem_az_cut(theta_s_deg, samples=360):
    """Standalone element pattern azimuth cut (reference curve)."""
    phi = np.linspace(0, 2 * np.pi, samples)
    tht = np.full_like(phi, np.radians(theta_s_deg))
    return np.degrees(phi), 20 * np.log10(patch_element_pattern(tht, phi) + 1e-12)


def _elem_el_cut(phi_s_deg, samples=180):
    """Standalone element pattern elevation cut (reference curve)."""
    tht = np.linspace(0, np.pi, samples)
    phi = np.full_like(tht, np.radians(phi_s_deg))
    return np.degrees(tht), 20 * np.log10(patch_element_pattern(tht, phi) + 1e-12)


# ══════════════════════════════════════════════════════════════
#  PRESET GEOMETRIES
# ══════════════════════════════════════════════════════════════

PRESETS = {
    "1": {"name": "Uniform Linear (8 el)",
          "positions": np.array([[i*0.5, 0, 0] for i in range(8)], dtype=float)},

    "2": {"name": "Uniform Planar 4×4 (16 el)",
          "positions": np.array([[i*0.5, j*0.5, 0]
                                  for i in range(4) for j in range(4)], dtype=float)},

    "3": {"name": "Archimedes Spiral (12 el)",
          "positions": np.array([[0.1*t*np.cos(t), 0.1*t*np.sin(t), 0]
                                  for t in np.linspace(0, 4*np.pi, 12)], dtype=float)},

    "4": {"name": "Helix / 3-D Spiral (10 el)",
          "positions": np.array([[0.5*np.cos(t), 0.5*np.sin(t), 0.3*t]
                                  for t in np.linspace(0, 3*np.pi, 10)], dtype=float)},

    "5": {"name": "Random 3-D Cluster (12 el, seed=42)",
          "positions": (lambda r: np.column_stack([
              r.uniform(-1.5, 1.5, 12),
              r.uniform(-1.5, 1.5, 12),
              r.uniform(-0.5, 0.5, 12)]))(np.random.default_rng(42))},

    "6": {"name": "Circular Ring (8 el)",
          "positions": np.array([[np.cos(t), np.sin(t), 0]
                                  for t in np.linspace(0, 2*np.pi, 9)[:-1]], dtype=float)},
}


# ══════════════════════════════════════════════════════════════
#  CLI  INPUT
# ══════════════════════════════════════════════════════════════

def cli_input() -> np.ndarray:
    print("\n" + "═" * 62)
    print("  🛰  PHASED ARRAY RADAR SIMULATOR — Element Setup")
    print("═" * 62)
    print("\nChoose input mode:\n")
    print("  [1]  Create custom geometry")
    print("  [2]  Load a preset geometry\n")
    mode = input("  Mode [1/2]: ").strip()

    if mode == "2":
        print("\n  Available presets:")
        for k, v in PRESETS.items():
            print(f"    [{k}]  {v['name']}")
        choice = input("\n  Select preset: ").strip()
        if choice in PRESETS:
            pos = PRESETS[choice]["positions"]
            print(f"\n  ✔  Loaded: {PRESETS[choice]['name']} ({len(pos)} elements)")
            return pos
        print("  Invalid — defaulting to preset 1")
        return PRESETS["1"]["positions"]

    # Manual / CSV
    print()
    print("Choose custom mode:\n")
    print("  [1]  Manual input")
    print("  [2]  Load CSV file  (header: x,y,z)\n")
    cmode = input("  Custom Mode [1/2]: ").strip()

    positions = []

    if cmode == "2":
        fname = input("  CSV file name : ").strip()
        with open('../positions/'+fname, mode="r") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                positions.append([float(row["x"]), float(row["y"]), float(row["z"])])
        print(f"\n  ✔  Loaded {len(positions)} elements from CSV")
    else:
        while True:
            try:
                N = int(input("  Number of elements: "))
                assert N >= 1
                break
            except (ValueError, AssertionError):
                print("  ✘ Enter a positive integer.")
        print(f"\n  Enter (x y z) for each element [units of λ]:")
        print("  Example:  0 0 0   or   0.5 0.25 -0.1\n")
        for i in range(N):
            while True:
                raw = input(f"    Element {i+1:>3}: ").strip().split()
                try:
                    positions.append([float(raw[0]), float(raw[1]), float(raw[2])])
                    break
                except Exception:
                    print("    ✘ Need 3 numbers.")

    return np.array(positions, dtype=float)


# ══════════════════════════════════════════════════════════════
#  MATPLOTLIB DARK STYLE
# ══════════════════════════════════════════════════════════════

BG     = "#050510"
PANEL  = "#0d0d20"
CYAN   = "#00e5ff"
LIME   = "#39ff14"
ORANGE = "#ff6b35"
YELLOW = "#ffd700"
MGENTA = "#ff00aa"
GRAY   = "#3a3a5c"
LGRAY  = "#555577"   # light gray for element-pattern reference curves

def style_ax3d(ax, title=""):
    ax.set_facecolor(BG)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor(GRAY)
    ax.grid(True, color=GRAY, alpha=0.25, linewidth=0.5)
    ax.tick_params(colors="#888888", labelsize=6)
    ax.xaxis.label.set_color(CYAN)
    ax.yaxis.label.set_color(CYAN)
    ax.zaxis.label.set_color(CYAN)
    if title:
        ax.set_title(title, color=CYAN, fontsize=9, pad=4)

def style_ax2d(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(GRAY)
    ax.tick_params(colors="#888888", labelsize=7)
    ax.grid(color=GRAY, alpha=0.3, linewidth=0.5)
    if title:  ax.set_title(title, color=CYAN, fontsize=9, pad=4)
    if xlabel: ax.set_xlabel(xlabel, color="#aaaacc", fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color="#aaaacc", fontsize=8)


# ══════════════════════════════════════════════════════════════
#  MAIN GUI
# ══════════════════════════════════════════════════════════════

def launch_gui(positions: np.ndarray):
    N = len(positions)

    fig = plt.figure(figsize=(17, 9), facecolor=BG)
    fig.suptitle("🛰  PHASED ARRAY RADAR — BEAM STEERING  ·  PATCH ELEMENT PATTERN",
                 color=CYAN, fontsize=12, fontweight="bold",
                 fontfamily="monospace", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           left=0.04, right=0.97,
                           bottom=0.22, top=0.94,
                           hspace=0.35, wspace=0.28)

    ax_beam = fig.add_subplot(gs[:, 0], projection="3d")   # 3-D beam pattern
    ax_elem = fig.add_subplot(gs[0, 1], projection="3d")   # element geometry
    ax_az   = fig.add_subplot(gs[1, 1])                    # azimuth cut
    ax_el   = fig.add_subplot(gs[0, 2])                    # elevation cut
    ax_info = fig.add_subplot(gs[1, 2])                    # info panel

    state = {
        "theta":    30.0,   # elevation steering angle  0–180°
        "phi":       0.0,   # azimuth  steering angle   0–360°
        "elem_pat": False,  # element pattern multiplication on/off
    }

    # ── Sliders ──────────────────────────────────────────────
    sl_ax_t = plt.axes([0.07, 0.13, 0.40, 0.025], facecolor=PANEL)
    sl_ax_p = plt.axes([0.07, 0.08, 0.40, 0.025], facecolor=PANEL)

    sl_theta = Slider(sl_ax_t, "θ  Elevation (°)", 0, 180,
                      valinit=30.0, valstep=1.0, color=CYAN)
    sl_phi   = Slider(sl_ax_p, "φ  Azimuth   (°)", 0, 360,
                      valinit=0.0,  valstep=1.0, color=LIME)
    for sl in (sl_theta, sl_phi):
        sl.label.set_color("white");  sl.label.set_fontsize(9)
        sl.valtext.set_color(YELLOW)

    # ── Steering preset buttons ───────────────────────────────
    bax_r  = plt.axes([0.52, 0.09, 0.065, 0.035], facecolor=PANEL)
    bax_z  = plt.axes([0.59, 0.09, 0.085, 0.035], facecolor=PANEL)
    bax_45 = plt.axes([0.68, 0.09, 0.085, 0.035], facecolor=PANEL)
    bax_bs = plt.axes([0.77, 0.09, 0.10,  0.035], facecolor=PANEL)

    btn_reset = Button(bax_r,  "Reset",        color=PANEL, hovercolor="#1a1a38")
    btn_zen   = Button(bax_z,  "→ Zenith",     color=PANEL, hovercolor="#1a1a38")
    btn_45    = Button(bax_45, "→ 45°/45°",    color=PANEL, hovercolor="#1a1a38")
    btn_bs    = Button(bax_bs, "→ Broadside",  color=PANEL, hovercolor="#1a1a38")
    for b in (btn_reset, btn_zen, btn_45, btn_bs):
        b.label.set_color(CYAN); b.label.set_fontsize(8)

    # ── Element-pattern toggle button ─────────────────────────
    bax_ep   = plt.axes([0.52, 0.145, 0.22, 0.038], facecolor=PANEL)
    btn_elem = Button(bax_ep, "⊡  Elem. Pattern ×AF  :  OFF",
                      color=PANEL, hovercolor="#1a1a38")
    btn_elem.label.set_color(ORANGE)
    btn_elem.label.set_fontsize(8.5)
    btn_elem.label.set_fontweight("bold")

    # ── Resolution radio ─────────────────────────────────────
    rad_ax = plt.axes([0.52, 0.02, 0.20, 0.065], facecolor=PANEL)
    radio  = RadioButtons(rad_ax, ("Low res", "Med res", "High res"),
                          active=1, activecolor=CYAN)
    for lbl in radio.labels:
        lbl.set_color("white"); lbl.set_fontsize(8)

    RES_MAP = {"Low res": (36, 72), "Med res": (72, 144), "High res": (120, 240)}
    _res = ["Med res"]

    # ── Element geometry (static) ─────────────────────────────
    def draw_elements():
        ax_elem.cla()
        style_ax3d(ax_elem, f"Array Geometry  ({N} elements)")
        cmap = matplotlib.colormaps.get_cmap("plasma").resampled(N)
        for i, pos in enumerate(positions):
            ax_elem.scatter(*pos, color=cmap(i / max(N-1, 1)), s=120,
                            marker="^", edgecolors="white", linewidths=0.5, zorder=5)
            ax_elem.text(pos[0], pos[1], pos[2], f" E{i+1}",
                         color="white", fontsize=6, zorder=6)
        lo, hi = positions.min(0), positions.max(0)
        for d in range(3):
            ax_elem.plot(
                [lo[0], hi[0]] if d==0 else [lo[0]]*2,
                [lo[1], hi[1]] if d==1 else [lo[1]]*2,
                [lo[2], hi[2]] if d==2 else [lo[2]]*2,
                color=GRAY, linewidth=0.5, alpha=0.4)
        ax_elem.set_xlabel("X (λ)"); ax_elem.set_ylabel("Y (λ)"); ax_elem.set_zlabel("Z (λ)")

    draw_elements()

    # ── 3-D Beam ──────────────────────────────────────────────
    def draw_beam(theta_d, phi_d, res_key):
        use_ep = state["elem_pat"]
        rt, rp = RES_MAP[res_key]
        X, Y, Z, pat, THETA, PHI = compute_pattern(
            positions, theta_d, phi_d, rt, rp, apply_elem=use_ep)

        tag = "AF × Elem. Pattern" if use_ep else "Array Factor only"
        ax_beam.cla()
        style_ax3d(ax_beam,
                   f"3-D Beam  θ={theta_d:.0f}°  φ={phi_d:.0f}°   [{tag}]\n"
                   f"Peak {10*np.log10(pat.max()+1e-12):.1f} dB  ·  N={N} elements")

        norm   = Normalize(vmin=pat.min(), vmax=pat.max())
        colors = cm.plasma(norm(pat))
        ax_beam.plot_surface(X.T, Y.T, Z.T,
                             facecolors=colors.transpose(1,0,2),
                             alpha=0.85, linewidth=0, antialiased=True)

        # Ghost reference sphere
        th, ph = np.linspace(0,np.pi,30), np.linspace(0,2*np.pi,60)
        TH, PH = np.meshgrid(th, ph)
        r = 0.15
        ax_beam.plot_wireframe(r*np.sin(TH)*np.cos(PH),
                               r*np.sin(TH)*np.sin(PH),
                               r*np.cos(TH),
                               color=GRAY, alpha=0.12,
                               linewidth=0.3, rstride=3, cstride=3)

        # Steering arrow
        max_r = max(np.sqrt(X**2+Y**2+Z**2).max(), 0.3)
        sc = max_r * 1.3
        ts, ps = np.radians(theta_d), np.radians(phi_d)
        ax_beam.quiver(0, 0, 0,
                       sc*np.sin(ts)*np.cos(ps),
                       sc*np.sin(ts)*np.sin(ps),
                       sc*np.cos(ts),
                       color=YELLOW, linewidth=2.0, arrow_length_ratio=0.15)

        # Scaled element positions
        ax_beam.scatter(positions[:,0]*0.05, positions[:,1]*0.05, positions[:,2]*0.05,
                        color=LIME, s=20, marker="o",
                        edgecolors="white", linewidths=0.3, zorder=5)

        # If element pattern is ON, also draw a faint XY ground plane disc
        if use_ep:
            ang = np.linspace(0, 2*np.pi, 64)
            r_disc = max_r * 0.3
            ax_beam.plot(r_disc*np.cos(ang), r_disc*np.sin(ang),
                         np.zeros(64), color=ORANGE,
                         linewidth=0.8, alpha=0.4, linestyle="--")

        ax_beam.set_xlabel("X"); ax_beam.set_ylabel("Y"); ax_beam.set_zlabel("Z")

    # ── 1-D Cuts ──────────────────────────────────────────────
    def draw_cuts(theta_d, phi_d):
        use_ep = state["elem_pat"]

        # ── Azimuth cut ───────────────────────
        ax_az.cla()
        phi_deg, az_db   = azimuth_cut(positions, theta_d, phi_d,
                                        apply_elem=use_ep)
        phi_deg_e, az_ep = _elem_az_cut(theta_d)   # standalone element pattern

        # Element pattern reference (always shown as faint dotted)
        ax_az.plot(phi_deg_e, az_ep, color=LGRAY, linewidth=1.0,
                   linestyle=":", zorder=2, label="Elem. pat.")

        if use_ep:
            # Also show array-factor-only as a faint dashed curve for comparison
            phi_deg_af, az_af = azimuth_cut(positions, theta_d, phi_d,
                                             apply_elem=False)
            ax_az.plot(phi_deg_af, az_af, color=LIME, linewidth=0.8,
                       linestyle="--", alpha=0.35, zorder=3, label="AF only")

        # Main (active) curve
        main_lbl = "AF × Elem" if use_ep else "Array Factor"
        main_col = CYAN if use_ep else LIME
        ax_az.fill_between(phi_deg, az_db, az_db.min(),
                            color=main_col, alpha=0.12, zorder=3)
        ax_az.plot(phi_deg, az_db, color=main_col, linewidth=1.8,
                   zorder=4, label=main_lbl)

        ax_az.axvline(phi_d, color=YELLOW, linewidth=1.2,
                      linestyle="--", alpha=0.8)
        peak = az_db.max()
        ax_az.axhline(peak - 3, color=ORANGE, linewidth=0.8,
                      linestyle=":", alpha=0.7, label="-3 dB")

        style_ax2d(ax_az, f"Azimuth Cut  θ={theta_d:.0f}°", "φ (°)", "|AF| (dB)")
        ax_az.set_xlim(0, 360)
        ylo = min(az_db.min(), az_ep.min()) - 2
        ax_az.set_ylim(ylo, peak + 3)
        ax_az.legend(fontsize=6, loc="upper right",
                     facecolor=PANEL, edgecolor=GRAY,
                     labelcolor="white", framealpha=0.8)

        # ── Elevation cut ─────────────────────
        ax_el.cla()
        tht_deg, el_db    = elevation_cut(positions, theta_d, phi_d,
                                           apply_elem=use_ep)
        tht_deg_e, el_ep  = _elem_el_cut(phi_d)

        ax_el.plot(tht_deg_e, el_ep, color=LGRAY, linewidth=1.0,
                   linestyle=":", zorder=2, label="Elem. pat.")

        if use_ep:
            tht_deg_af, el_af = elevation_cut(positions, theta_d, phi_d,
                                               apply_elem=False)
            ax_el.plot(tht_deg_af, el_af, color=MGENTA, linewidth=0.8,
                       linestyle="--", alpha=0.35, zorder=3, label="AF only")

        main_lbl2 = "AF × Elem" if use_ep else "Array Factor"
        main_col2 = CYAN if use_ep else MGENTA
        ax_el.fill_between(tht_deg, el_db, el_db.min(),
                            color=main_col2, alpha=0.12, zorder=3)
        ax_el.plot(tht_deg, el_db, color=main_col2, linewidth=1.8,
                   zorder=4, label=main_lbl2)

        ax_el.axvline(theta_d, color=YELLOW, linewidth=1.2,
                      linestyle="--", alpha=0.8)
        peak2 = el_db.max()
        ax_el.axhline(peak2 - 3, color=ORANGE, linewidth=0.8,
                      linestyle=":", alpha=0.7, label="-3 dB")

        style_ax2d(ax_el, f"Elevation Cut  φ={phi_d:.0f}°", "θ (°)", "|AF| (dB)")
        ax_el.set_xlim(0, 180)
        ylo2 = min(el_db.min(), el_ep.min()) - 2
        ax_el.set_ylim(ylo2, peak2 + 3)
        ax_el.legend(fontsize=6, loc="upper right",
                     facecolor=PANEL, edgecolor=GRAY,
                     labelcolor="white", framealpha=0.8)

    # ── Info panel ────────────────────────────────────────────
    def draw_info(theta_d, phi_d):
        ax_info.cla()
        ax_info.set_facecolor(PANEL)
        for spine in ax_info.spines.values():
            spine.set_color(GRAY)
        ax_info.set_xticks([]); ax_info.set_yticks([])

        use_ep = state["elem_pat"]
        ts, ps = np.radians(theta_d), np.radians(phi_d)
        ux, uy, uz = (np.sin(ts)*np.cos(ps),
                      np.sin(ts)*np.sin(ps),
                      np.cos(ts))
        centroid = positions.mean(axis=0)
        span     = positions.max(axis=0) - positions.min(axis=0)

        _, _, _, pat, _, _ = compute_pattern(positions, theta_d, phi_d,
                                              72, 144, apply_elem=use_ep)
        peak_db = 10 * np.log10(pat.max() + 1e-12)

        # Warn if steering below ground plane while elem pat is on
        lower_warn = use_ep and (theta_d > 90)
        warn_str  = "  ⚠ θ>90°: blocked by gnd plane" if lower_warn else ""
        warn_col  = ORANGE

        ep_status_str = "ACTIVE  ✔" if use_ep else "OFF"
        ep_col        = LIME    if use_ep else ORANGE

        rows = [
            ("── ARRAY STATS ──────────────", CYAN),
            (f"  Elements   : {N}", "white"),
            (f"  Centroid   : ({centroid[0]:.2f},{centroid[1]:.2f},{centroid[2]:.2f}) λ", "white"),
            (f"  Span X/Y/Z : {span[0]:.2f}/{span[1]:.2f}/{span[2]:.2f} λ", "white"),
            ("", "white"),
            ("── BEAM DIRECTION ───────────", CYAN),
            (f"  θ (elevation) : {theta_d:.0f}°", YELLOW),
            (f"  φ (azimuth)   : {phi_d:.0f}°",   YELLOW),
            (f"  Unit vec  : ({ux:.3f},{uy:.3f},{uz:.3f})", "white"),
            ("", "white"),
            ("── ELEMENT PATTERN ──────────", CYAN),
            (f"  Model  : Rectangular Patch", "white"),
            (f"  L = {PATCH_L:.2f} λ  (resonant, x-axis)", "white"),
            (f"  W = {PATCH_W:.2f} λ  (width,    y-axis)", "white"),
            (f"  Gnd plane : Z=0  (upper hemi only)", "white"),
            (f"  Status : {ep_status_str}", ep_col),
            (warn_str, warn_col),
            ("", "white"),
            ("── PATTERN MULT. ────────────", CYAN),
            ("  P_tot = |E_elem|² × |AF/N|²", "#aaaacc"),
            ("", "white"),
            ("── PERFORMANCE ──────────────", CYAN),
            (f"  Peak gain  : {peak_db:.1f} dB", LIME),
            (f"  Max AF     : {10*np.log10(N):.1f} dB (N={N})", "white"),
        ]

        for i, (text, color) in enumerate(rows):
            ax_info.text(0.04, 0.98 - i*0.044, text,
                         transform=ax_info.transAxes,
                         color=color, fontsize=7.2,
                         fontfamily="monospace",
                         verticalalignment="top")

    # ── Full update ───────────────────────────────────────────
    def update(td=None, pd=None):
        td = state["theta"] if td is None else td
        pd = state["phi"]   if pd is None else pd
        state["theta"], state["phi"] = td, pd
        draw_beam(td, pd, _res[0])
        draw_cuts(td, pd)
        draw_info(td, pd)
        fig.canvas.draw_idle()

    update(30.0, 0.0)

    # ── Callbacks ─────────────────────────────────────────────
    sl_theta.on_changed(lambda v: update(sl_theta.val, sl_phi.val))
    sl_phi.on_changed  (lambda v: update(sl_theta.val, sl_phi.val))

    def on_reset(e):  sl_theta.reset(); sl_phi.reset()
    def on_zen(e):    sl_theta.set_val(0);  sl_phi.set_val(0)
    def on_45(e):     sl_theta.set_val(45); sl_phi.set_val(45)
    def on_bs(e):     sl_theta.set_val(90); sl_phi.set_val(0)
    def on_res(lbl):  _res[0] = lbl; update()

    btn_reset.on_clicked(on_reset)
    btn_zen.on_clicked(on_zen)
    btn_45.on_clicked(on_45)
    btn_bs.on_clicked(on_bs)
    radio.on_clicked(on_res)

    def on_elem_toggle(event):
        state["elem_pat"] = not state["elem_pat"]
        if state["elem_pat"]:
            btn_elem.label.set_text("⊠  Elem. Pattern ×AF  :  ON  ✔")
            btn_elem.label.set_color(LIME)
        else:
            btn_elem.label.set_text("⊡  Elem. Pattern ×AF  :  OFF")
            btn_elem.label.set_color(ORANGE)
        update()

    btn_elem.on_clicked(on_elem_toggle)

    plt.show()


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    matplotlib.rcParams["toolbar"] = "toolbar2"
    positions = cli_input()
    print("\n" + "─" * 62)
    print(f"  Loaded {len(positions)} element(s). Launching visualiser…")
    print("─" * 62 + "\n")
    launch_gui(positions)
