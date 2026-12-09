"""
╔══════════════════════════════════════════════════════════════════╗
║      PHASED ARRAY RADAR SIMULATOR — GPU ACCELERATED             ║
║   NVIDIA CUDA via CuPy  |  Arbitrary 3D element placement       ║
╚══════════════════════════════════════════════════════════════════╝

INSTALL:
    pip install numpy matplotlib

    For NVIDIA GPU acceleration (pick one matching your CUDA version):
        pip install cupy-cuda12x      # CUDA 12.x  (most modern cards)
        pip install cupy-cuda11x      # CUDA 11.x
        pip install cupy-cuda102      # CUDA 10.2

    Check your CUDA version:   nvcc --version   or   nvidia-smi

HOW TO RUN:
    python phased_array_radar.py

The simulator auto-detects your GPU. If CuPy is installed and a CUDA
GPU is found, all array-factor math runs on the GPU using a custom
CUDA kernel (sincosf, no intermediate tensors). Falls back to NumPy
transparently if no GPU is available.
"""

import sys
import csv
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, Button, RadioButtons
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (registers 3d projection)
from matplotlib.colors import Normalize
from matplotlib import cm

# ═══════════════════════════════════════════════════════════
#  GPU BACKEND DETECTION
#  xp  = cupy  (GPU) or numpy (CPU)  — same API, drop-in swap
# ═══════════════════════════════════════════════════════════

GPU_AVAILABLE  = False
GPU_INFO_SHORT = "CPU · NumPy"
GPU_INFO_LONG  = "No CUDA GPU detected — running on CPU"
_gpu_positions = None   # cached GPU copy of element positions
_cuda_kernel   = None   # compiled kernel handle

try:
    import cupy as cp

    # Force actual device init so we catch driver errors here
    _probe = cp.array([1.0], dtype=cp.float32)
    del _probe

    dev        = cp.cuda.Device(0)
    mem_total  = dev.mem_info[1] / 1024 ** 3
    props      = cp.cuda.runtime.getDeviceProperties(0)
    _gpu_name  = props["name"].decode()

    GPU_AVAILABLE  = True
    GPU_INFO_SHORT = f"{_gpu_name}"
    GPU_INFO_LONG  = f"{_gpu_name}  ·  {mem_total:.1f} GB VRAM  ·  CuPy {cp.__version__}"
    xp = cp
    print(f"\n  ✔  GPU : {GPU_INFO_LONG}")
    print("  ✔  Backend : CuPy CUDA (custom sincosf kernel)")

except ImportError:
    xp = np
    print("\n  ℹ  CuPy not installed.")
    print("     Install: pip install cupy-cuda12x   (match your CUDA version)")
    print("  ℹ  Running on CPU (NumPy)")
except Exception as _e:
    xp = np
    GPU_INFO_LONG = f"GPU init failed: {_e}  — falling back to CPU"
    print(f"\n  ⚠  {GPU_INFO_LONG}")


# ── Raw CUDA kernel ──────────────────────────────────────────────────────
# Each CUDA thread computes one observation point (one cell in the theta/phi
# grid). Uses sincosf() which maps to a single FSINCOS hardware instruction,
# and avoids materialising the huge (N × M) intermediate array that the
# vectorised NumPy version needs.
# ─────────────────────────────────────────────────────────────────────────
_CUDA_SRC = r"""
extern "C" __global__ void af_kernel(
    const float* __restrict__ pos,     // (N,3) row-major: [x0,y0,z0, x1,y1,z1, ...]
    const float* __restrict__ alpha,   // (N,)  steering phase per element
    const float* __restrict__ sx,      // (M,)  direction cosines (flattened grid)
    const float* __restrict__ sy,
    const float* __restrict__ sz,
    float*       __restrict__ af_re,   // (M,)  output: real part
    float*       __restrict__ af_im,   // (M,)  output: imag part
    const int N,
    const int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    const float K    = 6.28318530718f;   // 2*pi  (wavelength = 1)
    const float sxv  = sx[idx];
    const float syv  = sy[idx];
    const float szv  = sz[idx];

    float re = 0.0f, im = 0.0f;

    for (int n = 0; n < N; n++) {
        float phase = K * (pos[n*3]*sxv + pos[n*3+1]*syv + pos[n*3+2]*szv)
                      + alpha[n];
        float s, c;
        sincosf(phase, &s, &c);
        re += c;
        im += s;
    }
    af_re[idx] = re;
    af_im[idx] = im;
}
"""

def _ensure_kernel():
    global _cuda_kernel
    if _cuda_kernel is None and GPU_AVAILABLE:
        _cuda_kernel = cp.RawKernel(_CUDA_SRC, "af_kernel")
    return _cuda_kernel


def _to_numpy(arr):
    """Pull a CuPy or NumPy array to CPU ndarray."""
    if GPU_AVAILABLE and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


# ═══════════════════════════════════════════════════════════
#  PHYSICS CONSTANTS
# ═══════════════════════════════════════════════════════════

LAMBDA = 1.0
K      = 2.0 * np.pi / LAMBDA

THETA_RES = 72
PHI_RES   = 144


# ═══════════════════════════════════════════════════════════
#  CORE MATH  (GPU or CPU, selected at runtime)
# ═══════════════════════════════════════════════════════════

def _steering_phases(pos_xp, theta_s: float, phi_s: float):
    """Phase applied to each element to steer beam — runs on xp device."""
    ux = xp.float32(np.sin(theta_s) * np.cos(phi_s))
    uy = xp.float32(np.sin(theta_s) * np.sin(phi_s))
    uz = xp.float32(np.cos(theta_s))
    return -xp.float32(K) * (pos_xp[:, 0] * ux +
                              pos_xp[:, 1] * uy +
                              pos_xp[:, 2] * uz)


def _array_factor_gpu(pos_gpu, alpha_gpu, sx, sy, sz):
    """
    CuPy RawKernel path — maximum GPU throughput.
    sx/sy/sz are CuPy float32 arrays of any shape; returns same shape complex64.
    """
    kernel = _ensure_kernel()
    M      = sx.size
    af_re  = cp.empty(M, dtype=cp.float32)
    af_im  = cp.empty(M, dtype=cp.float32)

    THREADS = 256
    blocks  = (M + THREADS - 1) // THREADS

    kernel(
        (blocks,), (THREADS,),
        (
            pos_gpu.ravel(),
            alpha_gpu,
            sx.ravel().astype(cp.float32),
            sy.ravel().astype(cp.float32),
            sz.ravel().astype(cp.float32),
            af_re, af_im,
            np.int32(len(alpha_gpu)),
            np.int32(M),
        )
    )
    cp.cuda.Stream.null.synchronize()
    return (af_re + 1j * af_im).reshape(sx.shape)


def _array_factor_cpu(pos_np, alpha_np, sx, sy, sz):
    """
    NumPy vectorised fallback.
    Avoids (N×M) intermediate by using broadcasting; still O(N·M) ops.
    """
    extra_dims = sx.ndim
    sl = (slice(None),) + (None,) * extra_dims

    phase = np.float32(K) * (
        pos_np[:, 0][sl] * sx +
        pos_np[:, 1][sl] * sy +
        pos_np[:, 2][sl] * sz
    ) + alpha_np[sl]

    return np.sum(np.exp(1j * phase), axis=0)


def array_factor(positions_np: np.ndarray,
                 THETA, PHI,
                 theta_s: float, phi_s: float):
    """
    Dispatch to GPU (CuPy raw kernel) or CPU (NumPy) depending on availability.
    Always returns a NumPy array (matplotlib lives on CPU).
    """
    global _gpu_positions

    if GPU_AVAILABLE:
        # Upload positions once and cache
        if _gpu_positions is None or len(_gpu_positions) != len(positions_np):
            _gpu_positions = cp.asarray(positions_np, dtype=cp.float32)

        alpha_gpu = _steering_phases(_gpu_positions, theta_s, phi_s)
        sx = cp.asarray(np.sin(THETA) * np.cos(PHI), dtype=cp.float32)
        sy = cp.asarray(np.sin(THETA) * np.sin(PHI), dtype=cp.float32)
        sz = cp.asarray(np.cos(THETA),                dtype=cp.float32)
        af = _array_factor_gpu(_gpu_positions, alpha_gpu, sx, sy, sz)
        return _to_numpy(af)

    else:
        alpha_np = _steering_phases(positions_np.astype(np.float32),
                                    theta_s, phi_s)
        sx = (np.sin(THETA) * np.cos(PHI)).astype(np.float32)
        sy = (np.sin(THETA) * np.sin(PHI)).astype(np.float32)
        sz =  np.cos(THETA).astype(np.float32)
        return _array_factor_cpu(positions_np.astype(np.float32),
                                 alpha_np, sx, sy, sz)


def compute_pattern(positions, theta_s_deg, phi_s_deg,
                    res_t=THETA_RES, res_p=PHI_RES):
    ts    = np.radians(theta_s_deg)
    ps    = np.radians(phi_s_deg)
    theta = np.linspace(0, np.pi,     res_t, dtype=np.float32)
    phi   = np.linspace(0, 2*np.pi,   res_p, dtype=np.float32)
    THETA, PHI = np.meshgrid(theta, phi)

    t0  = time.perf_counter()
    AF  = array_factor(positions, THETA, PHI, ts, ps)
    dt  = (time.perf_counter() - t0) * 1000   # ms

    pat = (np.abs(AF) / len(positions)) ** 2
    X   = pat * np.sin(THETA) * np.cos(PHI)
    Y   = pat * np.sin(THETA) * np.sin(PHI)
    Z   = pat * np.cos(THETA)
    return X, Y, Z, pat, THETA, PHI, dt


def azimuth_cut(positions, theta_s_deg, phi_s_deg, samples=360):
    ts  = np.radians(theta_s_deg)
    ps  = np.radians(phi_s_deg)
    phi = np.linspace(0, 2*np.pi, samples, dtype=np.float32)
    tht = np.full_like(phi, ts)
    AF  = array_factor(positions, tht, phi, ts, ps)
    return np.degrees(phi), 20 * np.log10(np.abs(AF) / len(positions) + 1e-12)


def elevation_cut(positions, theta_s_deg, phi_s_deg, samples=180):
    ts  = np.radians(theta_s_deg)
    ps  = np.radians(phi_s_deg)
    tht = np.linspace(0, np.pi, samples, dtype=np.float32)
    phi = np.full_like(tht, ps)
    AF  = array_factor(positions, tht, phi, ts, ps)
    return np.degrees(tht), 20 * np.log10(np.abs(AF) / len(positions) + 1e-12)


# ═══════════════════════════════════════════════════════════
#  PRESET GEOMETRIES
# ═══════════════════════════════════════════════════════════

PRESETS = {
    "1": {"name": "Uniform Linear (8 el)",
          "positions": np.array([[i*0.5, 0, 0] for i in range(8)], dtype=np.float32)},

    "2": {"name": "Uniform Planar 4×4 (16 el)",
          "positions": np.array([[i*0.5, j*0.5, 0]
                                  for i in range(4) for j in range(4)], dtype=np.float32)},

    "3": {"name": "Archimedes Spiral (12 el)",
          "positions": np.array([[0.1*t*np.cos(t), 0.1*t*np.sin(t), 0]
                                  for t in np.linspace(0, 4*np.pi, 12)], dtype=np.float32)},

    "4": {"name": "Helix / 3-D Spiral (10 el)",
          "positions": np.array([[0.5*np.cos(t), 0.5*np.sin(t), 0.3*t]
                                  for t in np.linspace(0, 3*np.pi, 10)], dtype=np.float32)},

    "5": {"name": "Random 3-D Cluster (12 el, seed=42)",
          "positions": (lambda r: np.column_stack([
              r.uniform(-1.5, 1.5, 12), r.uniform(-1.5, 1.5, 12),
              r.uniform(-0.5, 0.5, 12)]))(np.random.default_rng(42)).astype(np.float32)},

    "6": {"name": "Circular Ring (8 el)",
          "positions": np.array([[np.cos(t), np.sin(t), 0]
                                  for t in np.linspace(0, 2*np.pi, 9)[:-1]], dtype=np.float32)},

    "7": {"name": "Conformal Dome (20 el)",
          "positions": np.array([[np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t)]
                                  for t in np.linspace(0.2, np.pi/2, 4)
                                  for p in np.linspace(0, 2*np.pi, 5, endpoint=False)],
                                dtype=np.float32)},
}


# ═══════════════════════════════════════════════════════════
#  CLI INPUT
# ═══════════════════════════════════════════════════════════

def cli_input() -> np.ndarray:
    print("\n" + "═" * 62)
    print("  🛰  PHASED ARRAY RADAR SIMULATOR")
    print(f"  Backend : {GPU_INFO_LONG}")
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
            print(f"\n  ✔ Loaded: {PRESETS[choice]['name']} ({len(pos)} elements)")
            return pos
        else:
            print("  Invalid choice — defaulting to preset 1")
            return PRESETS["1"]["positions"]

    # Manual entry
    print()
    while True:
        try:
            print("\nChoose custom mode:\n")
            print("  [1]  Manual input")
            print("  [2]  Load CSV file\n")

            manualmode = input("  Custom Mode [1/2]: ").strip()
            N = int(input("  Number of elements: "))
            if N < 1:
                raise ValueError
            break
        except ValueError:
            print("  ✘ Please enter a positive integer.")


    positions = []
    if manualmode == '1':
        print(f"\n  Enter (x y z) for each element [in units of λ]:")
        print("  Example: 0 0 0   or   0.5 0.25 -0.1\n")
        for i in range(N):
            while True:
                raw = input(f"    Element {i+1:>2}: ").strip().split()
                try:
                    x, y, z = float(raw[0]), float(raw[1]), float(raw[2])
                    positions.append([x, y, z])
                    break
                except:
                    print("    ✘ Need exactly 3 numbers. Try again.")
    else:
        filename = input("  Enter name of file : ")
        with open('../positions/'+filename, mode='r') as file:
            reader = csv.DictReader(file) 
            for row in reader:
                # Access by position: 0=x, 1=y, 2=z
                x, y, z = float(row['x']), float(row['y']), float(row['z'])
                positions.append((x, y, z))

    return np.array(positions, dtype=float)


# ═══════════════════════════════════════════════════════════
#  STYLE HELPERS
# ═══════════════════════════════════════════════════════════

BG     = "#050510"
PANEL  = "#0d0d20"
CYAN   = "#00e5ff"
LIME   = "#39ff14"
ORANGE = "#ff6b35"
YELLOW = "#ffd700"
MGENTA = "#ff00aa"
GRAY   = "#3a3a5c"
GREEN  = "#00ff88"
RED    = "#ff4444"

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


# ═══════════════════════════════════════════════════════════
#  GPU WARMUP
#  First CuPy kernel launch has JIT overhead (~500 ms).
#  Run a tiny dummy call before the GUI opens so the user
#  never sees a stall on the first slider drag.
# ═══════════════════════════════════════════════════════════

def warmup_gpu(positions_np):
    if not GPU_AVAILABLE:
        return
    print("  ⚙  Compiling CUDA kernel (one-time JIT) …", end="", flush=True)
    t0 = time.perf_counter()
    dummy_theta = np.array([0.1, 0.2], dtype=np.float32)
    dummy_phi   = np.array([0.1, 0.2], dtype=np.float32)
    array_factor(positions_np, dummy_theta, dummy_phi, 0.5, 0.5)
    dt = time.perf_counter() - t0
    print(f" done ({dt*1000:.0f} ms)")


# ═══════════════════════════════════════════════════════════
#  MAIN GUI
# ═══════════════════════════════════════════════════════════

def launch_gui(positions: np.ndarray):
    N = len(positions)

    fig = plt.figure(figsize=(17, 9), facecolor=BG)
    backend_tag = f"[GPU · {GPU_INFO_SHORT}]" if GPU_AVAILABLE else "[CPU · NumPy]"
    fig.suptitle(f"🛰  PHASED ARRAY RADAR — BEAM STEERING SIMULATOR   {backend_tag}",
                 color=CYAN, fontsize=12, fontweight="bold",
                 fontfamily="monospace", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           left=0.04, right=0.97,
                           bottom=0.22, top=0.94,
                           hspace=0.35, wspace=0.28)

    ax_beam = fig.add_subplot(gs[:, 0], projection="3d")
    ax_elem = fig.add_subplot(gs[0, 1], projection="3d")
    ax_az   = fig.add_subplot(gs[1, 1])
    ax_el   = fig.add_subplot(gs[0, 2])
    ax_info = fig.add_subplot(gs[1, 2])

    state = {"theta": 30.0, "phi": 0.0, "last_dt_ms": 0.0}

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

    # ── Buttons ──────────────────────────────────────────────
    bax = [plt.axes([0.52 + i*0.09, 0.09, 0.082, 0.04], facecolor=PANEL)
           for i in range(4)]
    btn_reset = Button(bax[0], "Reset",       color=PANEL, hovercolor="#1a1a38")
    btn_zen   = Button(bax[1], "→ Zenith",    color=PANEL, hovercolor="#1a1a38")
    btn_45    = Button(bax[2], "→ 45° / 45°", color=PANEL, hovercolor="#1a1a38")
    btn_bs    = Button(bax[3], "→ Broadside", color=PANEL, hovercolor="#1a1a38")
    for b in (btn_reset, btn_zen, btn_45, btn_bs):
        b.label.set_color(CYAN); b.label.set_fontsize(8)

    # ── Resolution radio ─────────────────────────────────────
    res_options = ("Low", "Med", "High", "Ultra ⚡") if GPU_AVAILABLE else ("Low", "Med", "High")
    rad_ax = plt.axes([0.52, 0.02, 0.22, 0.065], facecolor=PANEL)
    radio  = RadioButtons(rad_ax, res_options, active=1, activecolor=CYAN)
    for lbl in radio.labels:
        lbl.set_color("white"); lbl.set_fontsize(8)

    RES_MAP = {"Low": (36, 72), "Med": (72, 144), "High": (120, 240),
               "Ultra ⚡": (240, 480)}
    _res = ["Med"]

    # ── Element scatter (static) ──────────────────────────────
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
        rt, rp = RES_MAP[res_key]
        X, Y, Z, pat, THETA, PHI, dt_ms = compute_pattern(positions, theta_d, phi_d, rt, rp)
        state["last_dt_ms"] = dt_ms

        ax_beam.cla()
        style_ax3d(ax_beam,
                   f"3-D Beam Pattern   θ={theta_d:.0f}°  φ={phi_d:.0f}°\n"
                   f"Peak {10*np.log10(pat.max()+1e-12):.1f} dB  ·  "
                   f"N={N}  ·  {dt_ms:.1f} ms")

        norm   = Normalize(vmin=pat.min(), vmax=pat.max())
        colors = cm.plasma(norm(pat))
        ax_beam.plot_surface(X.T, Y.T, Z.T,
                             facecolors=colors.transpose(1,0,2),
                             alpha=0.85, linewidth=0, antialiased=True)

        # Ghost sphere for scale reference
        th, ph = np.linspace(0,np.pi,30), np.linspace(0,2*np.pi,60)
        TH, PH = np.meshgrid(th, ph)
        r = 0.15
        ax_beam.plot_wireframe(r*np.sin(TH)*np.cos(PH),
                               r*np.sin(TH)*np.sin(PH),
                               r*np.cos(TH),
                               color=GRAY, alpha=0.12, linewidth=0.3,
                               rstride=3, cstride=3)

        # Steering arrow
        max_r = max(np.sqrt(X**2 + Y**2 + Z**2).max(), 0.3)
        sc = max_r * 1.3
        ts, ps = np.radians(theta_d), np.radians(phi_d)
        ax_beam.quiver(0, 0, 0,
                       sc*np.sin(ts)*np.cos(ps),
                       sc*np.sin(ts)*np.sin(ps),
                       sc*np.cos(ts),
                       color=YELLOW, linewidth=2.0, arrow_length_ratio=0.15)

        ax_beam.scatter(positions[:,0]*0.05, positions[:,1]*0.05, positions[:,2]*0.05,
                        color=LIME, s=20, marker="o",
                        edgecolors="white", linewidths=0.3, zorder=5)
        ax_beam.set_xlabel("X"); ax_beam.set_ylabel("Y"); ax_beam.set_zlabel("Z")

    # ── 1-D Cuts ──────────────────────────────────────────────
    def draw_cuts(theta_d, phi_d):
        ax_az.cla()
        phi_deg, az_db = azimuth_cut(positions, theta_d, phi_d)
        ax_az.fill_between(phi_deg, az_db, az_db.min(), color=LIME, alpha=0.15)
        ax_az.plot(phi_deg, az_db, color=LIME, linewidth=1.5)
        ax_az.axvline(phi_d, color=YELLOW, linewidth=1.2, linestyle="--", alpha=0.8)
        peak = az_db.max()
        ax_az.axhline(peak - 3, color=ORANGE, linewidth=0.8, linestyle=":", alpha=0.7)
        style_ax2d(ax_az, f"Azimuth Cut  θ={theta_d:.0f}°", "φ (°)", "|AF| (dB)")
        ax_az.set_xlim(0, 360)
        ax_az.set_ylim(az_db.min() - 2, peak + 2)

        ax_el.cla()
        tht_deg, el_db = elevation_cut(positions, theta_d, phi_d)
        ax_el.fill_between(tht_deg, el_db, el_db.min(), color=MGENTA, alpha=0.15)
        ax_el.plot(tht_deg, el_db, color=MGENTA, linewidth=1.5)
        ax_el.axvline(theta_d, color=YELLOW, linewidth=1.2, linestyle="--", alpha=0.8)
        peak2 = el_db.max()
        ax_el.axhline(peak2 - 3, color=ORANGE, linewidth=0.8, linestyle=":", alpha=0.7)
        style_ax2d(ax_el, f"Elevation Cut  φ={phi_d:.0f}°", "θ (°)", "|AF| (dB)")
        ax_el.set_xlim(0, 180)
        ax_el.set_ylim(el_db.min() - 2, peak2 + 2)

    # ── Info panel ────────────────────────────────────────────
    def draw_info(theta_d, phi_d):
        ax_info.cla()
        ax_info.set_facecolor(PANEL)
        for spine in ax_info.spines.values():
            spine.set_color(GRAY)
        ax_info.set_xticks([]); ax_info.set_yticks([])

        ts, ps = np.radians(theta_d), np.radians(phi_d)
        ux = np.sin(ts)*np.cos(ps)
        uy = np.sin(ts)*np.sin(ps)
        uz = np.cos(ts)

        _, _, _, pat, _, _, _ = compute_pattern(positions, theta_d, phi_d, 72, 144)
        peak_db = 10 * np.log10(pat.max() + 1e-12)
        centroid = positions.mean(axis=0)
        span     = positions.max(axis=0) - positions.min(axis=0)
        dt_ms    = state["last_dt_ms"]

        # GPU memory (live)
        if GPU_AVAILABLE:
            free, total = cp.cuda.Device(0).mem_info
            vram_used   = (total - free) / 1024**2
            vram_total  = total / 1024**3
            gpu_line_color = GREEN
            gpu_line = f"  VRAM used       : {vram_used:.0f} MB / {vram_total:.1f} GB"
        else:
            gpu_line_color = RED
            gpu_line = "  No CUDA GPU  (install cupy-cuda12x)"

        backend_color = GREEN if GPU_AVAILABLE else RED
        backend_str   = f"  Compute         : {'CUDA GPU ⚡' if GPU_AVAILABLE else 'CPU NumPy'}"

        rows = [
            ("── GPU / COMPUTE ────────────", CYAN),
            (backend_str,                    backend_color),
            (gpu_line,                       gpu_line_color),
            (f"  Last render     : {dt_ms:.1f} ms", YELLOW),
            ("",                             "white"),
            ("── ARRAY STATS ──────────────", CYAN),
            (f"  Elements        : {N}",     "white"),
            (f"  Centroid        : ({centroid[0]:.2f},{centroid[1]:.2f},{centroid[2]:.2f}) λ", "white"),
            (f"  Span X/Y/Z      : {span[0]:.2f}/{span[1]:.2f}/{span[2]:.2f} λ", "white"),
            ("",                             "white"),
            ("── BEAM DIRECTION ───────────", CYAN),
            (f"  Elevation θ     : {theta_d:.0f}°", YELLOW),
            (f"  Azimuth   φ     : {phi_d:.0f}°",  YELLOW),
            (f"  Unit vector     : ({ux:.3f},{uy:.3f},{uz:.3f})", "white"),
            ("",                             "white"),
            ("── PERFORMANCE ──────────────", CYAN),
            (f"  Peak gain       : {peak_db:.1f} dB", LIME),
            (f"  Max AF (N el)   : {10*np.log10(N):.1f} dB", "white"),
        ]

        for i, (text, color) in enumerate(rows):
            ax_info.text(0.04, 0.97 - i * 0.054, text,
                         transform=ax_info.transAxes,
                         color=color, fontsize=7.5,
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

    def on_reset(e):   sl_theta.reset(); sl_phi.reset()
    def on_zen(e):     sl_theta.set_val(0);  sl_phi.set_val(0)
    def on_45(e):      sl_theta.set_val(45); sl_phi.set_val(45)
    def on_bs(e):      sl_theta.set_val(90); sl_phi.set_val(0)
    def on_radio(lbl): _res[0] = lbl; update()

    btn_reset.on_clicked(on_reset)
    btn_zen.on_clicked(on_zen)
    btn_45.on_clicked(on_45)
    btn_bs.on_clicked(on_bs)
    radio.on_clicked(on_radio)

    plt.show()


# ═══════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    matplotlib.rcParams["toolbar"] = "toolbar2"
    positions = cli_input()
    print("\n" + "─" * 62)
    print(f"  Loaded {len(positions)} element(s). Warming up …")
    warmup_gpu(positions)
    print("  Launching visualiser …")
    print("─" * 62 + "\n")
    launch_gui(positions)
