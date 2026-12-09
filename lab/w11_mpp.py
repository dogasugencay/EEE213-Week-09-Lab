"""EEE213 Week 11 lab - numerical problem No. 4:
solar-cell maximum power point (MPP) with Newton's method.

Reproduces every number on the numerical page (numerical.html) and in the
Week 11 form. Run from the repository folder:   python lab/w11_mpp.py
Requirements: NumPy; matplotlib only for the figure (pip install numpy matplotlib).

Model: single-diode cell without series or shunt resistance
    I(V) = I_L - I_0 [exp(V/(n V_T)) - 1],   V_T = k_B T / q
    P(V) = V I(V)
MPP: dP/dV = 0, i.e. f(V) = 0 with (x = V/(n V_T))
    f(V)  = I_L - I_0 (e^x - 1) - I_0 x e^x                     [A]
    f'(V) = -(I_0/(n V_T)) e^x (2 + x)    (derived by hand)     [A/V]
Newton: V_{m+1} = V_m - f(V_m)/f'(V_m)
Converged when |V_{m+1} - V_m| < TOL_V and |f(V_{m+1})| < TOL_F within
MAX_IT iterations; otherwise the run is reported as not converged.
Nothing is random, so no seed is used.
"""
import platform
from pathlib import Path

import numpy as np

# ---------------- constants (exact SI values) ----------------
K_B = 1.380649e-23        # J/K, Boltzmann constant
Q = 1.602176634e-19       # C, elementary charge

# ---------------- cell parameters (stated assumptions) ----------------
I_L = 5.0                 # A, light-generated current (about 1000 W/m^2)
I_0 = 1.0e-9              # A, diode saturation current
N = 1.2                   # dimensionless, diode ideality factor
T = 298.15                # K, cell temperature (25 degC)

# ---------------- solver settings ----------------
TOL_V = 1e-12             # V
TOL_F = 1e-12             # A
MAX_IT = 50               # count

V_T = K_B * T / Q         # V
A = N * V_T               # V


def current(v):
    return I_L - I_0 * np.expm1(v / A)


def power(v):
    return v * current(v)


def f(v):
    x = v / A
    return I_L - I_0 * np.expm1(x) - I_0 * x * np.exp(x)


def fprime(v):
    x = v / A
    return -(I_0 / A) * np.exp(x) * (2.0 + x)


def newton(v0, table=False):
    """Return (V, iterations, converged). Stops on non-finite values."""
    v = v0
    if table:
        print(f"      m   V_m (V)              f(V_m) (A)       |dV| (V)")
        print(f"      0   {v:.15f}    {f(v):+.3e}")
    with np.errstate(over="ignore", invalid="ignore"):
        for m in range(1, MAX_IT + 1):
            dv = -f(v) / fprime(v)
            v_new = v + dv
            if not np.isfinite(v_new) or not np.isfinite(f(v_new)):
                return v_new, m, False
            if table:
                print(f"     {m:2d}   {v_new:.15f}    {f(v_new):+.3e}    {abs(dv):.3e}")
            v = v_new
            if abs(dv) < TOL_V and abs(f(v)) < TOL_F:
                return v, m, True
    return v, MAX_IT, False


print(f"Python {platform.python_version()}, NumPy {np.__version__}")
print("\n[3.2] parameters (stated assumptions): "
      f"I_L = {I_L} A, I_0 = {I_0:.1e} A, n = {N} (dimensionless), T = {T} K")
V_OC = A * np.log(I_L / I_0 + 1.0)
print(f"[3.2] V_T = k_B T / q = {V_T:.6f} V | n V_T = {A:.6f} V")
print(f"[3.2] allowed range of V: 0 < V < V_oc = {V_OC:.6f} V "
      f"(I_sc = I(0) = {current(0.0):.3f} A)")

# ---------------- derivative check: hand f' vs central difference ----------------
H = 1e-6                  # V
print(f"\n[4] derivative check, central difference with h = {H:.0e} V:")
worst, worst_abs = 0.0, 0.0
for v in [0.50, 0.55, 0.60, 0.65, 0.68]:
    fd = (f(v + H) - f(v - H)) / (2 * H)
    diff = abs(fd - fprime(v))
    rel = diff / abs(fprime(v))
    worst, worst_abs = max(worst, rel), max(worst_abs, diff)
    print(f"      V = {v:.2f} V: f' = {fprime(v):+.6e} A/V, finite difference = {fd:+.6e} A/V, "
          f"|difference| = {diff:.1e} A/V, relative {rel:.1e}")
print(f"[4] largest |difference|: {worst_abs:.1e} A/V | largest relative difference: "
      f"{worst:.1e} (dimensionless)")

# would the check catch a mistake? deliberately wrong derivative: product-rule
# term x e^x dropped, so (1 + x) instead of (2 + x)
def fprime_wrong(v):
    x = v / A
    return -(I_0 / A) * np.exp(x) * (1.0 + x)


bad = max(abs((f(v + H) - f(v - H)) / (2 * H) - fprime_wrong(v)) / abs(fprime_wrong(v))
          for v in [0.50, 0.55, 0.60, 0.65, 0.68])
print(f"[4] same check on a deliberately wrong f' (1 + x instead of 2 + x): "
      f"largest relative difference {bad:.1e} (dimensionless)")

# ---------------- Newton from the open-circuit voltage ----------------
V0 = V_OC
print(f"\n[5] Newton from V_0 = V_oc = {V0:.6f} V "
      f"(TOL_V = {TOL_V:.0e} V, TOL_F = {TOL_F:.0e} A, MAX_IT = {MAX_IT}):")
v_mp, its, ok = newton(V0, table=True)
i_mp, p_mp = current(v_mp), power(v_mp)
print(f"[5] converged: {ok} after {its} iterations")
print(f"[5] V_mp = {v_mp:.6f} V, I_mp = {i_mp:.6f} A, P_mp = {p_mp:.6f} W")
ff = p_mp / (V_OC * current(0.0))
print(f"[5] fill factor P_mp / (V_oc I_sc) = {ff:.4f} (dimensionless)")

# ---------------- effect of the initial guess ----------------
print("\n[5] effect of the initial guess:")
for v0 in [0.10, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, V_OC, 0.80]:
    v, m, conv = newton(v0)
    res = f"V = {v:.6f} V" if conv else "not converged (overflow), stopped"
    print(f"      V_0 = {v0:.4f} V: {res} after {m} iteration(s)")

# ---------------- independent check: grid search of P(V) ----------------
STEP = 1e-6               # V
grid = np.arange(0.0, V_OC, STEP)
p = power(grid)
j = int(np.argmax(p))
print(f"\n[6] independent check: P(V) on a grid 0 to V_oc, step {STEP:.0e} V "
      f"({len(grid)} points)")
print(f"[6] grid maximum: V = {grid[j]:.6f} V, P = {p[j]:.6f} W")
print(f"[6] difference from Newton: |dV| = {abs(grid[j] - v_mp):.1e} V, "
      f"|dP| = {abs(p[j] - p_mp):.1e} W")

# ---------------- figure: I-V and P-V curves ----------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("\n[fig] matplotlib not installed: figure not written")
else:
    out = Path(__file__).resolve().parent.parent / "figures" / "w11_iv_pv.png"
    out.parent.mkdir(exist_ok=True)
    v = np.linspace(0.0, V_OC, 1000)
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(v, current(v), color="#1f5fa8", label="I(V)")
    ax1.set_xlabel("Cell voltage V (V)")
    ax1.set_ylabel("Cell current I (A)", color="#1f5fa8")
    ax1.set_ylim(0, 1.1 * I_L)
    ax2 = ax1.twinx()
    ax2.plot(v, power(v), color="#c2571a", label="P(V)")
    ax2.set_ylabel("Power P (W)", color="#c2571a")
    ax2.set_ylim(0, 1.1 * p_mp)
    ax2.plot([v_mp], [p_mp], "o", color="#c2571a")
    ax2.annotate(f"MPP: {v_mp:.4f} V, {p_mp:.4f} W", (v_mp, p_mp),
                 xytext=(-150, -30), textcoords="offset points")
    ax1.axvline(v_mp, color="grey", lw=0.8, ls="--")
    ax1.set_xlim(0, 0.72)
    ax1.set_title("Single-diode cell: I-V and P-V curves, MPP by Newton's method")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\n[fig] written: figures/{out.name}")
