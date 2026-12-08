"""
Complex Analysis in Electrostatic Field Analysis
Math 312 - Advanced Mathematics with Software Application, E-JUST, Fall 2026

Infinite line charge +lambda at z = a in front of a grounded conducting plane x = 0.
Method of images: image line charge -lambda at z = -a (outside the physical region x > 0).

Complex potential   W(z) = phi + i*psi = -k * Log((z - a)/(z + a)),   k = lambda / (2*pi*eps0)
Complex derivative  W'(z) = -2*k*a / (z**2 - a**2)
Electric field      Ex + i*Ey = -conj(W'(z))
Induced charge      sigma(y) = eps0 * Ex(0, y) = -lambda*a / (pi*(a**2 + y**2))

Log is the principal complex logarithm (Arg in (-pi, pi]), as returned by numpy.
Its branch cut lies where (z - a)/(z + a) is real and negative, i.e. on the segment
0 <= x < a, y = 0 inside the physical region. phi and E are continuous there;
only psi jumps by 2*pi*k (a property of the chosen branch, not of the field).

Requirements: Python 3, NumPy, Matplotlib.
Running the script prints the verification tests and saves
  figure1_equipotentials_field_lines.png
  figure2_field_magnitude_surface_charge.png
in the same folder as the script.
"""

from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# 1. Parameters (SI units)
# ----------------------------------------------------------------------------
EPS0 = 8.854187817e-12                   # F/m, CODATA 2014 value (rounded)
LAMBDA = 1.0e-9                          # C/m, line charge density
A = 1.0                                  # m, distance from the plane
K = LAMBDA / (2 * np.pi * EPS0)          # k in V, Eq. (9)

# Computational domain: physical region x > 0 (the charge at z = a is masked);
# the column x = 0 is the conductor surface, used for the boundary-condition checks
X_MIN, X_MAX = 0.0, 2.5         # m
Y_MIN, Y_MAX = -1.5, 1.5        # m
H = 0.0025                      # grid spacing, m

OUT_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# 2. Model functions
# ----------------------------------------------------------------------------
def complex_potential(z):                # Eq. (10), principal Log
    """W(z) = -k Log((z - a)/(z + a)), principal branch."""
    return -K * np.log((z - A) / (z + A))


def electric_potential(x, y):
    """phi(x, y) = Re W = -k ln|(z - a)/(z + a)|, in V (no branch cut)."""
    r_plus_sq = (x - A) ** 2 + y ** 2    # squared distance to the real charge
    r_minus_sq = (x + A) ** 2 + y ** 2   # squared distance to the image charge
    return -0.5 * K * np.log(r_plus_sq / r_minus_sq)


def stream_function(x, y):
    """psi(x, y) = Im W = -k Arg((z - a)/(z + a)), principal Arg in (-pi, pi]."""
    return -K * np.angle((x + 1j * y - A) / (x + 1j * y + A))


def complex_derivative(z):               # Eq. (13), V/m
    """W'(z) = -2 k a / (z^2 - a^2), in V/m."""
    return -2 * K * A / (z**2 - A**2)


def electric_field(z):                   # Eq. (7): Ex + iEy = -conj(W')
    """Ex + i Ey = -conj(W'(z)); returns (Ex, Ey) in V/m."""
    e = -np.conj(complex_derivative(z))
    return e.real, e.imag


def sigma_analytical(y):                 # Eq. (16), C/m^2
    """Induced surface charge density on x = 0: -lambda a / (pi (a^2 + y^2)), in C/m^2."""
    return -LAMBDA * A / (np.pi * (A**2 + y**2))


# ----------------------------------------------------------------------------
# 3. Grid and fields
# ----------------------------------------------------------------------------
x = np.arange(X_MIN, X_MAX + H / 2, H)
y = np.arange(Y_MIN, Y_MAX + H / 2, H)
X, Y = np.meshgrid(x, y)                 # rows: y, columns: x
Z = X + 1j * Y

at_charge = np.isclose(X, A) & np.isclose(Y, 0.0)   # the singular grid point
Z_safe = np.where(at_charge, np.nan, Z)              # never evaluate at z = a

with np.errstate(divide="ignore", invalid="ignore"):
    W = complex_potential(Z_safe)
    PHI = electric_potential(X, Y)
    PSI = stream_function(X, Y)
    EX, EY = electric_field(Z_safe)
PHI[at_charge] = np.nan
PSI[at_charge] = np.nan
E_MAG = np.hypot(EX, EY)

dist_charge = np.abs(Z - A)
on_cut = (np.abs(Y) < 1.5 * H) & (X < A)           # strip around the branch cut
safe = (dist_charge > 0.1) & ~on_cut                # away from singularity and cut
interior = np.zeros_like(safe)
interior[1:-1, 1:-1] = True                         # central differences available

# ----------------------------------------------------------------------------
# 4. Verification tests
# ----------------------------------------------------------------------------
def report(name, value, ok):
    print(f"{name:<55s} {value:11.3e}   {'PASS' if ok else 'FAIL'}")
    assert ok, name


print(f"k = lambda/(2 pi eps0) = {K:.6f} V")
print(f"grid: {x.size} x {y.size} points, h = {H} m, "
      f"x in [{X_MIN}, {X_MAX}] m, y in [{Y_MIN}, {Y_MAX}] m\n")
print(f"{'Test':<55s} {'value':>11s}   result")

# Test 1: W = phi + i psi, with phi and psi from Eqs. (11) and (12)
m = ~at_charge
err1 = np.max(np.abs(W[m] - (PHI[m] + 1j * PSI[m]))) / K
report("1  W vs phi + i psi, Eqs. (11)-(12) (rel. to k)", err1, err1 < 1e-12)

# Test 2: W'(z) from Eq. (13) vs difference quotients of W at a few points
#         (taken along the real and the imaginary direction)
zs = np.array([0.5 + 0.5j, 1.5 - 0.7j, 2.0 + 1.0j, 0.3 - 1.2j, 1.2 + 0.4j, 2.4 - 0.2j])
d = 1e-6
dW_real = (complex_potential(zs + d) - complex_potential(zs - d)) / (2 * d)
dW_imag = (complex_potential(zs + 1j * d) - complex_potential(zs - 1j * d)) / (2j * d)
dW_exact = complex_derivative(zs)
err2 = max(np.max(np.abs(dW_real - dW_exact) / np.abs(dW_exact)),
           np.max(np.abs(dW_imag - dW_exact) / np.abs(dW_exact)))
report("2  dW/dz (both directions) vs Eq. (13) (rel.)", err2, err2 < 1e-6)

# Test 3: field from -conj(W') vs the numerical gradient of phi on the grid
dphi_dy, dphi_dx = np.gradient(PHI, H, H)               # central differences
mask3 = safe & interior & (dist_charge > 0.2)
err3 = np.hypot(-dphi_dx - EX, -dphi_dy - EY)[mask3] / E_MAG[mask3]
report("3  E from W' vs -grad phi, |z-a| > 0.2 m (rel.)", np.max(err3), np.max(err3) < 1e-3)

# Test 4: Cauchy-Riemann equations on the grid (stencils kept off the cut)
dpsi_dy, dpsi_dx = np.gradient(PSI, H, H)
mask4 = mask3 & ~((np.abs(Y) < 3 * H) & (X < A))
cr = np.maximum(np.abs(dphi_dx - dpsi_dy), np.abs(dphi_dy + dpsi_dx))[mask4] / E_MAG[mask4]
report("4  Cauchy-Riemann residuals / |E|", np.max(cr), np.max(cr) < 1e-3)

# Test 5: the grounded plane has phi(0, y) = 0
y_line = np.linspace(-50, 50, 20001)
err5 = np.max(np.abs(electric_potential(0.0, y_line)))
report("5  max |phi(0, y)| on the plane, V", err5, err5 < 1e-12)

# Test 6: on the plane the field is normal (Ey = 0) and points into it (Ex < 0)
ex0, ey0 = electric_field(1j * y_line)
bad6 = np.count_nonzero((np.abs(ey0) > 1e-12 * np.abs(ex0)) | (ex0 >= 0))
report("6  points on the plane without Ey = 0, Ex < 0", bad6, bad6 == 0)

# Test 7: sigma = eps0 Ex(0, y) agrees with Eq. (16) and is negative everywhere
sigma_from_field = EPS0 * ex0
err7 = np.max(np.abs(sigma_from_field - sigma_analytical(y_line)) / np.abs(sigma_analytical(y_line)))
report("7  eps0 Ex(0,y) vs Eq. (16) (rel.), sigma < 0", err7,
       err7 < 1e-12 and np.all(sigma_analytical(y_line) < 0))

# Test 8: sigma from the grid potential (one-sided difference at x = 0) vs Eq. (16)
dphi_dx_plane = (-3 * PHI[:, 0] + 4 * PHI[:, 1] - PHI[:, 2]) / (2 * H)
sigma_numerical = -EPS0 * dphi_dx_plane                 # sigma = -eps0 dphi/dn, n = +x
err8 = np.max(np.abs(sigma_numerical - sigma_analytical(y)) / np.abs(sigma_analytical(y)))
report("8  numerical vs analytical sigma on the grid (rel.)", err8, err8 < 1e-4)

# Test 9: total induced charge. The exact integral over the whole plane is -lambda;
#         numerically we integrate over a long but finite strip |y| <= L, so the
#         result is slightly smaller in magnitude (the far tails are missing)
L_far = 1.0e4                                           # m
y_long = np.linspace(-L_far, L_far, 2_000_001)          # step 0.01 m
q_total = np.trapezoid(sigma_analytical(y_long), y_long)
err9 = abs(q_total / (-LAMBDA) - 1)
report(f"9  trapezoid on |y| <= {L_far:.0e} m vs -lambda (rel.)", err9, err9 < 1e-3)

q_window = np.trapezoid(sigma_numerical, y)
print(f"\nE on the plane at y = 0: Ex = {electric_field(0j)[0]:.4f} V/m (exact -2k/a = {-2*K/A:.4f})")
print(f"sigma(0) = {sigma_analytical(0.0):.4e} C/m^2 (exact -lambda/(pi a))")
print(f"median of test 3 error: {np.median(err3):.2e}")
print(f"induced charge on |y| <= {L_far:.0e} m: {q_total/LAMBDA:.6f} lambda (whole plane, exact: -1 lambda)")
print(f"induced charge in the plotted window |y| <= {Y_MAX} m only: {q_window/LAMBDA:.4f} lambda "
      f"(exact {-(2/np.pi)*np.arctan(Y_MAX/A):.4f} lambda)")
print("\nAll verification tests passed.")

# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
matplotlib.rcParams.update({"font.family": "serif", "font.size": 9,
                            "mathtext.fontset": "dejavuserif"})
EXTENT = [X_MIN, X_MAX, Y_MIN, Y_MAX]


def draw_plane_and_charge(ax):
    ax.axvline(0, color="k", lw=3, zorder=5)
    ax.fill_betweenx([Y_MIN, Y_MAX], -0.08, 0, color="0.6", hatch="///", lw=0, zorder=4)
    ax.plot(A, 0, "o", ms=8, mfc="red", mec="k", zorder=6)
    ax.set_xlim(-0.08, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


# Figure 1: equipotentials (phi = const) and field lines (psi = const)
fig1, ax = plt.subplots(figsize=(4.4, 5.3))
phi_levels = [2.5, 5, 10, 15, 20, 30, 40, 60]                       # V
cs = ax.contour(X, Y, PHI, levels=phi_levels, colors="tab:blue", linewidths=1.0)
ax.clabel(cs, fmt="%g V", fontsize=7, inline_spacing=2)
n_tubes = 24                                                         # equal flux between lines
psi_levels = -K * np.pi + (2 * K * np.pi / n_tubes) * np.arange(1, n_tubes)
psi_plot = np.where(on_cut | (dist_charge < 0.02), np.nan, PSI)      # do not draw across the cut
ax.contour(X, Y, psi_plot, levels=psi_levels, colors="tab:red", linewidths=0.8, linestyles="solid")
ax.plot([0, A], [0, 0], color="tab:red", lw=0.8)                    # the field line psi = +-k pi
draw_plane_and_charge(ax)
ax.legend(handles=[Line2D([], [], color="tab:blue", label=r"equipotential, $\varphi$ = const"),
                   Line2D([], [], color="tab:red", label=r"field line, $\psi$ = const"),
                   Line2D([], [], marker="o", ls="", mfc="red", mec="k", ms=7,
                          label=r"line charge $+\lambda$ at $z=a$"),
                   Line2D([], [], color="k", lw=3, label=r"grounded plane $x=0$, $\varphi=0$")],
          loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=7, frameon=False)
fig1.tight_layout()
fig1_path = OUT_DIR / "figure1_equipotentials_field_lines.png"
fig1.savefig(fig1_path, dpi=300)

# Figure 2: (a) |E| with direction arrows, (b) induced surface charge density
fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
emag_plot = np.where(dist_charge < 0.03, np.nan, E_MAG)
im = ax_a.imshow(emag_plot, origin="lower", extent=EXTENT, cmap="viridis",
                 norm=LogNorm(vmin=5, vmax=500), interpolation="bilinear")
cb = fig2.colorbar(im, ax=ax_a, fraction=0.05, pad=0.03)
cb.set_label(r"$|\mathbf{E}|$ (V/m)")
step = 60                                                            # one arrow every 0.15 m
xq, yq = X[::step, ::step] + 0.075, Y[::step, ::step] + 0.075
keep = (np.abs(xq + 1j * yq - A) > 0.15) & (xq < X_MAX) & (yq < Y_MAX)
exq, eyq = electric_field(xq + 1j * yq)
nq = np.hypot(exq, eyq)
ax_a.quiver(xq[keep], yq[keep], (exq / nq)[keep], (eyq / nq)[keep], color="white",
            scale=26, width=0.005, headwidth=4, headlength=4, pivot="mid")
draw_plane_and_charge(ax_a)
ax_a.set_title("(a)", fontsize=9)

y_fine = np.linspace(Y_MIN, Y_MAX, 601)
ax_b.plot(y_fine, sigma_analytical(y_fine) * 1e9, "k-", lw=1.4, label=r"analytical, $-\lambda a/[\pi(a^2+y^2)]$")
sel = slice(0, None, 50)
ax_b.plot(y[sel], sigma_numerical[sel] * 1e9, "o", mfc="none", mec="tab:red", ms=5,
          label=r"numerical, $-\varepsilon_0\,\partial\varphi/\partial x$ on grid")
ax_b.set_xlabel("y (m)")
ax_b.set_ylabel(r"$\sigma$ (nC/m$^2$)")
ax_b.set_xlim(Y_MIN, Y_MAX)
ax_b.grid(alpha=0.3)
ax_b.legend(fontsize=7, loc="upper center")
ax_b.set_ylim(-0.34, -0.03)
ax_b.set_title("(b)", fontsize=9)
fig2.tight_layout()
fig2_path = OUT_DIR / "figure2_field_magnitude_surface_charge.png"
fig2.savefig(fig2_path, dpi=300)

print(f"\nSaved {fig1_path.name} and {fig2_path.name}")
if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
    plt.show()
