# Complex Analysis in Electrostatic Field Analysis

A Python implementation of the complex-potential solution for an infinite positive
line charge near a grounded conducting plane. The project uses the **method of
images** and verifies the analytical electric field and induced surface charge
with numerical calculations.

## Physical model

- Physical region: `x > 0`
- Grounded conducting plane: `x = 0`
- Real line charge: `+lambda` at `z = a`
- Image line charge: `-lambda` at `z = -a`

The complex coordinate is `z = x + iy`. The complex potential is

\[
W(z) = -k\,\mathrm{Log}\!\left(\frac{z-a}{z+a}\right),
\qquad
k = \frac{\lambda}{2\pi\varepsilon_0}.
\]

The electric field and induced surface charge density are

\[
E_x+iE_y=-\overline{W'(z)},\qquad
W'(z)=-\frac{2ka}{z^2-a^2},
\]

\[
\sigma(y)=-\frac{\lambda a}{\pi(a^2+y^2)}.
\]

The total induced charge per unit length over the entire grounded plane is
`Q' = -lambda`.

## Parameters used

| Parameter | Value |
|---|---:|
| Line charge density, `lambda` | `1.0e-9 C/m` |
| Distance, `a` | `1.0 m` |
| Vacuum permittivity, `eps0` | `8.854187817e-12 F/m` |
| Potential coefficient, `k` | `17.975104 V` |
| Computational domain | `0 <= x <= 2.5 m`, `-1.5 <= y <= 1.5 m` |
| Grid spacing | `h = 0.0025 m` |
| Grid dimensions | `1001 x 1201` points |

The principal complex logarithm is used. Its branch cut in the physical region
lies on `y = 0`, `0 <= x < a`. The potential and electric field remain continuous
there; the stream function has a branch-dependent jump.

## Verification

The script performs **17 individual numerical checks grouped into 9 test
categories**, covering:

1. Complex potential and its real/imaginary parts.
2. Complex derivative.
3. Electric field versus the numerical gradient of the potential.
4. Cauchy–Riemann equations.
5. Grounded-plane potential boundary condition.
6. Normal electric field at the conductor.
7. Analytical surface-charge formula and sign.
8. Numerical versus analytical surface charge.
9. Induced-charge integration over a large interval and over the computational
   window.

It also performs a grid-refinement study, reducing the grid spacing from
`5 mm` to `2.5 mm`. The reported error ratios are `4.00`, `3.99`, and `4.00`,
consistent with second-order finite-difference accuracy.

Selected results from the latest execution:

- All 17 numerical checks passed.
- Maximum relative error for numerical surface charge: `4.167e-06`.
- Maximum relative error for field versus potential gradient: `5.725e-05`.
- Median field comparison error: `1.99e-06`.
- Induced charge over `|y| <= 1e6 m`: approximately `-0.99999937 lambda`.
- Induced charge in the plotted window `|y| <= 1.5 m`: approximately
  `-0.6257 lambda`.
- At the plane centre: `Ex(0, 0) = -35.9502 V/m` and
  `sigma(0) = -3.1831e-10 C/m^2`.

## Figures

### Figure 1 — Equipotentials and field lines

Blue curves are equipotential lines (`phi = constant`); red curves are field
lines (`psi = constant`). The black vertical line represents the grounded plane,
and the red marker represents the positive line charge.

![Equipotentials and field lines](figure1_equipotentials_field_lines.png)

### Figure 2 — Electric field and induced surface charge

Panel (a) shows the electric-field magnitude and direction. Panel (b) compares
the analytical surface-charge density with its numerical estimate on the grid.

![Electric field magnitude and surface charge](figure2_field_magnitude_surface_charge.png)

## Requirements

- Python 3.10 or later
- NumPy 2.0 or later
- Matplotlib 3.8 or later

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

Place the script and both figure files in the same folder, then run:

```bash
python line_charge_grounded_plane.py
```

The script prints the verification results in the terminal and saves the two
PNG figures in the same folder as the script.

## Repository contents

```text
complex-analysis-electrostatics/
├── line_charge_grounded_plane.py
├── README.md
├── requirements.txt
├── figure1_equipotentials_field_lines.png
└── figure2_field_magnitude_surface_charge.png
```

## Notes

This is an idealized two-dimensional electrostatic model: an infinitely long,
thin line charge near a perfect, infinite grounded conducting plane in vacuum.
The numerical grid is finite, so the charge integrated over the plotted window
is not the entire induced charge on the infinite plane.

The academic report is intentionally not included in this repository because
it may contain personal or university-identifying information.
