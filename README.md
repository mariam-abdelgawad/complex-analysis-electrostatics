# Complex Analysis in Electrostatic Field Analysis

**Math 312 – Advanced Mathematics with Software Application**
Egypt-Japan University of Science and Technology (E-JUST), Fall 2026
Instructor: Dr. Shaimaa Mahmoud Helal

Python implementation of an infinite line charge in front of a grounded conducting plane, solved with **complex potentials** and the **method of images**.

## Team

| No. | Name |
| --- | --- |
| 1 | Malak Radwan |
| 2 | Mariam Mohammed |
| 3 | Salma Tarek |
| 4 | Nour Mohammed |
| 5 | Shaza Ahmed |

## Problem

A line charge $+\lambda$ at $z = a$ sits in front of a grounded conducting plane $x = 0$ (physical region $x > 0$). The conductor is replaced by an image charge $-\lambda$ at $z = -a$, which gives the complex potential

$$W(z) = \varphi + i\psi = -k\ \mathrm{Log} \left(\frac{z-a}{z+a}\right), \qquad k = \frac{\lambda}{2\pi\varepsilon_0}$$

| Quantity | Formula |
| --- | --- |
| Complex derivative | $W'(z) = -\dfrac{2ka}{z^2 - a^2}$ |
| Electric field | $E_x + iE_y = -\overline{W'(z)}$ |
| Induced surface charge | $\sigma(y) = -\dfrac{\lambda a}{\pi (a^2 + y^2)}$ |
| Total induced charge | $Q' = -\lambda$ per unit length |

`Log` is the principal complex logarithm. The stream function $\psi$ has a branch cut on the segment $0 \le x < a,\ y = 0$; $\varphi$ and $\mathbf{E}$ are continuous across it.

## Results

**Figure 1** – equipotentials ($\varphi$ = const, blue) and field lines ($\psi$ = const, red), with equal flux between neighbouring lines.

![Equipotentials and field lines](figure1_equipotentials_field_lines.png)

**Figure 2** – (a) field magnitude $|\mathbf{E}|$ with direction arrows, (b) induced surface charge density: analytical vs. numerical.

![Field magnitude and surface charge density](figure2_field_magnitude_surface_charge.png)

## Verification

The script runs 9 checks and stops with an assertion error if any of them fails.

| # | Test | Max. relative error |
| --- | --- | --- |
| 1 | $W$ vs. $\varphi + i\psi$ | ≤ 1.58 × 10⁻¹⁵ |
| 2 | $W'(z)$ vs. difference quotients | ≤ 2.10 × 10⁻¹⁰ |
| 3 | $\mathbf{E}$ from $W'$ vs. $-\nabla\varphi$ | ≤ 5.73 × 10⁻⁵ |
| 4 | Cauchy–Riemann residuals | ≤ 1.14 × 10⁻⁴ \|E\| |
| 5 | $\varphi = 0$ on the plane | 0 |
| 6 | $E_y = 0$, $E_x < 0$ on the plane | passes |
| 7 | $\sigma = \varepsilon_0 E_x$ vs. analytical | ≤ 4.71 × 10⁻¹⁶ |
| 8 | Numerical vs. analytical $\sigma$ on the grid | ≤ 4.17 × 10⁻⁶ |
| 9 | Total induced charge | −0.999936 λ on \|y\| ≤ 10⁴ m (exact: −λ) |

## Getting started

Requirements: Python 3, **NumPy ≥ 2.0** (the script uses `np.trapezoid`), and Matplotlib.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
python line_charge_grounded_plane.py
```

The script prints the verification table and saves both figures next to itself.

## Parameters

Defaults (edit at the top of the script):

| Symbol | Value | Meaning |
| --- | --- | --- |
| `LAMBDA` | 1.0 × 10⁻⁹ C/m | line charge density |
| `A` | 1.0 m | distance of the charge from the plane |
| `EPS0` | 8.854187817 × 10⁻¹² F/m | CODATA 2014 value |
| `H` | 2.5 mm | grid spacing (1001 × 1201 points) |

## Repository contents

```
.
├── line_charge_grounded_plane.py   # model, tests and figures
├── figure1_equipotentials_field_lines.png
├── figure2_field_magnitude_surface_charge.png
├── requirements.txt
└── README.md
```

## Limitations

- Idealised model: infinitely long thin wire, perfect infinite plane, static field in vacuum.
- The field diverges at the wire, so the grid point at $z = a$ is masked.
- Finite differences are not taken across the branch cut or very close to the wire.
- The plotted window $|y| \le 1.5$ m holds only about −0.6257 λ of the induced charge.

## References

1. E. Kreyszig, *Advanced Engineering Mathematics*, 10th ed., Wiley, 2011.
2. J. W. Brown and R. V. Churchill, *Complex Variables and Applications*, 9th ed., McGraw-Hill, 2014.
3. D. J. Griffiths, *Introduction to Electrodynamics*, 4th ed., Cambridge Univ. Press, 2017.
4. P. J. Mohr, D. B. Newell, B. N. Taylor, "CODATA recommended values of the fundamental physical constants: 2014," *Rev. Mod. Phys.* 88, 035009, 2016.
5. C. R. Harris et al., "Array programming with NumPy," *Nature* 585, 357–362, 2020.
6. J. D. Hunter, "Matplotlib: A 2D graphics environment," *Comput. Sci. Eng.* 9(3), 90–95, 2007.
