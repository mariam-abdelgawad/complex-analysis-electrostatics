# Complex Analysis in Electrostatic Field Analysis

## Project Overview

This project applies complex analysis to an electrostatic problem involving an infinite positive line charge located near a grounded conducting plane.

The method of images is used to represent the grounded plane by introducing an equivalent negative image charge. The complex potential is then used to calculate and visualize the electric field and the induced surface charge density on the conducting plane.

The project was developed as part of **Math 312 – Advanced Mathematics with Software Application** at Egypt-Japan University of Science and Technology (E-JUST).

## Mathematical Model

The physical system consists of:

- A positive infinite line charge with linear charge density λ = 1.0 × 10⁻⁹ C/m.
- The line charge is located at x = a, where a = 1 m.
- A grounded conducting plane is located at x = 0.
- An equivalent negative image charge is placed at x = −a.

The complex coordinate is:

z = x + iy

The complex potential is:

W(z) = −k Log[(z − a)/(z + a)]

where:

k = λ/(2πε₀)

The electric field is obtained from the complex derivative:

Ex + iEy = −conj(W′(z))

The induced surface charge density is calculated using:

σ(y) = −λa / [π(a² + y²)]

## Repository Contents

- **line_charge_complex_potential.py**  
  The complete Python implementation, including the complex potential calculation, electric field computation, surface charge density calculation, numerical verification, and figure generation.

- **figures/**  
  Contains the generated figures:
  - `figure1_equipotentials_field_lines.png`
  - `figure2_field_magnitude_surface_charge.png`

## Requirements

The code uses the following Python libraries:

- NumPy
- Matplotlib

Install the required libraries using:

```bash
pip install numpy matplotlib
```

## How to Run

1. Download or clone this repository.
2. Make sure Python and the required libraries are installed.
3. Run the Python script:

```bash
python line_charge_complex_potential.py
```

The script performs the calculations and numerical checks, then generates the figures.

## Numerical Verification

The implementation includes numerical checks to verify:

- The complex potential and its real and imaginary components.
- The analytical complex derivative.
- The relationship between the electric field and the potential gradient.
- The Cauchy–Riemann equations.
- The grounded-plane boundary conditions.
- The induced surface charge density.
- The total induced charge obtained through numerical integration.

All 17 individual numerical checks passed in the final execution.

## Results

The generated figures illustrate:

1. **Equipotential Curves and Electric Field Lines:** A visualization of the electrostatic potential and the corresponding electric field lines.
2. **Electric Field Magnitude and Surface Charge Density:** A visualization of the electric field magnitude and direction, together with a comparison between analytical and numerical surface charge density.

The numerical results confirm that the induced charge over the entire conducting plane approaches −λ, as predicted by the analytical solution.

## Academic Information

**Course:** Math 312 – Advanced Mathematics with Software Application  
**Project Title:** Complex Analysis in Electrostatic Field Analysis  
**University:** Egypt-Japan University of Science and Technology (E-JUST)

