# Thermal scalar-field Weyl-polynomial scan
Requires Python 3 and NumPy. Run `python3 thermal_weyl.py` from this directory to regenerate the two CSV files. For the quadrature check, run `python3 thermal_weyl.py --order 192 --cutoff 50 --output verification`.

- `thermal_weyl_scan.csv` gives the signed CHSH expectation as a function of the center parameter lambda, absolute half-width, polynomial family and degree, and dimensionless inverse temperature beta*m. The entry `inf` denotes the vacuum.
- `thermal_weyl_crossings.csv` provides refined brackets' crossing estimates for the absolute CHSH value of two. The direction is given with increasing inverse temperature. Only sign changes found on the scan grid are listed.

The script checks the published degree-five and degree-511 vacuum benchmarks from Eur. Phys. J. C 86, 1224 (2026), DOI 10.1140/epjc/s10052-026-16508-z.
