# Gaussian scalar Bell–CHSH calculation

The V6 scalar calculation uses the same positive-frequency Gaussian shape as
the Majorana construction. The width sigma is the width of the amplitude,
not of the squared amplitude. Each scalar wedge is normalized symplectically.

From a checkout of the repository, install the dependencies in the root
requirements.txt and run:

    python gaussian_scan/thermal_weyl_gaussian.py
    python gaussian_scan/thermal_weyl_gaussian.py --order 192 --cutoff 50 --output verification

The script imports the finite Weyl-sum evaluator from bosonic_scan.
The full scan and bracketed crossings are written to separate CSV files.
The value inf denotes the vacuum. A threshold is recorded only where a
sign-changing bracket was found. The Figure 3 CSV contains the exact
coordinates used in the LaTeX plot.
