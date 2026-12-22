"""Scalar CHSH with the same positive-frequency Gaussian as the Majorana sector."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import wofz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bosonic_scan"))
from thermal_weyl import chsh, moments, polynomial, quadrature


def gaussian_packet(width):
    """Use a normalized half-Gaussian spectral amplitude of width sigma."""
    nodes, weights = quadrature(64)
    t = 5 * (nodes + 1)
    weights = weights * (10 / np.sqrt(np.pi)) * np.exp(-t * t)
    freq = width * t
    a = 1 / np.sqrt(-weights @ np.expm1(-2 * np.pi * freq))
    b = 1 / np.sqrt(weights @ np.expm1(2 * np.pi * freq))
    diff = a * np.expm1(-np.pi * freq) - b * np.expm1(np.pi * freq) + (a - b)
    vacuum = np.array([2 * a * a - 1, 2 * b * b + 1,
                       (a - b) ** 2 + weights @ (diff * diff)])

    def seed(z):
        return np.sqrt(width / (2 * np.sqrt(np.pi))) * wofz(width * z / np.sqrt(2))

    def samples(theta):
        u = seed(theta)
        right_image = seed(-theta + 1j * np.pi)
        left_image = seed(-theta - 1j * np.pi)
        right = a * np.stack([u + right_image, u - right_image])
        left = b * np.stack([u + left_image, u - left_image])
        return np.stack([abs(right)**2, abs(left)**2, abs(right-left)**2], axis=1)

    return vacuum, samples


def run(output, order, cutoff):
    grid = np.unique(np.r_[np.geomspace(1e-16, 30, 217), 0.001, np.inf])
    widths = (0.00001, 0.0001, 0.001, 0.005, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "thermal_weyl_gaussian.csv").open("w", newline="") as curve_file, (
        output / "thermal_weyl_gaussian_crossings.csv"
    ).open("w", newline="") as crossing_file:
        curve = csv.writer(curve_file)
        crossings = csv.writer(crossing_file)
        curve.writerow(["sigma", "degree", "family", "beta_m", "chsh"])
        crossings.writerow(["sigma", "degree", "family", "beta_m", "direction"])
        for width in widths:
            seed = gaussian_packet(width)
            covariances = [moments(seed, x, order, cutoff) for x in grid]
            degrees = (0, 15, 63, 127, 255, 511)
            if width <= 0.0001:
                degrees += (8191,)
            for degree in degrees:
                poly = polynomial(degree)
                family = "Fejer" if degree else "three-harmonic"

                def bell(x):
                    return abs(chsh(moments(seed, x, order, cutoff), seed[0], poly)) - 2

                values = np.array([chsh(cov, seed[0], poly) for cov in covariances])
                curve.writerows((width, degree or 5, family, x, f"{value:.12g}")
                                for x, value in zip(grid, values))
                above = abs(values) > 2
                for i in np.flatnonzero(above[1:] != above[:-1]):
                    hi = grid[i + 1] if np.isfinite(grid[i + 1]) else cutoff
                    root = brentq(lambda y: bell(np.exp(y)), np.log(grid[i]), np.log(hi))
                    crossings.writerow((width, degree or 5, family, f"{np.exp(root):.12g}",
                                        "up" if above[i + 1] else "down"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--order", type=int, default=128)
    parser.add_argument("--cutoff", type=float, default=45)
    args = parser.parse_args()
    run(args.output, args.order, args.cutoff)
