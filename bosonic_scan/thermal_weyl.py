"""Reproduce the finite-temperature scalar-field CHSH scan (requires NumPy)."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=None)
def quadrature(order):
    return np.polynomial.legendre.leggauss(order)


def packet(lam, width):
    """Return the vacuum moments and weighted rapidity integrands."""
    center = -np.log(lam) / np.pi
    x, w = quadrature(32)
    freq = center + width * x
    mean = lambda y: np.dot(w, y) / 2
    a = 1 / np.sqrt(-mean(np.expm1(-2 * np.pi * freq)))
    b = 1 / np.sqrt(mean(np.expm1(2 * np.pi * freq)))
    vacuum = np.array([
        2 * a * a - 1,
        2 * b * b + 1,
        (a - b) ** 2 + mean((a * np.exp(-np.pi * freq) - b * np.exp(np.pi * freq)) ** 2),
    ])

    def psi(z):
        return np.sqrt(width / np.pi) * np.exp(1j * center * z) * np.sinc(width * z / np.pi)

    def samples(theta):
        u = psi(theta)
        sr = psi(-theta + 1j * np.pi)
        sl = psi(-theta - 1j * np.pi)
        right = a * np.stack([u + sr, u - sr])
        left = b * np.stack([u + sl, u - sl])
        return np.stack([abs(right) ** 2, abs(left) ** 2, abs(right - left) ** 2], axis=1)

    return vacuum, samples


def moments(seed, beta_m, order, cutoff):
    vacuum, samples = seed
    if beta_m >= cutoff:
        return np.tile(vacuum, (2, 1))
    x, w = quadrature(order)
    limit = np.arccosh(cutoff / beta_m)
    theta = limit * (x + 1) / 2
    bose = 2 / np.expm1(beta_m * np.cosh(theta))
    return vacuum + limit * (samples(theta) @ (w * bose))


def polynomial(degree):
    if degree == 0:
        return np.array([1, 3, 5]), np.array([1.2, -0.3, 0.1])
    odd = np.arange(1, degree + 1, 2, dtype=float)
    weights = (-1.0) ** np.arange(len(odd)) * (1 / odd - 1 / (degree + 1))
    return odd, weights / np.sum(weights)


def cross(moment, vacuum, odd, c):
    a, b, d = moment
    va, vb, vd = vacuum
    vk = (va + vb - vd) / 2
    # Vacuum is a lower bound on every thermal quadratic form. Completing its
    # square bounds the full omitted contribution uniformly in beta.
    gap = max(0.0, 2 - abs(1 - vk / va) * odd[-1])
    omitted_bound = (abs(c).sum() ** 2
                     * (np.exp(-np.pi / 4 * va * gap**2)
                        + np.exp(-np.pi / 4 * va * (1 + vk / va)**2)) / 2)
    if omitted_bound < 1e-14:
        return np.dot(c * c, np.exp(-np.pi / 4 * d * odd**2)) / 2
    k = (a + b - d) / 2
    n = odd[None, :]
    m = odd[:, None]
    residual = max(0.0, b - k * (k / a))
    qplus = a * (m + k / a * n) ** 2 + residual * n**2
    qminus = a * (m - k / a * n) ** 2 + residual * n**2
    return c @ ((np.exp(-np.pi / 4 * qplus) + np.exp(-np.pi / 4 * qminus)) @ c) / 2


def chsh(two_moments, vacuum, poly):
    return np.sqrt(2) * sum(cross(item, vacuum, *poly) for item in two_moments)


def scan(output, order, cutoff):
    temperatures = np.r_[np.geomspace(1e-17, 10.0, 217), np.inf]
    degrees = [0, 15, 63, 127, 255, 511]
    jobs = [(lam, frac * (-np.log(lam) / np.pi), degrees)
            for lam in (0.85, 0.90, 0.95, 0.97, 0.99, 0.999, 0.9999, 0.99999)
            for frac in (0.10, 0.30, 0.70)]
    jobs += [(0.99, 0.001, degrees), (0.99999, 1e-6, [0, 511, 8191]),
             (0.999999, 1e-7, [0, 511, 8191])]
    if abs(chsh(moments(packet(0.99, 0.001), np.inf, order, cutoff),
                packet(0.99, 0.001)[0], polynomial(0)) - 2.1488540073) > 5e-10:
        raise RuntimeError("Degree-five vacuum reference failed")
    if abs(chsh(moments(packet(0.99999, 1e-6), np.inf, order, cutoff),
                packet(0.99999, 1e-6)[0], polynomial(511)) - 2.8002741385) > 5e-7:
        raise RuntimeError("Degree-511 vacuum reference failed")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "thermal_weyl_scan.csv").open("w", newline="") as curves, \
         (output / "thermal_weyl_crossings.csv").open("w", newline="") as roots:
        curve = csv.writer(curves)
        crossing = csv.writer(roots)
        curve.writerow(["lambda", "half_width", "degree", "family", "beta_m", "chsh"])
        crossing.writerow(["lambda", "half_width", "degree", "family", "beta_m", "direction"])
        for lam, width, active_degrees in jobs:
            seed = packet(lam, width)
            vacuum = seed[0]
            samples = [moments(seed, beta_m, order, cutoff) for beta_m in temperatures]
            for degree in active_degrees:
                poly = polynomial(degree)
                label = (degree or 5, "Fejer" if degree else "three-harmonic")
                values = np.array([chsh(item, vacuum, poly) for item in samples])
                curve.writerows((lam, width, *label, x, f"{y:.12g}")
                                for x, y in zip(temperatures, values))
                for index in np.flatnonzero((abs(values[:-1]) > 2) != (abs(values[1:]) > 2)):
                    lo, hi = temperatures[index:index+2]
                    increasing = abs(values[index]) < 2
                    if np.isinf(hi):
                        hi = cutoff
                    for _ in range(30):
                        mid = np.sqrt(lo * hi)
                        above = abs(chsh(moments(seed, mid, order, cutoff), vacuum, poly)) > 2
                        if above == increasing:
                            hi = mid
                        else:
                            lo = mid
                    crossing.writerow((lam, width, *label, f"{np.sqrt(lo * hi):.12g}",
                                       "up" if increasing else "down"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--order", type=int, default=128)
    parser.add_argument("--cutoff", type=float, default=45)
    args = parser.parse_args()
    scan(args.output, args.order, args.cutoff)
