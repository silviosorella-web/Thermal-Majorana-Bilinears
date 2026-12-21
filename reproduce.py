"""Reproduce the numerical tables and curves for Thermal Majorana Bilinears."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from scipy.special import wofz

DATA = Path(__file__).resolve().parent / "data"
WIDTHS = (.05, .1, .15, .2, .25, .3, .5)
TEMPERATURES = (.01, .05, .1, .25, .5, 1, 2, 4, 8, 16, np.inf)
ALICE_AXES = ((1, 2, 1), (2, 0, 1), (0, 1, -1))
BOB_AXES = ((4, 5, -1), (5, 3, 1), (3, 4, 1))


class GaussianModes:
    def __init__(self, sigma):
        self.sigma = sigma
        cutoff = 12 + np.pi * sigma

        def center(sign):
            def integrand(x):
                weight = np.exp(-x*x) + np.exp(-x*x + sign*2*np.pi*sigma*x)
                return weight * np.array([x, 1])

            numerator, denominator = quad_vec(integrand, 0, cutoff, epsabs=1e-12)[0]
            return numerator / denominator

        self.center_a, self.center_b = center(-1), center(1)
        gram = 2*np.pi*sigma*quad_vec(self.spectral_gram, 0, cutoff, epsabs=1e-12)[0]
        self.norms = np.sqrt(gram.diagonal().real)
        self.vacuum = gram.imag / np.outer(self.norms, self.norms)

    def spectral_gram(self, x):
        a = np.array([1, 1j, x-self.center_a])
        b = np.array([1, -1j, x-self.center_b])
        weight = np.exp(-x*x)

        def within_wedge(seed, sign):
            overlap = np.outer(seed.conj(), seed)
            reflected_weight = np.exp(-x*x + sign*2*np.pi*self.sigma*x)
            return weight*overlap + reflected_weight*overlap.conj()

        cross = 2j*weight*np.outer(a.conj(), b).real
        return np.block([[within_wedge(a, -1), cross],
                         [cross.conj().T, within_wedge(b, 1)]])

    def half_transform(self, z):
        argument = self.sigma*z/np.sqrt(2)
        w = wofz(argument)
        derivative = -2*argument*w + 2j/np.sqrt(np.pi)
        prefactor = self.sigma*np.sqrt(np.pi/2)
        return prefactor*w, -1j*prefactor*derivative/np.sqrt(2)

    def rapidity_modes(self, theta):
        primary, auxiliary = self.half_transform(theta)
        right, auxiliary_right = self.half_transform(-theta+1j*np.pi)
        left, auxiliary_left = self.half_transform(-theta-1j*np.pi)
        return np.array([
            primary+right,
            1j*(primary-right),
            auxiliary+auxiliary_right-self.center_a*(primary+right),
            1j*(primary+left),
            primary-left,
            1j*(auxiliary+auxiliary_left-self.center_b*(primary+left)),
        ])/self.norms

    def covariance(self, beta_mass):
        if np.isinf(beta_mass):
            return self.vacuum
        if beta_mass == 0:
            return np.zeros_like(self.vacuum)
        # The correction has an exponentially small tail once beta*m*cosh(theta) > 80.
        cutoff = np.arccosh(max(1, 80/beta_mass))

        def integrand(theta):
            positive = self.rapidity_modes(theta)
            negative = self.rapidity_modes(-theta)
            boltzmann = np.exp(-beta_mass*np.cosh(theta))
            weight = -2*boltzmann/(1+boltzmann)
            return weight*(np.outer(positive.conj(), positive)
                           + np.outer(negative.conj(), negative)).imag

        return self.vacuum + quad_vec(integrand, 0, cutoff, epsabs=2e-12)[0]


def observables(covariance):
    a = covariance[0, 3]
    b = -covariance[1, 4]
    table_fields = (a, b, math.sqrt(2)*(a+b), 2*math.hypot(a,b))
    matrix = np.empty((3, 3))
    for row, (a1, a2, a_sign) in enumerate(ALICE_AXES):
        for column, (b1, b2, b_sign) in enumerate(BOB_AXES):
            matrix[row, column] = a_sign*b_sign*(
                covariance[a1,a2]*covariance[b1,b2]
                - covariance[a1,b1]*covariance[a2,b2]
                + covariance[a1,b2]*covariance[a2,b1]
            )
    singular = np.linalg.svd(matrix, compute_uv=False)
    table_bilinears = (*matrix.diagonal(), matrix[0,2], matrix[2,0],
                       2*math.hypot(matrix[0,0],matrix[1,1]), 2*np.linalg.norm(singular[:2]))
    return table_fields, table_bilinears


def crossing(modes, observable, column=-1):
    def objective(log_beta):
        return observables(modes.covariance(np.exp(log_beta)))[observable][column]-2

    if observables(modes.vacuum)[observable][column] <= 2:
        return None
    return np.exp(brentq(objective, -40, 5, xtol=1e-10))


def csv_file(name, columns, rows):
    def cell(value):
        if value is None:
            return ""
        if isinstance(value, (float, np.floating)):
            return format(value, ".12g")
        return value

    with (DATA/name).open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([cell(v) for v in row] for row in rows)


def write_figures(modes):
    for name, index, minimum, points, widths, ylabel in [
        ("fields", 0, 1e-4, 46, (.05,.1,.2,.3,.5), r"$S_\beta$"),
        ("bilinears", 1, 1e-6, 46, (.05,.1,.15,.2,.25), r"$S^{\rm bil}_\beta$"),
    ]:
        beta_grid = np.geomspace(minimum, 30, points)
        figure, axis = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        rows = []
        for width in widths:
            curve = [observables(modes[width].covariance(beta))[index][-1] for beta in beta_grid]
            axis.semilogx(beta_grid, curve, label=fr"$\sigma={width:g}$")
            rows.extend(zip([width]*len(curve), beta_grid, curve))
        axis.axhline(2, color="0.25", linestyle="--", label="Local bound")
        axis.axhline(2*np.sqrt(2), color="0.25", linestyle=":", label="Tsirelson bound")
        axis.set(xlabel=r"$\beta m$", ylabel=ylabel, ylim=(0,3), xlim=(minimum,30))
        axis.grid(alpha=.25)
        axis.legend(ncols=2, fontsize=8)
        figure.savefig(DATA/f"figure-{name}.pdf",
                       metadata={"CreationDate":None,"ModDate":None})
        plt.close(figure)
        csv_file(f"figure-{name}.csv", ("sigma","beta_m","S_beta"), rows)


def main():
    DATA.mkdir(exist_ok=True)
    modes = {width: GaussianModes(width) for width in WIDTHS}
    thermal = [observables(modes[.2].covariance(beta)) for beta in TEMPERATURES]
    csv_file("table-1-fields.csv", ("beta_m","a","b","fixed_CHSH","optimized_CHSH"),
             ((beta, *values[0]) for beta,values in zip(TEMPERATURES,thermal)))
    csv_file("table-3-bilinears.csv", ("beta_m","T11","T22","T33","T13","T31","planar_CHSH","optimized_CHSH"),
             ((beta, *values[1]) for beta,values in zip(TEMPERATURES,thermal)))

    def vacuum_at(width, which):
        return observables(GaussianModes(width).vacuum)[which][-1]

    thresholds = [brentq(lambda width: vacuum_at(width, i)-2, .2,.4) for i in (0,1)]
    field_rows = [(width, observables(modes[width].vacuum)[0][-1], crossing(modes[width],0))
                  for width in (.05,.1,.2,.3,.5)]
    field_rows.insert(-1,(thresholds[0],2,np.inf))
    csv_file("table-2-field-crossings.csv", ("sigma","vacuum_CHSH","critical_beta_m"), field_rows)
    widths = WIDTHS[:-1]
    csv_file("table-4-bilinear-crossings.csv",
             ("sigma","field_vacuum_CHSH","bilinear_vacuum_CHSH","field_critical_beta_m",
              "bilinear_critical_beta_m"),
             ((width, observables(modes[width].vacuum)[0][-1],
               observables(modes[width].vacuum)[1][-1], crossing(modes[width],0),
               crossing(modes[width],1)) for width in widths))
    csv_file("additional-checks.csv", ("quantity","value"), [
        ("critical sigma for fields", thresholds[0]),
        ("critical sigma for bilinears", thresholds[1]),
        ("field fixed settings critical beta*m at sigma=0.2", crossing(modes[.2],0,2)),
        ("bilinear vacuum CHSH at sigma=0.02", vacuum_at(.02,1)),
        ("field CHSH at sigma=0.2 and beta*m=1e-4", observables(modes[.2].covariance(1e-4))[0][-1]),
        ("bilinear CHSH at sigma=0.2 and beta*m=1e-4", observables(modes[.2].covariance(1e-4))[1][-1]),
    ])
    write_figures(modes)


if __name__ == "__main__":
    main()
