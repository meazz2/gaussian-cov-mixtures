"""Full-law conditional TV for six approximations to the same flat posterior."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, softmax
from scipy.stats import chi2, norm

LAM = KAPPA = 0.25
BOX = (1 / 16, 16.)
RANKS = (256, 1024, 4096, 16384)
METHODS = ("fitted", "computable", "moment", "laplace_log", "laplace", "linearized")


def fit(rank, energy):
    m = round(KAPPA * rank)

    def score(scale):
        den = 1 + LAM * scale
        return (m * (1 - 1 / scale) + rank * LAM / den - energy * LAM / den**2) / 2

    assert score(BOX[0]) < 0 < score(BOX[1]), "fit outside the fixed box"
    scale = brentq(score, *BOX, xtol=1e-14)
    den = 1 + LAM * scale
    info = (m / scale**2 - rank * LAM**2 / den**2 + 2 * energy * LAM**2 / den**3) / 2
    assert info > 0
    return m, scale, info


@lru_cache
def grids(order, refined):
    nodes, weights = leggauss(order)
    tn, tw = leggauss(320 if refined else 240)
    hn, hw = hermgauss(128 if refined else 100)
    return (14 * nodes, 26 * nodes, 364 * np.outer(weights, weights),
            tn, tw, hn, hw / np.sqrt(np.pi))


def diagnostics(rank, energy, order, refined=False):
    x, y, weights, tn, tw, hn, hw = grids(order, refined)
    m, scale, info = fit(rank, energy)
    sl = LAM * scale
    hf = sl / (1 + sl)
    grad = LAM / (1 + sl)**2
    normal_sd = info**-0.5
    log_radius = (20 if refined else 17) * normal_sd / scale
    t = np.log(scale) + log_radius * tn
    s = np.exp(t)
    h = LAM * s / (1 + LAM * s)
    prob = softmax(-0.5 * (m * (s-t) + rank * np.log1p(LAM*s)
                           + energy / (1 + LAM*s)) + np.log(tw))
    avg = prob @ h
    var = prob @ (h - avg)**2
    magnitude = np.sqrt(energy / hf)
    df = rank - 1
    radial_sd = np.sqrt(2 * df)
    radial = df + radial_sd * y

    def density(shift, parallel, orthogonal, mix):
        px = norm.pdf(x[None, :], loc=shift[:, None], scale=np.sqrt(parallel[:, None]))
        py = radial_sd * chi2.pdf(radial[None, :] / orthogonal[:, None], df) / orthogonal[:, None]
        return (px.T * mix) @ py

    def gaussian(shift, parallel, orthogonal):
        return density(np.array([shift]), np.array([parallel]), np.array([orthogonal]), np.ones(1))

    def conditional(hs, mix):
        return density((hs - hf) * magnitude, hs/hf, hs/hf, mix)

    full = conditional(h, prob)
    lows, ups = (np.array(BOX) - scale) / normal_sd
    normal_radius = 14. if refined else 12.
    left, right = max(-normal_radius, lows), min(normal_radius, ups)
    t_standard = (left + right) / 2 + (right - left) * tn / 2
    conditioned_weights = norm.pdf(t_standard) * tw * (right-left) / (2 * (ndtr(ups)-ndtr(lows)))
    laplace_s = scale + normal_sd * t_standard
    laplace_h = LAM * laplace_s / (1 + LAM * laplace_s)
    log_laplace_s = scale * np.exp(np.sqrt(2) * normal_sd * hn / scale)
    log_laplace_h = LAM * log_laplace_s / (1 + LAM * log_laplace_s)
    delta = np.sqrt(2) * normal_sd * hn
    linear_shape = (1 + grad * delta / (2 * hf))**2
    distributions = {
        "fitted": gaussian(0., 1., 1.),
        "computable": gaussian(0., 1 + magnitude**2 * grad**2 / info, 1.),
        "moment": gaussian((avg-hf)*magnitude, (avg+energy*var)/hf, avg/hf),
        "laplace_log": conditional(log_laplace_h, hw),
        "laplace": conditional(laplace_h, conditioned_weights),
        "linearized": density(magnitude * grad * delta, linear_shape, linear_shape, hw),
    }
    scores = {name: 0.5*np.sum(weights*abs(full-dist)) for name, dist in distributions.items()}
    mass_error = max(abs(1-np.sum(weights*g)) for g in (full,*distributions.values()))
    return dict(rank=rank, energy=energy, scale=scale, information=info,
                mass_error=mass_error, **scores)



def normal_tv(mean, variance):
    """TV from a wider normal to standard normal, using their two density crossings."""
    a = 1 - 1 / variance
    b = mean / variance
    c = -np.log(variance) - mean**2 / variance
    discriminant = np.sqrt(b**2 - a*c)
    low, high = (-b-discriminant)/a, (-b+discriminant)/a
    sd = np.sqrt(variance)
    return (ndtr(high) - ndtr(low)) - (ndtr((high-mean)/sd) - ndtr((low-mean)/sd))


def score_limits():
    h = LAM/(1+LAM)
    q = 1-h
    linear = 2*h*q/(KAPPA+h**2)
    quadratic = q**2/(KAPPA+h**2)
    regression = np.sqrt(linear*quadratic/(1+linear))
    radial_variance = 1+quadratic
    conditional_variance = radial_variance-regression**2

    def score_integrand(u):
        return norm.pdf(u) * normal_tv(regression*u, conditional_variance)

    base = quad(score_integrand, -8, 8, epsabs=1e-9)[0]
    refined = quad(score_integrand, -10, 10, epsabs=1e-12)[0]
    return dict(fitted=normal_tv(0, 1+linear+quadratic), computable=refined,
                moment=refined, radius=normal_tv(0, radial_variance),
                score_correlation=regression/np.sqrt(radial_variance),
                refinement_change=abs(base-refined))

def summarize(samples):
    rows = []
    for rank in RANKS:
        cell = [row for row in samples if row["rank"] == rank]
        for method in METHODS:
            values = np.array([row[method] for row in cell])
            q10, med, q90 = np.quantile(values, [.10, .50, .90])
            rows.append(dict(rank=rank, method=method, replicates=len(values), mean=values.mean(),
                             se=values.std(ddof=1)/np.sqrt(len(values)), q10=q10, median=med, q90=q90))
    return rows


def save(output, name, rows):
    with (output / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def reproduce(replicates, checks, output):
    fixed, repeated, refinement, paired = [], [], [], []
    for rank in RANKS:
        fixed_coarse = diagnostics(rank, rank*(1+LAM), 384)
        fixed_fine = diagnostics(rank, rank*(1+LAM), 640, refined=True)
        fixed.append(fixed_fine)
        refinement.append(dict(rank=rank, sample="fixed", checked=1,
                               mass_error=fixed_fine["mass_error"],
                               **{col: abs(fixed_coarse[col]-fixed_fine[col]) for col in METHODS}))
        rng = np.random.default_rng(82491 + rank)
        energies = rng.noncentral_chisquare(rank, rank * LAM, size=replicates)
        values, differences, fine_mass = [], [], []
        for index, energy in enumerate(energies):
            row = diagnostics(rank, energy, 256)
            if index < checks:
                finer = diagnostics(rank, energy, 512, refined=True)
                differences.append([abs(row[col]-finer[col]) for col in METHODS])
                fine_mass.append(finer["mass_error"])
            values.append(dict(replicate=index, **row))
        repeated.extend(values)
        for comparator in ("laplace", "linearized"):
            diff = np.array([row[comparator]-row["laplace_log"] for row in values])
            paired.append(dict(rank=rank, comparison=comparator, replicates=replicates,
                               difference=diff.mean(), se=diff.std(ddof=1)/np.sqrt(replicates)))
        refinement.append(dict(rank=rank, sample="repeated", checked=checks,
                               mass_error=max(fine_mass),
                               **dict(zip(METHODS,np.max(differences,axis=0)))))
        print("rank",rank,"fixed", fixed[-1],"paired", paired[-2:],"refinement",refinement[-1],flush=True)
    save(output, "tv_conditioned.csv", fixed)
    save(output, "tv_replicates.csv", repeated)
    save(output, "tv_sampling_summary.csv", summarize(repeated))
    save(output, "tv_paired_summary.csv", paired)
    save(output, "tv_refinement.csv", refinement)
    save(output, "tv_score_limits.csv", [score_limits()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--check", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.replicates < 2 or not 1 <= args.check <= args.replicates:
        parser.error("provide at least two responses and at least one refinement")
    args.output.mkdir(parents=True, exist_ok=True)
    reproduce(args.replicates, args.check, args.output)
