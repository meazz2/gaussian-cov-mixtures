"""Two variance components for public lme4 sleepstudy reaction times."""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import gammainc, ndtri
from scipy.stats import chi2, ncx2, norm, qmc

HERE = Path(__file__).resolve().parent
LEVEL = 0.9
REGIONS = ("fitted", "kass_steffey", "moment", "corrected")


@dataclass
class Component:
    mean: np.ndarray
    parallel_variance: np.ndarray
    orthogonal_variance: np.ndarray
    weights: np.ndarray

    def sample(self, uniforms, df):
        indices = np.searchsorted(np.cumsum(self.weights), uniforms[:, 0]).clip(0, len(self.weights)-1)
        parallel = self.mean[indices] + np.sqrt(self.parallel_variance[indices]) * ndtri(uniforms[:, 1])
        orthogonal = self.orthogonal_variance[indices] * chi2.ppf(uniforms[:, 2], df)
        return parallel, orthogonal

    def grid_mass(self, x, r, weights, df):
        x_density = norm.pdf(x[None, :], self.mean[:, None],
                             np.sqrt(self.parallel_variance[:, None]))
        variance = self.orthogonal_variance[:, None]
        r_density = chi2.pdf(r[None, :] / variance, df) / variance
        return (weights * ((x_density.T * self.weights) @ r_density)).ravel()


def observations():
    records = np.genfromtxt(HERE.parent / "data/sleepstudy.csv", delimiter=",", names=True)
    subjects = np.unique(records["Subject"])
    days = np.arange(2, 10)
    centered = days - days.mean()
    data = np.stack([records["Reaction"][(records["Subject"] == s) & (records["Days"] >= 2)]
                     for s in subjects])
    assert data.shape == (18, 8)
    basis = np.stack([np.ones(len(days))/np.sqrt(len(days)), centered/np.linalg.norm(centered)],
                     axis=1)
    projected = data @ basis
    residuals = data - projected @ basis.T
    dof = residuals.shape[0] * (residuals.shape[1] - basis.shape[1])
    energy = ((projected - projected.mean(axis=0))**2).sum(axis=0)
    prior_energy = np.array([len(days)*30.**2, np.sum(centered**2)*5.**2])
    return energy, prior_energy, np.sum(residuals**2), dof, len(subjects)-1


def posterior_block(rank, energy, reference, width, order):
    def criterion(t):
        s = np.exp(t)
        sref = s * reference
        h = sref/(1+sref)
        likelihood = (rank * np.log1p(sref) + energy/(1+sref))/2
        score = (rank*h - energy*h*(1-h))/2
        hessian = (rank*h*(1-h) - energy*h*(1-h)*(1-2*h))/2
        if width is None:
            return likelihood + t**2/8, score + t/4, hessian + 1/4
        return (likelihood + width*(s-t)/2, score+width*(s-1)/2, hessian+width*s/2)

    grid = np.linspace(-28, 12, 401)
    gradients = criterion(grid)[1]
    roots = [brentq(lambda t: criterion(t)[1], x, y) for x, y, a, b in
             zip(grid[:-1], grid[1:], gradients[:-1], gradients[1:]) if a <= 0 < b]
    assert roots
    mode = min(roots, key=lambda t: criterion(t)[0])
    info = criterion(mode)[2]
    assert info > 0
    hf = reference * np.exp(mode)/(1+reference*np.exp(mode))
    lg, lw = gauss_grid(order)
    t = 20 * lg - 8
    exponents = -criterion(t)[0]
    prob = lw * np.exp(exponents - max(exponents))
    prob /= prob.sum()
    smoother = reference*np.exp(t)/(1+reference*np.exp(t))
    avg = prob @ smoother
    var = prob @ (smoother-avg)**2
    derivative = hf * (1-hf)
    magnitude = np.sqrt(energy/hf)

    def gaussian(shift, pv, ov):
        return Component(np.array([shift]), np.array([pv]), np.array([ov]), np.ones(1))

    hg, hw = np.polynomial.hermite.hermgauss(100)
    laplace_sref = reference * np.exp(mode + np.sqrt(2/info)*hg)
    laplace_h = laplace_sref/(1+laplace_sref)
    models = {
        "full": Component((smoother-hf)*magnitude, smoother/hf, smoother/hf, prob),
        "fitted": gaussian(0., 1., 1.),
        "kass_steffey": gaussian(0., 1+energy*derivative**2/(info*hf), 1.),
        "moment": gaussian((avg-hf)*magnitude, (avg+energy*var)/hf, avg/hf),
        "laplace_log": Component((laplace_h-hf)*magnitude, laplace_h/hf, laplace_h/hf, hw/np.sqrt(np.pi)),
    }
    return hf, derivative, info, np.exp(mode), models


@lru_cache
def gauss_grid(order):
    return leggauss(order)


def overlap_two_blocks(p1, q1, p2, q2):
    """Sum min(p1*p2, q1*q2) using an ordered likelihood ratio in block two."""
    ratio = np.divide(p2, q2, out=np.full_like(p2, np.inf), where=q2 > 0)
    indices = np.argsort(ratio)
    threshold = np.divide(q1, p1, out=np.full_like(p1, np.inf), where=p1 > 0)
    count = np.searchsorted(ratio[indices], threshold, side="right")
    cum_p = np.concatenate(([0.], np.cumsum(p2[indices])))
    cum_q = np.concatenate(([0.], np.cumsum(q2[indices])))
    return p1 @ cum_p[count] + q1 @ (cum_q[-1] - cum_q[count])


def tv_distances(blocks, rank, order):
    xg, wg = gauss_grid(order)
    outputs = []
    mass_error = 0.
    for _, _, _, _, laws in blocks:
        radius_x = max(np.max(abs(a.mean) + 11*np.sqrt(a.parallel_variance)) for a in laws.values())
        radius_r = chi2.ppf(1-1e-13, rank-1)*max(max(a.orthogonal_variance) for a in laws.values())
        weights = np.outer(wg, wg) * radius_x * radius_r / 2
        grid = {name: model.grid_mass(radius_x*xg, radius_r*(1+xg)/2, weights, rank-1)
                for name, model in laws.items()}
        mass_error = max(mass_error, max(abs(w.sum()-1) for w in grid.values()))
        outputs.append(grid)
    a, b = outputs
    tv = {f"tv_{method}": 1-overlap_two_blocks(a["full"], a[method], b["full"], b[method])
          for method in ("fitted", "kass_steffey", "moment", "laplace_log")}
    return tv, mass_error


def region_contents(blocks, rank, power=16, repetitions=8):
    summaries = []
    for seed in range(repetitions):
        uniforms = qmc.Sobol(d=6, scramble=True, seed=92318+seed).random_base2(power)
        # The parallel coordinate is measured from the fitted mean in units
        # of sqrt(h). Only the moment-matched ball uses the marginal mean.
        # Evaluate the Gaussian quantile and hierarchical content about the
        # same center, using common random numbers for all comparisons.
        def losses(draw_from, center):
            terms = []
            for j, (h, _, _, _, models) in enumerate(blocks):
                x, r = samples[j][draw_from]
                offset = models[center].mean.item()
                terms.append(h*((x - offset)**2 + r))
            return np.stack([terms[0], terms[1], terms[0]+terms[1]])

        distributions = ("full", "fitted", "kass_steffey", "moment")
        samples = [{m: models[m].sample(uniforms[:, 3*j:3*(j+1)], rank-1)
                    for m in distributions}
                   for j, (_, _, _, _, models) in enumerate(blocks)]
        # Each comparison uses the squared Euclidean distance.
        full = losses("full", "fitted")
        full_mm = losses("full", "moment")
        qs = {m: np.quantile(losses(m, m), LEVEL, axis=1)
              for m in distributions if m != "full"}
        corrections = []
        for group in ((0,), (1,), (0, 1)):
            v = sum(2*rank*blocks[j][0]**2 for j in group)
            e = sum((rank*blocks[j][1])**2/blocks[j][2] for j in group)
            corrections.append(ndtri(LEVEL)*(np.sqrt(v+e)-np.sqrt(v)))
        qs["corrected"] = qs["fitted"]+corrections
        summaries.append([((full_mm if m == "moment" else full) <= qs[m][:, None]).mean(axis=1)
                          for m in REGIONS])
    values = np.array(summaries)
    return values.mean(axis=0), values.std(axis=0, ddof=1)/np.sqrt(repetitions)


def gaussian_threshold(eigenvalues):
    """Quantile of a weighted sum of independent chi-square(1) variables.

    Expand the Laplace transform as a mixture of gamma laws with common
    scale twice the smallest eigenvalue. Stop when the omitted mass is
    below 1e-13. All eigenvalues in this study are strictly positive.
    """
    lam = np.asarray(eigenvalues)
    b = lam.min()
    ratios = 1 - b/lam
    weights = [np.sqrt(b/lam).prod()]
    coefficients = []
    for k in range(1, 1001):
        coefficients.append(np.sum(ratios**k)/2)
        weights.append(np.dot(weights, coefficients[::-1])/k)
        if abs(1 - sum(weights)) < 1e-13:
            break
    else:
        raise ArithmeticError("Gaussian quantile series did not converge")
    shapes = lam.size/2 + np.arange(len(weights))
    return brentq(lambda x: np.dot(weights, gammainc(shapes, x/(2*b))) - LEVEL,
                  0, lam.max()*chi2.ppf(0.9999, lam.size))


def integrated_contents(blocks, rank, order):
    """Hierarchical probabilities of the four methods' Euclidean regions."""
    grid, weights = gauss_grid(order)
    result = []
    for method in REGIONS:
        base = "fitted" if method == "corrected" else method
        eigenvalues, mixtures = [], []
        for h, _, _, _, models in blocks:
            gaussian, full = models[base], models["full"]
            # Undo the fitted standardization, retaining the appropriate
            # center for both the Gaussian and the hierarchical distribution.
            eigenvalues.append(h*np.r_[gaussian.parallel_variance.item(),
                                       np.repeat(gaussian.orthogonal_variance.item(), rank-1)])
            active = full.weights > 1e-15
            assert full.weights[~active].sum() < 1e-12
            shift = full.mean[active] - gaussian.mean.item()
            scale = full.parallel_variance[active]
            mixtures.append((full.weights[active], h*scale, shift**2/scale))

        def mixture(j, x, density=False):
            mass, scale, ncp = mixtures[j]
            z = np.asarray(x)[..., None] / scale
            values = (np.exp(ncx2.logpdf(z, rank, ncp))/scale if density
                      else ncx2.cdf(z, rank, ncp))
            return values @ mass

        row = []
        for group in ((0,), (1,), (0, 1)):
            q = gaussian_threshold(np.concatenate([eigenvalues[j] for j in group]))
            if method == "corrected":
                v = sum(2*rank*blocks[j][0]**2 for j in group)
                e = sum((rank*blocks[j][1])**2/blocks[j][2] for j in group)
                q += ndtri(LEVEL)*(np.sqrt(v+e)-np.sqrt(v))
            if len(group) == 1:
                row.append(mixture(group[0], q))
            else:
                # Conditional on Y the two block losses are independent.
                u = q*(1+grid)/2
                row.append(q/2 * (weights @ (mixture(0, u, True)*mixture(1, q-u))))
        result.append(row)
    return np.array(result)


def analyze(variance, raw_energy, prior_energy, rank, width):
    blocks = [posterior_block(rank, energy/variance, reference/variance, width, 360)
              for energy, reference in zip(raw_energy, prior_energy)]
    tv, mass_error = tv_distances(blocks, rank, 448)
    coarse, _ = tv_distances(blocks, rank, 256)
    fewer_nodes = [posterior_block(rank, energy/variance, reference/variance, width, 240)
                   for energy, reference in zip(raw_energy, prior_energy)]
    scale_coarse, _ = tv_distances(fewer_nodes, rank, 448)
    refine = max(max(abs(tv[k]-coarse[k]), abs(tv[k]-scale_coarse[k])) for k in tv)
    sobol, mcse = region_contents(blocks, rank)
    means = integrated_contents(blocks, rank, 192)
    check = integrated_contents(fewer_nodes, rank, 128)
    refinement = np.max(abs(means-check))
    discrepancy = np.max(abs(means-sobol))
    assert refinement < 2e-6 and discrepancy < 3e-4
    hs = np.array([b[0] for b in blocks])
    info = np.array([b[2] for b in blocks])
    e = (rank*np.array([b[1] for b in blocks]))**2 / info
    v = 2*rank*hs**2
    row = dict(prior="fixed" if width is None else "chi_square", sigma=np.sqrt(variance),
               m=width if width else 0, D=2*rank, scale_level=blocks[0][3],
               scale_slope=blocks[1][3], residual_spectrum=rank*np.sum((1+prior_energy/variance)**-2),
               fitted_residual_spectrum=rank*np.sum((1-hs)**2),
               eta_level=e[0]/v[0], eta_slope=e[1]/v[1], eta_joint=e.sum()/v.sum(),
               **tv, tv_mass_error=mass_error, tv_refinement=refine,
               region_refinement=refinement, region_sobol_difference=discrepancy)
    for i, method in enumerate(REGIONS):
        for j, metric in enumerate(("level", "slope", "joint")):
            row[f"content_{method}_{metric}"] = means[i, j]
            row[f"sobol_{method}_{metric}"] = sobol[i, j]
            row[f"mcse_{method}_{metric}"] = mcse[i, j]
    return row


def write_region_table(rows, output):
    """Reproduce the six rows of the reaction-time probability table."""
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Prior & Region & Plug-in & Kass--Steffey & Moment match & Adjusted \\",
             r"\midrule"]
    for i, (label, row) in enumerate(zip(("Fixed lognormal", r"\(\chi^2_{34}/34\)"), rows[:2])):
        if i:
            lines.append(r"\midrule")
        for name, metric in (("Level", "level"), ("Trend", "slope"), ("Joint", "joint")):
            values = [f"{row[f'content_{method}_{metric}']:.4f}" for method in REGIONS]
            lines.append(" & ".join([label, name, *values]) + r" \\")
            label = ""
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output/"sleepstudy_regions.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def reproduce(output):
    # Verify the ordered overlap calculation independently on a tiny tensor grid.
    p = np.array([.2, .3, .5])
    q = np.array([.1, .4, .5])
    x = np.array([.2, .8])
    y = np.array([.6, .4])
    np.testing.assert_allclose(overlap_two_blocks(p, q, x, y),
                               np.minimum(np.outer(p, x), np.outer(q, y)).sum())
    energy, prior, rss, dof, rank = observations()
    plug_in = rss/dof
    lower, upper = rss/chi2.ppf([.975, .025], dof)
    rows = [analyze(plug_in, energy, prior, rank, width) for width in (None, 2*rank)]
    rows.extend(analyze(v, energy, prior, rank, None) for v in (lower, upper))
    write_region_table(rows, output)
    for row in rows:
        print(row, flush=True)
    with (output/"sleepstudy_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"results")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    reproduce(args.output)
