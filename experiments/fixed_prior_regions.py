"""Flat spectrum with a fixed standard normal prior on log scale."""
import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import ndtri, softmax
from scipy.stats import chi2, ncx2

LEVEL = 0.90
LAM = 0.25


def comparisons(rank, energy, aligned_y, amplitude, refine=False):
    def derivatives(t):
        h = LAM * np.exp(t) / (1 + LAM * np.exp(t))
        q = 1 - h
        score = t + (rank * h - energy * h * q) / 2
        info = 1 + (rank * h * q - energy * h * q * (1 - 2 * h)) / 2
        return score, info

    fitted = np.array([brentq(lambda t: t + (rank - x / (1 + LAM*np.exp(t))) *
                             (LAM*np.exp(t)/(1 + LAM*np.exp(t))) / 2, -12, 6)
                       for x in energy])
    _, info = derivatives(fitted)
    assert np.all(info > 0), "nonpositive curvature at the fit"
    width = 18 if refine else 14
    nodes, weights = leggauss(256 if refine else 160)
    t = fitted[:, None] + width * nodes / np.sqrt(info[:, None])
    sl = LAM * np.exp(t)
    h = sl / (1 + sl)
    density = -(t**2 + rank * np.log1p(sl) + energy[:, None] / (1 + sl)) / 2
    prob = softmax(density + np.log(weights), axis=1)
    hb = (prob * h).sum(axis=1)
    vh = (prob * (h - hb[:, None])**2).sum(axis=1)
    hf = LAM * np.exp(fitted) / (1 + LAM * np.exp(fitted))
    z, gw = hermgauss(100 if refine else 64)
    z2 = 2 * z**2
    gw /= np.sqrt(np.pi)
    moment_weight = hb + vh * energy
    error = hb**2 * energy - 2 * hb * aligned_y * amplitude + amplitude**2
    fit_error = hf**2 * energy - 2 * hf * aligned_y * amplitude + amplitude**2
    nc = (h - hb[:, None])**2 * energy[:, None] / h

    def moment_cdf(radii):
        return chi2.cdf((radii[:, None] - moment_weight[:, None] * z2) / hb[:, None], rank - 1) @ gw

    def mixture_cdf(radii):
        return (prob * ncx2.cdf(radii[:, None] / h, rank, nc)).sum(axis=1)

    gaussian_q = np.array([brentq(lambda r: chi2.cdf((r - v * z2) / hb_i, rank-1) @ gw - LEVEL,
                                  0, 4 * rank * hb_i + 30 * v)
                           for hb_i, v in zip(hb, moment_weight)])
    fitted_v = 2 * rank * hf**2
    grad_t = rank * hf * (1 - hf)
    corrected_q = hf * chi2.ppf(LEVEL, rank) + ndtri(LEVEL) * (
        np.sqrt(fitted_v + grad_t**2 / info) - np.sqrt(fitted_v)
    )
    return np.column_stack((mixture_cdf(gaussian_q), moment_cdf(error), mixture_cdf(error),
                            fit_error - corrected_q))


def run(rank, replicates, check, output):
    rng = np.random.default_rng(154320 + rank)
    amplitude = np.sqrt(rank * LAM)
    aligned_y = amplitude + rng.normal(size=replicates)
    energy = aligned_y**2 + rng.chisquare(rank - 1, size=replicates)
    raw = comparisons(rank, energy, aligned_y, amplitude)
    refined = comparisons(rank, energy[:check], aligned_y[:check], amplitude, True) if check else raw[:0]
    decision = np.column_stack((raw[:, 1:3] <= LEVEL, raw[:, 3] <= 0))
    refined_decision = np.column_stack((refined[:, 1:3] <= LEVEL, refined[:, 3] <= 0))
    np.save(output / f"fixed_prior_{rank}.npy", raw)
    change = np.max(abs(refined - raw[:check]), initial=0, axis=0)
    full = decision[:, 1].astype(float)
    corr_gap = decision[:, 2] - full
    moment_gap = decision[:, 0] - full
    result = dict(rank=rank, replicates=replicates, checked=check, content=raw[:, 0].mean(),
                  moment=decision[:, 0].mean(), full=full.mean(), corrected=decision[:, 2].mean(),
                  moment_disagreement=np.mean(abs(moment_gap)),
                  corrected_disagreement=np.mean(abs(corr_gap)),
                  moment_gap_se=moment_gap.std(ddof=1)/np.sqrt(replicates),
                  corrected_gap_se=corr_gap.std(ddof=1)/np.sqrt(replicates),
                  max_cdf_refinement=max(change[:3]), max_radius_margin_refinement=change[3],
                  refinement_changes=np.count_nonzero(decision[:check] != refined_decision))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", nargs="+", type=int, default=[1024, 4096, 16384])
    parser.add_argument("--replicates", type=int, default=2048)
    parser.add_argument("--check", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.replicates < 2 or not 0 <= args.check <= args.replicates or min(args.ranks) < 16:
        parser.error("use ranks >= 16, at least two replicates and a valid refinement count")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [run(rank, args.replicates, args.check, args.output) for rank in args.ranks]
    with (args.output / "fixed_prior_summary.csv").open("w", newline="") as file:
        out = csv.DictWriter(file, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
