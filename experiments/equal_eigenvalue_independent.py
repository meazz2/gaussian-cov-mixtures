"""Check the flat-spectrum limits and finite-rank regions by scalar quadrature."""

import argparse
import csv
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_hermite, roots_legendre
from scipy.stats import chi2, ncx2

LAMBDA = 0.25
KAPPA = 0.25
LOCAL_TRUTH = 0.9167583082
LEVEL = 0.90
RANK = 16_384
REPLICATES = 8_192
SEED = 20261216


def normal_probability(value):
    return quad(lambda x: exp(-x * x / 2) / sqrt(2 * pi), -np.inf, value,
                epsabs=2e-13, epsrel=2e-13)[0]


def limiting_probabilities():
    h = LAMBDA / (1 + LAMBDA)
    q = 1 - h
    curvature = (KAPPA + h * h) / 2
    radial_variance = 2 * h * h
    scale_derivative = h * q
    scale_variance = scale_derivative**2 / curvature
    score_effect = scale_variance / 2
    bias = -LOCAL_TRUTH * (q * q - score_effect)
    sampling_sd = sqrt(2 * (h * h - score_effect)**2
                       + 4 * LAMBDA * (h * q + score_effect)**2)
    z = brentq(lambda x: normal_probability(x) - LEVEL, -8, 8)
    return np.array([
        normal_probability(z * sqrt(radial_variance / (radial_variance + scale_variance))),
        normal_probability((bias + z * sqrt(radial_variance)) / sampling_sd),
        normal_probability((bias + z * sqrt(radial_variance + scale_variance)) / sampling_sd),
    ])


def exact_region_probabilities(parallel_noise, perpendicular_energy, nodes, window):
    """Evaluate finite-rank posterior CDFs on one batch of simulated responses."""
    rank = RANK
    m = KAPPA * rank
    signal = sqrt(rank * LAMBDA + LOCAL_TRUTH * sqrt(rank))
    energy = (signal + parallel_noise)**2 + perpendicular_energy

    def log_scale_derivative(log_scale):
        scale = np.exp(log_scale)
        observation_var = 1 + LAMBDA * scale
        contraction = 1 - 1 / observation_var
        return (m * (1 - scale) + contraction * (energy / observation_var - rank)) / 2

    lower = np.full_like(energy, -1.0)
    upper = np.full_like(energy, 1.0)
    assert np.all(log_scale_derivative(lower) > 0)
    assert np.all(log_scale_derivative(upper) < 0)
    for _ in range(42):
        center = (lower + upper) / 2
        increasing = log_scale_derivative(center) > 0
        lower = np.where(increasing, center, lower)
        upper = np.where(increasing, upper, center)

    t_nodes, t_weights = roots_legendre(nodes)
    asymptotic_sd = sqrt(2 / (rank * (KAPPA + (LAMBDA / (1 + LAMBDA))**2)))
    log_scales = ((lower + upper)[:, None] / 2
                  + window * asymptotic_sd * t_nodes[None, :])
    scales = np.exp(log_scales)
    observation_var = 1 + LAMBDA * scales
    contraction = 1 - 1 / observation_var
    log_kernel = (m * (log_scales - scales) - rank * np.log(observation_var)
                  - energy[:, None] / observation_var) / 2
    weights = np.exp(log_kernel - log_kernel.max(axis=1, keepdims=True)) * t_weights
    weights /= weights.sum(axis=1, keepdims=True)
    mean_h = np.sum(weights * contraction, axis=1)
    centered_h = contraction - mean_h[:, None]
    var_h = np.sum(weights * centered_h**2, axis=1)
    gaussian_axis_var = mean_h + energy * var_h

    hermite_nodes, hermite_weights = roots_hermite(nodes)
    squared_axis = 2 * hermite_nodes**2
    axis_weights = hermite_weights / sqrt(pi)

    def gaussian_cdf(radius):
        bulk_threshold = ((radius[:, None] - gaussian_axis_var[:, None] * squared_axis)
                          / mean_h[:, None])
        return chi2.cdf(bulk_threshold, rank - 1) @ axis_weights

    def mixture_cdf(radius):
        noncentrality = centered_h**2 * energy[:, None] / contraction
        return np.sum(weights * ncx2.cdf(radius[:, None] / contraction, rank, noncentrality),
                      axis=1)

    lower = np.zeros_like(energy)
    upper = ((rank - 1) * mean_h + gaussian_axis_var
             + 10 * np.sqrt(2 * ((rank - 1) * mean_h**2 + gaussian_axis_var**2)))
    for _ in range(43):
        radius = (lower + upper) / 2
        too_small = gaussian_cdf(radius) < LEVEL
        lower = np.where(too_small, radius, lower)
        upper = np.where(too_small, upper, radius)

    truth_loss = ((mean_h * (signal + parallel_noise) - signal)**2
                  + mean_h**2 * perpendicular_energy)
    return np.column_stack((mixture_cdf((lower + upper) / 2),
                            gaussian_cdf(truth_loss), mixture_cdf(truth_loss)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    limiting = limiting_probabilities()
    assert np.array_equal(np.round(limiting, 3), [0.763, 0.289, 0.711])

    rng = np.random.default_rng(SEED)
    z = rng.standard_normal(REPLICATES)
    w = rng.chisquare(RANK - 1, REPLICATES)
    estimates = np.concatenate([exact_region_probabilities(z[i:i + 256], w[i:i + 256], 80, 11)
                                for i in range(0, REPLICATES, 256)])
    # Include extreme draws and samples nearest the two region boundaries.
    refinement_rows = np.unique(np.concatenate((np.argsort(np.abs(z))[-12:],
        np.argsort(np.abs(estimates[:, 1] - LEVEL))[:12],
        np.argsort(np.abs(estimates[:, 2] - LEVEL))[:12])))
    refined = exact_region_probabilities(z[refinement_rows], w[refinement_rows], 160, 14)
    max_cdf_change = np.max(np.abs(refined - estimates[refinement_rows]))
    assert max_cdf_change < 1e-8, max_cdf_change
    assert np.array_equal(refined[:, 1:] <= LEVEL, estimates[refinement_rows, 1:] <= LEVEL)
    estimates[:, 1:] = estimates[:, 1:] <= LEVEL
    means = estimates.mean(axis=0)
    mcse = estimates.std(axis=0, ddof=1) / sqrt(REPLICATES)

    # Reconstruct two coverage CDFs and Gaussian-region content on the original
    # responses with the independent integration code above.
    archive = np.load(output / f"flat_{RANK}.npy")
    original_rng = np.random.default_rng(86432 + RANK)
    original_z = original_rng.standard_normal(len(archive))
    original_w = original_rng.chisquare(RANK - 1, len(archive))
    archive_check = exact_region_probabilities(original_z[:256], original_w[:256], 120, 13)
    archive_error = np.max(np.abs(archive_check - archive[:256, [4, 1, 0]]))
    assert archive_error < 1e-8, archive_error

    path = output / "equal_eigenvalue_independent.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["quantity", "limiting_value", "finite_rank_estimate", "finite_rank_mcse",
                         "rank", "replicates", "seed", "max_refined_cdf_change", "max_archive_cdf_difference"])
        for name, limit, estimate, se in zip(
                ("hierarchical_content_of_gaussian_region", "gaussian_frequentist_coverage",
                 "hierarchical_frequentist_coverage"), limiting, means, mcse):
            writer.writerow([name, f"{limit:.10f}", f"{estimate:.10f}", f"{se:.10f}",
                             RANK, REPLICATES, SEED, f"{max_cdf_change:.3e}", f"{archive_error:.3e}"])
    print(path.read_text(), end="")


if __name__ == "__main__":
    main()
