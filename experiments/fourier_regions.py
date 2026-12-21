"""Fixed-target posterior comparison in a two-output periodic Gaussian model."""
import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, minimize
from scipy.special import ndtr, ndtri, softmax

CORE = np.array([[[0.5, 0.], [0., 0.05]], [[0.225, -0.15], [-0.15, 0.225]]])
SPECTRA = np.array([[1.45, 0.65], [0.9, 1.4], [1.25, 0.9], [0.65, 1.25]])
BANDS = np.array([0, 0, 1, 2, 3])
ORACLE = np.array([1.12, 1.08])
LEVELS = np.array([0.50, 0.80, 0.90, 0.95])
QUERIES = {"low-first": (0, 1, 2), "low-second": (0, 1, 2), "narrow-first": (0,)}
IDENTITY = np.eye(2)


def trace_product(first, second):
    return np.einsum("...ij,...ji->...", first, second)


def sqrt_matrix(mat):
    eigenvalues, vectors = np.linalg.eigh(mat)
    return (vectors * np.sqrt(eigenvalues)[..., None, :]) @ vectors.swapaxes(-1, -2)


def design(r):
    if r < 64 or r % 32:
        raise ValueError("use r >= 64 divisible by 32")
    counts = 2 * np.array([r // 32, r // 4 - r // 32, r // 4, r // 4, r // 4])
    kernels = SPECTRA[BANDS, :, None, None] * CORE
    width = round(0.125 * (4 * r))
    base = np.einsum("i,giab->gab", ORACLE, kernels)
    R = np.linalg.inv(IDENTITY + base)
    dH = R[:, None] @ kernels @ R[:, None]
    upper = BANDS >= 2
    information = 0.5 * np.einsum("g,giab,gjba->ij", counts[upper], dH[upper], kernels[upper])
    delta = np.linalg.solve(information, width * (1 - 1 / ORACLE) / 2)
    assert np.all(delta > 0), delta
    signal = base + np.einsum("i,giab,g->gab", delta, kernels, upper)
    truth = [np.tile(sqrt_matrix(2 * cov), (count // 2, 1)) for cov, count in zip(signal, counts)]
    invR = IDENTITY + base
    metrics = {name: invR @ CORE[int(name == "low-second")] @ invR for name in QUERIES}
    return counts, kernels, width, R, truth, metrics, signal


def criterion(scale, counts, kernels, width, energy, hessian=False):
    R = np.linalg.inv(IDENTITY + np.einsum("i,giab->gab", scale, kernels))
    dH = R[:, None] @ kernels @ R[:, None]
    objective = 0.5 * (width * np.sum(scale - np.log(scale))
                       - counts @ np.linalg.slogdet(R)[1] + trace_product(R, energy).sum())
    gradient = 0.5 * (width * (1 - 1 / scale)
                      + np.einsum("g,giab,gba->i", counts, kernels, R)
                      - np.einsum("giab,gba->i", dH, energy))
    if not hessian:
        return objective, gradient
    info = np.diag(width / (2 * scale**2))
    for j, k in product(range(len(scale)), repeat=2):
        second = dH[:, j] @ kernels[:, k] @ R + dH[:, k] @ kernels[:, j] @ R
        info[j, k] += 0.5 * (trace_product(second, energy).sum()
                             - counts @ trace_product(dH[:, j], kernels[:, k]))
    return objective, gradient, info


def fit_scale(counts, kernels, width, energy):
    def objective(log_scale):
        scale = np.exp(log_scale)
        value, gradient = criterion(scale, counts, kernels, width, energy)
        return value, gradient * scale

    result = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                      bounds=[(-6., 4.)] * 2, options={"ftol": 1e-15, "gtol": 1e-8})
    scale = np.exp(result.x)
    _, gradient, info = criterion(scale, counts, kernels, width, energy, hessian=True)
    assert np.max(abs(gradient * scale)) < 2e-4 and np.linalg.eigvalsh(info)[0] > 0, result
    return scale, info


def scale_grid(scale, info, counts, kernels, width, energy, nodes, radius):
    grid = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    scale_points = np.exp(np.log(scale) + radius * grid @
                          np.linalg.cholesky(np.linalg.inv(info)).T / scale)
    R = np.linalg.inv(IDENTITY + np.einsum("ni,giab->ngab", scale_points, kernels))
    log_density = -0.5 * (width * np.sum(scale_points - np.log(scale_points), axis=1)
                          - np.linalg.slogdet(R)[1] @ counts + trace_product(R, energy).sum(axis=1))
    return IDENTITY - R, log_density


def radial_inversion(nodes, weights, variance, cutoff):
    limit = cutoff / np.sqrt(variance)
    freq = limit * (1 + nodes) / 2
    factor = weights / (np.pi * (1 + nodes))

    def cdf_at(characteristic, squared_radius):
        radii = np.atleast_1d(squared_radius)
        result = 0.5 - np.imag(np.exp(-1j * radii[:, None] * freq)
                              * characteristic) @ factor
        return result if np.ndim(squared_radius) else result[0]
    return freq, cdf_at


def central_cf(freq, eigenvalues, counts):
    return np.exp(-0.5 * np.log1p(-2j * freq[:, None] * eigenvalues) @ counts)


def quantiles(cdf, levels, mean, sd):
    return np.array([brentq(lambda r: cdf(r) - level, max(0., mean - 13 * sd), mean + 16 * sd,
                            xtol=1e-9) for level in levels])


def norm2(arrays):
    return sum(np.sum(array * array) for array in arrays)


def evaluate(y, truth, counts, kernels, width, metrics, high_accuracy=False, benchmark=False):
    common_start = perf_counter()
    energy = np.array([Y.T @ Y for Y in y])
    scale, info = fit_scale(counts, kernels, width, energy)
    R = np.linalg.inv(IDENTITY + np.einsum("i,giab->gab", scale, kernels))
    H = IDENTITY - R
    dH = R[:, None] @ kernels @ R[:, None]
    common_seconds = perf_counter() - common_start
    start = perf_counter()
    fitted = {}
    freq_nodes, freq_weights = leggauss(108 if high_accuracy else 72)
    for name, groups in QUERIES.items():
        idx = np.array(groups)
        W = metrics[name][idx]
        L = sqrt_matrix(W)
        active = counts[idx]
        fitted_cov = L @ H[idx] @ L
        eigenvalues = np.linalg.eigvalsh(fitted_cov).ravel()
        copies = np.repeat(active, 2)
        fitted_variance = 2 * (copies @ eigenvalues**2)
        sensitivity = np.einsum("g,giab,gba->i", active, dH[idx], W)
        extra = sensitivity @ np.linalg.solve(info, sensitivity)
        cutoff = 32 if high_accuracy else 22
        freq, cdf = radial_inversion(freq_nodes, freq_weights, fitted_variance, cutoff)
        fitted_cf = central_cf(freq, eigenvalues, copies)
        fit_mean = copies @ eigenvalues
        fit_q = quantiles(lambda t: cdf(fitted_cf, t), LEVELS, fit_mean, np.sqrt(fitted_variance))
        corrected_q = fit_q + ndtri(LEVELS) * (np.sqrt(fitted_variance + extra)
                                               - np.sqrt(fitted_variance))
        fit_error = norm2((y[j] @ H[j] - truth[j]) @ ell for j, ell in zip(groups, L))
        fitted[name] = (idx, W, L, active, freq, cdf, fit_q, corrected_q, fit_error,
                        extra / fitted_variance)
    fit_seconds = common_seconds + perf_counter() - start

    start = perf_counter()
    scale_nodes, scale_weights = leggauss(51 if high_accuracy else 33)
    rich_H, log_density = scale_grid(scale, info, counts, kernels, width, energy, scale_nodes,
                                    14. if high_accuracy else 11.)
    posterior = softmax(log_density + np.log(np.outer(scale_weights, scale_weights)).ravel())
    averaged = np.einsum("n,ngab->gab", posterior, rich_H)
    full_seconds = common_seconds + perf_counter() - start
    output = {}
    for name, values in fitted.items():
        query_start = perf_counter()
        idx, W, L, active, freq, cdf, fit_q, corrected_q, fit_error, eta = values
        y_group = [y[j] for j in idx]
        fitted_shift = (rich_H[:, idx] - H[idx]) @ L
        shift = (rich_H[:, idx] - averaged[idx]) @ L
        cov = L @ rich_H[:, idx] @ L
        eig, vectors = np.linalg.eigh(cov)
        denom = 1 - 2j * freq[None, None, None, :] * eig[..., None]
        central = (-0.5 * active[None, :, None, None] * np.log(denom)).sum(axis=(1, 2))

        def mixture_cf(displacement):
            axes = displacement @ vectors
            distances = np.sum(axes * (energy[idx] @ axes), axis=2)
            noncentral = (distances[..., None] / denom).sum(axis=(1, 2))
            return posterior @ np.exp(central + 1j * freq * noncentral)

        mix = mixture_cf(shift)
        if benchmark:
            tr_cov = trace_product(cov, IDENTITY) @ active
            tr_cov2 = trace_product(cov, cov) @ active
            nr = trace_product(shift.swapaxes(-1, -2) @ energy[idx] @ shift, IDENTITY).sum(axis=1)
            conditional_mean = tr_cov + nr
            cross_var = trace_product(shift.swapaxes(-1, -2) @ energy[idx] @ shift, cov).sum(axis=1)
            radial_mean = posterior @ conditional_mean
            radial_variance = posterior @ (2 * tr_cov2 + 4 * cross_var + (conditional_mean-radial_mean)**2)
            quantiles(lambda t: cdf(mix, t), LEVELS, radial_mean, np.sqrt(radial_variance))
            full_seconds += perf_counter() - query_start
        fitted_center_mix = mixture_cf(fitted_shift)
        target_error = norm2((y[j] @ averaged[j] - truth[j]) @ ell for j, ell in zip(idx, L))
        # Within each band, coordinates orthogonal to the columns of Y have common covariance.
        # The posterior uncertainty of the mean acts only on the remaining two rows of each band.
        observed_span = np.array([np.linalg.qr(Y, mode="r") for Y in y_group])
        mean_offsets = (observed_span @ shift).reshape(len(posterior), -1)
        moment_small = (mean_offsets.T * posterior) @ mean_offsets
        mean_cov = L @ averaged[idx] @ L
        for j, block in enumerate(mean_cov):
            sl = slice(4 * j, 4 * (j + 1))
            moment_small[sl, sl] += np.kron(IDENTITY, block)
        moment_eig = np.r_[np.linalg.eigvalsh(mean_cov).ravel(), np.linalg.eigvalsh(moment_small)]
        moment_count = np.r_[np.repeat(active - 2, 2), np.ones(len(moment_small))]
        matched = central_cf(freq, moment_eig, moment_count)
        radius = quantiles(lambda t: cdf(matched, t), LEVELS, moment_count @ moment_eig,
                           np.sqrt(2 * (moment_count @ moment_eig**2)))
        output[name] = (np.array([cdf(mix, radius), cdf(fitted_center_mix, corrected_q),
                                 np.repeat(cdf(mix, target_error), len(LEVELS)),
                                 np.repeat(cdf(matched, target_error), len(LEVELS))]),
                        fit_error <= fit_q, fit_error <= corrected_q, eta)
    return output, fit_seconds, full_seconds


def theoretical(counts, kernels, width, R, metrics, signal):
    H = IDENTITY - R
    dH = R[:, None] @ kernels @ R[:, None]
    _, gradient, info = criterion(ORACLE, counts, kernels, width,
                                  counts[:, None, None] * (IDENTITY + signal), hessian=True)
    assert np.max(abs(gradient)) < 1e-9
    results = {}
    gradients = []
    for name, groups in QUERIES.items():
        idx = np.array(groups)
        W = np.zeros_like(H)
        W[idx] = metrics[name][idx]
        g = np.einsum("g,giab,gba->i", counts, dH, W)
        gradients.append(g)
        variance = 2 * (counts @ trace_product(W @ H, W @ H))
        margin_derivative = np.array([
            counts @ trace_product(W, dH[:, j] - dH[:, j] @ H - H @ dH[:, j])
            + 2 * counts @ trace_product(signal, dH[:, j] @ W @ R)
            for j in range(2)])
        ell = np.linalg.solve(info, margin_derivative)
        correction = np.einsum("i,giab->gab", ell, dH)
        matrix = H @ W @ H - correction / 2
        linear = -2 * H @ W @ R - correction
        sampling_variance = counts @ (2 * trace_product(matrix, matrix)
                                     + trace_product(linear.swapaxes(-1, -2) @ linear, signal))
        extra = g @ np.linalg.solve(info, g)
        eta = extra / variance
        z = ndtri(LEVELS)
        results[name] = (eta, ndtr(z / np.sqrt(1 + eta)),
                         ndtr(z * np.sqrt(variance / sampling_variance)),
                         ndtr(z * np.sqrt((variance + extra) / sampling_variance)))
    G = np.array(gradients[:2])
    assert np.linalg.matrix_rank(G) == 2
    extra_cov = G @ np.linalg.solve(info, G.T)
    print("Extra covariance per D, two dense queries:", extra_cov / (2 * counts.sum()), flush=True)
    return results


def simulate(r, replicates, refine, out):
    counts, kernels, width, R, truth, metrics, signal = design(r)
    limit = theoretical(counts, kernels, width, R, metrics, signal)
    rng = np.random.default_rng(532800 + r)
    records = []
    maximum_error, decision_changes = 0., 0
    correction_times, integration_times = [], []
    for i in range(replicates):
        y = [f + rng.normal(size=f.shape) for f in truth]
        values, correction_time, integration_time = evaluate(y, truth, counts, kernels, width, metrics, benchmark=(i < 32))
        if i < 32:
            correction_times.append(correction_time)
            integration_times.append(integration_time)
        refined = evaluate(y, truth, counts, kernels, width, metrics, high_accuracy=True)[0] if i < refine else None
        for name, (statistics, fitted, corrected, eta) in values.items():
            all_decisions = np.array([statistics[2] <= LEVELS, statistics[3] <= LEVELS, fitted, corrected])
            if refined is not None:
                maximum_error = max(maximum_error, np.max(abs(statistics - refined[name][0])))
                finer = refined[name][0]
                decision_changes += np.count_nonzero(all_decisions !=
                    np.array([finer[2] <= LEVELS, finer[3] <= LEVELS, refined[name][1], refined[name][2]]))
            for j, level in enumerate(LEVELS):
                record = dict(r=r, m=width, replicate=i, query=name, level=level, eta=eta,
                              content_moment=statistics[0, j], content_corrected=statistics[1, j],
                              full=int(all_decisions[0, j]), moment=int(all_decisions[1, j]),
                              fitted=int(fitted[j]), corrected=int(corrected[j]))
                records.append(record)
    summary = []
    for name, level in product(QUERIES, LEVELS):
        matching = [row for row in records if row["query"] == name and row["level"] == level]
        j = np.where(LEVELS == level)[0][0]
        e, cp, g, p = limit[name]
        averages = {key: np.mean([row[key] for row in matching]) for key in
                    ("eta", "content_moment", "content_corrected", "full", "moment", "fitted", "corrected")}
        gap_moment = np.array([row["full"] - row["moment"] for row in matching])
        gap_corrected = np.array([row["full"] - row["corrected"] for row in matching])
        row = dict(r=r, m=width, query=name, level=level, replicates=replicates, **averages,
                   moment_gap=gap_moment.mean(), moment_se=gap_moment.std(ddof=1)/np.sqrt(replicates),
                   moment_disagreement=abs(gap_moment).mean(), corrected_gap=gap_corrected.mean(),
                   corrected_se=gap_corrected.std(ddof=1)/np.sqrt(replicates),
                   corrected_disagreement=abs(gap_corrected).mean(),
                   eta_limit=e, content_limit=cp[j], moment_limit=g[j], full_limit=p[j])
        summary.append(row)
        if level == 0.9:
            print(row, flush=True)
    numeric = [dict(r=r, replicates=replicates, checked=refine, maximum_error=maximum_error,
                    decision_changes=decision_changes, timed=min(32, replicates), correction_ms=1000*np.median(correction_times),
                    full_quantile_ms=1000*np.median(integration_times))]
    print(numeric[0], flush=True)
    for name, rows in (("replicates", records), ("summary", summary), ("numerics", numeric)):
        with (out / f"geometry_{name}_{r}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--replicates", type=int, default=512)
    parser.add_argument("--check", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not 0 <= args.check <= args.replicates or args.replicates < 2:
        parser.error("require 0 <= check <= replicates and at least two replicates")
    args.output.mkdir(exist_ok=True, parents=True)
    for rank in args.rank:
        simulate(rank, args.replicates, args.check, args.output)
