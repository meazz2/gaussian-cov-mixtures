"""Verify the two covariance-component examples."""
import argparse
import csv
from pathlib import Path

import numpy as np

from fourier_regions import BANDS, IDENTITY, ORACLE, criterion, design


def information_check():
    rank = 512
    counts, kernels, width, R, _, metrics, signal = design(rank)
    d = 4 * rank
    dH = R[:, None] @ kernels @ R[:, None]
    upper = BANDS >= 2
    f_up = .5*np.einsum("g,giab,gjba->ij", counts[upper], dH[upper], kernels[upper])
    delta = np.linalg.solve(f_up, width * (1 - 1 / ORACLE) / 2)
    _, gradient, information = criterion(ORACLE, counts, kernels, width,
                                        counts[:, None, None] * (IDENTITY+signal), hessian=True)
    assert np.linalg.norm(gradient) < 1e-10
    lower = BANDS < 2
    g = np.stack([np.einsum("g,giab,gba->i", counts[lower], dH[lower], metrics[key][lower])
                  for key in ("low-first", "low-second")])
    extra = g @ np.linalg.solve(information, g.T) / d
    eig = np.linalg.eigvalsh(information/d)
    spectrum = np.linalg.eigvalsh(extra)
    return dict(delta1=delta[0], delta2=delta[1], information_min=eig[0],
                information_max=eig[1], extra_min=spectrum[0], extra_max=spectrum[1],
                smaller_share=spectrum[0] / spectrum.sum(), population_score_norm=np.linalg.norm(gradient))


def irreducible_example():
    kernels = np.array([np.diag([1.20, .22, .06]),
                        [[.13, .05, .06], [.05, .28, .07], [.06, .07, 1.10]]])
    assert np.linalg.eigvalsh(kernels).min() > 0
    assert np.min(np.abs(kernels[1][np.triu_indices(3, k=1)])) > 0
    residual = np.linalg.inv(np.eye(3) + kernels.sum(axis=0))
    derivatives = residual @ kernels @ residual
    per_block_info = .5*np.einsum("iab,jba->ij", derivatives, kernels)
    per_block_gradient = derivatives[:, [0, 2], [0, 2]].T
    additional = per_block_gradient @ np.linalg.solve(per_block_info, per_block_gradient.T)/3
    info = np.linalg.eigvalsh(per_block_info/3)
    eigen = np.linalg.eigvalsh(additional)
    return dict(information_min=info[0], information_max=info[1],
                extra_min=eigen[0], extra_max=eigen[1], smaller_share=eigen[0]/eigen.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for name, check in (("two_scale_information", information_check),
                        ("irreducible_information", irreducible_example)):
        result = check()
        with (args.output / (name + ".csv")).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(result))
            writer.writeheader()
            writer.writerow(result)
        print(name, result, flush=True)
