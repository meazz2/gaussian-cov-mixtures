"""Evaluate the analytic local-mean sensitivity of limiting coverage."""

import argparse
import csv
from math import sqrt
from pathlib import Path
from statistics import NormalDist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    normal = NormalDist()
    eigenvalue = width_ratio = 0.25
    h = eigenvalue / (1 + eigenvalue)
    q = 1 - h
    tau = q**2 / (width_ratio + h**2)
    c = h**2 * tau
    beta = q**2 - c
    sd = sqrt(2 * (h**2 - c)**2 + 4 * eigenvalue * (h * q + c)**2)
    gaussian_threshold = normal.inv_cdf(0.90) * sqrt(2) * h
    hierarchical_threshold = gaussian_threshold * sqrt(1 + tau)
    b_max = (gaussian_threshold + hierarchical_threshold) / (2 * beta)

    with (output / "coverage_sensitivity.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["b", "gaussian_coverage", "hierarchical_coverage", "difference"])
        for b in (0, 0.5, b_max, 1, 1.5):
            gaussian = normal.cdf((gaussian_threshold - b * beta) / sd)
            hierarchical = normal.cdf((hierarchical_threshold - b * beta) / sd)
            writer.writerow([b, gaussian, hierarchical, hierarchical - gaussian])


if __name__ == "__main__":
    main()
