"""Recreate numerical results from the original seeds and data."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--study", choices=("all", "width", "sleepstudy"), default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    results = output / "results"
    results.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(script, *arguments, cwd=output):
        parts = (sys.executable, "-u", str(ROOT / script), *map(str, arguments))
        print(f"Running {script}", flush=True)
        subprocess.run(parts, cwd=cwd, env=env, check=True)

    if args.study == "sleepstudy":
        run("experiments/sleepstudy.py", "--output", results)
        return

    run("experiments/network_width.py", "--output", results)
    run("reporting/network_width.py")
    if args.study == "width":
        return

    # The independent coverage calculation verifies against the baseline arrays.
    run("experiments/equal_eigenvalue_coverage.py", cwd=results)
    run("experiments/equal_eigenvalue_independent.py", "--output", results)
    run("experiments/projection_region_probabilities.py", "--output", results)
    run("experiments/projection_cdf_error.py")
    run("experiments/equal_eigenvalue_tv.py", "--output", results)
    run("experiments/fourier_regions.py", "--replicates", 1024, "--check", 32, "--output", results)
    run("experiments/fourier_information.py", "--output", results)
    run("experiments/fixed_prior_regions.py", "--output", results)
    run("experiments/sleepstudy.py", "--output", results)
    run("reporting/coverage_sensitivity.py", "--output", results)
    run("reporting/region_and_tv_figures.py")
    run("reporting/region_tables.py")
    run("reporting/tv_and_case_study_tables.py")


if __name__ == "__main__":
    main()
