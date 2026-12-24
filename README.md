# Gaussian approximation for covariance-mixture posteriors

Numerical reproduction code for *Gaussian approximation and credible regions
for covariance-mixture posteriors* by Emilio Porcu, Mohammed El-Amine Azz,
Antonello Maruotti, and Marcos López de Prado.

## Setup and run

Use Python 3.12. From the repository root, create a virtual environment and
install the pinned dependencies.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Recompute the full study from the original seeds and input dataset.

    python reproduce.py --output output

To run only the sample size and network width grid, including its coverage
and quadrature checks, run the command below.

    python reproduce.py --study width --output output

To reproduce only the reaction-time study, run

    python reproduce.py --study sleepstudy --output output

The file `output/results/sleepstudy_regions.tex` contains the probability table.
The first two rows of `output/results/sleepstudy_summary.csv` use the fitted
residual standard deviation. The last two are sensitivity checks. Fields named
`content_*` contain probabilities under the hierarchical posterior computed by
quadrature. The corresponding `sobol_*` and `mcse_*` fields give estimates from
eight scrambled Sobol sequences and their standard errors. The method
`moment` uses the marginal posterior mean for both the Gaussian radius and
the posterior probability. The `slope` fields refer to the trend.

The full run includes high-resolution quadrature and can take substantially
longer than the width grid. The runner uses a single OpenBLAS thread and a
noninteractive plotting backend. Each simulation sets its own seed. Timing
measurements can vary with hardware.

## Repository layout

| Location | Contents |
| --- | --- |
| experiments/network_width.py | Total variation, posterior region probabilities, coverage, and paired differences across network widths |
| experiments/equal_eigenvalue_coverage.py | Coverage and exact posterior probabilities in the equal-eigenvalue model |
| experiments/equal_eigenvalue_independent.py | Independent quadrature and simulation check of the coverage results |
| experiments/equal_eigenvalue_tv.py | Conditional total variation for fixed and repeated responses |
| experiments/projection_region_probabilities.py | Posterior probabilities of regions for projections of different ranks |
| experiments/projection_cdf_error.py | Errors of one-dimensional posterior projection distributions |
| experiments/fourier_regions.py | Coverage and posterior probabilities for bivariate Fourier designs |
| experiments/fourier_information.py | Information matrices and quadratic-loss covariance contributions for the Fourier designs |
| experiments/fixed_prior_regions.py | Fixed-hyperprior coverage and posterior probabilities |
| experiments/sleepstudy.py | Grouped regression illustration using repeated reaction times |
| reporting/ | Figures, table formatting, and the analytic coverage sensitivity calculation |
| data/sleepstudy.csv | Reaction-time data used by the grouped regression illustration |

The runner writes numerical outputs to `output/results/`. It writes
the width-grid figure and table fragments to `output/generated/`,
the remaining figures to `output/figures/`, and supporting table
fragments to `output/`. The scalar projection CDF checks print their
summaries to the terminal. The code can be run without manuscript files
or previously computed results.

The reaction-time input is the publicly distributed [lme4 sleepstudy
dataset](https://lme4.github.io/lme4/reference/sleepstudy.html), obtained
through [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/).
The analysis selects days 2–9 for each of the 18 subjects.
