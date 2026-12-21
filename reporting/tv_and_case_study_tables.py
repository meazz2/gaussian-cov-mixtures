"""Typeset the new six-way TV and mixed-model tables."""
import csv
from pathlib import Path

RESULTS = Path("results")
METHODS = {
    "fitted": r"\(Q_{\mathrm{fit}}^Y\)",
    "computable": r"\(G_0^Y\)",
    "moment": r"\(G^Y\)",
    "laplace_log": r"\(P_L^Y\)",
    "laplace": r"\(P_{L,s}^Y\)",
    "linearized": r"\(P_*^Y\)",
}


def read(name):
    with (RESULTS / name).open(newline="") as file:
        return list(csv.DictReader(file))


def table(name, cols, headers, rows):
    lines = [r"\begin{tabular}{@{}" + cols + r"@{}}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    Path(name).write_text("\n".join(lines) + "\n")


def number(row, key, places):
    return f"{float(row[key]):.{places}f}"


def tex_rank(row):
    return f"{int(row['rank']):,}"


def scientific(value):
    mantissa, exponent = f"{float(value):.2e}".split("e")
    return rf"\({mantissa}\times10^{{{int(exponent)}}}\)"


fixed = read("tv_conditioned.csv")
table("tv_conditioned_table.tex", "rrrrrrr", ["Rank", *METHODS.values()],
      [[tex_rank(row), *[number(row, key, 5) for key in METHODS]] for row in fixed])

repeated = read("tv_sampling_summary.csv")
paired = read("tv_paired_summary.csv")
rows = [[tex_rank(row) if row["method"] == "fitted" else "", METHODS[row["method"]],
         number(row, "mean", 6), scientific(row["se"]), number(row, "q10", 6),
         number(row, "q90", 6)] for row in repeated]
for row in paired:
    label = METHODS[row["comparison"]] + r" minus \(P_L^Y\)"
    rows.append([tex_rank(row), label, number(row, "difference", 6),
                 scientific(row["se"]), "", ""])
table("tv_sampling_table.tex", "rlrrrr", ["Rank", "Approximation", "Mean TV", "MCSE",
                                          "10th pct.", "90th pct."], rows)

sleepstudy = read("sleepstudy_summary.csv")[:2]
table("sleepstudy_table.tex", "lrrrrrrr",
      ["Prior", r"\(\eta_{\rm lev}\)", r"\(\eta_{\rm tr}\)", r"\(\eta_{\rm joint}\)",
       r"\(Q_{\rm fit}^Y\)", r"\(G_0^Y\)", r"\(G^Y\)", r"\(P_L^Y\)"],
      [[label, *[number(row, col, 4) for col in ("eta_level", "eta_slope", "eta_joint",
                                                "tv_fitted", "tv_kass_steffey",
                                                "tv_moment", "tv_laplace_log")]]
       for row, label in zip(sleepstudy, ("Fixed lognormal", r"\(\chi^2_{34}/34\)"))])

fixed_prior = read("fixed_prior_summary.csv")
fixed_prior_rows = [[tex_rank(row), *[number(row, key, 4) for key in
                                    ("content", "moment", "full", "corrected")]]
                    for row in fixed_prior]
fixed_prior_rows.append(["Limit", "0.6220", "0.6220", "0.9000", "0.9000"])
table("fixed_prior_table.tex", "rrrrr",
      ["Rank", "Gaussian content", "Gaussian cov.", "Full cov.", "Corrected cov."],
      fixed_prior_rows)
