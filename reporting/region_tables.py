"""Regenerate article tables from generated numerical results."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
RESULTS = ROOT / "results"
RANKS = (128, 512, 2048)
NAMES = {"low-first": "Low, first metric", "low-second": "Low, second metric",
         "narrow-first": "Narrow, first metric"}


def read_csv(name):
    with (RESULTS / name).open(newline="") as file:
        return list(csv.DictReader(file))


def emit(name, rows):
    (ROOT / name).write_text("\n".join(rows) + "\n")


def line(values):
    return " & ".join(map(str, values)) + r" \\"


def make_flat():
    lines = [r"\begin{tabular}{rccccc}", r"\toprule",
             line(("Rank", "Gaussian content", "Gaussian cov.", "Full cov.",
                   "Gaussian disc.", "Corrected disc.")), r"\midrule"]
    for rank in (256, 1024, 4096, 16384):
        full_cdf, moment_cdf, _, corrected_margin, content = np.load(RESULTS / f"flat_{rank}.npy").T
        full, moment, corrected = full_cdf <= 0.9, moment_cdf <= 0.9, corrected_margin <= 0
        rows = (content.mean(), moment.mean(), full.mean(), np.mean(full != moment))
        lines.append(line((f"{rank:,}", *(f"{val:.3f}" for val in rows),
                           f"{np.mean(full != corrected):.4f}")))
    lines += [line(("Limit", "0.763", "0.289", "0.711", "0.422", "0.0000")),
              r"\bottomrule", r"\end{tabular}"]
    emit("flat_table.tex", lines)


def make_geometry():
    for rank in RANKS:
        lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
                 line(("Metric", "Level", "Gauss. cont.", "Corr. cont.", "Full cov.",
                       "Gauss. gap (SE)", "Gauss. disc.", "Corr. disc.")), r"\midrule"]
        for row in read_csv(f"geometry_summary_{rank}.csv"):
            gap = float(row["moment_gap"])
            se = float(row["moment_se"])
            lines.append(line((NAMES[row["query"]], row["level"],
                               *(f"{float(row[key]):.3f}" for key in
                                 ("content_moment", "content_corrected", "full")),
                               f"{gap:+.3f} ({se:.3f})",
                               *(f"{float(row[key]):.3f}" for key in
                                 ("moment_disagreement", "corrected_disagreement")))))
        lines += [r"\bottomrule", r"\end{tabular}"]
        emit(f"geometry_detail_{rank}.tex", lines)


if __name__ == "__main__":
    make_flat()
    make_geometry()
