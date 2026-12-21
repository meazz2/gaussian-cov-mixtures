"""Plot conditional region content and whole-law errors from saved numerical records."""
import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, ndtri

RESULTS = Path("results")
FIGURES = Path("figures")
PDF_METADATA = {"CreationDate": datetime(2026, 12, 15, tzinfo=timezone.utc)}
mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelsize": 9, "legend.fontsize": 8, "pdf.fonttype": 42})


def read(name):
    with (RESULTS / name).open(newline="") as file:
        return list(csv.DictReader(file))


def content():
    data = read("geometry_replicates_2048.csv")
    levels = (.8, .9, .95)
    colors = ("#006b91", "#a94320", "#595291")
    x = np.geomspace(.00045, 2.5, 400)
    figure, ax = plt.subplots(figsize=(6.05, 3.18), layout="constrained")
    for level, color in zip(levels, colors):
        ax.plot(x, ndtr(ndtri(level) / np.sqrt(1+x)), color=color,
                linewidth=1.4, label=f"Level {level:.2f}")
        cell = [row for row in data if float(row["level"]) == level]
        for query in sorted({row["query"] for row in cell}):
            rows = [row for row in cell if row["query"] == query]
            ax.scatter(np.mean([float(row["eta"]) for row in rows]),
                       np.mean([float(row["content_moment"]) for row in rows]),
                       s=38, facecolors="white", edgecolors=color, marker="o", zorder=4)
    for row in read("projection_regions.csv"):
        rank = int(row["rank"])
        projected_rank = int(row["projected_rank"])
        eta = (.8**2 / (.25+.2**2)) * projected_rank / rank
        ax.scatter(eta, float(row["posterior_probability"]), s=29, c=colors[1], marker="D", zorder=5)
    ax.set(xscale="log", xlim=(x[0], x[-1]), ylim=(.675, .966),
           xlabel=r"Variance ratio $\eta_W$", ylabel="Hierarchical posterior probability")
    ax.grid(axis="y", color="#d9dee5", linewidth=.65)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=38, facecolors="white", edgecolors="#333333", label="Bivariate Fourier means")
    ax.scatter([], [], s=29, c="#333333", marker="D", label="Equal-eigenvalue projections")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    figure.savefig(FIGURES / "posterior_content.pdf", metadata=PDF_METADATA)
    plt.close(figure)


def whole_law():
    series = {
        "fitted": ("Plug-in Gaussian", "#36425e", "^"),
        "computable": ("Kass–Steffey Gaussian", "#a84a11", "o"),
        "moment": ("Moment-matched Gaussian", "#006c83", "x"),
        "laplace_log": ("Log-scale Laplace", "#ad471b", "D"),
        "laplace": ("Scale-coordinate Laplace", "#36425e", "^"),
        "linearized": ("Linearized mixture", "#006c83", "o"),
    }
    summary = read("tv_sampling_summary.csv")
    fixed = read("tv_conditioned.csv")
    ranks = np.array([int(row["rank"]) for row in fixed])
    figure, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.05, 3.72),
                                          layout="constrained")
    for position, (name, (label, color, marker)) in enumerate(series.items()):
        ax = top if position < 3 else bottom
        rows = [row for row in summary if row["method"] == name]
        mean, q10, q90 = [np.array([float(row[col]) for row in rows]) for col in ("mean", "q10", "q90")]
        ax.fill_between(ranks, q10, q90, color=color, alpha=.10, linewidth=0)
        ax.plot(ranks, mean, color=color, linewidth=1.35, label=label)
        ax.scatter(ranks, [float(row[name]) for row in fixed], marker=marker,
                   facecolors=color if marker == "x" else "white", color=color, s=30,
                   linewidths=1, zorder=4+position)
    top.set(ylim=(.3115,.3455), ylabel="Gaussian TV")
    bottom.set(xscale="log", yscale="log", ylim=(.00255,.0385), ylabel="Mixture TV",
               xlabel="Prior covariance rank $r$")
    bottom.set_yticks([.003, .006, .01, .02, .03], ["0.003", "0.006", "0.01", "0.02", "0.03"])
    bottom.set_xticks(ranks, [f"{r:,}" for r in ranks])
    bottom.minorticks_off()
    for ax in (top, bottom):
        ax.grid(axis="y", color="#d9dee5", linewidth=.65)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", ncol=3)
    figure.savefig(FIGURES / "whole_law_tv.pdf", metadata=PDF_METADATA)
    plt.close(figure)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    content()
    whole_law()
