#!/usr/bin/env python3
"""Writes the source data of the figures and tables from the results in records/.   Usage: python make_source_data.py [folder]"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURE = dict(samples="figure_1_samples", lower="figure_2a_lower_bound", borders="figure_2a_borders", upper="figure_2b_upper_bound", example="figure_3a_bounds",
              ratios="figure_3b_ratios", designs="figure_3b_designs", tests="table_1_tests", constants="table_2_constants", levels="table_E1_practical_levels")
RULE = {"Cantelli mean": "mean, Cantelli", "M": "mean, Cantelli", "Bernstein mean": "mean, Bernstein", "Catoni": "Catoni sum", "C": "Catoni sum",
        "winsorised Bennett": "capped gains", "B": "capped gains", "influence function": "one-sided sum", "S": "one-sided sum", "order statistic": "count",
        "count": "count", "binarised": "binomial after rounding", "all-zero": "all losses zero", "random": "largest loss, randomised"}


def record(name):
    return json.loads((HERE / "records" / f"{name}.json").read_text())


def design(alpha, cap, clusters, delta):
    v, x = cap * alpha * (1 - alpha), math.expm1(-math.log(2 * delta) / clusters)
    return v, x, dict(rare=math.sqrt(v * x), loss_one=(1 - alpha) * x, shift=math.sqrt(v * -math.log(4 * delta) / clusters))


def samples():
    """The two laws of each panel and the probability that seven clusters give the drawn sample."""
    p = record("samples")
    yield "panel", "law", "share_of_high_losses", "clusters", "high_losses_in_sample", "probability"
    yield "a", "mean alpha", 0.1, 7, 0, p["rare_null"]
    yield "a", "mean alpha - margin", 0, 7, 0, 1
    yield "b", "mean alpha", 0.5, 7, 3, p["shift_null"]
    yield "b", "mean alpha - margin", 0.4, 7, 3, p["shift_alternative"]


def lower():
    """D at alpha = 1/4 and delta = 0.05, and the term that sets it."""
    yield "clusters", "variance_cap", "D", "term"
    for g in record("regime_map")["G"]:
        for cap in np.geomspace(1e-3, 1, 31):
            v, x, t = design(0.25, cap, g, 0.05)
            term = "impossible" if v * x > 1 / 16 else "small shift" if t["shift"] > min(t["rare"], t["loss_one"]) else "rare cluster" if t["rare"] <= t["loss_one"] else "rare cluster, loss 1"
            yield g, cap, None if term == "impossible" else max(min(t["rare"], t["loss_one"]), t["shift"]), term


def borders():
    """The variance caps at which another term sets D, and the largest cap at which a certificate is possible."""
    yield "clusters", "cap_rare_cluster_to_loss_1", "cap_loss_1_to_small_shift", "largest_possible_cap"
    for g in record("regime_map")["G"]:
        x, b = math.expm1(-math.log(0.1) / g), -math.log(0.2)
        yield g, min(3 * x, 1), min(3 * x * x * g / b, 1), min(1 / (3 * x), 1)


def upper():
    """The smallest margin of the tests over sqrt(v x)."""
    d = record("regime_map")
    yield "clusters", "log_1_over_delta", "delta", "ratio", "test"
    for k, level in enumerate(d["L"]):
        for i, g in enumerate(d["G"]):
            yield g, level, math.exp(-level), d["ratio"][k][i], RULE[d["test"][k][i]]


def example():
    """The bounds at alpha = 1/4, cap 0.1 and delta = 0.05."""
    yield "clusters", "D", "four_D", "lower", "upper", "test"
    for q in record("practical_levels")["curve_alpha0.25_rho0.1_delta0.05"]:
        yield q["G"], q["D"], 4 * q["D"], q["lower"], q["upper"], RULE[q["test"]]


def designs():
    """All feasible designs of the grid."""
    yield "alpha", "variance_cap", "clusters", "delta", "D", "lower", "upper", "ratio", "test"
    for q in record("practical_levels")["rows"]:
        yield q["alpha"], q["rho"], q["G"], q["delta"], q["D"], q["lower"], q["upper"], q["upper"] / q["lower"], RULE[q["test"]]


def ratios():
    """Upper over lower bound for each cap and error level."""
    d = record("practical_levels")
    yield "delta", "variance_cap", "designs", "smallest", "quantile_10", "median", "quantile_90", "largest"
    for delta in d["grid"]["delta"]:
        for cap in d["grid"]["rho"]:
            q = np.array([o["upper"] / o["lower"] for o in d["rows"] if (o["delta"], o["rho"]) == (delta, cap)])
            yield delta, cap, len(q), q.min(), *np.quantile(q, [0.1, 0.5, 0.9]), q.max()


def tests():
    """Proved bounds on the margin of each test over D, for at least three clusters and delta up to 0.1."""
    t = record("certificate")["factor_four"]
    yield "test", "largest_margin_over_D"
    yield "1, capped gains", max(t["f1(0+)"], t["f1(ln10/3)"], t["f1(7/4)"])
    yield "2, count", t["f2(7/4)"]
    yield "3, mean", t["f3(ln10)"]


def constants():
    """Proved upper bounds by region: on the margin over sqrt(v x), and over D where the rare cluster would need a loss above 1."""
    d = record("certificate")
    yield "delta_up_to", "log_1_over_delta_per_cluster_up_to", "C", "computed_bound", "intervals", "C_linear_branch"
    for name, q in d["rows"].items():
        delta, _, share = name.removeprefix("delta<=").partition(",lambda<=")
        yield float(delta), 1 / int(share[2:]) if share else None, float(q["constant"]), q["bound"], q["intervals"], d["linear_branch"][delta]


def levels():
    """Ratio of the upper to the lower bound over the feasible designs of the grid."""
    yield "delta", "designs", "median", "quantile_90", "largest", "largest_lower_over_D"
    for delta, q in record("practical_levels")["summary"].items():
        yield float(delta), q["n"], q["median"], q["q90"], q["max"], q["lower_over_D_max"]


def text(x):
    return "" if x is None else f"{x:.10g}" if isinstance(x, (float, np.floating)) else str(x)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "source_data"
    out.mkdir(parents=True, exist_ok=True)
    for name, file in FIGURE.items():
        with open(out / f"{file}.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([text(x) for x in row] for row in globals()[name]())
    print(f"{len(FIGURE)} files written to {out.name}/")
