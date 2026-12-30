#!/usr/bin/env python3
"""Writes the source data of the figures and tables from the results in records/.   Usage: python make_source_data.py [folder]"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURE = dict(samples="samples", lower="lower_bound", borders="borders", upper="upper_bound", example="bounds", ratios="ratios", designs="designs", tests="three_tests",
              constants="constants", levels="ratios_by_error_level", sites="number_of_sites", plants="plant_levels", recordings="recordings", certified="recording_levels",
              wrong="wrong_limits", reach="reach")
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


def sites():
    """How many sites a demonstration at delta = 0.05 needs."""
    yield "level", "variance_cap", "without_any_loss", "no_test_below", "enough", "test"
    for level, caps in record("number_of_sites")["table"].items():
        for cap, q in caps.items():
            yield float(level), float(cap), q["spotless"], q["at_least"], q["enough"], q["test"]


def plants():
    """What six failures in 1,993 demands at 68 plants demonstrate, by assumption; levels as fractions of one."""
    d, small = record("feedwater_plants"), "fitted, smallest number of demands"
    cap, level, spread = d["caps"], d["certified_level"], d["published_fit"]["spread"]
    yield "assumption", "cap_of_the_plants", "cap_of_the_shares", "method", "level"
    yield "all plants are alike", None, None, "binomial limit for the pooled demands", d["pooled_limit"]
    yield "failure probabilities follow a beta distribution", None, None, "profile likelihood", d["fit"]["largest_mean"]
    yield "cap, demands unrelated to the failure probability", spread, cap["fitted"], "mean test", level["fitted"]
    yield "larger cap, demands unrelated to the failure probability", d["largest_spread_used"], cap["largest"], "mean test", level["largest"]
    yield "cap", spread, cap[small], "mean test", level[small]
    yield "none", None, None, "pass or fail with one random demand per plant", d["no_cap"]["level"]


def recordings():
    """Labelled pedestrians, counted over all frames, and those that a detector finds."""
    d, name = record("street_recordings"), dict(DPM="DPM", FRCNN="Faster R-CNN", SDP="SDP")
    yield "benchmark", "recording", "detector", "labelled", "found", "miss_share"
    for q, benchmark, detector in [(d["detectors"][k], "MOT17", v) for k, v in name.items()] + [(d[k], k, "supplied with the benchmark") for k in ("MOT15", "MOT20")]:
        for row in zip(q["recordings"], q["labelled"], q["found"], q["losses"]):
            yield benchmark, row[0], detector, *row[1:]


def certified():
    """The level below which the mean miss share of the seven recordings of MOT17 is certified; empty: none up to 1/2."""
    d = record("street_recordings")
    yield "detector", "variance_cap", "certified_level"
    for k, v in dict(DPM="DPM", FRCNN="Faster R-CNN", SDP="SDP").items():
        for cap, level in d["detectors"][k]["certified_level"].items():
            yield v, float(cap), level
    for cap in map(str, d["caps"]):
        yield "no miss in any recording", float(cap), d["best_case"][cap]


def reach():
    """What a number of sites can show at alpha = 1/4 and delta = 0.05: true means below the first value are certified, above the second one no test can promise it."""
    import groupbound as gb
    yield "variance_cap", "clusters", "certified_below", "out_of_reach_above"
    for cap in (0.2, 0.1, 0.05):
        for g in np.unique(np.round(np.geomspace(2, 300, 48)).astype(int)):
            b = gb.bounds(0.25, cap, int(g), 0.05)
            yield cap, int(g), max(0.25 - b.upper, 0), max(0.25 - b.lower, 0)


def wrong():
    """How often an upper limit lies below the true mean if the sites are drawn from the real ones."""
    d = record("limits_on_real_sites")
    yield "population", "true_mean", "variance_cap", "sites", "limit", "share_wrong", "median_limit"
    for k, name in dict(plants="68 plants, failures to start", SDP="seven recordings, SDP", FRCNN="seven recordings, Faster R-CNN", DPM="seven recordings, DPM").items():
        for limit, words in dict(t="t limit", pooled="binomial limit for the pooled trials", mean="mean test").items():
            for g, share, middle in zip(d[k]["sites"], d[k]["wrong"][limit], d[k]["median"][limit]):
                yield name, d[k]["true_mean"], d[k]["cap"] if limit == "mean" else None, g, words, share, middle


def text(x):
    return "" if x is None else f"{x:.10g}" if isinstance(x, (float, np.floating)) else str(x)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "source_data"
    out.mkdir(parents=True, exist_ok=True)
    for name, file in FIGURE.items():
        with open(out / f"{file}.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([text(x) for x in row] for row in globals()[name]())
    print(f"{len(FIGURE)} files written to {out.name}/")
