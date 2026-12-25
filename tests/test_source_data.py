import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import groupbound as gb
from make_source_data import FIGURE

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """The source data, freshly written from records/: name -> rows. Numbers are floats, an empty field is infinite."""
    out = tmp_path_factory.mktemp("source_data")
    subprocess.run([sys.executable, "-B", str(ROOT / "make_source_data.py"), str(out)], check=True, capture_output=True)
    assert {p.name for p in out.iterdir()} == {f"{file}.csv" for file in FIGURE.values()}

    def value(text):
        try:
            return float(text or "inf")
        except ValueError:
            return text
    tables = {}
    for name, file in FIGURE.items():
        with open(out / f"{file}.csv", newline="") as f:
            tables[name] = [{key: value(text) for key, text in row.items()} for row in csv.DictReader(f)]
    return tables


def test_the_ratios_follow_from_the_designs(data):
    designs = data["designs"]
    assert len(designs) == sum(q["designs"] for q in data["ratios"]) == sum(q["designs"] for q in data["levels"])
    for q in data["ratios"]:
        x = [d["ratio"] for d in designs if (d["delta"], d["variance_cap"]) == (q["delta"], q["variance_cap"])]
        assert np.quantile(x, [0, 0.1, 0.5, 0.9, 1]) == pytest.approx([q[k] for k in ("smallest", "quantile_10", "median", "quantile_90", "largest")], rel=1e-8)
    for q in data["levels"]:
        x = [d for d in designs if d["delta"] == q["delta"]]
        assert np.quantile([d["upper"] / d["lower"] for d in x], [0.5, 0.9, 1]) == pytest.approx([q["median"], q["quantile_90"], q["largest"]], rel=1e-8)
        assert max(d["lower"] / d["D"] for d in x) == pytest.approx(q["largest_lower_over_D"], rel=1e-8)


def test_the_lower_bound_and_its_borders(data):
    border = {q["clusters"]: [q["cap_rare_cluster_to_loss_1"], q["cap_loss_1_to_small_shift"], q["largest_possible_cap"]] for q in data["borders"]}
    for q in data["lower"]:
        assert gb.explicit_bound(0.25, q["variance_cap"], int(q["clusters"]), 0.05) == pytest.approx(q["D"], rel=1e-8)
        first, second, last = border[q["clusters"]]
        cap = q["variance_cap"] * (1 - 1e-9)                                                  # a border belongs to the part below it
        assert q["term"] == ("impossible" if cap > last else "rare cluster" if cap <= first else "rare cluster, loss 1" if cap <= second else "small shift")


def test_the_example_has_the_bounds_of_the_module(data):
    for q in data["example"]:
        assert q["D"] <= q["lower"] <= q["upper"] <= q["four_D"]
    for q in data["example"][::9]:
        b = gb.bounds(0.25, 0.1, int(q["clusters"]), 0.05)
        assert (b.explicit, b.lower, b.upper) == pytest.approx((q["D"], q["lower"], q["upper"]), rel=1e-8) and b.rule == q["test"]


def test_no_ratio_exceeds_the_constant_of_its_region(data):
    for q in data["upper"]:
        constant = min(c["C"] for c in data["constants"]
                       if q["delta"] <= c["delta_up_to"] * (1 + 1e-9) and q["log_1_over_delta"] / q["clusters"] <= c["log_1_over_delta_per_cluster_up_to"])
        assert 1 <= q["ratio"] <= constant


def test_the_interval_proof_prints_the_bounds_of_the_table(data):
    out = subprocess.run([sys.executable, "-B", str(ROOT / "checks/certificate.py")], check=True, capture_output=True, text=True).stdout
    lines = [line.split() for line in out.splitlines()]                                       # C = 3.2 delta <= 0.1 bound 3.180266
    for q in data["constants"]:
        assert q["computed_bound"] < q["C"]
        assert max(float(line[-1]) for line in lines if float(line[2]) == q["C"]) == round(q["computed_bound"], 6)
    assert {float(line[2]) for line in lines} == {q["C"] for q in data["constants"]}
    assert all(1 < q["largest_margin_over_D"] < 4 for q in data["tests"]) and math.isinf(data["constants"][0]["log_1_over_delta_per_cluster_up_to"])
