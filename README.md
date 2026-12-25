# groupbound

Guarantees for a mean loss when test data come in a few independent groups.

All images of a hospital share its scanner, and all answers of a user share this user. Such a cluster contributes one independent number, its mean loss between 0 and 1. The package tests whether the mean loss lies below a level *α* with error probability at most *δ*, and says how far below *α* it must lie before any method can show it.

```python
from groupbound import bounds, certify, upper_confidence_bound

losses = [0.02, 0.09, 0.05, 0.11, 0.04, 0.07, 0.12, 0.03]             # one mean loss per cluster
certify(losses, alpha=0.3, rho=0.05, delta=0.05)                      # True: the mean loss is below 0.3
upper_confidence_bound(losses, rho=0.05, delta=0.05)                  # 0.16
bounds(alpha=0.3, rho=0.05, clusters=8, delta=0.05)                   # what 8 clusters can and cannot show
```

- `rho` caps the variance between clusters at `rho * mu * (1 - mu)`; 1 is no restriction. It has to be known beforehand.
- `certify` uses the test with the smallest margin at the given design. Do not try several values of `rho`, or several tests, on the same losses. Tests that toss a coin are used only with `rng=`.
- `bounds` returns a formula `explicit`, a lower bound `lower`, an upper bound `upper`, and the test that reaches it.
- `alpha` may be at most 1/2 and `delta` at most 1/10.

`python examples/certify_hospitals.py` shows an example with twenty simulated hospitals.

## Recompute the results

Each program writes its result to `records/` within a minute.

| Program | What it does |
|---|---|
| `checks/run_certificate.py` | interval proof of the constants (`checks/certificate.py`) |
| `checks/second_certificate.py` | the same proof with another interval arithmetic |
| `checks/size_and_power.py` | size and power of every test at difficult laws |
| `checks/one_cluster_lp.py` | the smallest margin for one cluster, as a linear program |
| `checks/practical_levels.py` | lower and upper bounds for 1,192 designs |
| `checks/regime_map.py` | the upper bound by number of clusters and error level |

`python make_source_data.py` writes the source data from `records/`. The finished files are at https://doi.org/10.6084/m9.figshare.35492713.

## Requirements, licence, citation

Python 3.10 or later, NumPy and SciPy; the interval proof also needs mpmath. `pip install .` is optional, and `python -m pytest` runs the tests.

The code is under the MIT licence, the files in `records/` under CC BY 4.0. Please cite the entry in `CITATION.cff`.
