# groupbound

Guarantees for a mean loss when the evidence comes from a few independent sites.

All images of a hospital share its scanner, and all demands on a pump share its plant. Such a site contributes one independent number, its mean loss between 0 and 1. The package tests whether the mean loss over all sites lies below a level *α*, with an error probability of at most *δ*, and says how far below *α* it must lie before any method can show it.

```python
from groupbound import bounds, certify, upper_confidence_bound

losses = [0.02, 0.09, 0.05, 0.11, 0.04, 0.07, 0.12, 0.03]             # one mean loss per site
certify(losses, alpha=0.3, rho=0.05, delta=0.05)                      # True: the mean loss is below 0.3
upper_confidence_bound(losses, rho=0.05, delta=0.05)                  # 0.16
bounds(alpha=0.3, rho=0.05, clusters=8, delta=0.05)                   # what 8 sites can and cannot show
```

- `rho` caps the variance between sites at `rho * mu * (1 - mu)`, where `mu` is the mean; 1 is no restriction. It has to be known beforehand.
- `certify` uses the test with the smallest margin at the given design. Do not try several values of `rho`, or several tests, on the same losses. Tests that toss a coin are used only with `rng=`.
- `bounds` returns a formula `explicit`, a lower bound `lower`, an upper bound `upper`, and the test that reaches it.
- `alpha` may be at most 1/2 and `delta` at most 1/10.

`python examples/certify_hospitals.py` shows an example with twenty simulated hospitals.

## Worked examples

| Program | What it shows | Data |
|---|---|---|
| `examples/feedwater_plants.py` | what six failures to start in 1,993 demands at 68 nuclear plants say about the mean failure probability | `examples/feedwater_plants.csv`, from Table E-4 of [NUREG/CR-5500, Vol. 1](https://nrcoe.inl.gov/publicdocs/SystemStudies/nureg-cr-5500-vol-1.pdf) |
| `examples/street_recordings.py FOLDER` | what seven video recordings say about the miss share of three pedestrian detectors | the label files of [MOT17](https://motchallenge.net/data/MOT17/), [MOT15](https://motchallenge.net/data/MOT15/) and [MOT20](https://motchallenge.net/data/MOT20/), to be put into `FOLDER` |
| `examples/limits_on_real_sites.py` | how often three usual limits lie below the true mean if a few sites are drawn from these plants and recordings, whose mean is known: with ten plants the *t* limit does in 47% of draws, the mean test in none | the same two |

`examples/street_frames.py FOLDER` picks the frame of each recording that the article shows; `examples/stations.csv` holds the positions of the stations.

## Recompute the results

Each program writes its result to `records/` within a minute.

| Program | What it does |
|---|---|
| `checks/run_certificate.py` | interval proof of the constants (`checks/certificate.py`) |
| `checks/second_certificate.py` | the same proof with another interval arithmetic |
| `checks/size_and_power.py` | size and power of every test at difficult laws |
| `checks/one_cluster_lp.py` | the smallest margin for one site, as a linear program |
| `checks/practical_levels.py` | lower and upper bounds for 1,192 designs |
| `checks/rare_on_both_sides.py` | the lower bound for a rare bad site, over all samples in exact arithmetic |
| `checks/regime_map.py` | the upper bound by number of sites and error level |
| `checks/number_of_sites.py` | how many sites a demonstration needs |
| `checks/limits_on_real_sites_exact.py` | the shares of wrong limits, summed exactly over all samples |

`python make_source_data.py` writes the source data from `records/`. The finished files are at https://doi.org/10.6084/m9.figshare.35492713.

## Requirements, licence, citation

Python 3.10 or later, NumPy and SciPy; the interval proof also needs mpmath. `pip install .` is optional, and `python -m pytest` runs the tests.

The code is under the MIT licence, the files in `records/` under CC BY 4.0. Please cite the entry in `CITATION.cff`.
