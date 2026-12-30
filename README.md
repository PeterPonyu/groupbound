# groupbound

An upper limit for the mean failure probability of a fleet whose sites differ, from trials at a few of them.

A reliability claim for all plants, machines or vehicles of a kind rests on trials at a few of them. Some sites are much worse than others, and a small sample often misses them. The limit of this package holds for every fleet whose relative spread between sites (standard deviation divided by mean) stays under a cap *k*. After no failure it is the rule of three with another constant, and no smaller limit is possible. For measured losses it is the average times a factor.

```python
from groupbound import factor, limit, plan, zero

limit(0, trials=100, sites=12, k=1.0)      # 0.00291: no failure at 12 sites with 100 trials each
limit(2, trials=100, sites=12, k=1.0)      # 0.00786: two failures
zero(100, 12, 1.0) * 1200                  # 3.49: the constant that replaces the 3 of the rule of three
factor(20, 1.0)                            # 1.92: 20 sites with a measured loss each, limit = 1.92 times their average
plan(1.0, ratio=2)                         # 29: so many sites show a level of twice the mean in at least half of all demonstrations
```

The confidence is 95% unless `delta` is given. `limit_uneven(failures, trials_of_sites, k)` takes a different number of trials for every site.

## How to use it

1. Take the sites at random from the whole fleet. Sites from one place say little about the others.
2. Take the cap from an earlier record of the same or a similar fleet. In 198 of 199 pairs of periods, 1.5 times the earlier spread held for the next period. Without a record, 1.5 covers 90% and 2 covers 98% of the 125 fleets of plants, machines, networks, launchers and flights.
3. Fix the cap and the number of sites before the trials, with `plan`.
4. Run the trials and compute the limit.

## The study

The limit was tested on 282 real fleets: 75 failure modes of components in U.S. nuclear plants, lifts and escalators of New York, power networks of Brazil, graphics cards of the supercomputer Titan, space launchers, U.S. airports and aircraft, and 54 object detectors on road drives.

| Program in `study/` | What it does | Time on one core |
|---|---|---|
| `fleets.py`, `drives.py` | make the fleets from the public records | a minute; `drives.py` a minute per detector |
| `demonstrations.py` | draws 20,000 demonstrations per design from a fleet and compares eight limits (`limits.py`) | one to ten minutes per fleet |
| `same_cap.py` | gives the same cap to the gamma model, the normal model and the design effect | ten minutes for all fleets |
| `next_period.py`, `two_periods.py` | take cap and plan from one period and test them on the next | hours; a minute |
| `one_place.py` | sites from one place against sites from the whole fleet | a minute |
| `worst_fleet.py` | searches for the fleet on which the limit is wrong most often | a minute per design |
| `summary.py` | sums up all designs | seconds |
| `second_code.py` | computes limits and demonstrations again with separate code | a minute |

The first lines of each program say how to call it. The finished fleets and all results are at https://doi.org/10.6084/m9.figshare.35492713, so every program can start from there.

## Requirements, licence, citation

Python 3.10 or later, NumPy and SciPy; `fleets.py` also needs pandas and pyarrow. `pip install .` installs the module, and `python -m pytest` runs the tests.

The code is under the MIT licence. Please cite the entry in `CITATION.cff`.
