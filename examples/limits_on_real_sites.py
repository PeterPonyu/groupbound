"""How often three upper limits lie below the true mean if the sites are drawn from the real ones.

    python -B examples/limits_on_real_sites.py      reads feedwater_plants.csv and the records of the two examples, writes records/limits_on_real_sites.json (about 30 seconds)

The population is the set of real sites, each with the same probability: the 68 plants with their shares of failed demands, or the seven recordings with the miss shares of a
detector. The true mean is therefore known. G sites are drawn with replacement, and three limits with confidence 0.95 are computed from them: the usual t limit for the average loss, the
binomial limit for all trials of the drawn sites together, and the limit of the mean test under the cap that the article states. A limit is wrong if it lies below the true mean.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, t as student

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent / "records"
DELTA, SITES, DRAWS, PART = 0.05, (3, 5, 7, 10, 15, 20, 30, 40, 50, 68, 100), 200_000, 20_000


def mean_test(average, g, cap):
    """the lowest level that the mean test certifies; 1 if there is none up to 1/2"""
    lam = math.log(1 / DELTA) / g
    k, c = 1 - lam / 3, cap * lam
    level = (k * average + c + np.sqrt(np.maximum(c * (c + 2 * k * average - 2 * average**2), 0))) / (k * k + 2 * c)
    return np.where((level <= 0.5) & (average < k), level, 1.0)


def study(failed, trials, cap, rng):
    share = failed / trials
    mu = float(share.mean())
    out = dict(true_mean=mu, variance_ratio=float(share.var()) / (mu * (1 - mu)), cap=cap, sites=list(SITES), wrong=dict(t=[], pooled=[], mean=[]), median=dict(t=[], pooled=[], mean=[]), without=[])
    for g in SITES:
        got = dict(t=[], pooled=[], mean=[])
        for _ in range(DRAWS // PART):
            i = rng.integers(0, len(share), (PART, g))
            x, f, n = share[i], failed[i].sum(1), trials[i].sum(1)
            m = x.mean(1)
            got["t"].append(m + student.ppf(1 - DELTA, g - 1) * x.std(1, ddof=1) / math.sqrt(g))
            got["pooled"].append(beta.ppf(1 - DELTA, f + 1, n - f))
            got["mean"].append(mean_test(m, g, cap))
        for k, v in got.items():
            v = np.concatenate(v)
            out["wrong"][k].append(float((v < mu - 1e-12).mean()))
            out["median"][k].append(float(np.median(v)))
        out["without"].append(float((1 - np.count_nonzero(failed) / len(failed)) ** g))         # no drawn site has a failure
    return out


if __name__ == "__main__":
    plants = [x.split(",") for x in (HERE / "feedwater_plants.csv").read_text().splitlines() if not x.startswith("#")][1:]
    failed, demands = np.array([int(r[2]) for r in plants]), np.array([int(r[3]) for r in plants])
    streets = json.loads((RECORDS / "street_recordings.json").read_text())["detectors"]
    out = dict(draws=DRAWS, plants=study(failed, demands, json.loads((RECORDS / "feedwater_plants.json").read_text())["caps"]["fitted"], np.random.default_rng(1)))
    for k, d in enumerate(("SDP", "FRCNN", "DPM")):
        n = np.array(streets[d]["labelled"])
        out[d] = study(n - np.array(streets[d]["found"]), n, 0.2, np.random.default_rng(2 + k))
    (RECORDS / "limits_on_real_sites.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in ("plants", "SDP", "FRCNN", "DPM"):
        print(k, "true mean", round(out[k]["true_mean"], 5), "variance ratio", round(out[k]["variance_ratio"], 4), "cap", round(out[k]["cap"], 4))
        for j, g in enumerate(SITES):
            print("  ", g, {m: (round(out[k]["wrong"][m][j], 4), round(out[k]["median"][m][j], 4)) for m in ("t", "pooled", "mean")}, "none with a failure", round(out[k]["without"][j], 3))
