"""The worked example: what seven street recordings demonstrate about the mean miss share of a pedestrian detector.

    python -B examples/street_recordings.py FOLDER      reads the public label files in FOLDER and writes records/street_recordings.json (about 30 seconds)

FOLDER holds MOT17Labels.zip, 2DMOT2015Labels.zip and MOT20Labels.zip from https://motchallenge.net/data/MOT17/ (and MOT15/, MOT20/). They contain the labelled pedestrians and the
detections of public detectors as text; no detector is run here and no image is needed.

One recording is one site. Its loss is the share of its labelled pedestrians, counted over all frames, that the detector misses. A pedestrian
counts if the file marks it for evaluation and it is visible to at least one half (MOT15 gives no visibility, so all marked boxes count). It is
found if a one-to-one assignment of detections to pedestrians within the frame, with an overlap (intersection over union) of at least 0.5 for
every pair, gives it a detection; the largest possible number of pairs is taken. All detections of the file are used, whatever their score.
"""
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta, t as student

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import groupbound as gb  # noqa: E402

DELTA, CAPS, REQUIRED = 0.05, (0.05, 0.1, 0.2), 0.25
SHARED = ("ADL-Rundle-6", "ADL-Rundle-8", "ETH-Pedcross2", "Venice-2")       # recordings of MOT15 that MOT17 contains too


# ------------------------------------------------------------------ from the label files to one loss per recording
def rows(archive, name):
    with archive.open(name) as f:
        return np.loadtxt(io.TextIOWrapper(f), delimiter=",", ndmin=2)


def by_frame(table, last):
    """The rows of every frame 1..last, as a list of arrays."""
    table = table[np.argsort(table[:, 0], kind="stable")]
    return np.split(table, np.searchsorted(table[:, 0], np.arange(2, last + 1)))


def overlap(a, b):
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum((a[:, :2] + a[:, 2:])[:, None], (b[:, :2] + b[:, 2:])[None])
    inside = np.clip(high - low, 0, None).prod(axis=2)
    return inside / (a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None] - inside)


def recording(archive, folder, visibility):
    """Number of labelled pedestrians and of those found, over all frames of one recording."""
    true, found = rows(archive, f"{folder}/gt/gt.txt"), rows(archive, f"{folder}/det/det.txt")
    keep = true[:, 6] == 1
    if visibility:
        keep &= (true[:, 7] == 1) & (true[:, 8] >= 0.5)
    last = int(max(true[:, 0].max(), found[:, 0].max()))
    labelled = hits = 0
    for people, boxes in zip(by_frame(true[keep], last), by_frame(found, last)):
        labelled += len(people)
        if len(people) and len(boxes):
            pair = overlap(boxes[:, 2:6], people[:, 2:6]) >= 0.5
            hits += int(pair[linear_sum_assignment(pair, maximize=True)].sum())
    return labelled, hits


def median_height(archive, folder):
    true = rows(archive, f"{folder}/gt/gt.txt")
    return float(np.median(true[(true[:, 6] == 1) & (true[:, 7] == 1) & (true[:, 8] >= 0.5), 5]))


def frames(archive, folder):
    return next(int(x.split("=")[1]) for x in archive.read(f"{folder}/seqinfo.ini").decode().splitlines() if x.startswith("seqLength"))


def folders(archive):
    return sorted(n[:-len("/gt/gt.txt")] for n in archive.namelist() if "/train/" in "/" + n and n.endswith("/gt/gt.txt"))


def variance_ratio(losses):
    m = float(np.mean(losses))
    return float(np.var(losses, ddof=1)) / (m * (1 - m))


# ------------------------------------------------------------------ what the losses demonstrate
def certified_level(mean, sites, cap, delta):
    """The smallest level that the mean test certifies, or None if it is above 1/2.  It solves
    mean = level (1 - lam/3) - sqrt(2 cap lam level (1 - level)) with lam = ln(1/delta)/sites."""
    lam = math.log(1 / delta) / sites
    k, c = 1 - lam / 3, cap * lam
    level = (k * mean + c + math.sqrt(c * (c + 2 * k * mean - 2 * mean**2))) / (k * k + 2 * c)
    return level if level <= 0.5 else None


def spotless_level(sites, cap, delta):
    """The smallest level that a sample without any loss can demonstrate."""
    y = delta ** (-1 / sites) - 1
    return cap * y / (1 + cap * y)


def sites_needed(margin, cap, most=60):
    """With fewer sites than the first number no test can promise a certificate at this margin below REQUIRED, with the second number one of our tests does."""
    computed = [gb.bounds(REQUIRED, cap, g, DELTA) for g in range(1, most + 1)]
    need = [1 + max((g for g, b in enumerate(computed, 1) if getattr(b, key) > margin), default=0) for key in ("lower", "upper")]
    assert max(need) < most
    return dict(at_least=need[0], enough=need[1], test=computed[need[1] - 1].rule)


def summary(losses):
    x, g = np.array(losses), len(losses)
    levels = {str(c): certified_level(float(x.mean()), g, c, DELTA) for c in CAPS}
    return dict(losses=[float(v) for v in x], mean=float(x.mean()), variance_ratio=variance_ratio(x), certified_level=levels,
                t_bound=float(x.mean() + student.ppf(1 - DELTA, g - 1) * x.std(ddof=1) / math.sqrt(g)))


def main(folder):
    out = dict(delta=DELTA, caps=CAPS, detectors={})
    with zipfile.ZipFile(Path(folder) / "MOT17Labels.zip") as z:
        for detector in ("DPM", "FRCNN", "SDP"):
            names = [f for f in folders(z) if f.endswith("-" + detector)]
            counts = [recording(z, f, True) for f in names]
            total, hits = map(sum, zip(*counts))
            out["median_height"] = [median_height(z, f) for f in names]                    # in pixels; the labels are the same for the three detectors
            out["frames"] = [frames(z, f) for f in names]
            out["detectors"][detector] = dict(recordings=[f.split("-")[1] for f in names], labelled=[a for a, _ in counts], found=[b for _, b in counts],
                                              **summary([1 - b / a for a, b in counts]), all_labelled=total, all_missed=total - hits,
                                              bound_if_trials_were_independent=float(beta.ppf(1 - DELTA, total - hits + 1, hits)))
            for c, level in out["detectors"][detector]["certified_level"].items():      # among our tests without a coin, the mean test has the smallest margin
                if level:
                    best = min((r for r in gb.rules(level, float(c), len(names), DELTA) if not r.randomised), key=lambda r: r.margin)
                    assert best.name == "mean, Bernstein" and best.margin < level, (detector, c, best)
    # the sample of the detector SDP without its worst recording
    d = out["detectors"]["SDP"]
    worst = int(np.argmax(d["losses"]))
    rest = [v for i, v in enumerate(d["losses"]) if i != worst]
    out["without_worst"] = dict(recording=d["recordings"][worst], loss=d["losses"][worst], smallest_other=min(rest), largest_other=max(rest), **summary(rest),
                                chance_to_miss_one_in_seven=(6 / 7) ** 7)
    g = len(d["losses"])
    out["best_case"] = {str(c): spotless_level(g, c, DELTA) for c in (*CAPS, 1)}
    # the other two sets of recordings, for the size of the cap
    for file, name, visibility in (("2DMOT2015Labels.zip", "MOT15", False), ("MOT20Labels.zip", "MOT20", True)):
        with zipfile.ZipFile(Path(folder) / file) as z:
            names = [f for f in folders(z) if f.split("/")[-1] not in SHARED]
            counts = [recording(z, f, visibility) for f in names]
        losses = [1 - b / a for a, b in counts]
        out[name] = dict(recordings=[f.split("/")[-1] for f in names], labelled=[a for a, _ in counts], found=[b for _, b in counts], losses=losses,
                         variance_ratio=variance_ratio(losses))
    # how many recordings it would take to demonstrate the required level if the mean miss share is the one observed with SDP
    margin = REQUIRED - d["mean"]
    out["recordings_needed"] = dict(required=REQUIRED, margin=margin,
                                    **{str(c): sites_needed(margin, c) for c in CAPS})
    (HERE.parent / "records/street_recordings.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, d in out["detectors"].items():
        print(k, [round(v, 3) for v in d["losses"]], "mean", round(d["mean"], 4), "ratio", round(d["variance_ratio"], 3),
              "levels", {c: v and round(v, 4) for c, v in d["certified_level"].items()}, "t", round(d["t_bound"], 3),
              "pooled", d["all_missed"], "of", d["all_labelled"], round(d["bound_if_trials_were_independent"], 4))
    print("without the worst", {k: v for k, v in out["without_worst"].items() if k != "losses"})
    print("median height", out["median_height"], "frames", out["frames"], sum(out["frames"]))
    print("best case", out["best_case"], "\nratios", {k: (len(out[k]["losses"]), round(out[k]["variance_ratio"], 4)) for k in ("MOT15", "MOT20")})
    print("needed", out["recordings_needed"])


if __name__ == "__main__":
    main(sys.argv[1])
