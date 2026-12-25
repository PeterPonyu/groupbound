"""Certify the mean loss of a predictor from twenty hospitals.   Usage: python examples/certify_hospitals.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # works without installation
from groupbound import bounds, certify, upper_confidence_bound

RHO, DELTA = 0.02, 0.01
rng = np.random.default_rng(1)
losses = rng.beta(5, 45, 20)                                          # the mean loss at each hospital (simulated; the true mean is 0.1)
print(f"{len(losses)} hospitals with a mean loss of {losses.mean():.3f}; cap {RHO} on the variance between hospitals, error level {DELTA}")
for alpha in (0.1, 0.15, 0.2, 0.25):
    b = bounds(alpha, RHO, len(losses), DELTA)
    print(f"  below {alpha:.2f}: {'certified' if certify(losses, alpha, RHO, DELTA) else 'not certified':13s}  (promised with probability 1/2 for means up to "
          f"{alpha - b.upper:.3f}; no test can promise it above {alpha - b.lower:.3f})")
print(f"  upper confidence bound: {upper_confidence_bound(losses, RHO, DELTA):.3f}")
print("Smallest margin below 0.25 at which a certificate can be promised (at least, at most):")
for clusters in (5, 10, 20, 50, 100, 300):
    b = bounds(0.25, RHO, clusters, DELTA)
    print(f"  {clusters:3d} hospitals: {b.lower:.3f}, {b.upper:.3f}   ({b.rule})")
