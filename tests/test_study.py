"""The compared limits on simple data, and one small fleet from draw to result."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta

import limits

HERE = Path(__file__).resolve().parents[1]


def test_usual_limits():
    f, n = np.array([[1, 0, 2, 0]]), np.full((1, 4), 50)
    assert limits.pooled(f, n)[0] == pytest.approx(beta.ppf(.95, 4, 197))
    x = f / n
    assert limits.t_limit(x)[0] == pytest.approx(x.mean() + 2.3533634 * x.std(ddof=1) / 2)
    assert x.mean() < limits.design_effect(x, n)[0] < 1
    assert limits.hoeffding(x)[0] == pytest.approx(x.mean() + np.sqrt(np.log(20) / 8))


def test_beta_binomial_model_agrees_with_its_mean():
    values = np.arange(30)
    model = limits.BetaBinomial(values, np.full(30, 200), .02)
    rng = np.random.default_rng(3)
    f = rng.binomial(200, rng.beta(2, 98, (300, 30)))
    ratio, bayes = model.limits(f)
    assert .02 < np.median(ratio) < .04 and .02 < np.median(bayes) < .04


def test_one_place(tmp_path):
    rng = np.random.default_rng(4)
    p = np.r_[np.full(40, .02), np.full(40, .3)] * rng.uniform(.8, 1.2, 80)
    np.savez(tmp_path / 'fleets.npz', **{'toy:f': p * 1000, 'toy:n': np.full(80, 1000.)})
    (tmp_path / 'fleets.json').write_text(json.dumps(dict(fleets=[dict(name='toy', kind='toy')], components=[])))
    (tmp_path / 'places.json').write_text(json.dumps(dict(toy=['a'] * 40 + ['b'] * 40)))
    subprocess.run([sys.executable, '-B', str(HERE / 'study/one_place.py'), str(tmp_path), str(tmp_path / 'out.json')], check=True)
    r = json.loads((tmp_path / 'out.json').read_text())[0]
    assert r['one place']['site'] == pytest.approx(.5, abs=.02) and r['whole fleet']['site'] <= .05
