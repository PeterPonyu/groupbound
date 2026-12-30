"""Labelled road users that a detector misses, drive by drive (validation images of BDD100K).

    python study/drives.py match PREDICTIONS.json.gz LABELS.json FOLDER      one detector: the score at which every labelled object is found
    python study/drives.py count FOLDER LABELS.json TAGS.json rides_counts.npz      all detectors: labelled and missed objects per drive; TAGS gives the time of day of an image

Three groups: people (pedestrian, rider), vehicles (car, truck, bus, train, motorcycle, bicycle) and signals (traffic light, traffic sign). Within a group the boxes are taken in
the order of their scores; each box takes the free object with the largest overlap, if the intersection over union is at least one half. The result for a threshold is therefore
the part of the matches with scores above it. Clips whose names have the same first part come from one drive. The article uses the threshold with one false box per image.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

GROUP = {'pedestrian': 0, 'rider': 0, 'car': 1, 'truck': 1, 'bus': 1, 'train': 1, 'motorcycle': 1, 'bicycle': 1, 'traffic light': 2, 'traffic sign': 2}
RATES = (.1, .3, 1., 3.)


def overlap(a, b):
    """intersection over union of every row of a with every row of b, corners x1 y1 x2 y2"""
    w = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    i = np.clip(w[..., 0], 0, None) * np.clip(w[..., 1], 0, None)
    s = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return i / np.maximum(s(a)[:, None] + s(b)[None] - i, 1e-12)


def match():
    raw, labels, out = map(Path, sys.argv[2:])
    d = json.loads(labels.read_text())
    names, cat = [x['file_name'].split('/')[-1] for x in d['images']], {c['id']: GROUP[c['name']] for c in d['categories']}
    place = {x['id']: k for k, x in enumerate(d['images'])}
    objects = [[] for _ in names]
    for a in d['annotations']:
        x, y, w, h = a['bbox']
        objects[place[a['image_id']]].append((cat[a['category_id']], x, y, x + w, y + h))
    frames = {f['name'].split('/')[-1]: f['labels'] or [] for f in json.load(gzip.open(raw))['frames']}
    assert set(frames) <= set(names), 'other images'
    image, group, score, false = [], [], [], [[], [], []]
    for k, n in enumerate(names):
        g = np.array(objects[k], float).reshape(-1, 5)
        p = [(GROUP[b['category']], b['score'], *(b['box2d'][c] for c in ('x1', 'y1', 'x2', 'y2'))) for b in frames.get(n, []) if b['category'] in GROUP]
        p = np.array(p, float).reshape(-1, 6)
        got = np.full(len(g), -1.)
        for q in range(3):
            i, j = np.flatnonzero(g[:, 0] == q), np.flatnonzero(p[:, 0] == q)
            j = j[np.argsort(-p[j, 1], kind='stable')]
            free, v = np.ones(len(i), bool), overlap(p[j, 2:], g[i, 1:]) if len(i) and len(j) else np.zeros((len(j), len(i)))
            for r in range(len(j)):
                w = np.where(free, v[r], 0) if len(i) else np.zeros(1)
                b = int(w.argmax())
                if w[b] >= .5:
                    free[b], got[i[b]] = False, p[j[r], 1]
                else:
                    false[q].append(p[j[r], 1])
        image += [k] * len(g); group += g[:, 0].astype(int).tolist(); score += got.tolist()
    cut = np.full((3, len(RATES)), np.nan)
    for q in range(3):
        f = np.sort(np.array(false[q]))[::-1]
        for r, rate in enumerate(RATES):
            n = int(rate * len(names))
            cut[q, r] = np.nextafter(f[n], 2) if n < len(f) else 0.                                          # exactly n false boxes score above f[n], ties aside
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / (raw.name.replace('_det_bdd100k.json.gz', '') + '.npz'), image=np.array(image, np.int16), group=np.array(group, np.int8), score=np.array(score, np.float32),
                        cut=cut, rates=RATES, false=[len(f) for f in false], images=len(names), empty=sum(n not in frames for n in names))
    s, q = np.array(score), np.array(group)
    print(raw.name, 'found at one false box per image:', [round(float((s[q == k] >= cut[k, 2]).mean()), 3) for k in range(3)], flush=True)


def count():
    rides, labels, sets, out = map(Path, sys.argv[2:])
    d, attr = json.loads(labels.read_text()), json.loads(sets.read_text())
    names = [x['file_name'].split('/')[-1] for x in d['images']]
    first = [n.split('-')[0] for n in names]
    order = {r: k for k, r in enumerate(dict.fromkeys(first))}
    ride = np.array([order[r] for r in first])
    files = sorted(rides.glob('*.npz'))
    missed, total, cuts = np.zeros((len(files), 4, 3, len(order)), np.int16), None, []
    for k, f in enumerate(files):
        z = np.load(f)
        where, n = ride[z['image']], np.zeros((3, len(order)), int)
        for g in range(3):
            i = z['group'] == g
            n[g] = np.bincount(where[i], minlength=len(order))
            for r in range(4):
                missed[k, r, g] = np.bincount(where[i & (z['score'] < z['cut'][g, r])], minlength=len(order))
        assert total is None or (total == n).all()
        total, cuts = n, cuts + [z['cut']]
    time = np.array([attr[str(x['id'])]['timeofday'] for x in d['images']])
    night = np.array([np.mean(time[ride == k] == 'night') for k in range(len(order))])
    np.savez_compressed(out, detectors=[f.stem for f in files], labelled=total.astype(np.int16), missed=missed, cuts=np.array(cuts), clips=np.bincount(ride), night=night.astype(np.float32), rates=[.1, .3, 1, 3])


if __name__ == '__main__':
    dict(match=match, count=count)[sys.argv[1]]()
