"""One frame of every recording of MOT17 for the figure: the labelled pedestrians as boxes, and which of them the detector SDP finds (the labels are not part of this repository).

    python -B examples/street_frames.py FOLDER      reads MOT17Labels.zip in FOLDER and writes records/street_frames.json

Rules as in street_recordings.py. The frame shown is the one whose number of pedestrians and whose miss share lie closest to the median number and to the miss share of the recording.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import street_recordings as r  # noqa: E402


def frames(archive, folder):
    """-> per frame: boxes of the labelled pedestrians and whether each is found"""
    true, seen = r.rows(archive, f"{folder}/gt/gt.txt"), r.rows(archive, f"{folder}/det/det.txt")
    keep = (true[:, 6] == 1) & (true[:, 7] == 1) & (true[:, 8] >= 0.5)
    last = int(max(true[:, 0].max(), seen[:, 0].max()))
    out = []
    for people, boxes in zip(r.by_frame(true[keep], last), r.by_frame(seen, last)):
        hit = np.zeros(len(people), bool)
        if len(people) and len(boxes):
            pair = r.overlap(boxes[:, 2:6], people[:, 2:6]) >= 0.5
            i, j = linear_sum_assignment(pair, maximize=True)
            hit[j[pair[i, j]]] = True
        out.append((people[:, 2:6], hit))
    return out


def size(archive, folder):
    ini = dict(x.split("=") for x in archive.read(f"{folder}/seqinfo.ini").decode().split() if "=" in x)
    return int(ini["imWidth"]), int(ini["imHeight"])


if __name__ == "__main__":
    out = []
    with zipfile.ZipFile(Path(sys.argv[1]) / "MOT17Labels.zip") as z:
        for f in (f for f in r.folders(z) if f.endswith("-SDP")):
            every = frames(z, f)
            n, miss = np.array([len(b) for b, _ in every]), np.array([(~h).sum() for _, h in every])
            share, middle = miss.sum() / n.sum(), np.median(n)
            off = np.where(n > 0, abs(np.log(np.maximum(n, 1) / middle)) + 4 * abs(miss / np.maximum(n, 1) - share), 99)
            k = int(off.argmin())
            out.append(dict(recording=f.split("-")[1], frame=k + 1, size=size(z, f), share=float(share), median=float(middle), boxes=every[k][0].round(1).tolist(), found=every[k][1].tolist()))
            print(out[-1]["recording"], "frame", k + 1, "of", len(every), "size", out[-1]["size"], "people", int(n[k]), "missed", int(miss[k]), f"share of the recording {share:.3f}, median {middle:.0f}")
    (HERE.parent / "records/street_frames.json").write_text(json.dumps(out) + "\n")
