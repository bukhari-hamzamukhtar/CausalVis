"""
vlm_real/make_questions.py  —  build the real-video grounding probe from CCD
===========================================================================

The Car Crash Dataset (Bao et al., ACM MM 2020; MIT licence) is 1,500 real dashcam clips of
traffic accidents, 50 frames each, annotated with the frame the accident starts on, whether
the camera vehicle is involved, day or night, and the weather.

The accident never starts before frame 31 in any of the 1,500 clips. That gives a matched
within-video control that costs no extra footage:

    full   16 frames spread over frames 1..50    the collision is in the clip
    pre    16 frames spread over frames 1..30    the collision is not, same scene

So the two windows differ in whether the event happened and in nothing else: same road, same
camera, same weather, same traffic. Asking the same statements of both is the real-video
version of removing an object from a CLEVRER scene.

Clips are chosen to balance the three annotated attributes as far as the dataset allows, so
no statement can be answered well by guessing the majority.

    python vlm_real/make_questions.py --table <path to Crash_Table.csv> --n 400

Writes questions_ccd.json (uploaded to the GPU session) and questions_ccd.json.truth.json
(kept here, never uploaded, so the model is never shown an answer).
"""

import argparse
import csv
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))

# Frame indices are 1-based and match the file names C_<vid>_<nn>.jpg.
WINDOWS = {"full": (1, 50), "pre": (1, 30)}


def spread(lo, hi, n):
    """n frame numbers spread evenly over [lo, hi], endpoints included."""
    if n == 1:
        return [lo]
    return [int(round(lo + i * (hi - lo) / (n - 1))) for i in range(n)]


def load(table):
    rows = []
    for r in csv.DictReader(open(table, encoding="utf-8")):
        flags = [int(r["frame_%d" % i]) for i in range(1, 51)]
        if 1 not in flags:
            continue
        onset = flags.index(1) + 1
        rows.append({"clip": r["vidname"],
                     "onset": onset,
                     "ego": 1 if r["egoinvolve"].strip().lower() == "yes" else 0,
                     "night": 1 if r["timing"].strip().lower() == "night" else 0,
                     "adverse": 0 if r["weather"].strip().lower() == "normal" else 1})
    return rows


def choose(rows, n, seed):
    """Pick n clips that are as balanced as the dataset allows on the three attributes.

    Night is the scarce one (175 of 1,500), so it caps how even the split can be. Clips are
    taken from the rarest cells first and the common cells fill what is left.
    """
    rnd = random.Random(seed)
    cells = {}
    for r in rows:
        cells.setdefault((r["ego"], r["night"], r["adverse"]), []).append(r)
    for v in cells.values():
        rnd.shuffle(v)
    order = sorted(cells, key=lambda k: len(cells[k]))        # rarest cell first
    picked, want = [], n
    for i, k in enumerate(order):
        share = min(len(cells[k]), int(round(want / (len(order) - i))))
        picked += cells[k][:share]
        want -= share
    return sorted(picked, key=lambda r: r["clip"])[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, help="CCD Crash_Table.csv")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "questions_ccd.json"))
    a = ap.parse_args()

    rows = load(a.table)
    if not rows:
        raise SystemExit("no usable rows in %s" % a.table)
    pick = choose(rows, a.n, a.seed)

    items, truth = [], {}
    for r in pick:
        if r["onset"] <= WINDOWS["pre"][1]:
            # would put the collision inside the control window; CCD has none of these,
            # but the check stays so a different table cannot slip one through
            continue
        truth[r["clip"]] = {k: r[k] for k in ("onset", "ego", "night", "adverse")}
        for w, (lo, hi) in WINDOWS.items():
            items.append({"clip": r["clip"], "window": w,
                          "frames": spread(lo, hi, a.frames)})
    json.dump(items, open(a.out, "w"), indent=1)
    json.dump(truth, open(a.out + ".truth.json", "w"), indent=1)

    n = len(truth)
    print("%d clips, %d windows, %d frames each" % (n, len(items), a.frames))
    for k in ("ego", "night", "adverse"):
        s = sum(t[k] for t in truth.values())
        print("  %-8s %d yes / %d no  (%.0f%%)" % (k, s, n - s, 100.0 * s / n))
    print("wrote", a.out)
    print("wrote", a.out + ".truth.json", "(never uploaded)")


if __name__ == "__main__":
    main()
