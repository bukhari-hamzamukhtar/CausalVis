"""
vlm_real/visibility.py  —  is there anything to see at the annotated accident?
==============================================================================

CCD says which frame an accident starts on. It does not say whether a reader could tell.
Clip 000086 is a dark, motion blurred night scene whose vehicles are far away: brightened and
at full resolution, frame 31 looks like frame 28. A model that answers "no collision" there
is right about what is on the screen, and counting that as a miss would grade it against
evidence that is not present. CLEVRER had the same flaw, where a fifth of its annotated
collisions were invisible to any measurement we could make.

So visibility is measured. motion_kernel.py writes the mean absolute difference between every
consecutive pair of a clip's 50 frames. Dashcam footage moves constantly because the camera
moves, so a clip is compared only with itself:

    baseline   the median consecutive-frame change over frames 8..24, well before any onset
    peak       the largest change from two frames before the onset to five frames after
    ratio      peak / baseline

A ratio near 1 means the accident frame is no more eventful than ordinary driving in the same
clip. A large ratio means something abrupt happens where the annotation says it does.

    python vlm_real/visibility.py --motion <motion.csv>
"""

import argparse
import csv
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = (8, 24)            # frames whose changes define "ordinary driving" for that clip
NEAR = (-2, 5)            # how far either side of the onset to look for the event


def load(motion, truth):
    """clip -> dict with the 49 differences, the baseline, the peak and the ratio."""
    out = {}
    for r in csv.DictReader(open(motion, encoding="utf-8")):
        c = r["clip"]
        if c not in truth:
            continue
        d = [float(r["d%02d" % i]) for i in range(1, 50)]     # d[k-1] = frame k -> k+1
        o = truth[c]["onset"]
        base = st.median(d[BASE[0] - 1:BASE[1]])
        lo = max(1, o + NEAR[0])
        hi = min(49, o + NEAR[1])
        peak = max(d[lo - 1:hi]) if hi >= lo else 0.0
        out[c] = {"d": d, "baseline": base, "peak": peak,
                  "ratio": (peak / base) if base > 1e-6 else float("inf")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--truth", default=os.path.join(HERE, "questions_ccd.json.truth.json"))
    a = ap.parse_args()

    truth = json.load(open(a.truth, encoding="utf-8"))
    v = load(a.motion, truth)
    print("clips measured: %d of %d in the key" % (len(v), len(truth)))

    rs = sorted(x["ratio"] for x in v.values())
    n = len(rs)
    print("\nHOW MUCH THE PICTURE CHANGES AT THE ANNOTATED ACCIDENT")
    print("  (largest change near the onset, as a multiple of that clip's own ordinary change)")
    for name, q in (("p10", 0.10), ("p25", 0.25), ("median", 0.50), ("p75", 0.75),
                    ("p90", 0.90)):
        print("  %-6s %5.2fx" % (name, rs[min(n - 1, int(q * n))]))
    for t in (1.2, 1.5, 2.0, 3.0):
        k = sum(1 for r in rs if r < t)
        print("  below %.1fx: %3d clips (%4.1f%%) -- no more eventful than ordinary driving"
              % (t, k, 100.0 * k / n))

    print("\nMEAN CHANGE, LINED UP ON THE ANNOTATED ONSET")
    print("  each clip divided by its own baseline first, so camera motion cancels")
    prof = {}
    for c, x in v.items():
        o = truth[c]["onset"]
        for k in range(-8, 9):
            i = o + k
            if 1 <= i <= 49 and x["baseline"] > 1e-6:
                prof.setdefault(k, []).append(x["d"][i - 1] / x["baseline"])
    for k in range(-8, 9):
        if k in prof:
            m = st.mean(prof[k])
            print("  %+3d %5.2fx %s" % (k, m, "#" * int(round(m * 18))))

    print("\nBY ANNOTATION")
    for key, label in (("ego", "camera vehicle involved"), ("night", "night"),
                       ("adverse", "wet or snowy")):
        for val in (1, 0):
            sel = [v[c]["ratio"] for c in v if truth[c][key] == val]
            if sel:
                print("  %-24s %-3s n=%3d  median %5.2fx"
                      % (label, "yes" if val else "no", len(sel), st.median(sel)))


if __name__ == "__main__":
    main()
