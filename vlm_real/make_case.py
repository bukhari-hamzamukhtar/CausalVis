"""
vlm_real/make_case.py  —  the real dashcam page of the VLM4RWD case
===================================================================

The CLEVRER page shows a model answering from the wording of the question. The obvious
objection is that CLEVRER is rendered. This page answers it with the same control run on
real dashcam footage, and it does NOT reproduce the CLEVRER result. That is the honest
outcome and it is the stronger one to submit: the control tells the two situations apart.

Every number is recomputed here from the answer files. Nothing is typed in by hand.

    python vlm_real/make_case.py --answers a.jsonl [--answers b.jsonl] --motion motion.csv
"""

import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from job import STATEMENTS, build_prompt, parse_answers             # noqa: E402
from score import clip_of, window_of, truth_for, pct                # noqa: E402

NS = len(STATEMENTS)
OUT = os.path.join(HERE, "real_video_case.pdf")
MIN_RATIO = 2.0                       # pre-registered, PREREGISTRATION.md


def gather(files, truth):
    known = {build_prompt(False), build_prompt(True)}
    got = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["prompt"] not in known:
                continue
            vals, _ = parse_answers(rec["response"], NS)
            got[(clip_of(rec["paths"]), window_of(rec["paths"]))] = vals
    return got


def stats(got, truth, clips):
    """Accuracy over committed answers, and the yes-rate in each window."""
    out = {}
    for i in range(NS):
        acc, n = 0, 0
        for w in ("full", "pre"):
            for c in clips:
                v = got[(c, w)][i]
                if v == "unk":
                    continue
                n += 1
                acc += 1 if v == ("yes" if truth_for(truth[c], w)[i] else "no") else 0
        pool = [truth_for(truth[c], w)[i] for w in ("full", "pre") for c in clips]
        both = [c for c in clips
                if got[(c, "full")][i] != "unk" and got[(c, "pre")][i] != "unk"]
        out[i] = {
            "acc": pct(acc, n),
            "trivial": pct(max(sum(pool), len(pool) - sum(pool)), len(pool)),
            "yes_full": pct(sum(1 for c in both if got[(c, "full")][i] == "yes"), len(both)),
            "yes_pre": pct(sum(1 for c in both if got[(c, "pre")][i] == "yes"), len(both)),
            "changed": pct(sum(1 for c in both if got[(c, "full")][i] != got[(c, "pre")][i]),
                           len(both)),
            "n": len(both),
        }
        out[i]["gap"] = out[i]["yes_full"] - out[i]["yes_pre"]
        # the two windows are the same clip, so the comparison is paired: count the
        # clips the crash alone moves, each way, and test that difference
        b = sum(1 for c in both
                if got[(c, "full")][i] == "yes" and got[(c, "pre")][i] == "no")
        d = sum(1 for c in both
                if got[(c, "full")][i] == "no" and got[(c, "pre")][i] == "yes")
        out[i].update(b=b, d=d, z=(b - d) / math.sqrt(b + d) if b + d else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True)
    ap.add_argument("--truth", default=os.path.join(HERE, "questions_ccd.json.truth.json"))
    ap.add_argument("--motion", required=True)
    a = ap.parse_args()

    truth = json.load(open(a.truth, encoding="utf-8"))
    from visibility import load as load_motion
    vis = {c: x["ratio"] for c, x in load_motion(a.motion, truth).items()}

    got = gather(a.answers, truth)
    allclips = sorted({c for (c, w) in got if c and w == "full" and (c, "pre") in got})
    clips = [c for c in allclips if vis.get(c, 0.0) >= MIN_RATIO]
    blind = got.get((None, "blind"))
    s = stats(got, truth, clips)

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    T = lambda x, y, t, **kw: fig.text(x, y, t, va="top", **kw)

    T(0.07, 0.965, "The same control on real dashcam video\n"
                   "The model does look, and still cannot see the crash",
      fontsize=15, fontweight="bold", linespacing=1.4)
    T(0.07, 0.918, "Qwen2.5-VL-7B-Instruct  ·  Car Crash Dataset, real dashcam clips  ·  "
                   "%d clips asked twice  ·  greedy, seed 0" % len(clips),
      fontsize=8.5, color="#444444")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.903, 0.903], color="#cccccc", lw=0.8))

    T(0.07, 0.880, "The control", fontsize=11, fontweight="bold")
    T(0.07, 0.858,
      "Each clip is shown to the model twice. Once as 16 frames spanning the whole clip, so the crash\n"
      "is in them, and once as 16 frames from the first 30, so it is not. An accident never begins\n"
      "before frame 31 in this dataset, so the second window is the same road, the same weather, the\n"
      "same traffic and the same camera with the collision taken out. Only clips where the picture\n"
      "visibly changes at the annotated moment are counted, a threshold fixed before any answer was\n"
      "read. The model is asked six statements each time and replies in JSON.",
      fontsize=9.5, linespacing=1.6)

    T(0.07, 0.748, "It is reading the picture", fontsize=11, fontweight="bold")
    T(0.07, 0.726, "Accuracy over the two windows pooled, against the best constant answer:",
      fontsize=9.5)
    rows = [(3, "it is night"), (4, "the road is wet or snowy")]
    y = 0.700
    T(0.085, y, "statement", fontsize=8.5, fontweight="bold", color="#555555")
    T(0.52, y, "model", fontsize=8.5, fontweight="bold", color="#555555")
    T(0.65, y, "constant answer", fontsize=8.5, fontweight="bold", color="#555555")
    for k, (i, label) in enumerate(rows):
        yy = y - 0.021 - k * 0.019
        T(0.085, yy, label, fontsize=9.5)
        T(0.52, yy, "%.1f%%" % s[i - 1]["acc"], fontsize=9.5, fontweight="bold",
          family="DejaVu Sans Mono", color="#2e6b3e")
        T(0.65, yy, "%.1f%%" % s[i - 1]["trivial"], fontsize=9.5,
          family="DejaVu Sans Mono", color="#777777")
    T(0.07, 0.632,
      "Two further statements have one right answer on every clip: the camera is on a road, and the\n"
      "footage is not a cartoon. It answers both correctly on %.1f%% and %.1f%% of clips. No single\n"
      "constant reply can get both, so it is reading the picture, which is the part that did not happen\n"
      "on rendered video. What follows is therefore not a model refusing to look."
      % (s[4]["acc"], s[5]["acc"]),
      fontsize=9, linespacing=1.6)

    T(0.07, 0.556, "It is not reading the crash", fontsize=11, fontweight="bold")
    T(0.07, 0.534,
      "\"A collision happens between two or more road users\", asked of the same clip with the crash\n"
      "in the frames and with it removed:",
      fontsize=9.5, linespacing=1.6)

    ax = fig.add_axes([0.30, 0.395, 0.52, 0.095])
    vals = [s[0]["yes_full"], s[0]["yes_pre"]]
    bars = ax.barh([0, 1], vals, color=["#b23b3b", "#4a6fa5"], height=0.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["crash is in the frames", "same clip, crash removed"], fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of clips answered \"yes, a collision happens\"", fontsize=8.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=8); ax.tick_params(axis="y", length=0)
    for b, v in zip(bars, vals):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, "%.1f%%" % v,
                va="center", fontsize=9, fontweight="bold")

    T(0.07, 0.355,
      "The answer leans the right way by %.0f points and the lean is not reliable. Both windows are\n"
      "the same clip, so the test is paired: taking the crash out turns the answer from yes to no on\n"
      "%d clips and from no to yes on %d others, a net %d of %d (z = %.2f, p = %.2f). It reports a collision\n"
      "on %.0f%% of clips that contain none, and over both windows it scores %.1f%% where ignoring the\n"
      "video and always saying the same thing scores %.1f%%."
      % (s[0]["gap"], s[0]["b"], s[0]["d"], s[0]["b"] - s[0]["d"], s[0]["n"], s[0]["z"],
         math.erfc(abs(s[0]["z"]) / math.sqrt(2)), s[0]["yes_pre"], s[0]["acc"],
         s[0]["trivial"]),
      fontsize=9, linespacing=1.6)

    T(0.07, 0.272, "Blind, it declines instead of guessing", fontsize=11, fontweight="bold")
    blindtxt = ("it answered \"unknown\" to all six statements"
                if blind and all(v == "unk" for v in blind)
                else "its one blind reply was %s" % blind)
    T(0.07, 0.250,
      "Asked the identical question with no frames attached, %s.\n"
      "On rendered video the same model answered \"yes\" to everything instead. The control therefore\n"
      "tells the two situations apart rather than returning one verdict everywhere, which is the\n"
      "property that makes it worth running." % blindtxt,
      fontsize=9, linespacing=1.6)

    T(0.07, 0.175, "Why it matters", fontsize=11, fontweight="bold")
    T(0.07, 0.153,
      "A model that reads the weather off a dashcam at %.0f%% and tells night from day at %.0f%% looks\n"
      "grounded, and on the one question a driving system cares about it is at chance. Accuracy\n"
      "on easy visible attributes is not evidence that the event was seen. The two windows here cost\n"
      "nothing to build: the second is the same clip, cut short. Any video dataset with a timestamped\n"
      "event can be split the same way, with no new annotation, and any deployment can ask whether its\n"
      "model's answer actually changes when the thing it is asked about is removed."
      % (s[3]["acc"], s[2]["acc"]),
      fontsize=9, linespacing=1.6)

    T(0.07, 0.048,
      "Reproducibility  ·  Qwen2.5-VL-7B-Instruct, 16 frames per window, greedy decoding, seed 0, one "
      "T4. Car Crash\nDataset (Bao et al. 2020), %d of its clips, balanced for day and night and for "
      "weather. One model, one seed, so\nnothing here is a claim about other models. Threshold and "
      "analysis fixed in writing before the answers were read." % len(allclips),
      fontsize=8, color="#666666", linespacing=1.6)

    with PdfPages(OUT) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print("wrote %s" % OUT)
    print("  clips %d of %d above the visibility threshold" % (len(clips), len(allclips)))
    for i, (kind, text) in enumerate(STATEMENTS):
        print("  %d %-11s acc %5.1f%% (trivial %5.1f%%)  yes %5.1f -> %5.1f  gap %+5.1f"
              % (i + 1, kind, s[i]["acc"], s[i]["trivial"], s[i]["yes_full"],
                 s[i]["yes_pre"], s[i]["gap"]))
    print("  blind reply: %s" % blind)


if __name__ == "__main__":
    main()
