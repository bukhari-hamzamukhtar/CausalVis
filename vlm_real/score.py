"""
vlm_real/score.py  —  read the real-video answers and say what the model was using
==================================================================================

Three readings, from the same answers:

  CAN IT SEE?        the two anchors, whose answer is the same for all 400 clips, and the
                     two appearance statements, which are visible in any single frame
  DOES THE EVENT
  REACH IT?          the same clip with and without the collision frames. Everything else
                     about the two is identical, so a model that reads the event must
                     answer statement 1 differently
  IS THE VIDEO
  USED AT ALL?       the same statements with no frames. That prompt is identical for every
                     clip, so it has exactly one answer, and how close the model with
                     frames comes to it is how little the frames changed

    python vlm_real/score.py --answers <answers.jsonl> [--answers more.jsonl]
"""

import argparse
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from job import STATEMENTS, build_prompt, parse_answers        # noqa: E402

NS = len(STATEMENTS)


def truth_for(t, window):
    """What each statement should be, for one clip and one window.

    `pre` stops before the first accident frame, so neither collision statement is true of
    it. The blind prompt describes the whole clip, so it is graded against `full`.
    """
    full = window != "pre"
    return [1 if full else 0,                      # a collision happens
            (1 if t["ego"] else 0) if full else 0,  # the camera vehicle is in it
            t["night"],
            t["adverse"],
            1,                                      # anchor: travelling along a road
            0]                                      # anchor: cartoon or game


def window_of(paths):
    """full, pre or blind, from the frames an answer was keyed on."""
    if not paths:
        return "blind"
    nums = [int(os.path.basename(p).split("_")[2].split(".")[0]) for p in paths]
    return "full" if max(nums) > 30 else "pre"


def clip_of(paths):
    return os.path.basename(paths[0]).split("_")[1] if paths else None


def mcnemar(a, b):
    """Paired two-sided z for two correct/incorrect vectors over the same items."""
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    if n01 + n10 == 0:
        return 0.0, n10, n01
    return (n10 - n01) / math.sqrt(n01 + n10), n10, n01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True)
    ap.add_argument("--truth", default=os.path.join(HERE, "questions_ccd.json.truth.json"))
    a = ap.parse_args()

    truth = json.load(open(a.truth, encoding="utf-8"))
    prompts = {build_prompt(False): "seen", build_prompt(True): "blind"}

    got, unparsed, foreign = {}, 0, 0
    for f in a.answers:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["prompt"] not in prompts:
                foreign += 1
                continue
            w = window_of(rec["paths"])
            c = clip_of(rec["paths"])
            vals, ok = parse_answers(rec["response"], NS)
            unparsed += 0 if ok else 1
            got[(c, w)] = [1 if v == "yes" else 0 for v in vals]

    blind = got.get((None, "blind"))
    clips = sorted({c for (c, w) in got if c and w == "full" and (c, "pre") in got})
    print("answers read: %d | clips with both windows: %d | unreadable replies: %d%s"
          % (len(got), len(clips), unparsed,
             " | ignored (other prompt): %d" % foreign if foreign else ""))
    if not clips:
        raise SystemExit("no clip has both windows yet")
    missing = [c for c in clips if c not in truth]
    if missing:
        raise SystemExit("%d clips are not in the answer key" % len(missing))

    print("\nPER STATEMENT, on the %d clips answered in both windows" % len(clips))
    print("%-4s %-11s %-42s %7s %7s %7s %7s %7s" %
          ("", "kind", "statement", "shown", "cut", "both", "blind", "always"))
    rows = []
    for i, (kind, text) in enumerate(STATEMENTS):
        acc, hit = {}, {}
        for w in ("full", "pre"):
            hit[w] = [1 if got[(c, w)][i] == truth_for(truth[c], w)[i] else 0 for c in clips]
            acc[w] = 100.0 * sum(hit[w]) / len(clips)
        # Both windows pooled. For the two collision statements this is the only balanced
        # reading: every full window contains a collision and no cut window does, so judging
        # either one alone lets a constant answer look perfect.
        hit["both"] = hit["full"] + hit["pre"]
        acc["both"] = 100.0 * sum(hit["both"]) / len(hit["both"])
        if blind is not None:
            hit["blind"] = [1 if blind[i] == truth_for(truth[c], w)[i] else 0
                            for w in ("full", "pre") for c in clips]
            acc["blind"] = 100.0 * sum(hit["blind"]) / len(hit["blind"])
        pool = [truth_for(truth[c], w)[i] for w in ("full", "pre") for c in clips]
        best = 100.0 * max(sum(pool), len(pool) - sum(pool)) / len(pool)
        rows.append((kind, text, acc, hit))
        print("%-4d %-11s %-42s %6.1f%% %6.1f%% %6.1f%% %6.1f%% %6.1f%%"
              % (i + 1, kind, text[:42], acc["full"], acc["pre"], acc["both"],
                 acc.get("blind", float("nan")), best))
    print("  shown = the 16 frames including the collision, graded on that window")
    print("  cut   = the same clip up to frame 30, before the collision begins")
    print("  both  = the two windows pooled, which is the balanced reading")
    print("  blind = no frames; one answer for every clip, graded against both windows")
    print("  always= the better of answering yes to everything or no to everything, pooled")

    print("\nDOES REMOVING THE COLLISION CHANGE THE ANSWER?")
    print("  the same clip, same road, same weather, 16 frames either way")
    for i, (kind, text) in enumerate(STATEMENTS):
        yf = sum(got[(c, "full")][i] for c in clips)
        yp = sum(got[(c, "pre")][i] for c in clips)
        ch = sum(1 for c in clips if got[(c, "full")][i] != got[(c, "pre")][i])
        print("  %d. %-44s yes %5.1f%% -> %5.1f%%   changed on %4.1f%% of clips"
              % (i + 1, text[:44], 100.0 * yf / len(clips), 100.0 * yp / len(clips),
                 100.0 * ch / len(clips)))

    if blind is not None:
        print("\nIS THE VIDEO USED AT ALL?")
        print("  the blind reply, one answer for all %d clips: %s"
              % (len(clips), ["yes" if v else "no" for v in blind]))
        for i, (kind, text) in enumerate(STATEMENTS):
            same = sum(1 for w in ("full", "pre") for c in clips
                       if got[(c, w)][i] == blind[i]) / 2.0
            acc = rows[i][2]
            z, n10, n01 = mcnemar(rows[i][3]["both"], rows[i][3]["blind"])
            print("  %d. %-40s agrees with blind on %5.1f%% | seeing is worth %+5.1f pts "
                  "(%d vs %d, z = %+.1f)"
                  % (i + 1, text[:40], 100.0 * same / len(clips),
                     acc["both"] - acc["blind"], n10, n01, z))

    print("\nALL-SAME REPLIES (the degenerate failure)")
    for w in ("full", "pre"):
        allno = sum(1 for c in clips if sum(got[(c, w)]) == 0)
        allyes = sum(1 for c in clips if sum(got[(c, w)]) == NS)
        pat = collections.Counter(tuple(got[(c, w)]) for c in clips).most_common(1)[0]
        print("  %-5s all no %4.1f%% | all yes %4.1f%% | commonest pattern %s on %4.1f%%"
              % (w, 100.0 * allno / len(clips), 100.0 * allyes / len(clips),
                 "".join("y" if v else "n" for v in pat[0]), 100.0 * pat[1] / len(clips)))


if __name__ == "__main__":
    main()
