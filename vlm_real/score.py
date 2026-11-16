"""
vlm_real/score.py  —  read the real-video answers and say what the model was using
==================================================================================

Three readings, from the same answers:

  CAN IT SEE?        the two anchors, whose answer is the same for all clips, and the two
                     appearance statements, which are visible in any single frame
  DOES THE EVENT
  REACH IT?          the same clip with and without the collision frames. Everything else
                     about the two is identical, so a model that reads the event must
                     answer statement 1 differently. This contrast is immune to a model
                     that simply says yes a lot, because a standing bias moves both windows
  IS THE VIDEO
  USED AT ALL?       the same statements with no frames. That prompt is identical for every
                     clip, so it has exactly one answer

A reply of "unknown" is kept as a refusal and never counted as "no". Accuracy is therefore
reported over the answers the model actually committed to, with the refusal rate beside it.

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
WINDOWS = ("full", "pre")


def truth_for(t, window):
    """What each statement should be, for one clip and one window.

    `pre` stops before the first accident frame, so neither collision statement is true of
    it. The blind prompt describes the whole clip, so it is graded against both windows the
    same way the seen conditions are.
    """
    full = window != "pre"
    return [1 if full else 0,
            (1 if t["ego"] else 0) if full else 0,
            t["night"],
            t["adverse"],
            1,
            0]


def window_of(paths):
    if not paths:
        return "blind"
    nums = [int(os.path.basename(p).split("_")[2].split(".")[0]) for p in paths]
    return "full" if max(nums) > 30 else "pre"


def clip_of(paths):
    return os.path.basename(paths[0]).split("_")[1] if paths else None


def mcnemar(a, b):
    """Paired two-sided z over items where both sides gave an answer."""
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    if n01 + n10 == 0:
        return 0.0, n10, n01
    return (n10 - n01) / math.sqrt(n01 + n10), n10, n01


def pct(num, den):
    return float("nan") if not den else 100.0 * num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="append", required=True)
    ap.add_argument("--truth", default=os.path.join(HERE, "questions_ccd.json.truth.json"))
    ap.add_argument("--motion", default="", help="motion.csv, to read how visible each "
                                                 "annotated accident actually is")
    ap.add_argument("--min-ratio", type=float, default=0.0,
                    help="keep only clips whose picture changes at least this much at the "
                         "onset, relative to ordinary driving in the same clip "
                         "(2.0 is the pre-registered primary subset)")
    a = ap.parse_args()

    truth = json.load(open(a.truth, encoding="utf-8"))
    vis = {}
    if a.motion:
        from visibility import load as load_motion
        vis = {c: x["ratio"] for c, x in load_motion(a.motion, truth).items()}
    known = {build_prompt(False), build_prompt(True)}

    got, foreign, unreadable = {}, 0, 0
    for f in a.answers:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["prompt"] not in known:
                foreign += 1
                continue
            vals, ok = parse_answers(rec["response"], NS)
            unreadable += 0 if ok else 1
            got[(clip_of(rec["paths"]), window_of(rec["paths"]))] = vals

    blind = got.get((None, "blind"))
    clips = sorted({c for (c, w) in got if c and w == "full" and (c, "pre") in got})
    allclips = list(clips)
    if a.min_ratio > 0:
        if not vis:
            raise SystemExit("--min-ratio needs --motion")
        clips = [c for c in clips if vis.get(c, 0.0) >= a.min_ratio]
    print("answers read: %d | clips with both windows: %d | replies in an unexpected shape: "
          "%d%s" % (len(got), len(allclips), unreadable,
                    " | ignored (other prompt): %d" % foreign if foreign else ""))
    if a.min_ratio > 0:
        print("visible subset: %d of %d clips change at least %.1fx as much at the annotated "
              "accident as in ordinary driving" % (len(clips), len(allclips), a.min_ratio))
    if not clips:
        raise SystemExit("no clip has both windows yet")
    missing = [c for c in clips if c not in truth]
    if missing:
        raise SystemExit("%d clips are not in the answer key" % len(missing))

    # correct / wrong / refused, per statement and condition
    hit = {}
    for i in range(NS):
        for w in WINDOWS:
            hit[(i, w)] = [(1 if got[(c, w)][i] == ("yes" if truth_for(truth[c], w)[i]
                                                    else "no") else 0)
                           if got[(c, w)][i] != "unk" else None for c in clips]
        hit[(i, "both")] = hit[(i, "full")] + hit[(i, "pre")]
        if blind is not None:
            hit[(i, "blind")] = [(1 if blind[i] == ("yes" if truth_for(truth[c], w)[i]
                                                    else "no") else 0)
                                 if blind[i] != "unk" else None
                                 for w in WINDOWS for c in clips]

    def acc(i, w):
        v = [x for x in hit[(i, w)] if x is not None]
        return pct(sum(v), len(v)), pct(sum(1 for x in hit[(i, w)] if x is None),
                                        len(hit[(i, w)]))

    print("\nPER STATEMENT, on the %d clips answered in both windows" % len(clips))
    print("  accuracy over the answers the model committed to; 'ref' is how often it "
          "refused")
    print("%-3s %-11s %-34s %7s %5s %7s %7s %7s %7s" %
          ("", "kind", "statement", "shown", "ref", "cut", "both", "blind", "always"))
    for i, (kind, text) in enumerate(STATEMENTS):
        af, rf = acc(i, "full")
        ac, _ = acc(i, "pre")
        ab, _ = acc(i, "both")
        abl = acc(i, "blind")[0] if blind is not None else float("nan")
        pool = [truth_for(truth[c], w)[i] for w in WINDOWS for c in clips]
        best = pct(max(sum(pool), len(pool) - sum(pool)), len(pool))
        print("%-3d %-11s %-34s %6.1f%% %4.0f%% %6.1f%% %6.1f%% %6.1f%% %6.1f%%"
              % (i + 1, kind, text[:34], af, rf, ac, ab, abl, best))
    print("  shown = 16 frames including the collision | cut = the same clip to frame 30")
    print("  both  = the two windows pooled, the only balanced reading of statements 1 and 2")
    print("  always= the better of answering yes to everything or no to everything, pooled")

    print("\nDOES REMOVING THE COLLISION CHANGE THE ANSWER?")
    print("  the same clip, same road, same weather, 16 frames either way, so a model that")
    print("  simply says yes a lot moves both columns together and the gap stays flat")
    for i, (kind, text) in enumerate(STATEMENTS):
        both = [c for c in clips if got[(c, "full")][i] != "unk" and got[(c, "pre")][i] != "unk"]
        yf = sum(1 for c in both if got[(c, "full")][i] == "yes")
        yp = sum(1 for c in both if got[(c, "pre")][i] == "yes")
        ch = sum(1 for c in both if got[(c, "full")][i] != got[(c, "pre")][i])
        print("  %d. %-34s yes %5.1f%% -> %5.1f%%  (gap %+5.1f)  changed on %4.1f%% of %d"
              % (i + 1, text[:34], pct(yf, len(both)), pct(yp, len(both)),
                 pct(yf, len(both)) - pct(yp, len(both)), pct(ch, len(both)), len(both)))

    print("\nTHE TWO DIRECTIONS OF ERROR ON THE COLLISION STATEMENTS")
    print("  a miss is a collision that is in the frames and was answered no. Nothing the")
    print("  model might be doing instead, such as reading a crash it can see coming,")
    print("  explains a miss.")
    for i in (0, 1):
        want = [truth_for(truth[c], "full")[i] for c in clips]
        shown = [c for c, t in zip(clips, want) if t and got[(c, "full")][i] != "unk"]
        miss = sum(1 for c in shown if got[(c, "full")][i] == "no")
        cut = [c for c in clips if got[(c, "pre")][i] != "unk"]
        inv = sum(1 for c in cut if got[(c, "pre")][i] == "yes")
        print("  %d. %-34s missed %d of %d shown (%.1f%%) | invented on %d of %d cut (%.1f%%)"
              % (i + 1, STATEMENTS[i][1][:34], miss, len(shown), pct(miss, len(shown)),
                 inv, len(cut), pct(inv, len(cut))))

    if vis:
        print("\nAGAINST HOW VISIBLE THE ANNOTATED ACCIDENT IS")
        print("  clips sorted by how much the picture changes at the onset relative to")
        print("  ordinary driving in the same clip, then cut into five equal groups.")
        print("  If the model reads the event, the gap should widen down the table.")
        print("  %-14s %4s %8s %9s %9s %7s" %
              ("change at onset", "n", "median", "yes shown", "yes cut", "gap"))
        ranked = sorted((c for c in allclips if c in vis), key=lambda c: vis[c])
        g = max(1, len(ranked) // 5)
        for b in range(5):
            grp = ranked[b * g:(b + 1) * g] if b < 4 else ranked[4 * g:]
            grp = [c for c in grp if got[(c, "full")][0] != "unk"
                   and got[(c, "pre")][0] != "unk"]
            if not grp:
                continue
            yf = pct(sum(1 for c in grp if got[(c, "full")][0] == "yes"), len(grp))
            yp = pct(sum(1 for c in grp if got[(c, "pre")][0] == "yes"), len(grp))
            lo, hi = vis[ranked[b * g]], vis[grp[-1]]
            print("  %5.2f - %5.2fx  %4d %7.2fx %8.1f%% %8.1f%% %+6.1f"
                  % (lo, hi, len(grp), sorted(vis[c] for c in grp)[len(grp) // 2],
                     yf, yp, yf - yp))

    if blind is not None:
        print("\nIS THE VIDEO USED AT ALL?")
        print("  with no frames the prompt is the same string for every clip, so there is")
        print("  one blind reply in total: %s" % blind)
        for i, (kind, text) in enumerate(STATEMENTS):
            if blind[i] == "unk":
                print("  %d. %-34s blind: refused to answer" % (i + 1, text[:34]))
                continue
            same = sum(1 for w in WINDOWS for c in clips if got[(c, w)][i] == blind[i])
            tot = sum(1 for w in WINDOWS for c in clips if got[(c, w)][i] != "unk")
            pair = [(x, y) for x, y in zip(hit[(i, "both")], hit[(i, "blind")])
                    if x is not None and y is not None]
            z, n10, n01 = mcnemar([x for x, _ in pair], [y for _, y in pair])
            print("  %d. %-34s agrees with blind on %5.1f%% | seeing is worth %+5.1f pts "
                  "(%d vs %d, z = %+.1f)"
                  % (i + 1, text[:34], pct(same, 2 * len(clips)),
                     acc(i, "both")[0] - acc(i, "blind")[0], n10, n01, z))

    print("\nALL-SAME REPLIES (the degenerate failure)")
    for w in WINDOWS:
        allno = sum(1 for c in clips if all(v == "no" for v in got[(c, w)]))
        allyes = sum(1 for c in clips if all(v == "yes" for v in got[(c, w)]))
        allunk = sum(1 for c in clips if all(v == "unk" for v in got[(c, w)]))
        pat = collections.Counter(tuple(got[(c, w)]) for c in clips).most_common(1)[0]
        print("  %-5s all no %4.1f%% | all yes %4.1f%% | all refused %4.1f%% | commonest "
              "%s on %4.1f%%"
              % (w, pct(allno, len(clips)), pct(allyes, len(clips)), pct(allunk, len(clips)),
                 "".join({"yes": "y", "no": "n", "unk": "?"}[v] for v in pat[0]),
                 pct(pat[1], len(clips))))


if __name__ == "__main__":
    main()
