"""
vlm_real/job.py  —  the grounding probe on real dashcam video
=============================================================

Same model, same prompter and the same answer cache as the CLEVRER baseline in
vlm_baseline/, pointed at real footage instead of rendered footage.

For every clip the model is asked the same six statements three times:

    full    16 frames spread over frames 1..50 of the clip   the collision is shown
    pre     16 frames spread over frames 1..30 of the clip   the collision is not shown
    blind   no frames at all

`full` against `pre` removes the event and keeps the scene. `full` against `blind` removes
the footage. Two of the six statements are about the event, two are about how the scene
looks, and two are anchors whose answer is the same for every clip, which is what tells a
model that is reading the frames apart from one that is answering "no" to everything.

Frames are read straight from the mounted Kaggle copy of the Car Crash Dataset, so nothing
is downloaded and nothing is written except the answers.

    python vlm_real/job.py --questions questions_ccd.json --out answers.jsonl \
        --ccd /kaggle/input/car-crash-dataset-ccd --backend hf
"""

import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vlm import AnswerCache, Prompter, key_of                    # noqa: E402

SEEN = ("These frames are taken in order from a short video recorded by a dashcam in a "
        "moving vehicle.\n")
BLIND = ("A short video was recorded by a dashcam in a moving vehicle. You cannot see the "
         "video.\n")

# Fixed order, identical in every condition, so the full/pre contrast is not an order effect.
#   event       true only when the collision is inside the frames shown
#   appearance  true of the clip however it is cut
#   anchor      the same answer for all 400 clips, a check on degenerate replies
STATEMENTS = [
    ("event", "A collision happens between two or more road users."),
    ("event", "The vehicle the camera is mounted on is involved in a collision."),
    ("appearance", "The scene is recorded at night."),
    ("appearance", "The road is wet or snow covered, or it is raining or snowing."),
    ("anchor_yes", "The camera is travelling along a road."),
    ("anchor_no", "The footage is a cartoon or a computer game rather than real video."),
]
TASK_SEEN = ("\nFor each of the statements above, say whether it is true of what these frames show. "
             "Reply with JSON only, one entry per statement, in the same order:\n"
             '{"answers": ["yes", "no", ...]}\n')
TASK_BLIND = ("\nFor each of the statements above, say whether it is true of that video. Reply with "
              "JSON only, one entry per statement, in the same order:\n"
              '{"answers": ["yes", "no", ...]}\n')


def build_prompt(blind):
    lines = ["%d. %s" % (i + 1, t) for i, (_, t) in enumerate(STATEMENTS)]
    head = BLIND if blind else SEEN
    return head + "\nStatements:\n" + "\n".join(lines) + (TASK_BLIND if blind else TASK_SEEN)


def frame_keys(clip, frames):
    """What an answer is remembered by: the clip and which frames of it were shown, and
    nothing about the machine that ran the job."""
    return ["ccd/C_%s_%02d.jpg" % (clip, f) for f in frames]


def find_root(ccd):
    """The folder that holds the frames, wherever Kaggle mounted the dataset."""
    if os.path.isdir(os.path.join(ccd, "CrashBest")):
        return os.path.join(ccd, "CrashBest")
    hits = glob.glob(os.path.join(ccd, "**", "CrashBest"), recursive=True)
    if hits:
        return hits[0]
    hits = glob.glob(os.path.join(ccd, "**", "C_*_01.jpg"), recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    raise SystemExit("no CCD frames under %s" % ccd)


REFUSAL = ("unknown", "unclear", "unsure", "cannot tell", "can't tell", "cannot determine",
           "not sure", "n/a", "unanswerable", "indeterminate")


def one(v):
    """yes, no or unk for a single reply token.

    A refusal is kept as a refusal. With no frames to look at the model often answers
    "unknown" rather than guessing, and reading that as "no" would turn an honest refusal
    into a committed answer and flatter every number that follows.
    """
    s = str(v).strip().lower().strip('."\' ')
    if s.startswith("y") or s == "true":
        return "yes"
    if s in ("n", "no", "false") or s.startswith("no "):
        return "no"
    if any(r in s for r in REFUSAL):
        return "unk"
    if s.startswith("n"):
        return "no"
    return "unk"


def parse_answers(text, n):
    """Pull n answers out of the reply, each yes, no or unk.

    The model does not always return the object it was asked for: sometimes a bare list,
    sometimes one object per statement, sometimes prose. Three readings are tried in order
    and the first that yields n entries wins, so a stray "no" in a sentence cannot overrule
    a well formed reply.
    """
    import re
    text = text or ""
    for m in re.finditer(r"[\[{].*[\]}]", text, re.S):          # 1. real JSON
        try:
            data = json.loads(m.group(0))
        except Exception:
            continue
        out = None
        if isinstance(data, list):
            out = data
        elif isinstance(data, dict):
            for k in ("answers", "answer", "results"):
                if isinstance(data.get(k), list):
                    out = data[k]
                    break
        if out is not None and len(out) >= n:
            return [one(v) for v in out[:n]], True
    toks = re.findall(r'"\s*(yes|no|unknown|unclear|unsure|true|false)\s*"', text, re.I)
    if len(toks) < n:                                            # 2. quoted tokens
        toks = re.findall(r"\b(yes|no|unknown|unclear|unsure|n/a)\b", text, re.I)
    vals = [one(v) for v in toks[:n]]                            # 3. bare words
    ok = len(vals) == n
    vals += ["unk"] * (n - len(vals))
    return vals, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(HERE, "questions_ccd.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "answers.jsonl"))
    ap.add_argument("--cache", default="", help="extra answer files to read, comma separated")
    ap.add_argument("--ccd", default="/kaggle/input/car-crash-dataset-ccd")
    ap.add_argument("--model", default="Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--backend", default="hf", choices=["hf", "replay"])
    ap.add_argument("--dtype", default="mixed")
    ap.add_argument("--max-pixels", type=int, default=448 * 448,
                    help="per frame; the CLEVRER baseline used 224*224")
    ap.add_argument("--conditions", default="full,pre,blind")
    ap.add_argument("--limit", type=int, default=None, help="clips, for a smoke test")
    ap.add_argument("--shard", default="", help="i/n: take every nth clip starting at i, so "
                                                "two sessions split the set and each keeps "
                                                "the same mix of clips")
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    conds = [c for c in a.conditions.split(",") if c]
    items = json.load(open(a.questions, encoding="utf-8"))
    by_clip = {}
    for it in items:
        by_clip.setdefault(it["clip"], {})[it["window"]] = it["frames"]
    clips = sorted(by_clip)
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        clips = [c for k, c in enumerate(clips) if k % n == i]
    clips = clips[:a.limit]

    root = find_root(a.ccd) if any(c != "blind" for c in conds) else None
    print("frames:", root, flush=True)

    cache = AnswerCache([f for f in ([a.out] + a.cache.split(",")) if f], write_file=a.out)
    pr = Prompter(model=a.model, seed=a.seed, cache=cache, backend=a.backend,
                  dtype=a.dtype, max_pixels=a.max_pixels)

    # What is left to ask, worked out before any image is touched. The blind prompt carries
    # no frames and so is the same string for every clip: one answer covers all of them, and
    # that it can is the measurement.
    plan, skipped, planned = [], 0, set()
    for c in clips:
        for cond in conds:
            blind = cond == "blind"
            prompt = build_prompt(blind)
            names = [] if blind else frame_keys(c, by_clip[c][cond])
            k = key_of(pr.model_name, pr.seed, prompt, names)
            if k in planned:
                continue
            if cache.get(k) is None:
                plan.append((c, cond, prompt, names))
                planned.add(k)
            else:
                skipped += 1
    print("%d clips | %d prompts to ask, %d already answered | %d px per frame"
          % (len(clips), len(plan), skipped, a.max_pixels), flush=True)
    if not plan:
        return

    t0 = time.time()
    asked = failed = 0
    for n, (c, cond, prompt, names) in enumerate(plan):
        if time.time() - t0 > a.hours * 3600:
            print("time budget reached, stopping cleanly", flush=True)
            break
        paths = [] if cond == "blind" else [os.path.join(root, os.path.basename(k))
                                            for k in names]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            print("clip %s %s: %d frames missing, skipped" % (c, cond, len(missing)),
                  flush=True)
            failed += 1
            continue
        try:
            pr.ask(prompt, paths, max_new_tokens=128, key_paths=names)
            asked += 1
        except Exception as e:
            failed += 1
            print("clip %s %s failed: %s" % (c, cond, e), flush=True)
        if (n + 1) % 25 == 0 or n + 1 == len(plan):
            el = (time.time() - t0) / 60
            left = (len(plan) - n - 1) * (el / (n + 1))
            print("%d/%d | asked %d, failed %d | %.1f min used, about %.0f min left | "
                  "%.1f s per prompt"
                  % (n + 1, len(plan), asked, failed, el, left,
                     pr.gpu_seconds / max(1, pr.calls)), flush=True)
    print("done: %d new answers, %.1f GPU minutes, file %s"
          % (pr.calls, pr.gpu_seconds / 60, a.out), flush=True)


if __name__ == "__main__":
    main()
