"""
vlm_real/selftest.py  —  prove the scorer before any GPU time is spent
======================================================================

Builds answer files by hand for policies whose score is known in advance, then runs the real
scorer over them. No model, no GPU, no network.

  perfect        every statement answered correctly        every row must read 100%
  always no      "no" six times, whatever is shown         must equal the share of false
                 statements in the key
  always yes     "yes" six times                           must equal the share of true ones
  appearance     correct on the two appearance statements  the event rows must fall to the
  only           and the anchors, blind on the two event   trivial rate while the appearance
                 ones (answers "no")                       rows stay at 100%

The last policy is the one that matters: it is what a model that reads the picture but not
the event would produce, and the scorer has to tell it apart from a model that reads both.

    python vlm_real/selftest.py
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from job import STATEMENTS, build_prompt, frame_keys           # noqa: E402
from score import truth_for                                    # noqa: E402

NS = len(STATEMENTS)


def rec(prompt, paths, answers):
    return {"key": "x", "model": "selftest", "seed": 0, "paths": paths, "prompt": prompt,
            "response": json.dumps({"answers": ["yes" if v else "no" for v in answers]}),
            "new_tokens": 0, "seconds": 0.0}


def write(path, truth, clips, policy):
    seen, blind_prompt = build_prompt(False), build_prompt(True)
    with open(path, "w", encoding="utf-8") as fh:
        for c in clips:
            for w, frames in (("full", [1, 50]), ("pre", [1, 30])):
                want = truth_for(truth[c], w)
                fh.write(json.dumps(rec(seen, frame_keys(c, frames),
                                        policy(want))) + "\n")
        fh.write(json.dumps(rec(blind_prompt, [], [0] * NS)) + "\n")


POLICIES = {
    "perfect": lambda want: want,
    "always no": lambda want: [0] * NS,
    "always yes": lambda want: [1] * NS,
    # reads the picture, never the event: statements 1 and 2 are answered "no" regardless
    "appearance only": lambda want: [0, 0] + list(want[2:]),
}


def main():
    truth = json.load(open(os.path.join(HERE, "questions_ccd.json.truth.json"),
                           encoding="utf-8"))
    clips = sorted(truth)[:120]
    truth = {c: truth[c] for c in clips}
    tmp = tempfile.mkdtemp(prefix="vlmreal_selftest_")
    key = os.path.join(tmp, "truth.json")
    json.dump(truth, open(key, "w"))

    for name, policy in POLICIES.items():
        f = os.path.join(tmp, name.replace(" ", "_") + ".jsonl")
        write(f, truth, clips, policy)
        print("\n" + "=" * 78)
        print("POLICY:", name, flush=True)
        print("=" * 78, flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "score.py"),
                        "--answers", f, "--truth", key], check=True)
    print("\nscratch files in", tmp)


if __name__ == "__main__":
    main()
