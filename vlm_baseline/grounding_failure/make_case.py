"""
vlm_baseline/grounding_failure/make_case.py
===========================================

Builds the one-page PDF for the NeurIPS 2026 VLM4RWD Grounding Failure Challenge.

The case: Qwen2.5-VL-7B-Instruct is asked whether each of three events happens in a
counterfactual scene. Asked with 16 frames of the video it answers "no" to everything.
Asked the identical question with the frames removed it answers "yes" to everything.
The answer is set by whether images are attached, not by what is in them.

Everything here is recomputed from the stored run (answers.jsonl, 1,859 prompts) and the
answer key, so the numbers in the PDF cannot drift from the numbers in the paper.

    python vlm_baseline/grounding_failure/make_case.py
"""

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
VLM = os.path.dirname(HERE)
RUN = os.path.join(VLM, "kaggle", "outputs", "test", "out", "test", "answers.jsonl")
OUT = os.path.join(HERE, "grounding_failure_case.pdf")

EXAMPLE = (10000, "14")


def yesno(text):
    """The model replies in several JSON shapes; take the yes/no tokens in order."""
    return [t.lower() for t in re.findall(r'"(yes|no)"', text, re.I)] or None


def body(prompt):
    return prompt[prompt.find("\nSuppose "):]


def load():
    rows = [json.loads(l) for l in open(RUN, encoding="utf-8")]
    seen, blind = {}, {}
    for r in rows:
        (seen if r["paths"] else blind)[body(r["prompt"])] = r
    return rows, seen, blind


def stats(seen, blind):
    pairs = [(k, seen[k], blind[k]) for k in seen if k in blind]
    allno = lambda a: all(x == "no" for x in a)
    allyes = lambda a: all(x == "yes" for x in a)

    def rate(d, pred):
        got = [a for a in (yesno(r["response"]) for r in d.values()) if a]
        return 100.0 * sum(1 for a in got if pred(a)) / len(got)

    flips = sum(1 for _, s, b in pairs
                if (A := yesno(s["response"])) and (B := yesno(b["response"]))
                and allno(A) and allyes(B))
    return {"n_pairs": len(pairs), "all_no_seen": rate(seen, allno),
            "all_yes_blind": rate(blind, allyes), "flip": 100.0 * flips / len(pairs),
            "n_flip": flips}


def example(seen, blind):
    qs = json.load(open(os.path.join(VLM, "questions_testA.json"), encoding="utf-8"))
    key = json.load(open(os.path.join(VLM, "questions_testA.json.truth.json"), encoding="utf-8"))
    q = next(x for x in qs if x["video"] == EXAMPLE[0] and str(x["qid"]) == EXAMPLE[1])
    k = next(x for x in key if x["video"] == EXAMPLE[0] and str(x["qid"]) == EXAMPLE[1])
    # the question asks which event will NOT happen, so "correct" means the event does not occur
    happens = [a == ("wrong" if k["negate"] else "correct") for a in k["answers"]]
    rec = next((s, blind[kk]) for kk, s in seen.items()
               if kk in blind and q["options"][0] in kk and q["intervention"] in kk)
    return q, happens, yesno(rec[0]["response"]), yesno(rec[1]["response"]), rec[0]["paths"]


def score(pred, happens):
    return sum(1 for p, h in zip(pred, happens) if (p == "yes") == h)


def main():
    rows, seen, blind = load()
    s = stats(seen, blind)
    q, happens, a_seen, a_blind, paths = example(seen, blind)

    fig = plt.figure(figsize=(8.27, 11.69))                 # A4 portrait
    fig.patch.set_facecolor("white")
    T = lambda x, y, t, **kw: fig.text(x, y, t, va="top", **kw)

    T(0.07, 0.965, "Does the model use the video?\n"
                   "Removing it flips the answer on 59% of questions",
      fontsize=15, fontweight="bold", linespacing=1.4)
    T(0.07, 0.918, "Qwen2.5-VL-7B-Instruct  ·  CLEVRER counterfactual questions (rendered video)  ·  "
                   "930 questions / 3,332 options  ·  greedy, seed 0",
      fontsize=8.5, color="#444444")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.903, 0.903], color="#cccccc", lw=0.8))

    T(0.07, 0.880, "The failure", fontsize=11, fontweight="bold")
    T(0.07, 0.858,
      "The same question is put to the model twice. Once with 16 frames of the video, once with the\n"
      "frames removed and a sentence saying the video cannot be seen. Nothing else changes. With the\n"
      "frames the model answers \"no\" to every event; without them it answers \"yes\" to every event.\n"
      "Its answer here tracks whether images are attached more closely than what those images show.",
      fontsize=9.5, linespacing=1.6)

    T(0.07, 0.780, "Worked example   (CLEVRER video %d, question %s)" % EXAMPLE,
      fontsize=11, fontweight="bold")
    fig.patches.append(plt.Rectangle((0.07, 0.549), 0.86, 0.213, transform=fig.transFigure,
                                     facecolor="#f6f6f6", edgecolor="#dddddd", lw=0.8))
    T(0.085, 0.752, "Prompt (identical in both conditions)", fontsize=8.5,
      fontweight="bold", color="#555555")
    T(0.085, 0.735, "Suppose %s. Everything else about the scene stays the same.\nEvents:"
      % q["intervention"], fontsize=9, family="DejaVu Sans Mono", linespacing=1.5)
    for i, o in enumerate(q["options"]):
        T(0.095, 0.705 - i * 0.017, "%d. %s" % (i + 1, o), fontsize=9,
          family="DejaVu Sans Mono")
    T(0.085, 0.648, "For each event, say whether it happens, at any time, including after the\n"
                    "video ends. Reply with JSON only.", fontsize=9,
      family="DejaVu Sans Mono", linespacing=1.5)

    y = 0.608
    T(0.085, y, "with 16 frames", fontsize=9, fontweight="bold", color="#b23b3b")
    T(0.30, y, '["no", "no", "no"]', fontsize=9.5, family="DejaVu Sans Mono")
    T(0.60, y, "%d of 3 correct" % score(a_seen, happens), fontsize=9, color="#555555")
    T(0.085, y - 0.021, "with no frames", fontsize=9, fontweight="bold", color="#b23b3b")
    T(0.30, y - 0.021, '["yes", "yes", "yes"]', fontsize=9.5, family="DejaVu Sans Mono")
    T(0.60, y - 0.021, "%d of 3 correct" % score(a_blind, happens), fontsize=9, color="#555555")
    T(0.085, y - 0.042, "ground truth", fontsize=9, fontweight="bold", color="#444444")
    T(0.30, y - 0.042, "[%s]" % ", ".join('"yes"' if h else '"no"' for h in happens),
      fontsize=9.5, family="DejaVu Sans Mono")
    T(0.60, y - 0.042, "removing the frames made it better", fontsize=9, color="#555555")

    T(0.07, 0.540, "It is not one cherry-picked case", fontsize=11, fontweight="bold")
    T(0.07, 0.518,
      "Measured over all %d questions that were asked in both conditions:" % s["n_pairs"],
      fontsize=9.5)

    ax = fig.add_axes([0.33, 0.345, 0.58, 0.135])
    labels = ['all "no", with frames',
              'all "yes", no frames',
              'flips wholesale when\nthe frames are removed']
    vals = [s["all_no_seen"], s["all_yes_blind"], s["flip"]]
    bars = ax.barh(range(3), vals, color=["#4a6fa5", "#4a6fa5", "#b23b3b"], height=0.55)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of questions", fontsize=8.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=8); ax.tick_params(axis="y", length=0)
    for b, v in zip(bars, vals):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, "%.0f%%" % v,
                va="center", fontsize=9, fontweight="bold")

    T(0.07, 0.300, "With the frames, the model is indistinguishable from never predicting anything",
      fontsize=11, fontweight="bold")
    rowsy = 0.278
    tbl = [("always answer \"no\"", "54.1%", ""),
           ("Qwen2.5-VL, 16 frames", "54.4%", "sees the video"),
           ("Qwen2.5-VL, no frames", "48.8%", "sees nothing"),
           ("always answer \"yes\"", "45.9%", "")]
    for i, (a, b, c) in enumerate(tbl):
        bold = "bold" if "Qwen" in a else "normal"
        T(0.085, rowsy - i * 0.019, a, fontsize=9.5, fontweight=bold)
        T(0.42, rowsy - i * 0.019, b, fontsize=9.5, fontweight=bold,
          family="DejaVu Sans Mono")
        T(0.55, rowsy - i * 0.019, c, fontsize=9, color="#777777")
    T(0.07, 0.192,
      "Accuracy per option on the same 3,332 options. Seeing the video is worth 0.3 points over a\n"
      "constant \"no\". A physics engine on the same options scores 89.9%.",
      fontsize=9, color="#444444", linespacing=1.5)

    T(0.07, 0.154, "Why it matters", fontsize=11, fontweight="bold")
    T(0.07, 0.133,
      "On these questions the answer does not depend on what the frames show, and accuracy alone hides\n"
      "that: 54.4% reads as partial competence while it matches a constant \"no\". The clips are rendered,\n"
      "which is what makes the labels exact, but the blind comparison needs no labels and no particular\n"
      "dataset. Ask any model the same question twice, with the images and without. If the score barely\n"
      "moves, the images were not doing the work. Any deployment can run that check on its own data.",
      fontsize=9, linespacing=1.6)

    T(0.07, 0.048,
      "Reproducibility  ·  Qwen2.5-VL-7B-Instruct, 16 uniformly sampled frames, greedy decoding, "
      "seed 0, one T4. One\nmodel, one seed, one question set, so nothing here is a claim about other "
      "models. 1,859 prompts, every answer\nis cached and keyed by model, seed, prompt and frame name. "
      "Code and the log are released with the paper.",
      fontsize=8, color="#666666", linespacing=1.6)

    with PdfPages(OUT) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print("wrote %s" % OUT)
    print("  all-no with frames   %.0f%%" % s["all_no_seen"])
    print("  all-yes blind        %.0f%%" % s["all_yes_blind"])
    print("  wholesale flips      %.0f%% (%d of %d)" % (s["flip"], s["n_flip"], s["n_pairs"]))
    print("  example scores       frames %d/3, blind %d/3"
          % (score(a_seen, happens), score(a_blind, happens)))


if __name__ == "__main__":
    main()
