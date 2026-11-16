"""Kaggle CPU job: how much does the picture actually change, frame by frame.

A clip can carry an accident annotation and still show nothing a reader could see: clip
000086 is a dark, motion blurred night scene where the vehicles involved are far away, and
at the resolution the model is given, frame 31 looks like frame 28. Grading a model for
answering "no collision" there would be scoring it against evidence that is not present.

So the picture is measured rather than assumed. For every clip this writes the mean absolute
difference between each consecutive pair of its 50 frames, downscaled to 160x90 grey. The
accident frame is NOT used here and is not even uploaded: the profile is written out whole
and the onset-relative reading is done on the laptop against the answer key.

Dashcam footage moves constantly because the camera moves, so only a clip's change relative
to its own baseline means anything. That ratio is formed later, per clip.

Writes /kaggle/working/out/motion/motion.csv: clip, d01, d02, ... d49
"""

import csv
import glob
import json
import os

import numpy as np
from PIL import Image

hits = glob.glob("/kaggle/input/**/questions_ccd.json", recursive=True)
if not hits:
    raise SystemExit("code dataset not found under /kaggle/input")
clips = sorted({i["clip"] for i in json.load(open(hits[0], encoding="utf-8"))})

frames = glob.glob("/kaggle/input/**/CrashBest", recursive=True)
if not frames:
    raise SystemExit("CCD frames not found")
root = frames[0]
print("clips:", len(clips), "| frames:", root, flush=True)

out_dir = "/kaggle/working/out/motion"
os.makedirs(out_dir, exist_ok=True)


def grey(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((160, 90), Image.BILINEAR), dtype=np.float32)


done = skipped = 0
with open(os.path.join(out_dir, "motion.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["clip"] + ["d%02d" % i for i in range(1, 50)])
    for c in clips:
        paths = [os.path.join(root, "C_%s_%02d.jpg" % (c, i)) for i in range(1, 51)]
        if not all(os.path.exists(p) for p in paths):
            skipped += 1
            continue
        try:
            a = [grey(p) for p in paths]
        except Exception as e:
            print("clip %s unreadable: %s" % (c, e), flush=True)
            skipped += 1
            continue
        w.writerow([c] + ["%.4f" % float(np.abs(a[i + 1] - a[i]).mean()) for i in range(49)])
        done += 1
        if done % 50 == 0:
            print("%d/%d" % (done, len(clips)), flush=True)
print("done: %d clips, %d skipped" % (done, skipped), flush=True)
