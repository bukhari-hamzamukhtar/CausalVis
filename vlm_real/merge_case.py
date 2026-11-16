"""
vlm_real/merge_case.py  —  the two case pages as one PDF for the VLM4RWD upload

Page 1 is the real dashcam control, because the call asks for real-world examples.
Page 2 is the rendered-video case, which is where the ground truth is exact.

    python vlm_real/merge_case.py [--out <path>]
"""

import argparse
import os
import shutil

from pypdf import PdfWriter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAGES = [os.path.join(HERE, "real_video_case.pdf"),
         os.path.join(ROOT, "vlm_baseline", "grounding_failure",
                      "grounding_failure_case.pdf")]
DOWNLOADS = os.path.join(os.path.expanduser("~"), "Downloads")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "grounding_failure_case.pdf"))
    ap.add_argument("--downloads", default=DOWNLOADS)
    a = ap.parse_args()

    for p in PAGES:
        if not os.path.exists(p):
            raise SystemExit("missing %s: build it first" % p)

    w = PdfWriter()
    for p in PAGES:
        w.append(p)
    with open(a.out, "wb") as fh:
        w.write(fh)
    print("wrote %s (%d pages)" % (a.out, len(w.pages)))

    if os.path.isdir(a.downloads):
        dest = os.path.join(a.downloads, "grounding_failure_case.pdf")
        shutil.copy2(a.out, dest)
        print("copied to %s" % dest)


if __name__ == "__main__":
    main()
