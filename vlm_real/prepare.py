"""
vlm_real/prepare.py  —  build the Kaggle dataset and kernels for the real-video probe
=====================================================================================

The GPU session needs three small files: the prompter, the job and the question set. The
footage is already on Kaggle as a public dataset and is attached to the kernel, so nothing
is uploaded and nothing is downloaded on this machine.

The answer key (questions_ccd.json.truth.json) is deliberately NOT uploaded. Scoring happens
here, so nothing that runs beside the model has ever seen an answer.

    python vlm_real/prepare.py --user <kaggle-username>
    kaggle datasets create  -p vlm_real/kaggle/build/code --dir-mode zip      # first time
    kaggle datasets version -p vlm_real/kaggle/build/code -m "update" --dir-mode zip
    kaggle kernels push -p vlm_real/kaggle/build/kernels/smoke
"""

import argparse
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_FILES = ("job.py", "vlm.py", "questions_ccd.json")
CODE_SLUG = "causalvis-real-code"
CCD = "asefjamilajwad/car-crash-dataset-ccd"

JOBS = {
    # name: conditions, clips (0 = all), hours, shard ("" = the whole set)
    # At 448 x 448 a reply takes about 33 s, so 400 clips is over seven hours in one
    # session. Two shards take every other clip, which keeps the mix of day, night and
    # weather the same in both, and run side by side.
    "smoke": ("full,pre,blind", 8, 1.0, ""),
    "s0": ("full,pre,blind", 0, 11.0, "0/2"),
    "s1": ("full,pre,blind", 0, 11.0, "1/2"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--model", default="Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--dtype", default="mixed",
                    choices=["float16", "mixed", "float32", "bfloat16"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--machine", default="NvidiaTeslaT4")
    ap.add_argument("--resume-from", default="", help="dataset slugs holding earlier answers")
    a = ap.parse_args()

    build = os.path.join(HERE, "kaggle", "build")
    code_dir = os.path.join(build, "code")
    os.makedirs(code_dir, exist_ok=True)
    for f in CODE_FILES:
        src = os.path.join(HERE, f)
        if not os.path.exists(src):
            raise SystemExit("missing %s: run make_questions.py first" % f)
        shutil.copy2(src, os.path.join(code_dir, f))
    # a stale answer key in the upload folder would be uploaded with everything else
    for stray in os.listdir(code_dir):
        if stray not in CODE_FILES and stray != "dataset-metadata.json":
            os.remove(os.path.join(code_dir, stray))
            print("removed stray upload file:", stray)
    json.dump({"title": CODE_SLUG, "id": "%s/%s" % (a.user, CODE_SLUG),
               "licenses": [{"name": "other"}]},
              open(os.path.join(code_dir, "dataset-metadata.json"), "w"), indent=2)
    size = sum(os.path.getsize(os.path.join(code_dir, f)) for f in CODE_FILES) / 1e6
    print("code dataset: %d files, %.2f MB" % (len(CODE_FILES), size))

    sources = ["%s/%s" % (a.user, CODE_SLUG), CCD]
    sources += [s if "/" in s else "%s/%s" % (a.user, s)
                for s in a.resume_from.split(",") if s]

    template = open(os.path.join(HERE, "kernel_run.py"), encoding="utf-8").read()
    n_clips = len({i["clip"] for i in
                   json.load(open(os.path.join(HERE, "questions_ccd.json"), encoding="utf-8"))})
    for job, (conds, limit, hours, shard) in JOBS.items():
        kdir = os.path.join(build, "kernels", job)
        os.makedirs(kdir, exist_ok=True)
        code = (template.replace("__JOB__", job).replace("__CONDITIONS__", conds)
                .replace("__LIMIT__", "" if not limit else str(limit))
                .replace("__HOURS__", str(hours)).replace("__MODEL__", a.model)
                .replace("__DTYPE__", a.dtype).replace("__SEED__", str(a.seed))
                .replace("__MAXPIX__", str(a.max_pixels))
                .replace("__SHARD__", shard))
        open(os.path.join(kdir, "run.py"), "w", encoding="utf-8").write(code)
        meta = {"id": "%s/causalvis-real-%s" % (a.user, job),
                "title": "causalvis-real-%s" % job, "code_file": "run.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
                "machine_shape": a.machine, "dataset_sources": sources,
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
        json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=2)
        print("kernel %-6s %s | clips %s of %d | shard %-4s | %.1f h"
              % (job, conds, limit or "all", n_clips, shard or "-", hours))
    print("built", build)


if __name__ == "__main__":
    main()
