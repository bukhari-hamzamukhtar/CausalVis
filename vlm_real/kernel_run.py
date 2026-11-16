"""Kaggle GPU job: the real-video grounding probe.

Two datasets are mounted read-only under /kaggle/input: this project's small code dataset
and the Car Crash Dataset. Nothing is downloaded and nothing large is written, so the
session's own disk stays almost empty.

Answers from earlier sessions can be attached as further datasets; anything already in one
is never asked again, so a run that hits the session limit continues where it stopped.

Filled in by vlm_real/prepare.py.
"""

import glob
import os
import shutil
import subprocess
import sys

JOB = "__JOB__"
CONDITIONS = "__CONDITIONS__"
LIMIT = "__LIMIT__"
HOURS = "__HOURS__"
MODEL = "__MODEL__"
DTYPE = "__DTYPE__"
SEED = "__SEED__"
MAXPIX = "__MAXPIX__"
SHARD = "__SHARD__"

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.51.3", "accelerate", "qwen-vl-utils"], check=True)

hits = glob.glob("/kaggle/input/**/job.py", recursive=True)
if not hits:
    raise SystemExit("code dataset not found under /kaggle/input")
code = os.path.dirname(hits[0])

work = "/tmp/proj"          # outside /kaggle/working, so Kaggle does not save copies of it
shutil.rmtree(work, ignore_errors=True)
shutil.copytree(code, work)

ccd = glob.glob("/kaggle/input/**/CrashBest", recursive=True)
if not ccd:
    raise SystemExit("CCD frames not found: attach asefjamilajwad/car-crash-dataset-ccd")
ccd_root = os.path.dirname(ccd[0])

caches = sorted(p for p in glob.glob("/kaggle/input/**/answers*.jsonl", recursive=True))
print("code:", code, "| ccd:", ccd_root, "| caches:", caches, flush=True)

out_dir = "/kaggle/working/out/%s" % JOB
os.makedirs(out_dir, exist_ok=True)
subprocess.run(["nvidia-smi"], check=False)

cmd = [sys.executable, "job.py",
       "--questions", os.path.join(work, "questions_ccd.json"),
       "--out", os.path.join(out_dir, "answers.jsonl"),
       "--ccd", ccd_root,
       "--hours", HOURS, "--model", MODEL, "--dtype", DTYPE, "--backend", "hf",
       "--conditions", CONDITIONS, "--seed", SEED, "--max-pixels", MAXPIX]
if LIMIT:
    cmd += ["--limit", LIMIT]
if SHARD:
    cmd += ["--shard", SHARD]
if caches:
    cmd += ["--cache", ",".join(caches)]
print("running:", " ".join(cmd), flush=True)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run(cmd, cwd=work, env=env, check=False)

p = os.path.join(out_dir, "answers.jsonl")
n = sum(1 for _ in open(p, encoding="utf-8")) if os.path.exists(p) else 0
print("answers written this session:", n, flush=True)
