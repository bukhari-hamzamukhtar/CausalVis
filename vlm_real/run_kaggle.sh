#!/bin/bash
# Push one real-video job to Kaggle, wait for it, and download its answers into
# vlm_real/kaggle/outputs/<job>.
#
#   bash vlm_real/run_kaggle.sh smoke
#   bash vlm_real/run_kaggle.sh main 43200
#
# The Kaggle CLI reads its own credentials; nothing is passed on the command line here.
# Pass "nopush" as the third argument to wait for a job that is already running.
JOB=$1
T=${2:-43200}
PUSH=${3:-push}
USER=${KAGGLE_USER:-bukharihamzamukhtar}
K="python -m kaggle"
SLUG="$USER/causalvis-real-$JOB"
BUILD="/g/CausalVis/vlm_real/kaggle/build/kernels/$JOB"
DEST="/g/CausalVis/vlm_real/kaggle/outputs/$JOB"

if [ "$PUSH" = "push" ]; then
  while true; do
    r=$(cd "$BUILD" && $K kernels push -p . 2>&1 | grep -v Warning | tail -1)
    case "$r" in
      *successfully*) echo "[$(date +%T)] pushed $JOB"; break ;;
      *) echo "[$(date +%T)] not pushed yet: ${r:0:90}"; sleep 300 ;;
    esac
  done
fi

while true; do
  s=$($K kernels status "$SLUG" 2>&1 | grep -v Warning | tail -1)
  case "$s" in
    *COMPLETE*|*ERROR*|*CANCEL*) echo "[$(date +%T)] $JOB: $s"; break ;;
    *RUNNING*|*QUEUED*) sleep 120 ;;
    *) echo "[$(date +%T)] $JOB: no status (${s:0:90}), retrying"; sleep 120 ;;
  esac
done

mkdir -p "$DEST"
for try in 1 2 3 4 5; do
  $K kernels output "$SLUG" -p "$DEST" 2>&1 | grep -v Warning | tail -2
  [ -s "$DEST/out/$JOB/answers.jsonl" ] && break
  echo "[$(date +%T)] download incomplete (try $try), retrying"; sleep 60
done
if [ -s "$DEST/out/$JOB/answers.jsonl" ]; then
  echo "FETCHED $JOB: $(wc -l < "$DEST/out/$JOB/answers.jsonl") answers"
else
  echo "FETCH FAILED $JOB"
fi
