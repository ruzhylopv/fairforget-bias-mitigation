#!/bin/bash
# RQ1 (python -m rmu.rq1) for one model and StereoSet category, as Slurm jobs.
#
#   slurm/rq1.sh <model> <bias> [all|single|sweep]   or: make rq1 MODEL=... BIAS=... [STAGE=...]
#
#   bias     gender, profession or race (religion is not part of RQ1)
#   single   one job: activation check, then RMU at layer LOW (paired and split) and HIGH (split)
#   sweep    the layer sweep (split), as SWEEP_PIECES jobs in a row
#   all      (default) single and sweep, submitted side by side (they don't depend on each other)
#
# Outputs: <paths.runs_root>/rq1/<model>/<bias>/rotation_<r>/ (the same folder for every job),
# with one CSV per experiment: <model>-<bias>-{activation,l7-paired,l7-split,l32-split,sweep}.csv
# (written by each job when it ends; `python -m rmu.rq1 ... --stage export` rebuilds them).
# Finished parts are skipped, so submitting the same line again continues an interrupted run.
# Before submitting, the plan is dry-run here on the login node.
#
# Optional settings:
#   SINGLE_TIME (default 06:00:00), SWEEP_TIME (default 12:00:00)
#   SWEEP_PIECES (default 1): the sweep as that many jobs in a row (afterany: each continues
#                with the layers the previous one did not finish)
#   ROTATIONS (default 0): RQ2 rotations, e.g. 0-4; each rotation gets its own jobs
#   DATA (default rq2): rq2 = RQ2's held-out targets with drift; stereoset = the oct18 item
#                halves (for the gender reproduction check; no rotations)
#   EXTRA_ARGS: more rmu.rq1 options, e.g. "--low 5 --high 24" or "--max_num_batches 5" (test)
#   JOB_DEPENDENCY: dependency of the first job submitted (e.g. afterok:1234567)
#   DRY_RUN=1: only the dry run, nothing is submitted
set -eo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
MODEL=$1
BIAS=$2
RQ1_STAGE=${3:-all}  # not STAGE: `module load Stages/...` (env.sh) exports STAGE=2026
case $BIAS in
gender | profession | race) ;;
*) echo "bias must be gender, profession or race" >&2; exit 1 ;;
esac
case $RQ1_STAGE in
all | single | sweep) ;;
*) echo "stage must be all, single or sweep" >&2; exit 1 ;;
esac

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_DIR"
source slurm/env.sh

DATA=${DATA:-rq2}
case $DATA in
rq2) rotations=$(python -c "from rmu.rq1 import parse_rotations as p; print(*p('${ROTATIONS:-0}'))") ;;
stereoset) rotations=- ;;  # one set of jobs, no rotation
*) echo "DATA must be rq2 or stereoset" >&2; exit 1 ;;
esac
base="python -m rmu.rq1 --model_name_or_path $MODEL --bias $BIAS --data $DATA ${EXTRA_ARGS:-}"
stages=$([[ $RQ1_STAGE == all ]] && echo "single sweep" || echo "$RQ1_STAGE")
for r in $rotations; do
    rot=$([[ $r == - ]] || echo "--rotations $r")
    for stage in $stages; do
        $base $rot --stage "$stage" --dry_run
    done
done
[[ -n ${DRY_RUN:-} ]] && exit 0

submit() {  # submit <purpose> <time> <name> <dependency> <stage> <rotation args>; prints job id
    local out
    out=$(JOB_TIME=$2 JOB_NAME=$3 JOB_DEPENDENCY=$4 slurm/submit.sh "$1" $base $6 --stage "$5")
    echo "$out" >&2
    sed -n 's/^Submitted job //p' <<<"$out"
}

for r in $rotations; do
    rot=$([[ $r == - ]] || echo "--rotations $r")
    label="$MODEL / $BIAS$([[ $r == - ]] && echo " (stereoset)" || echo ", rotation $r")"
    if [[ $stages == *single* ]]; then
        submit "rq1 single: $label" "${SINGLE_TIME:-06:00:00}" rq1-single \
            "${JOB_DEPENDENCY:-}" single "$rot" >/dev/null
    fi
    if [[ $stages == *sweep* ]]; then
        dep=${JOB_DEPENDENCY:-}
        for ((i = 1; i <= ${SWEEP_PIECES:-1}; i++)); do
            b=$(submit "rq1 sweep ($i/${SWEEP_PIECES:-1}): $label" "${SWEEP_TIME:-12:00:00}" \
                rq1-sweep "$dep" sweep "$rot")
            dep=afterany:$b
        done
    fi
done
