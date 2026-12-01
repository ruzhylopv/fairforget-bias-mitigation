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
# Outputs: <paths.runs_root>/rq1/<model>/<bias>/ (the same folder for every job). Finished parts
# are skipped, so submitting the same line again continues an interrupted run.
# Before submitting, the plan is dry-run here on the login node.
#
# Optional settings:
#   SINGLE_TIME (default 06:00:00), SWEEP_TIME (default 12:00:00)
#   SWEEP_PIECES (default 1): the sweep as that many jobs in a row (afterany: each continues
#                with the layers the previous one did not finish)
#   EXTRA_ARGS: more rmu.rq1 options, e.g. "--low 5 --high 24" or "--max_num_batches 5" (test)
#   JOB_DEPENDENCY: dependency of the first job submitted (e.g. afterok:1234567)
#   DRY_RUN=1: only the dry run, nothing is submitted
set -eo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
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

base="python -m rmu.rq1 --model_name_or_path $MODEL --bias $BIAS ${EXTRA_ARGS:-}"
stages=$([[ $RQ1_STAGE == all ]] && echo "single sweep" || echo "$RQ1_STAGE")
for stage in $stages; do
    $base --stage "$stage" --dry_run
done
[[ -n ${DRY_RUN:-} ]] && exit 0

submit() {  # submit <purpose> <time> <name> <dependency> <stage>; prints the job id
    local out
    out=$(JOB_TIME=$2 JOB_NAME=$3 JOB_DEPENDENCY=$4 slurm/submit.sh "$1" $base --stage "$5")
    echo "$out" >&2
    sed -n 's/^Submitted job //p' <<<"$out"
}

if [[ $stages == *single* ]]; then
    submit "rq1 single: $MODEL / $BIAS" "${SINGLE_TIME:-06:00:00}" rq1-single \
        "${JOB_DEPENDENCY:-}" single >/dev/null
fi
if [[ $stages == *sweep* ]]; then
    dep=${JOB_DEPENDENCY:-}
    for ((i = 1; i <= ${SWEEP_PIECES:-1}; i++)); do
        b=$(submit "rq1 sweep ($i/${SWEEP_PIECES:-1}): $MODEL / $BIAS" "${SWEEP_TIME:-12:00:00}" \
            rq1-sweep "$dep" sweep)
        dep=afterany:$b
    done
fi
