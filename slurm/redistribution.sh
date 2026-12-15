#!/bin/bash
# Bias redistribution (python -m redistribution.pipeline) for one checkpoint, as one GPU job.
#
#   slurm/redistribution.sh <model> [<checkpoint> <tag>]
#   or: make redistribution MODEL=... [CKPT=... TAG=...]
#
#   no checkpoint   the original model: tag "baseline", needed once per model
#   checkpoint      any save_pretrained folder (rmu.unlearn, evaluation.unlearn_eval, ...);
#                   tag e.g. adaptive-rmu-L32-a5-seed42 (docs/redistribution.md)
#
# Before submitting, the pipeline is dry-run here on the login node, so a run that cannot
# start (missing checkpoint or data, a drift layer the model does not have, another run under
# the same tag) fails now instead of after the queue. A run that was cut off continues where it
# stopped: submit the same line again (finished steps are skipped).
#
# Optional settings:
#   JOB_TIME (default 00:45:00)   SEED (training seed, if the tag has no -seed<N>)
#   AXES ("race religion", default all)   LIMIT (first N items per step, for a quick check)
#   EXTRA_ARGS (any other pipeline option, e.g. "--layer_id 24 --no-bbq")
#   JOB_DEPENDENCY (e.g. afterok:1234567, to start after the unlearning job)
#   DRY_RUN=1: only the dry run, nothing is submitted
set -eo pipefail

if [[ $# -lt 1 || $# -eq 2 ]]; then
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
MODEL=$1
CKPT=${2:-}
TAG=${3:-}

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_DIR"
source slurm/env.sh

args=(--model "$MODEL")
[[ -n $CKPT ]] && args+=(--checkpoint "$(realpath -m "$CKPT")" --tag "$TAG")
[[ -n ${SEED:-} ]] && args+=(--seed "$SEED")
[[ -n ${AXES:-} ]] && args+=(--axes $AXES)
[[ -n ${LIMIT:-} ]] && args+=(--limit "$LIMIT")
# shellcheck disable=SC2206  # EXTRA_ARGS is meant to split into options
[[ -n ${EXTRA_ARGS:-} ]] && args+=($EXTRA_ARGS)

python -m redistribution.pipeline "${args[@]}" --dry_run
[[ -n ${DRY_RUN:-} ]] && exit 0

JOB_TIME=${JOB_TIME:-00:45:00} JOB_NAME=redistribution JOB_DEPENDENCY=${JOB_DEPENDENCY:-} \
    slurm/submit.sh "redistribution: $MODEL / ${TAG:-baseline}" \
    python -m redistribution.pipeline "${args[@]}"
